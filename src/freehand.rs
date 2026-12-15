use crate::config::MochiConfig;
use crate::llm::{LlmClient, ModelResponse, ResourceMeter, ResponseItem};
use crate::probe_hub::ProbeWriteGuard;
use crate::prompts::extract_json_value;
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::shell::{BashToolResult, run_bash_parallel_sandboxed, run_bash_sandboxed};
use crate::transcript::{SelfPruneStats, Transcript};
use anyhow::{Context, Result, anyhow};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Shared Freehand agent driver for Specifier and Executor:
/// handles dynamic model context & KV-cache pricing, suffix-optimal garbage collection of
/// model-marked prunable outputs + emergency compaction, parallel sandboxed `bash`, and Probe integrity.
pub struct FreehandDriver<'a> {
    pub workspace_dir: &'a Path,
    pub max_timeout_sec: u64,
    pub context_limit: usize,
    pub compaction_ratio: f32,
    pub cache_read_ratio: f32,
    pub policy: SandboxPolicy,
    pub approver: Option<Arc<dyn PermissionApprover>>,
    pub baseline_hashes: Option<HashMap<PathBuf, String>>,
    pub probe_write_guard: Option<Arc<ProbeWriteGuard>>,
}

impl<'a> FreehandDriver<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        workspace_dir: &'a Path,
        max_timeout_sec: u64,
        context_limit: usize,
        compaction_ratio: f32,
        policy: SandboxPolicy,
        approver: Option<Arc<dyn PermissionApprover>>,
        baseline_hashes: Option<HashMap<PathBuf, String>>,
    ) -> Self {
        Self {
            workspace_dir, max_timeout_sec, context_limit, compaction_ratio, cache_read_ratio: 0.15,
            policy, approver, baseline_hashes, probe_write_guard: None,
        }
    }

    pub fn with_probe_write_guard(mut self, guard: Option<Arc<ProbeWriteGuard>>) -> Self {
        self.probe_write_guard = guard;
        self
    }

    pub async fn resolve_dynamic_context(
        &mut self,
        config: &MochiConfig,
        llm: &dyn LlmClient,
        model: &str,
        custom_compaction: bool,
        meter: &mut ResourceMeter,
    ) {
        meter.compaction_ratio = self.compaction_ratio;
        if let Some(caps) = llm.model_caps(model).await {
            self.cache_read_ratio = caps.cache_read_ratio;
            if !custom_compaction && caps.context_length > 0 {
                self.context_limit = config.effective_context_budget(Some(caps.context_length));
                meter.context_limit = self.context_limit;
            }
        }
    }

    /// Runs suffix-optimal KV-cache garbage collection on model-marked outputs before each LLM turn,
    /// falling back to deterministic emergency compaction only if context still hits `compaction_ratio`.
    pub fn maybe_gc_or_compact(
        &self,
        transcript: &mut Transcript,
        meter: &ResourceMeter,
        llm: &dyn LlmClient,
    ) -> Result<(Option<SelfPruneStats>, Option<usize>)> {
        let force = transcript.should_compact(self.context_limit, self.compaction_ratio);
        let rem = meter.remaining_turns();
        let pruned = transcript.collect_marked_if_optimal(self.cache_read_ratio, rem, force)?;
        if pruned.is_some() {
            llm.record_self_prune();
        }
        let compacted = if transcript.should_compact(self.context_limit, self.compaction_ratio)
            && transcript.emergency_compact(self.context_limit, self.compaction_ratio)?
        {
            Some(transcript.compactions)
        } else {
            None
        };
        Ok((pruned, compacted))
    }

    /// Executes one or more same-turn `bash` calls concurrently (capped at `MAX_BATCH_CONCURRENCY`),
    /// preserving input order and verifying read-only Probe hashes.
    pub async fn exec_bash_parallel(&self, commands: &[(String, u64)]) -> Result<Vec<(BashToolResult, String)>> {
        let results = if commands.len() == 1 {
            vec![run_bash_sandboxed(
                self.workspace_dir, &commands[0].0, commands[0].1, self.max_timeout_sec, &self.policy, self.approver.as_deref(),
            ).await?]
        } else {
            run_bash_parallel_sandboxed(
                self.workspace_dir, commands, self.max_timeout_sec, &self.policy, self.approver.clone(),
            ).await?
        };
        if let Some(hashes) = &self.baseline_hashes {
            self.verify_hashes_with_guard(hashes).await?;
        }
        Ok(results.into_iter().map(|r| { let s = r.format_compact(); (r, s) }).collect())
    }

    async fn verify_hashes_with_guard(&self, expected: &HashMap<PathBuf, String>) -> Result<()> {
        for (path, orig_hash) in expected {
            let mut actual = blake3::hash(
                &fs::read(path).with_context(|| format!("read-only probe missing after command: {}", path.display()))?,
            )
            .to_hex()
            .to_string();
            if actual == *orig_hash {
                continue;
            }
            if let Some(g) = &self.probe_write_guard {
                if g.is_permitted(path, &actual) {
                    continue;
                }
                for _ in 0..15 {
                    if g.active_writes() == 0 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    let bytes = fs::read(path).with_context(|| format!("read-only probe missing after command: {}", path.display()))?;
                    actual = blake3::hash(&bytes).to_hex().to_string();
                    if actual == *orig_hash || g.is_permitted(path, &actual) {
                        break;
                    }
                }
                if actual == *orig_hash || g.is_permitted(path, &actual) {
                    continue;
                }
            }
            return Err(anyhow!("Executor tampered with read-only probe file {}", path.display()));
        }
        Ok(())
    }
}

fn sanitize_tool_args(raw: &str) -> String {
    if serde_json::from_str::<serde_json::Value>(raw).is_ok_and(|v| v.is_object()) {
        raw.to_string()
    } else {
        r#"{"_truncated_invalid_json":true}"#.into()
    }
}

/// Extracts native OpenAI Responses `function_call` items (sanitizing truncated JSON once so transcripts
/// never poison subsequent LLM requests with HTTP 400), with a clean text-JSON fallback.
pub fn normalize_tool_calls(reply: &ModelResponse, prefix: &str, step: usize) -> (Vec<ResponseItem>, Vec<(String, String, String)>) {
    let mut calls = Vec::new();
    let mut sanitized = Vec::with_capacity(reply.output.len());
    for item in &reply.output {
        match item {
            ResponseItem::FunctionCall { call_id, name, arguments } => {
                let clean = sanitize_tool_args(arguments);
                calls.push((call_id.clone(), name.clone(), clean.clone()));
                sanitized.push(ResponseItem::FunctionCall {
                    call_id: call_id.clone(), name: name.clone(), arguments: clean,
                });
            }
            other => sanitized.push(other.clone()),
        }
    }
    if !calls.is_empty() {
        return (sanitized, calls);
    }
    let text = reply.output_text();
    if let Ok(val) = extract_json_value(&text) && let Some(act) = val.get("action").and_then(|v| v.as_str()) {
        let (cid, args) = (format!("{prefix}_{step}"), val.to_string());
        return (vec![ResponseItem::function_call(&cid, act, &args)], vec![(cid, act.to_string(), args)]);
    }
    (sanitized, Vec::new())
}
