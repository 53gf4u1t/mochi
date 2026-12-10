use crate::config::MochiConfig;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem};
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::shell::{BashToolResult, run_bash_parallel_sandboxed, run_bash_sandboxed, verify_probe_hashes};
use crate::transcript::{SelfPruneStats, Transcript};
use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Shared Freehand agent driver for Specifier and Executor:
/// handles dynamic model context limits, 2-step self-prune/emergency compaction,
/// single or same-turn parallel sandboxed `bash`, read-only Probe integrity checks, and transcript disk sync.
pub struct FreehandDriver<'a> {
    pub workspace_dir: &'a Path,
    pub max_timeout_sec: u64,
    pub transcript_path: PathBuf,
    pub context_limit: usize,
    pub compaction_ratio: f32,
    pub compaction_demanded: bool,
    pub cache_read_ratio: f32,
    pub turns_since_prune: usize,
    pub policy: SandboxPolicy,
    pub approver: Option<Arc<dyn PermissionApprover>>,
    pub baseline_hashes: Option<HashMap<PathBuf, String>>,
}

impl<'a> FreehandDriver<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        workspace_dir: &'a Path,
        max_timeout_sec: u64,
        transcript_path: PathBuf,
        context_limit: usize,
        compaction_ratio: f32,
        policy: SandboxPolicy,
        approver: Option<Arc<dyn PermissionApprover>>,
        baseline_hashes: Option<HashMap<PathBuf, String>>,
    ) -> Self {
        Self {
            workspace_dir, max_timeout_sec, transcript_path, context_limit, compaction_ratio,
            compaction_demanded: false, cache_read_ratio: 0.15, turns_since_prune: 0,
            policy, approver, baseline_hashes,
        }
    }

    pub async fn resolve_dynamic_context(
        &mut self,
        config: &MochiConfig,
        llm: &dyn LlmClient,
        model: &str,
        custom_compaction: bool,
        meter: &mut ResourceMeter,
    ) {
        if let Some(caps) = llm.model_caps(model).await {
            self.cache_read_ratio = caps.cache_read_ratio;
            if !custom_compaction && caps.context_length > 0 {
                self.context_limit = config.effective_context_budget(Some(caps.context_length));
                meter.context_limit = self.context_limit;
            }
        }
    }

    pub fn note_turn(&mut self) { self.turns_since_prune += 1; }

    pub fn format_meter_with_prune_advice(&self, transcript: &Transcript, meter: &ResourceMeter) -> String {
        let base = meter.format();
        let rem = meter.max_turns.saturating_sub(meter.turn);
        if let Some((waste, be)) = transcript.kv_prune_advice(self.cache_read_ratio, rem, self.turns_since_prune) {
            format!("{base}\n[Prune: ADVISED — ~{waste} stale tool tok >= {be} KV break-even; batch-prune stale lines in 1 bash call now]")
        } else { base }
    }

    /// Enforces 2-step compaction: first demands model-driven bash pruning; on next turn falls back
    /// to emergency deterministic compaction and returns `Some(compactions_count)`.
    pub fn check_compaction(&mut self, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<Option<usize>> {
        if !transcript.should_compact(self.context_limit, self.compaction_ratio) {
            self.compaction_demanded = false;
            return Ok(None);
        }
        if self.compaction_demanded {
            self.compaction_demanded = false;
            if transcript.emergency_compact(self.context_limit, self.compaction_ratio)? {
                self.turns_since_prune = 0;
                return Ok(Some(transcript.compactions));
            }
            return Ok(None);
        }
        self.compaction_demanded = true;
        meter.context_tokens = transcript.estimated_tokens();
        transcript.push(ResponseItem::user(format!(
            "MANDATORY COMPACTION: Context {} >= {:.0}% limit. Use `bash` THIS TURN to prune verbose lines in `{}` keeping lines 1-2, a work summary, and your latest state.\n{}",
            meter.context_tokens, self.compaction_ratio * 100.0, self.transcript_path.display(), meter.format()
        )))?;
        Ok(None)
    }

    /// Executes one or more same-turn `bash` calls concurrently (capped at `MAX_BATCH_CONCURRENCY`),
    /// preserving input order, verifying read-only Probe hashes, and syncing any transcript self-pruning.
    pub async fn exec_bash_parallel(
        &mut self,
        transcript: &mut Transcript,
        commands: &[(String, u64)],
    ) -> Result<(Vec<(BashToolResult, String)>, Option<SelfPruneStats>)> {
        let results = if commands.len() == 1 {
            vec![run_bash_sandboxed(
                self.workspace_dir, &commands[0].0, commands[0].1, self.max_timeout_sec, &self.policy, self.approver.as_deref(),
            ).await?]
        } else {
            run_bash_parallel_sandboxed(
                self.workspace_dir, commands, self.max_timeout_sec, &self.policy, self.approver.clone(),
            ).await?
        };
        if let Some(hashes) = &self.baseline_hashes { verify_probe_hashes(hashes)?; }
        let mut pairs: Vec<(BashToolResult, String)> = results.into_iter().map(|r| { let s = r.format_compact(); (r, s) }).collect();
        let mut note = String::new();
        let pruned = self.sync_transcript(transcript, &mut note);
        if !note.is_empty() && let Some((_, last_out)) = pairs.last_mut() { last_out.push_str(&note); }
        Ok((pairs, pruned))
    }

    fn sync_transcript(&mut self, transcript: &mut Transcript, out: &mut String) -> Option<SelfPruneStats> {
        match transcript.sync_from_disk() {
            Ok(Some(st)) => {
                self.compaction_demanded = false;
                self.turns_since_prune = 0;
                out.push_str(&format!(
                    "\n[transcript self-pruned #{}: {} -> {} tok (-{})]",
                    st.edit_number, st.before_tokens, st.after_tokens, st.tokens_saved
                ));
                Some(st)
            }
            Ok(None) => None,
            Err(err) => {
                out.push_str(&format!("\n[transcript sync warning: {err}]"));
                None
            }
        }
    }
}
