use crate::config::MochiConfig;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem};
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::shell::{
    BashBatchCmd, BashToolResult, run_bash_batch_sandboxed, run_bash_sandboxed, verify_probe_hashes,
};
use crate::transcript::{SelfPruneStats, Transcript};
use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Shared Freehand agent driver for Specifier and Executor:
/// handles dynamic model context limits, 2-step self-prune/emergency compaction,
/// sandboxed `bash`/`bash_batch`, read-only Probe integrity checks, and transcript disk sync.
pub struct FreehandDriver<'a> {
    pub workspace_dir: &'a Path,
    pub max_timeout_sec: u64,
    pub transcript_path: PathBuf,
    pub context_limit: usize,
    pub compaction_ratio: f32,
    pub compaction_demanded: bool,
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
            compaction_demanded: false, policy, approver, baseline_hashes,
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
        if !custom_compaction
            && let Some(model_ctx) = llm.model_context_window(model).await
        {
            self.context_limit = config.effective_context_budget(Some(model_ctx));
            meter.context_limit = self.context_limit;
        }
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

    pub async fn exec_bash(
        &mut self,
        transcript: &mut Transcript,
        command: &str,
        timeout_sec: u64,
    ) -> Result<(BashToolResult, Option<SelfPruneStats>, String)> {
        let res = run_bash_sandboxed(
            self.workspace_dir, command, timeout_sec, self.max_timeout_sec, &self.policy, self.approver.as_deref(),
        ).await?;
        if let Some(hashes) = &self.baseline_hashes { verify_probe_hashes(hashes)?; }
        let mut out = res.format_compact();
        let pruned = self.sync_transcript(transcript, &mut out);
        Ok((res, pruned, out))
    }

    pub async fn exec_bash_batch(
        &mut self,
        transcript: &mut Transcript,
        commands: &[BashBatchCmd],
    ) -> Result<(Vec<BashToolResult>, Option<SelfPruneStats>, String)> {
        let results = run_bash_batch_sandboxed(
            self.workspace_dir, commands, self.max_timeout_sec, &self.policy, self.approver.clone(),
        ).await?;
        if let Some(hashes) = &self.baseline_hashes { verify_probe_hashes(hashes)?; }
        let mut out = format!("BATCH ({} cmds)", results.len());
        for (idx, r) in results.iter().enumerate() {
            out.push_str(&format!("\n#{idx} {}", r.format_compact()));
        }
        let pruned = self.sync_transcript(transcript, &mut out);
        Ok((results, pruned, out))
    }

    fn sync_transcript(&mut self, transcript: &mut Transcript, out: &mut String) -> Option<SelfPruneStats> {
        match transcript.sync_from_disk() {
            Ok(Some(st)) => {
                self.compaction_demanded = false;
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
