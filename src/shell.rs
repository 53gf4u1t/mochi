use crate::sandbox::{
    PermissionApprover, PermissionDecision, PermissionRequest, SandboxPolicy,
    detect_outside_paths, run_caged_command,
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const BASH_HEAD_BYTES: usize = 4 * 1024;
const BASH_TAIL_BYTES: usize = 8 * 1024;
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String, pub timeout_ms: u64, pub exit_code: Option<i32>, pub timed_out: bool,
    pub stdout: String, pub stderr: String, pub elapsed_ms: u128,
}

impl BashToolResult {
    pub fn format_compact(&self) -> String {
        let mut out = if self.timed_out { format!("BASH TIMEOUT ({}ms)", self.elapsed_ms) } else {
            format!("BASH exit={} ({}ms)", self.exit_code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()), self.elapsed_ms)
        };
        let (sout, serr) = (self.stdout.trim_end(), self.stderr.trim_end());
        if !sout.is_empty() { out.push_str("\nOUT:\n"); out.push_str(sout); }
        if !serr.is_empty() { out.push_str("\nERR:\n"); out.push_str(serr); }
        out
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BashBatchCmd { pub command: String, #[serde(default = "default_cmd_timeout")] pub timeout_sec: u64 }
pub(crate) fn default_cmd_timeout() -> u64 { 30 }

pub fn truncate_head_tail(input: &str, head_bytes: usize, tail_bytes: usize) -> String {
    if input.len() <= head_bytes + tail_bytes { return input.to_string(); }
    let mut head_end = head_bytes.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) { head_end -= 1; }
    let mut tail_start = input.len().saturating_sub(tail_bytes);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) { tail_start += 1; }
    if head_end >= tail_start { return input.to_string(); }
    let dropped = tail_start - head_end;
    format!("{}\n... [truncated {dropped} bytes] ...\n{}", &input[..head_end], &input[tail_start..])
}

async fn resolve_outside_access(
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>, command: &str,
    outside: Vec<PathBuf>, reason: &str, extra_once: &mut Vec<PathBuf>,
) -> std::result::Result<(), String> {
    if outside.is_empty() { return Ok(()); }
    let dec = match approver {
        Some(a) => a.approve(&PermissionRequest { command: command.into(), outside_paths: outside.clone(), reason: reason.into() }).await,
        None => PermissionDecision::Deny,
    };
    match dec {
        PermissionDecision::Deny => {
            let paths = outside.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
            Err(format!("SANDBOX DENIED: outside path(s) [{paths}] require user allowance (sandbox allows project={}, data={}, /tmp).", policy.project_root.display(), policy.project_data_dir.display()))
        }
        PermissionDecision::AllowOnce => { extra_once.extend(outside); Ok(()) }
        PermissionDecision::AllowForConversation | PermissionDecision::AllowForProject => {
            for p in outside { policy.add_allowed_path(p.clone()); extra_once.push(p); }
            Ok(())
        }
    }
}

pub async fn run_bash_sandboxed_ms(
    workspace: impl AsRef<Path>, command: &str, timeout_ms: u64, max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>,
) -> Result<BashToolResult> {
    let clamped_ms = timeout_ms.clamp(50, max_timeout_sec.max(1).saturating_mul(1000));
    let started = Instant::now();
    let mut extra_once = Vec::new();
    if policy.enabled {
        let outside = detect_outside_paths(command, workspace.as_ref(), policy);
        if let Err(msg) = resolve_outside_access(policy, approver, command, outside, "pre-flight path outside sandbox", &mut extra_once).await {
            return Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: Some(126), timed_out: false, stdout: String::new(), stderr: msg, elapsed_ms: started.elapsed().as_millis() });
        }
    }
    let mut out = run_caged_command(workspace.as_ref(), command, clamped_ms, policy, &extra_once).await?;
    if policy.enabled && !out.timed_out && out.exit_code != Some(0) && !out.denied_paths.is_empty() && approver.is_some()
        && resolve_outside_access(policy, approver, command, out.denied_paths.clone(), "OS kernel sandbox denied outside path", &mut extra_once).await.is_ok()
    {
        out = run_caged_command(workspace.as_ref(), command, clamped_ms, policy, &extra_once).await?;
    }
    let mut stderr = truncate_head_tail(&String::from_utf8_lossy(&out.stderr_bytes), BASH_HEAD_BYTES, BASH_TAIL_BYTES);
    if !out.timed_out && out.exit_code != Some(0) && !out.violation_notes.is_empty() {
        stderr.push_str(&format!("\n[procage sandbox denials: {}]", out.violation_notes.join("; ")));
    }
    Ok(BashToolResult {
        command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out,
        stdout: truncate_head_tail(&String::from_utf8_lossy(&out.stdout_bytes), BASH_HEAD_BYTES, BASH_TAIL_BYTES),
        stderr, elapsed_ms: started.elapsed().as_millis(),
    })
}

pub async fn run_bash_ms(workspace: impl AsRef<Path>, command: &str, timeout_ms: u64, max_timeout_sec: u64) -> Result<BashToolResult> {
    let pol = SandboxPolicy::disabled(workspace.as_ref());
    run_bash_sandboxed_ms(workspace, command, timeout_ms, max_timeout_sec, &pol, None).await
}

pub async fn run_bash(workspace: impl AsRef<Path>, command: &str, timeout_sec: u64, max_timeout_sec: u64) -> Result<BashToolResult> {
    run_bash_ms(workspace, command, timeout_sec.saturating_mul(1000), max_timeout_sec).await
}

pub async fn run_bash_sandboxed(
    workspace: impl AsRef<Path>, command: &str, timeout_sec: u64, max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>,
) -> Result<BashToolResult> {
    run_bash_sandboxed_ms(workspace, command, timeout_sec.saturating_mul(1000), max_timeout_sec, policy, approver).await
}

pub async fn run_bash_batch(workspace: &Path, commands: &[BashBatchCmd], max_timeout_sec: u64) -> Result<Vec<BashToolResult>> {
    let pol = SandboxPolicy::disabled(workspace);
    run_bash_batch_sandboxed(workspace, commands, max_timeout_sec, &pol, None).await
}

pub async fn run_bash_batch_sandboxed(
    workspace: &Path, commands: &[BashBatchCmd], max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>,
) -> Result<Vec<BashToolResult>> {
    let sem = Arc::new(Semaphore::new(MAX_BATCH_CONCURRENCY));
    let mut set: JoinSet<(usize, Result<BashToolResult>)> = JoinSet::new();
    for (idx, cmd) in commands.iter().take(MAX_BATCH_CONCURRENCY).enumerate() {
        let (ws, command, timeout_sec, permit_sem, pol, app) = (
            workspace.to_path_buf(), cmd.command.clone(), cmd.timeout_sec, Arc::clone(&sem), policy.clone(), approver.clone(),
        );
        set.spawn(async move {
            let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
            (idx, run_bash_sandboxed(&ws, &command, timeout_sec, max_timeout_sec, &pol, app.as_deref()).await)
        });
    }
    let mut ordered: Vec<Option<BashToolResult>> = vec![None; commands.len().min(MAX_BATCH_CONCURRENCY)];
    while let Some(joined) = set.join_next().await {
        let (idx, res) = joined.context("bash_batch task panicked")?;
        ordered[idx] = Some(res?);
    }
    Ok(ordered.into_iter().flatten().collect())
}

pub fn snapshot_probe_hashes(paths: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
    let mut map = HashMap::with_capacity(paths.len());
    for p in paths {
        let bytes = fs::read(p).with_context(|| format!("read probe file {} for integrity check", p.display()))?;
        map.insert(p.clone(), blake3::hash(&bytes).to_hex().to_string());
    }
    Ok(map)
}

pub fn verify_probe_hashes(expected: &HashMap<PathBuf, String>) -> Result<()> {
    for (path, orig_hash) in expected {
        let bytes = fs::read(path).with_context(|| format!("read-only probe missing after command: {}", path.display()))?;
        if blake3::hash(&bytes).to_hex().as_str() != orig_hash {
            return Err(anyhow!("Executor tampered with read-only probe file {}", path.display()));
        }
    }
    Ok(())
}
