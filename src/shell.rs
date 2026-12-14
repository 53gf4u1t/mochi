use crate::sandbox::{
    PermissionApprover, PermissionDecision, PermissionRequest, SandboxPolicy,
    run_caged_command_with_net,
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
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 12;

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

async fn resolve_sandbox_escalation(
    policy: &SandboxPolicy,
    approver: Option<&dyn PermissionApprover>,
    command: &str,
    outside: Vec<PathBuf>,
    denied_network: bool,
    extra_once: &mut Vec<PathBuf>,
    allow_network_once: &mut bool,
) -> std::result::Result<(), String> {
    let want_net = denied_network && !policy.workspace_readonly && !policy.is_network_allowed();
    if outside.is_empty() && !want_net {
        return Ok(());
    }
    let reason = match (!outside.is_empty(), want_net) {
        (true, true) => "OS kernel sandbox denied outside path(s) and outbound network (e.g. package install)",
        (true, false) => "OS kernel sandbox denied outside path",
        (false, true) => "OS kernel sandbox denied outbound network (e.g. package install / download)",
        (false, false) => unreachable!(),
    };
    let dec = match approver {
        Some(a) => a.approve(&PermissionRequest { command: command.into(), outside_paths: outside.clone(), reason: reason.into() }).await,
        None => PermissionDecision::Deny,
    };
    match dec {
        PermissionDecision::Deny => {
            let mut parts = Vec::new();
            if !outside.is_empty() {
                let paths = outside.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
                parts.push(format!("outside path(s) [{paths}]"));
            }
            if want_net {
                parts.push("outbound network access".into());
            }
            Err(format!(
                "SANDBOX DENIED: {} require user allowance (sandbox allows project={}, data={}, /tmp).",
                parts.join(" and "),
                policy.project_root.display(),
                policy.project_data_dir.display()
            ))
        }
        PermissionDecision::AllowOnce => {
            extra_once.extend(outside);
            if want_net {
                *allow_network_once = true;
            }
            Ok(())
        }
        PermissionDecision::AllowForConversation | PermissionDecision::AllowForProject => {
            for p in outside {
                policy.add_allowed_path(p.clone());
                extra_once.push(p);
            }
            if want_net {
                policy.set_allow_network(true);
                *allow_network_once = true;
            }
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
    let mut allow_network_once = false;
    let mut out = run_caged_command_with_net(
        workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_network_once,
    ).await?;
    let mut denied_banner: Option<String> = None;
    let can_escalate_net = out.denied_network && !policy.workspace_readonly && !policy.is_network_allowed();
    if policy.enabled && !out.timed_out && out.exit_code != Some(0) && (!out.denied_paths.is_empty() || can_escalate_net) {
        match resolve_sandbox_escalation(
            policy,
            approver,
            command,
            out.denied_paths.clone(),
            can_escalate_net,
            &mut extra_once,
            &mut allow_network_once,
        ).await {
            Ok(()) => {
                out = run_caged_command_with_net(
                    workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_network_once,
                ).await?;
            }
            Err(msg) => {
                denied_banner = Some(msg);
            }
        }
    }
    let mut stderr = truncate_head_tail(&String::from_utf8_lossy(&out.stderr_bytes), BASH_HEAD_BYTES, BASH_TAIL_BYTES);
    if let Some(msg) = denied_banner {
        if !stderr.is_empty() { stderr.push('\n'); }
        stderr.push_str(&msg);
    }
    if !out.timed_out && out.exit_code != Some(0) && !out.violation_notes.is_empty() {
        stderr.push_str(&format!("\n[procage sandbox denials: {}]", out.violation_notes.join("; ")));
    }
    Ok(BashToolResult {
        command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out,
        stdout: truncate_head_tail(&String::from_utf8_lossy(&out.stdout_bytes), BASH_HEAD_BYTES, BASH_TAIL_BYTES),
        stderr, elapsed_ms: started.elapsed().as_millis(),
    })
}

pub async fn run_bash_sandboxed(
    workspace: impl AsRef<Path>, command: &str, timeout_sec: u64, max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>,
) -> Result<BashToolResult> {
    run_bash_sandboxed_ms(workspace, command, timeout_sec.saturating_mul(1000), max_timeout_sec, policy, approver).await
}

pub async fn run_bash_parallel_sandboxed(
    workspace: &Path, commands: &[(String, u64)], max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>,
) -> Result<Vec<BashToolResult>> {
    let sem = Arc::new(Semaphore::new(MAX_BATCH_CONCURRENCY));
    let mut set: JoinSet<(usize, Result<BashToolResult>)> = JoinSet::new();
    for (idx, (cmd_str, timeout_sec)) in commands.iter().enumerate() {
        let (ws, command, timeout_sec, permit_sem, pol, app) = (
            workspace.to_path_buf(), cmd_str.clone(), *timeout_sec, Arc::clone(&sem), policy.clone(), approver.clone(),
        );
        set.spawn(async move {
            let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
            (idx, run_bash_sandboxed(&ws, &command, timeout_sec, max_timeout_sec, &pol, app.as_deref()).await)
        });
    }
    let mut ordered: Vec<Option<BashToolResult>> = vec![None; commands.len()];
    while let Some(joined) = set.join_next().await {
        let (idx, res) = joined.context("parallel bash task panicked")?;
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
