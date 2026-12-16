use crate::sandbox::{
    PermissionApprover, PermissionDecision, PermissionRequest, SandboxPolicy,
    run_caged_command_with_net,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use std::time::Instant;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

/// Generous inline return threshold (64 KiB) for slow commands (>2s); fast commands (<=2s)
/// returning massive walls (>32 KiB) are withheld and spilled losslessly to keep context lean.
pub const INLINE_OUTPUT_LIMIT_BYTES: usize = 64 * 1024;
pub const FAST_OUTPUT_WINDOW_MS: u128 = 2_000;
pub const FAST_OUTPUT_CHAR_BUDGET: usize = 32 * 1024;
const SPILL_HEAD_BYTES: usize = 12 * 1024;
const SPILL_TAIL_BYTES: usize = 12 * 1024;
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 12;
static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String, pub timeout_ms: u64, pub exit_code: Option<i32>, pub timed_out: bool,
    pub stdout: String, pub stderr: String, pub elapsed_ms: u128,
    #[serde(default)]
    pub withheld_budget: bool,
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
    truncate_head_tail_with_note(input, head_bytes, tail_bytes, None)
}

fn truncate_head_tail_with_note(
    input: &str,
    head_bytes: usize,
    tail_bytes: usize,
    extra_note: Option<&str>,
) -> String {
    if input.len() <= head_bytes + tail_bytes {
        return match extra_note {
            Some(note) => format!("{input}\n{note}"),
            None => input.to_string(),
        };
    }
    let mut head_end = head_bytes.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) { head_end -= 1; }
    let mut tail_start = input.len().saturating_sub(tail_bytes);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) { tail_start += 1; }
    if head_end >= tail_start {
        return match extra_note {
            Some(note) => format!("{input}\n{note}"),
            None => input.to_string(),
        };
    }
    let dropped = tail_start - head_end;
    let marker = match extra_note {
        Some(note) => format!("\n... [omitted {dropped} middle bytes — {note}] ...\n"),
        None => format!("\n... [truncated {dropped} bytes] ...\n"),
    };
    format!("{}{marker}{}", &input[..head_end], &input[tail_start..])
}

/// Returns `raw` verbatim when within `INLINE_OUTPUT_LIMIT_BYTES`; otherwise saves the full
/// captured stream to a readable file in the agent's scratchpad and returns head + tail + path.
pub(crate) fn format_or_spill_stream(
    raw: &str,
    dropped_pipe_bytes: usize,
    stream_name: &str,
    policy: &SandboxPolicy,
) -> String {
    if raw.len() <= INLINE_OUTPUT_LIMIT_BYTES && dropped_pipe_bytes == 0 {
        return raw.to_string();
    }
    let spill_root = if !policy.conv_scratchpad.as_os_str().is_empty() {
        policy.conv_scratchpad.join("cmd_outputs")
    } else if !policy.project_scratchpad.as_os_str().is_empty() {
        policy.project_scratchpad.join("cmd_outputs")
    } else {
        std::env::temp_dir().join("mochi_cmd_outputs")
    };
    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
    let spill_path = spill_root.join(format!("{}-{seq}-{stream_name}.txt", std::process::id()));
    let saved = fs::create_dir_all(&spill_root)
        .and_then(|_| fs::write(&spill_path, raw.as_bytes()))
        .is_ok();
    let total_lines = raw.lines().count();
    let pipe_note = if dropped_pipe_bytes > 0 {
        format!("; pipe cap dropped {dropped_pipe_bytes} additional bytes past 4 MiB")
    } else {
        String::new()
    };
    let note = if saved {
        format!(
            "output was {} bytes ({total_lines} lines){pipe_note}; full captured output saved to `{}` — inspect with `rg`/`sed`/`python3` or tighten your command",
            raw.len(),
            spill_path.display()
        )
    } else {
        format!(
            "output was {} bytes ({total_lines} lines){pipe_note} — tighten your command to filter stdout",
            raw.len()
        )
    };
    truncate_head_tail_with_note(raw, SPILL_HEAD_BYTES, SPILL_TAIL_BYTES, Some(&note))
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
    let want_net = denied_network && !policy.is_network_allowed();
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
    let can_escalate_net = out.denied_network && !policy.is_network_allowed();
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
                crate::system_log::emit(
                    None,
                    None,
                    crate::system_log::SystemEventKind::SandboxEvent {
                        agent: "sandbox".into(),
                        command: command.chars().take(160).collect(),
                        denied_paths: out.denied_paths.len(),
                        denied_network: can_escalate_net,
                        decision: "escalated_allowed".into(),
                    },
                );
                out = run_caged_command_with_net(
                    workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_network_once,
                ).await?;
            }
            Err(msg) => {
                crate::system_log::emit(
                    None,
                    None,
                    crate::system_log::SystemEventKind::SandboxEvent {
                        agent: "sandbox".into(),
                        command: command.chars().take(160).collect(),
                        denied_paths: out.denied_paths.len(),
                        denied_network: can_escalate_net,
                        decision: "denied".into(),
                    },
                );
                denied_banner = Some(msg);
            }
        }
    }
    let elapsed_ms = started.elapsed().as_millis();
    let stdout_raw = String::from_utf8_lossy(&out.stdout_bytes);
    let stderr_raw = String::from_utf8_lossy(&out.stderr_bytes);
    let combined_chars = stdout_raw.chars().count().saturating_add(stderr_raw.chars().count());
    if !out.timed_out
        && elapsed_ms <= FAST_OUTPUT_WINDOW_MS
        && (combined_chars > FAST_OUTPUT_CHAR_BUDGET || out.stdout_dropped > 0 || out.stderr_dropped > 0)
    {
        let spill_root = if !policy.conv_scratchpad.as_os_str().is_empty() {
            policy.conv_scratchpad.join("cmd_outputs")
        } else if !policy.project_scratchpad.as_os_str().is_empty() {
            policy.project_scratchpad.join("cmd_outputs")
        } else {
            std::env::temp_dir().join("mochi_cmd_outputs")
        };
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let spill_path = spill_root.join(format!("{}-{seq}-withheld.txt", std::process::id()));
        let mut combined = String::with_capacity(stdout_raw.len() + stderr_raw.len() + 32);
        if !stdout_raw.is_empty() {
            combined.push_str(&stdout_raw);
        }
        if !stderr_raw.is_empty() {
            if !combined.is_empty() { combined.push_str("\n--- STDERR ---\n"); }
            combined.push_str(&stderr_raw);
        }
        let saved = fs::create_dir_all(&spill_root)
            .and_then(|_| fs::write(&spill_path, combined.as_bytes()))
            .is_ok();
        let total_lines = combined.lines().count();
        let saved_note = if saved {
            format!("; full output saved to `{}`", spill_path.display())
        } else {
            String::new()
        };
        let mut notice = format!(
            "[Output withheld: {combined_chars} chars ({total_lines} lines) returned in {elapsed_ms}ms > {FAST_OUTPUT_CHAR_BUDGET} char fast-command budget{saved_note}. Return only needed lines, slices, or derived facts to keep context token-efficient.]"
        );
        if let Some(msg) = denied_banner {
            notice.push('\n');
            notice.push_str(&msg);
        }
        return Ok(BashToolResult {
            command: command.into(),
            timeout_ms: clamped_ms,
            exit_code: out.exit_code,
            timed_out: out.timed_out,
            stdout: String::new(),
            stderr: notice,
            elapsed_ms,
            withheld_budget: true,
        });
    }
    let mut stderr = format_or_spill_stream(&stderr_raw, out.stderr_dropped, "stderr", policy);
    if let Some(msg) = denied_banner {
        if !stderr.is_empty() { stderr.push('\n'); }
        stderr.push_str(&msg);
    }
    if !out.timed_out && out.exit_code != Some(0) && !out.violation_notes.is_empty() {
        stderr.push_str(&format!("\n[procage sandbox denials: {}]", out.violation_notes.join("; ")));
    }
    let stdout = format_or_spill_stream(&stdout_raw, out.stdout_dropped, "stdout", policy);
    Ok(BashToolResult {
        command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out,
        stdout, stderr, elapsed_ms, withheld_budget: false,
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
