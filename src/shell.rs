use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest, SandboxPolicy, canonicalize_best_effort, run_caged_command_with_net};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

pub const INLINE_OUTPUT_LIMIT_BYTES: usize = 64 * 1024;
pub const FAST_OUTPUT_WINDOW_MS: u128 = 2_000;
pub const FAST_OUTPUT_CHAR_BUDGET: usize = 32 * 1024;
const SPILL_HEAD_BYTES: usize = 12 * 1024;
const SPILL_TAIL_BYTES: usize = 12 * 1024;
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String, pub timeout_ms: u64, pub exit_code: Option<i32>, pub timed_out: bool,
    pub stdout: String, pub stderr: String, pub elapsed_ms: u128,
    #[serde(default)] pub withheld_budget: bool,
    #[serde(default)] pub sandbox_denied: bool,
}

impl BashToolResult {
    pub fn format_compact(&self) -> String {
        let mut out = if self.timed_out { format!("BASH TIMEOUT ({}ms)", self.elapsed_ms) }
            else { format!("BASH exit={} ({}ms)", self.exit_code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()), self.elapsed_ms) };
        let (sout, serr) = (self.stdout.trim_end(), self.stderr.trim_end());
        if !sout.is_empty() { out.push_str("\nOUT:\n"); out.push_str(sout); }
        if !serr.is_empty() { out.push_str("\nERR:\n"); out.push_str(serr); }
        out
    }
}

pub(crate) fn default_cmd_timeout() -> u64 { 30 }

#[cfg(any(test, feature = "test-support"))]
pub fn truncate_head_tail(input: &str, head_bytes: usize, tail_bytes: usize) -> String {
    truncate_head_tail_with_note(input, head_bytes, tail_bytes, None)
}

pub(crate) fn truncate_head_tail_with_note(input: &str, head_bytes: usize, tail_bytes: usize, extra_note: Option<&str>) -> String {
    let with_note = |s: &str| extra_note.map_or_else(|| s.to_string(), |n| format!("{s}\n{n}"));
    if input.len() <= head_bytes + tail_bytes { return with_note(input); }
    let mut head_end = head_bytes.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) { head_end -= 1; }
    let mut tail_start = input.len().saturating_sub(tail_bytes);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) { tail_start += 1; }
    if head_end >= tail_start { return with_note(input); }
    let dropped = tail_start - head_end;
    let marker = extra_note.map_or_else(|| format!("\n... [truncated {dropped} bytes] ...\n"), |n| format!("\n... [omitted {dropped} middle bytes — {n}] ...\n"));
    format!("{}{marker}{}", &input[..head_end], &input[tail_start..])
}

pub(crate) fn format_inline_stream(raw: &str, dropped_pipe_bytes: usize) -> String {
    if raw.len() <= INLINE_OUTPUT_LIMIT_BYTES && dropped_pipe_bytes == 0 { return raw.to_string(); }
    let total_lines = raw.lines().count();
    let pipe_note = if dropped_pipe_bytes > 0 { format!("; pipe cap dropped {dropped_pipe_bytes} additional bytes past 4 MiB") } else { String::new() };
    let note = format!("output was {} bytes ({total_lines} lines){pipe_note} — re-run with targeted filtering (`rg`/`sed`/`tail`) or redirect to scratchpad if you need a full log", raw.len());
    truncate_head_tail_with_note(raw, SPILL_HEAD_BYTES, SPILL_TAIL_BYTES, Some(&note))
}

async fn resolve_sandbox_escalation(
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>, command: &str,
    outside: Vec<PathBuf>, denied_network: bool, extra_once: &mut Vec<PathBuf>, allow_network_once: &mut bool,
) -> std::result::Result<(), String> {
    let want_net = denied_network && !policy.is_network_allowed();
    if outside.is_empty() && !want_net { return Ok(()); }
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
            if !outside.is_empty() { parts.push(format!("outside path(s) [{}]", outside.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "))); }
            if want_net { parts.push("outbound network access".into()); }
            Err(format!("SANDBOX DENIED: {} require user allowance (sandbox allows project={}, data={}, /tmp).", parts.join(" and "), policy.project_root.display(), policy.project_data_dir.display()))
        }
        PermissionDecision::AllowOnce => { extra_once.extend(outside); if want_net { *allow_network_once = true; } Ok(()) }
        PermissionDecision::AllowForConversation | PermissionDecision::AllowForProject => {
            for p in outside { policy.add_allowed_path(p.clone()); extra_once.push(p); }
            if want_net { policy.set_allow_network(true); *allow_network_once = true; }
            Ok(())
        }
    }
}

const MAX_RO_SNAPSHOT_ENTRIES: usize = 20_000;
const MAX_RO_BACKUP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RO_BACKUP_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const RO_SKIP_DIRS: &[&str] = &[".git", ".mochi", "target", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox"];

#[derive(Clone)]
struct RoFileEntry {
    len: u64,
    mtime_ns: u128,
    hash: Option<[u8; 32]>,
    backup: Option<Vec<u8>>,
    symlink_target: Option<PathBuf>,
}

struct WorkspaceRoSnapshot {
    root: PathBuf,
    writable_exempt: Vec<PathBuf>,
    is_git: bool,
    entries: HashMap<PathBuf, RoFileEntry>,
    dirs: BTreeSet<PathBuf>,
}

#[derive(Default)]
struct SharedRoSlot {
    active: usize,
    baseline: Option<Arc<WorkspaceRoSnapshot>>,
}

struct RoActiveLease {
    slot: Option<Arc<tokio::sync::Mutex<SharedRoSlot>>>,
    snap: Arc<WorkspaceRoSnapshot>,
    exempt: Vec<PathBuf>,
}

impl Drop for RoActiveLease {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            if let Ok(mut g) = slot.try_lock() {
                g.active = g.active.saturating_sub(1);
                if g.active == 0 { g.baseline = None; }
            } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let mut g = slot.lock().await;
                    g.active = g.active.saturating_sub(1);
                    if g.active == 0 { g.baseline = None; }
                });
            }
        }
    }
}

fn ws_ro_slot(root: &Path) -> Arc<tokio::sync::Mutex<SharedRoSlot>> {
    static SLOTS: OnceLock<Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<SharedRoSlot>>>>> = OnceLock::new();
    let map = SLOTS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = canonicalize_best_effort(root);
    Arc::clone(map.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert_with(|| Arc::new(tokio::sync::Mutex::new(SharedRoSlot::default()))))
}

async fn acquire_ro_lease(policy: &SandboxPolicy) -> Result<RoActiveLease> {
    let slot = ws_ro_slot(&policy.project_root);
    let exempt = ro_writable_exempt_paths(policy);
    let mut g = slot.lock().await;
    let snap = match &g.baseline {
        Some(existing) => Arc::clone(existing),
        None => {
            let (root, ex) = (policy.project_root.clone(), exempt.clone());
            let captured = Arc::new(tokio::task::spawn_blocking(move || capture_ro_snapshot(root, ex)).await.context("workspace readonly snapshot panicked")?);
            g.baseline = Some(Arc::clone(&captured));
            captured
        }
    };
    g.active += 1;
    drop(g);
    Ok(RoActiveLease { slot: Some(slot), snap, exempt })
}

async fn verify_and_release_ro_lease(mut lease: RoActiveLease) -> Result<Vec<String>> {
    let Some(slot) = lease.slot.take() else { return Ok(Vec::new()); };
    let mut g = slot.lock().await;
    let (snap, exempt) = (Arc::clone(&lease.snap), lease.exempt.clone());
    let touched = tokio::task::spawn_blocking(move || verify_and_revert_ro_snapshot(&snap, &exempt)).await.context("workspace readonly verify panicked")?;
    g.active = g.active.saturating_sub(1);
    if g.active == 0 { g.baseline = None; }
    Ok(touched)
}

fn ro_writable_exempt_paths(policy: &SandboxPolicy) -> Vec<PathBuf> {
    let mut out = vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), policy.conv_assets.clone()];
    if !policy.scratchpad_only_writes { out.push(policy.adapters_dir.clone()); }
    if policy.extensions_writable { out.extend([&policy.extensions_dir, &policy.ephemeral_extensions_dir].into_iter().flatten().cloned()); }
    if let Ok(g) = policy.extra_allowed.read() { out.extend(g.iter().cloned()); }
    out.into_iter().map(|p| canonicalize_best_effort(&p)).collect()
}

fn ro_is_skipped(path: &Path, exempt: &[PathBuf]) -> bool {
    if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| RO_SKIP_DIRS.contains(&n)) { return true; }
    exempt.iter().any(|ex| path == ex || path.starts_with(ex))
}

fn capture_ro_snapshot(root: PathBuf, exempt: Vec<PathBuf>) -> WorkspaceRoSnapshot {
    let root = canonicalize_best_effort(&root);
    let is_git = root.join(".git").exists();
    let (mut entries, mut dirs, mut stack, mut backup_used) = (HashMap::new(), BTreeSet::new(), vec![root.clone()], 0usize);
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            if entries.len() >= MAX_RO_SNAPSHOT_ENTRIES { break; }
            let p = ent.path();
            if ro_is_skipped(&p, &exempt) { continue; }
            let Ok(meta) = fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() {
                entries.insert(p.clone(), RoFileEntry { len: 0, mtime_ns: 0, hash: None, backup: None, symlink_target: fs::read_link(&p).ok() });
            } else if meta.is_dir() {
                dirs.insert(p.clone());
                stack.push(p);
            } else if meta.is_file() {
                let len = meta.len();
                let mtime_ns = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                let (hash, backup) = if len <= MAX_RO_BACKUP_FILE_BYTES && backup_used + (len as usize) <= MAX_RO_BACKUP_TOTAL_BYTES {
                    match fs::read(&p) {
                        Ok(bytes) => {
                            let h = *blake3::hash(&bytes).as_bytes();
                            backup_used += bytes.len();
                            (Some(h), Some(bytes))
                        }
                        Err(_) => (None, None),
                    }
                } else {
                    (None, None)
                };
                entries.insert(p, RoFileEntry { len, mtime_ns, hash, backup, symlink_target: None });
            }
        }
    }
    WorkspaceRoSnapshot { root, writable_exempt: exempt, is_git, entries, dirs }
}

fn verify_and_revert_ro_snapshot(snap: &WorkspaceRoSnapshot, caller_exempt: &[PathBuf]) -> Vec<String> {
    let is_exempt = |p: &Path| ro_is_skipped(p, &snap.writable_exempt) || caller_exempt.iter().any(|ex| p == ex || p.starts_with(ex));
    let (mut cur_files, mut cur_dirs, mut stack) = (HashMap::new(), BTreeSet::new(), vec![snap.root.clone()]);
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            if cur_files.len() >= MAX_RO_SNAPSHOT_ENTRIES { break; }
            let p = ent.path();
            if is_exempt(&p) { continue; }
            let Ok(meta) = fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() {
                cur_files.insert(p.clone(), (0u64, 0u128, fs::read_link(&p).ok()));
            } else if meta.is_dir() {
                cur_dirs.insert(p.clone());
                stack.push(p);
            } else if meta.is_file() {
                let mtime_ns = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                cur_files.insert(p, (meta.len(), mtime_ns, None));
            }
        }
    }
    let mut touched: BTreeSet<String> = BTreeSet::new();
    let mut git_restore: Vec<PathBuf> = Vec::new();
    let rel_str = |p: &Path| p.strip_prefix(&snap.root).unwrap_or(p).display().to_string();

    // 1. Delete newly created files.
    for p in cur_files.keys() {
        if !snap.entries.contains_key(p) {
            touched.insert(format!("created {}", rel_str(p)));
            let _ = fs::remove_file(p);
        }
    }
    // 2. Restore modified or deleted files.
    for (p, old) in &snap.entries {
        if is_exempt(p) { continue; }
        let changed = match cur_files.get(p) {
            None => true,
            Some((len, mtime_ns, sym)) => {
                if old.symlink_target.is_some() || sym.is_some() {
                    old.symlink_target != *sym
                } else if *len != old.len || *mtime_ns != old.mtime_ns {
                    true
                } else if let Some(old_h) = old.hash {
                    fs::read(p).map(|b| *blake3::hash(&b).as_bytes() != old_h).unwrap_or(true)
                } else {
                    false
                }
            }
        };
        if !changed { continue; }
        let kind = if cur_files.contains_key(p) { "modified" } else { "deleted" };
        touched.insert(format!("{kind} {}", rel_str(p)));
        if let Some(target) = &old.symlink_target {
            let _ = fs::remove_file(p);
            #[cfg(unix)]
            let _ = std::os::unix::fs::symlink(target, p);
        } else if let Some(bytes) = &old.backup {
            if let Some(par) = p.parent() { let _ = fs::create_dir_all(par); }
            let _ = fs::write(p, bytes);
        } else if snap.is_git && let Ok(rel) = p.strip_prefix(&snap.root) {
            git_restore.push(rel.to_path_buf());
        }
    }
    if !git_restore.is_empty() {
        let _ = std::process::Command::new("git").arg("-C").arg(&snap.root).args(["checkout", "HEAD", "--"]).args(&git_restore).output();
    }
    // 3. Remove newly created directories (deepest first).
    let mut new_dirs: Vec<PathBuf> = cur_dirs.difference(&snap.dirs).cloned().collect();
    new_dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    for d in new_dirs {
        touched.insert(format!("created {}/", rel_str(&d)));
        let _ = fs::remove_dir_all(&d);
    }
    touched.into_iter().collect()
}

pub async fn run_bash_sandboxed_ms(
    workspace: impl AsRef<Path>, command: &str, timeout_ms: u64, max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>,
) -> Result<BashToolResult> {
    let clamped_ms = timeout_ms.clamp(50, max_timeout_sec.max(1).saturating_mul(1000));
    let (started, mut extra_once, mut allow_net) = (Instant::now(), Vec::new(), false);
    let ro_lease = if !policy.enabled && policy.workspace_readonly {
        Some(acquire_ro_lease(policy).await?)
    } else {
        None
    };
    let mut out = run_caged_command_with_net(workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_net).await?;
    if let Some(lease) = ro_lease {
        let touched = verify_and_release_ro_lease(lease).await?;
        if !touched.is_empty() {
            let elapsed_ms = started.elapsed().as_millis();
            crate::system_log::emit(None, None, crate::system_log::SystemEventKind::SandboxEvent {
                agent: "workspace_readonly_guard".into(), command: command.chars().take(160).collect(),
                denied_paths: touched.len(), denied_network: false, decision: "reverted_denied".into(),
            });
            let list: String = touched.iter().take(12).cloned().collect::<Vec<_>>().join(", ");
            let extra = if touched.len() > 12 { format!(" (+{} more)", touched.len() - 12) } else { String::new() };
            let msg = format!(
                "SANDBOX DENIED [workspace_readonly]: This agent has read-only access to workspace '{}' and cannot modify files ({list}{extra}). All workspace edits were reverted. Executor implements workspace changes later; write ONLY to your assigned Probe folder, scratchpad, or `/tmp`.",
                policy.project_root.display()
            );
            return Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: Some(1), timed_out: false, stdout: String::new(), stderr: msg, elapsed_ms, withheld_budget: false, sandbox_denied: true });
        }
    }
    let mut denied_banner: Option<String> = None;
    let can_esc_net = out.denied_network && !policy.is_network_allowed();
    if policy.enabled && !out.timed_out && out.exit_code != Some(0) && (!out.denied_paths.is_empty() || can_esc_net) {
        let esc_res = resolve_sandbox_escalation(policy, approver, command, out.denied_paths.clone(), can_esc_net, &mut extra_once, &mut allow_net).await;
        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::SandboxEvent {
            agent: "sandbox".into(), command: command.chars().take(160).collect(),
            denied_paths: out.denied_paths.len(), denied_network: can_esc_net,
            decision: if esc_res.is_ok() { "escalated_allowed" } else { "denied" }.into(),
        });
        match esc_res {
            Ok(()) => out = run_caged_command_with_net(workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_net).await?,
            Err(msg) => denied_banner = Some(msg),
        }
    }
    let elapsed_ms = started.elapsed().as_millis();
    let (stdout_raw, stderr_raw) = (String::from_utf8_lossy(&out.stdout_bytes), String::from_utf8_lossy(&out.stderr_bytes));
    let combined_chars = stdout_raw.chars().count().saturating_add(stderr_raw.chars().count());
    if !out.timed_out && elapsed_ms <= FAST_OUTPUT_WINDOW_MS && (combined_chars > FAST_OUTPUT_CHAR_BUDGET || out.stdout_dropped > 0 || out.stderr_dropped > 0) {
        let total_lines = stdout_raw.lines().count() + stderr_raw.lines().count();
        let mut notice = format!("[Output withheld: {combined_chars} chars ({total_lines} lines) returned in {elapsed_ms}ms > {FAST_OUTPUT_CHAR_BUDGET} char fast-command budget. Re-run with targeted filtering (`rg`, `sed -n`, `head`/`tail`, or a short `python3` slice) to print only needed lines or derived facts.]");
        let sandbox_denied = denied_banner.is_some();
        if let Some(msg) = denied_banner { notice.push('\n'); notice.push_str(&msg); }
        return Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out, stdout: String::new(), stderr: notice, elapsed_ms, withheld_budget: true, sandbox_denied });
    }
    let mut stderr = format_inline_stream(&stderr_raw, out.stderr_dropped);
    let sandbox_denied = denied_banner.is_some();
    if let Some(msg) = denied_banner { if !stderr.is_empty() { stderr.push('\n'); } stderr.push_str(&msg); }
    if !out.timed_out && out.exit_code != Some(0) && !out.violation_notes.is_empty() {
        stderr.push_str(&format!("\n[procage sandbox denials: {}]", out.violation_notes.join("; ")));
    }
    let stdout = format_inline_stream(&stdout_raw, out.stdout_dropped);
    Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out, stdout, stderr, elapsed_ms, withheld_budget: false, sandbox_denied })
}

pub async fn run_bash_sandboxed(workspace: impl AsRef<Path>, command: &str, timeout_sec: u64, max_timeout_sec: u64, policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>) -> Result<BashToolResult> {
    run_bash_sandboxed_ms(workspace, command, timeout_sec.saturating_mul(1000), max_timeout_sec, policy, approver).await
}

pub async fn run_bash_parallel_sandboxed(workspace: &Path, commands: &[(String, u64)], max_timeout_sec: u64, policy: &SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>) -> Result<Vec<BashToolResult>> {
    let (sem, mut set) = (Arc::new(Semaphore::new(MAX_BATCH_CONCURRENCY)), JoinSet::new());
    for (idx, (cmd_str, timeout_sec)) in commands.iter().enumerate() {
        let (ws, cmd, tsec, s, pol, app) = (workspace.to_path_buf(), cmd_str.clone(), *timeout_sec, Arc::clone(&sem), policy.clone(), approver.clone());
        set.spawn(async move {
            let _permit = s.acquire_owned().await.expect("semaphore open");
            (idx, run_bash_sandboxed(&ws, &cmd, tsec, max_timeout_sec, &pol, app.as_deref()).await)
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
    paths.iter().map(|p| {
        let hash = crate::rust_probe::hash_probe_tree(p).with_context(|| format!("hash probe {} for integrity check", p.display()))?;
        Ok((p.clone(), hash))
    }).collect()
}
