use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest, SandboxPolicy, canonicalize_best_effort, run_caged_command_with_net};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, OnceLock},
    time::{Instant, UNIX_EPOCH},
};
use tokio::{sync::Semaphore, task::JoinSet};

pub const INLINE_OUTPUT_LIMIT_BYTES: usize = 64 * 1024;
const SPILL_HEAD_BYTES: usize = 12 * 1024;
const SPILL_TAIL_BYTES: usize = 12 * 1024;
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String, pub timeout_ms: u64, pub exit_code: Option<i32>, pub timed_out: bool,
    pub stdout: String, pub stderr: String, pub elapsed_ms: u128,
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

pub fn default_cmd_timeout() -> u64 { 120 }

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
    let pipe_note = if dropped_pipe_bytes > 0 { format!("; pipe cap dropped {dropped_pipe_bytes} additional bytes past 4 MiB") } else { String::new() };
    let note = format!("output was {} bytes ({} lines){pipe_note} — re-run with targeted filtering (`rg`/`sed`/`tail`) or redirect to scratchpad if you need a full log", raw.len(), raw.lines().count());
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
            if want_net {
                policy.set_allow_network(true); *allow_network_once = true;
                if dec == PermissionDecision::AllowForProject {
                    let pol = policy.clone();
                    match tokio::task::spawn_blocking(move || pol.persist_project_allow_network(true)).await {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            eprintln!("[Sandbox] Warning: failed to persist project network allowance: {e:#}");
                            crate::system_log::emit(policy.project_id.as_deref(), None, crate::system_log::SystemEventKind::SandboxEvent {
                                agent: "sandbox".into(), command: command.chars().take(160).collect(),
                                denied_paths: 0, denied_network: true, decision: format!("persist_error: {e}"),
                            });
                        }
                        Err(e) => eprintln!("[Sandbox] Warning: project network allowance persistence task failed: {e}"),
                    }
                }
            }
            Ok(())
        }
    }
}

const MAX_RO_SNAPSHOT_ENTRIES: usize = 20_000;
const MAX_RO_BACKUP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RO_BACKUP_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const RO_SKIP_DIRS: &[&str] = &[".git", ".mochi", "target", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RoGuardKind { WorkspaceReadonly, ReadonlyProbe, WorktreeIsolation }
impl RoGuardKind {
    fn tag(self) -> &'static str {
        match self { Self::ReadonlyProbe => "readonly_probe", Self::WorktreeIsolation => "worktree_isolation", Self::WorkspaceReadonly => "workspace_readonly" }
    }
}

#[derive(Clone)]
struct RoFileEntry { len: u64, mtime_ns: u128, mode: Option<u32>, hash: Option<[u8; 32]>, backup: Option<Vec<u8>>, symlink_target: Option<PathBuf> }
struct WorkspaceRoSnapshot {
    root: PathBuf, skip_build_dirs: bool, writable_exempt: Vec<PathBuf>, truncated: bool,
    entries: HashMap<PathBuf, RoFileEntry>, dirs: BTreeSet<PathBuf>, dir_modes: HashMap<PathBuf, u32>, git_clean_unbacked: HashSet<PathBuf>,
}
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct RoSlotKey { root: PathBuf, skip_build_dirs: bool, exempt: Vec<PathBuf> }
#[derive(Default)]
struct SharedRoState { active: usize, baseline_epoch: u64, baseline: Option<Arc<WorkspaceRoSnapshot>>, baseline_dirty: bool }
#[derive(Default)]
struct SharedRoSlot { io_lock: tokio::sync::Mutex<()>, state: Mutex<SharedRoState> }

fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

struct RoEpochGuard(Option<u64>);
impl Drop for RoEpochGuard { fn drop(&mut self) { if let Some(ep) = self.0.take() { lock_unpoison(writable_registry()).unregister_ro_epoch(ep); } } }

struct RoActiveLease {
    kind: RoGuardKind, root: PathBuf, skip_build_dirs: bool, baseline_epoch: u64,
    slot: Option<Arc<SharedRoSlot>>, snap: Arc<WorkspaceRoSnapshot>, exempt: Vec<PathBuf>, _epoch_guard: RoEpochGuard,
}
#[derive(Clone, PartialEq, Eq, Hash)]
struct WritableGrantKey { root: PathBuf, excluded: Vec<PathBuf> }
#[derive(Default)]
struct WritableGrantState { active: usize, last_epoch: u64 }
#[derive(Default)]
struct WritableRegistry { epoch: u64, grants: HashMap<WritableGrantKey, WritableGrantState>, active_ro_epochs: BTreeMap<u64, usize> }

fn writable_registry() -> &'static Mutex<WritableRegistry> {
    static REG: OnceLock<Mutex<WritableRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(WritableRegistry::default()))
}
fn paths_overlap(a: &Path, b: &Path) -> bool { a == b || a.starts_with(b) || b.starts_with(a) }
fn is_path_exempt(path: &Path, exempt: &[PathBuf]) -> bool { exempt.iter().any(|ex| path == ex || path.starts_with(ex)) }

fn is_writer_ignored_by_ro(w_root: &Path, ro_root: &Path, skip_build_dirs: bool, ro_exempt: &[PathBuf]) -> bool {
    is_path_exempt(w_root, ro_exempt)
        || (skip_build_dirs && w_root.strip_prefix(ro_root).is_ok_and(|rel| rel.components().any(|c| c.as_os_str().to_str().is_some_and(|s| RO_SKIP_DIRS.contains(&s)))))
}

impl WritableRegistry {
    fn register_ro_epoch(&mut self, baseline_epoch: u64) { *self.active_ro_epochs.entry(baseline_epoch).or_insert(0) += 1; }
    fn unregister_ro_epoch(&mut self, baseline_epoch: u64) {
        if let Some(cnt) = self.active_ro_epochs.get_mut(&baseline_epoch) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 { self.active_ro_epochs.remove(&baseline_epoch); }
        }
        self.prune_stale();
    }
    fn prune_stale(&mut self) {
        if self.grants.len() > 256 {
            let mut cutoff = self.epoch.saturating_sub(1024);
            if let Some((&min_ro, _)) = self.active_ro_epochs.iter().next() { cutoff = cutoff.min(min_ro); }
            self.grants.retain(|_, st| st.active > 0 || st.last_epoch >= cutoff);
        }
    }
    fn acquire(&mut self, keys: &[WritableGrantKey]) {
        if keys.is_empty() { return; }
        self.epoch = self.epoch.saturating_add(1);
        let ep = self.epoch;
        for k in keys { let st = self.grants.entry(k.clone()).or_default(); st.active += 1; st.last_epoch = ep; }
    }
    fn release(&mut self, keys: &[WritableGrantKey]) {
        if keys.is_empty() { return; }
        self.epoch = self.epoch.saturating_add(1);
        let ep = self.epoch;
        for k in keys { if let Some(st) = self.grants.get_mut(k) { st.active = st.active.saturating_sub(1); st.last_epoch = ep; } }
        self.prune_stale();
    }
    fn had_concurrent_writer(&self, ro_root: &Path, skip_build_dirs: bool, ro_exempt: &[PathBuf], baseline_epoch: u64) -> bool {
        self.grants.iter().any(|(k, st)| {
            (st.active > 0 || st.last_epoch > baseline_epoch)
                && !is_writer_ignored_by_ro(&k.root, ro_root, skip_build_dirs, ro_exempt)
                && !k.excluded.iter().any(|ex| ro_root == ex || ro_root.starts_with(ex))
                && paths_overlap(ro_root, &k.root)
        })
    }
}

struct WritableActiveLease { keys: Vec<WritableGrantKey> }
impl Drop for WritableActiveLease { fn drop(&mut self) { if !self.keys.is_empty() { lock_unpoison(writable_registry()).release(&self.keys); } } }

/// RAII guard for an authorized Rust-side write (e.g., git merge, `meta.toml` sync, Probe publish).
/// Acquires an active writer grant on `WritableRegistry` *before* the write begins and releases it
/// (bumping the epoch) on `Drop`, so concurrent `--no-sandbox` read-only snapshot guards never revert it.
pub struct AuthorizedWriteGuard { _lease: WritableActiveLease }

#[must_use = "hold AuthorizedWriteGuard across the write so concurrent RO guards do not revert it"]
pub fn begin_authorized_write(path: &Path) -> AuthorizedWriteGuard {
    let keys = vec![WritableGrantKey { root: canonicalize_best_effort(path), excluded: Vec::new() }];
    lock_unpoison(writable_registry()).acquire(&keys);
    AuthorizedWriteGuard { _lease: WritableActiveLease { keys } }
}

/// RAII guard bundle protecting `hidden_repo` and `probe_dir` (read-only) while marking a distinct
/// `workspace` writable during uncaged (`--no-sandbox`) `ProbeRunner::run` execution.
pub struct UncagedProbeGuard { ro_leases: Vec<RoActiveLease>, writable_lease: Option<WritableActiveLease> }

pub async fn acquire_uncaged_probe_guards(hidden_repo: Option<&Path>, probe_dir: &Path, workspace: &Path) -> Result<UncagedProbeGuard> {
    let (canon_ws, canon_probe, canon_hidden) = (canonicalize_best_effort(workspace), canonicalize_best_effort(probe_dir), hidden_repo.map(canonicalize_best_effort));
    let mut targets = Vec::new();
    if canon_probe.is_dir() { targets.push((canon_probe.clone(), false, RoGuardKind::ReadonlyProbe, Vec::new())); }
    if let Some(ref orig) = canon_hidden && *orig != canon_ws && orig.is_dir() {
        let ex = if canon_ws.starts_with(orig) { vec![canon_ws.clone()] } else { Vec::new() };
        targets.push((orig.clone(), true, RoGuardKind::WorktreeIsolation, ex));
    }
    let priv_paths = crate::sandbox_procage::collect_adapter_private_paths(&canon_probe, canon_probe.parent());
    let _ = crate::sandbox_procage::seal_hidden_paths_for_root_uncaged(&priv_paths)?;
    let ro_leases = acquire_ro_leases_for_targets(targets).await?;
    let writable_lease = if canon_hidden.as_ref().is_none_or(|h| h != &canon_ws) && canon_ws.is_dir() {
        let mut excluded = vec![canon_probe];
        if let Some(orig) = canon_hidden { excluded.push(orig); }
        excluded.sort(); excluded.dedup();
        let keys = vec![WritableGrantKey { root: canon_ws, excluded }];
        lock_unpoison(writable_registry()).acquire(&keys);
        Some(WritableActiveLease { keys })
    } else { None };
    Ok(UncagedProbeGuard { ro_leases, writable_lease })
}

pub async fn verify_and_release_uncaged_probe_guards(mut guard: UncagedProbeGuard) -> Result<Vec<(String, PathBuf, Vec<String>)>> {
    drop(guard.writable_lease.take());
    let violations = verify_and_release_ro_leases(std::mem::take(&mut guard.ro_leases)).await?;
    Ok(violations.into_iter().map(|(kind, root, touched)| (kind.tag().to_string(), root, touched)).collect())
}

fn collect_authorized_writable_grants(policy: &SandboxPolicy) -> Vec<WritableGrantKey> {
    if policy.enabled { return Vec::new(); }
    let mut grants = Vec::new();
    if !policy.workspace_readonly && policy.project_root.is_dir() {
        let mut excluded: Vec<PathBuf> = policy.protected_probe_dirs.iter().map(|p| canonicalize_best_effort(p)).collect();
        let canon_ws = canonicalize_best_effort(&policy.project_root);
        if let Some(ref orig) = policy.protected_repo_root {
            let canon_orig = canonicalize_best_effort(orig);
            if canon_orig != canon_ws { excluded.push(canon_orig); }
        }
        excluded.sort(); excluded.dedup();
        grants.push(WritableGrantKey { root: canon_ws, excluded });
    }
    if let Ok(g) = policy.extra_allowed.read() {
        grants.extend(g.iter().map(|p| WritableGrantKey { root: canonicalize_best_effort(p), excluded: Vec::new() }));
    }
    grants
}

fn acquire_writable_lease(policy: &SandboxPolicy) -> WritableActiveLease {
    let keys = collect_authorized_writable_grants(policy);
    if !keys.is_empty() { lock_unpoison(writable_registry()).acquire(&keys); }
    WritableActiveLease { keys }
}

impl Drop for RoActiveLease {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut st = lock_unpoison(&slot.state);
            st.active = st.active.saturating_sub(1);
            if st.active == 0 { st.baseline = None; st.baseline_dirty = false; }
        }
    }
}

type RoSlot = Arc<SharedRoSlot>;

fn normalize_exempt(exempt: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = exempt.into_iter().map(|p| canonicalize_best_effort(&p)).collect();
    out.sort(); out.dedup(); out
}

fn ws_ro_slot(root: &Path, skip_build_dirs: bool, normalized_exempt: &[PathBuf]) -> RoSlot {
    static SLOTS: OnceLock<Mutex<HashMap<RoSlotKey, RoSlot>>> = OnceLock::new();
    let key = RoSlotKey { root: canonicalize_best_effort(root), skip_build_dirs, exempt: normalized_exempt.to_vec() };
    let mut g = lock_unpoison(SLOTS.get_or_init(|| Mutex::new(HashMap::new())));
    if g.len() > 256 { g.retain(|_, slot| Arc::strong_count(slot) > 1 || lock_unpoison(&slot.state).active > 0); }
    Arc::clone(g.entry(key).or_insert_with(|| Arc::new(SharedRoSlot::default())))
}

fn collect_ro_guard_targets(policy: &SandboxPolicy) -> Vec<(PathBuf, bool, RoGuardKind, Vec<PathBuf>)> {
    if policy.enabled { return Vec::new(); }
    let mut targets = Vec::new();
    if policy.workspace_readonly && policy.project_root.is_dir() {
        targets.push((canonicalize_best_effort(&policy.project_root), true, RoGuardKind::WorkspaceReadonly, ro_writable_exempt_paths(policy)));
    }
    for pdir in &policy.protected_probe_dirs {
        let canon = canonicalize_best_effort(pdir);
        if canon.is_dir() { targets.push((canon, false, RoGuardKind::ReadonlyProbe, Vec::new())); }
    }
    if let Some(ref orig) = policy.protected_repo_root {
        let (canon_orig, canon_ws) = (canonicalize_best_effort(orig), canonicalize_best_effort(&policy.project_root));
        if canon_orig != canon_ws && canon_orig.is_dir() {
            let mut ex = ro_writable_exempt_paths(policy);
            if canon_ws.starts_with(&canon_orig) && !ex.contains(&canon_ws) { ex.push(canon_ws); }
            targets.push((canon_orig, true, RoGuardKind::WorktreeIsolation, ex));
        }
    }
    targets
}

async fn acquire_ro_leases_for_targets(mut targets: Vec<(PathBuf, bool, RoGuardKind, Vec<PathBuf>)>) -> Result<Vec<RoActiveLease>> {
    for (_, _, _, ex) in &mut targets { *ex = normalize_exempt(std::mem::take(ex)); }
    // Sort deterministically by (root, skip_build_dirs, exempt) so multi-root lock acquisition never deadlocks.
    targets.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.3.cmp(&b.3)));
    let mut deduped: Vec<(PathBuf, bool, RoGuardKind, Vec<PathBuf>)> = Vec::with_capacity(targets.len());
    for t in targets { if !deduped.iter().any(|d| d.0 == t.0 && d.1 == t.1 && d.3 == t.3) { deduped.push(t); } }
    let mut leases = Vec::with_capacity(deduped.len());
    for (root, skip_build_dirs, kind, exempt) in deduped {
        let slot = ws_ro_slot(&root, skip_build_dirs, &exempt);
        let _io = slot.io_lock.lock().await;
        let cached = { let st = lock_unpoison(&slot.state); st.baseline.as_ref().map(|b| (Arc::clone(b), st.baseline_epoch, st.baseline_dirty)) };
        let reuse = cached.and_then(|(existing, ep, dirty)| {
            let stale = dirty || lock_unpoison(writable_registry()).had_concurrent_writer(&root, skip_build_dirs, &exempt, ep);
            (!stale).then_some((existing, ep))
        });
        let (snap, baseline_epoch, epoch_guard) = match reuse {
            Some((existing, ep)) => {
                lock_unpoison(writable_registry()).register_ro_epoch(ep);
                lock_unpoison(&slot.state).active += 1;
                (existing, ep, RoEpochGuard(Some(ep)))
            }
            None => {
                let (snap_epoch, eg) = {
                    let mut reg = lock_unpoison(writable_registry());
                    let ep = reg.epoch; reg.register_ro_epoch(ep); (ep, RoEpochGuard(Some(ep)))
                };
                let (r, ex) = (root.clone(), exempt.clone());
                let captured = Arc::new(tokio::task::spawn_blocking(move || capture_ro_snapshot(r, skip_build_dirs, ex)).await.context("readonly snapshot panicked")?);
                let mut st = lock_unpoison(&slot.state);
                st.baseline = Some(Arc::clone(&captured)); st.baseline_epoch = snap_epoch; st.baseline_dirty = false; st.active += 1;
                (captured, snap_epoch, eg)
            }
        };
        drop(_io);
        leases.push(RoActiveLease { kind, root, skip_build_dirs, baseline_epoch, slot: Some(slot), snap, exempt, _epoch_guard: epoch_guard });
    }
    Ok(leases)
}

async fn acquire_ro_leases(policy: &SandboxPolicy) -> Result<Vec<RoActiveLease>> { acquire_ro_leases_for_targets(collect_ro_guard_targets(policy)).await }

async fn verify_and_release_ro_leases(leases: Vec<RoActiveLease>) -> Result<Vec<(RoGuardKind, PathBuf, Vec<String>)>> {
    let mut violations = Vec::new();
    for lease in leases {
        let Some(slot) = lease.slot.as_ref().map(Arc::clone) else { continue; };
        let _io = slot.io_lock.lock().await;
        let concurrent_writer = lock_unpoison(writable_registry()).had_concurrent_writer(&lease.root, lease.skip_build_dirs, &lease.exempt, lease.baseline_epoch);
        let touched = if concurrent_writer {
            let mut st = lock_unpoison(&slot.state);
            if st.baseline_epoch == lease.baseline_epoch { st.baseline_dirty = true; }
            Vec::new()
        } else {
            let (snap, exempt) = (Arc::clone(&lease.snap), lease.exempt.clone());
            tokio::task::spawn_blocking(move || verify_and_revert_ro_snapshot(&snap, &exempt)).await.context("readonly verify panicked")?
        };
        let (kind, root) = (lease.kind, lease.root.clone());
        drop(lease); drop(_io);
        if !touched.is_empty() { violations.push((kind, root, touched)); }
    }
    // Prefer specific boundary violations (`readonly_probe`, `worktree_isolation`) ahead of broad `workspace_readonly`.
    violations.sort_by_key(|(k, _, _)| match k { RoGuardKind::ReadonlyProbe => 0u8, RoGuardKind::WorktreeIsolation => 1u8, RoGuardKind::WorkspaceReadonly => 2u8 });
    Ok(violations)
}

fn ro_writable_exempt_paths(policy: &SandboxPolicy) -> Vec<PathBuf> {
    let mut out = vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), policy.conv_assets.clone()];
    if policy.extensions_writable { out.extend([&policy.extensions_dir, &policy.ephemeral_extensions_dir].into_iter().flatten().cloned()); }
    if let Ok(g) = policy.extra_allowed.read() { out.extend(g.iter().cloned()); }
    normalize_exempt(out)
}

fn ro_is_skipped(path: &Path, skip_build_dirs: bool, exempt: &[PathBuf]) -> bool {
    (skip_build_dirs && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| RO_SKIP_DIRS.contains(&n)))
        || exempt.iter().any(|ex| path == ex || path.starts_with(ex))
}

fn unix_file_mode(meta: &fs::Metadata) -> Option<u32> {
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; Some(meta.permissions().mode() & 0o7777) }
    #[cfg(not(unix))]
    { let _ = meta; None }
}

fn restore_unix_mode(path: &Path, mode: Option<u32>) {
    #[cfg(unix)]
    if let Some(m) = mode { use std::os::unix::fs::PermissionsExt; let _ = fs::set_permissions(path, fs::Permissions::from_mode(m)); }
    #[cfg(not(unix))]
    { let _ = (path, mode); }
}

fn ensure_ancestors_writable(path: &Path, root: &Path, orig_dir_modes: &HashMap<PathBuf, u32>, saved_dir_modes: &mut HashMap<PathBuf, u32>) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let (mut cur, mut chain) = (path.parent(), Vec::new());
        while let Some(d) = cur { chain.push(d.to_path_buf()); if d == root { break; } cur = d.parent(); }
        // Loosen top-down so child directories can be stat'd and chmod'd.
        for d in chain.into_iter().rev() {
            if let Ok(meta) = fs::symlink_metadata(&d) && meta.is_dir() {
                let cur_mode = meta.permissions().mode() & 0o7777;
                if cur_mode & 0o700 != 0o700 {
                    saved_dir_modes.entry(d.clone()).or_insert_with(|| orig_dir_modes.get(&d).copied().unwrap_or(cur_mode));
                    let _ = fs::set_permissions(&d, fs::Permissions::from_mode(cur_mode | 0o700));
                }
            }
        }
    }
    #[cfg(not(unix))]
    { let _ = (path, root, orig_dir_modes, saved_dir_modes); }
}

fn ensure_file_writable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::symlink_metadata(path) && meta.is_file() {
            let cur_mode = meta.permissions().mode() & 0o7777;
            if cur_mode & 0o200 == 0 { let _ = fs::set_permissions(path, fs::Permissions::from_mode(cur_mode | 0o200)); }
        }
    }
    #[cfg(not(unix))]
    { let _ = path; }
}

fn make_tree_writable(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut queue = VecDeque::from([dir.to_path_buf()]);
        while let Some(d) = queue.pop_front() {
            if let Ok(meta) = fs::symlink_metadata(&d) && meta.is_dir() {
                let m = meta.permissions().mode() & 0o7777;
                if m & 0o700 != 0o700 { let _ = fs::set_permissions(&d, fs::Permissions::from_mode(m | 0o700)); }
                if let Ok(rd) = fs::read_dir(&d) {
                    for p in rd.flatten().map(|e| e.path()) { if fs::symlink_metadata(&p).is_ok_and(|em| em.is_dir()) { queue.push_back(p); } }
                }
            }
        }
    }
    #[cfg(not(unix))]
    { let _ = dir; }
}

fn parse_git_z_path(bytes: &[u8]) -> PathBuf {
    #[cfg(unix)]
    { use std::os::unix::ffi::OsStrExt; PathBuf::from(std::ffi::OsStr::from_bytes(bytes)) }
    #[cfg(not(unix))]
    { PathBuf::from(String::from_utf8_lossy(bytes).into_owned()) }
}

/// Returns the subset of `unbacked_files` verified to be tracked in `HEAD` and clean against `HEAD`.
/// Fails closed (returns empty set) if `git status` fails or `HEAD` does not exist.
fn collect_git_head_clean_paths(root: &Path, unbacked_files: &[PathBuf]) -> HashSet<PathBuf> {
    if unbacked_files.is_empty() || !crate::worktree::is_git_workspace(root) { return HashSet::new(); }
    let Ok(out) = crate::worktree::git(root).args(["status", "--porcelain=v1", "-z", "--ignored=matching", "--untracked-files=all"]).output() else { return HashSet::new(); };
    if !out.status.success() { return HashSet::new(); }
    let (mut dirty_paths, mut records) = (Vec::new(), out.stdout.split(|&b| b == 0).filter(|r| !r.is_empty()));
    while let Some(rec) = records.next() {
        if rec.len() < 4 || rec[2] != b' ' { continue; }
        dirty_paths.push(parse_git_z_path(rec[3..].strip_suffix(b"/").unwrap_or(&rec[3..])));
        if (matches!(rec[0], b'R' | b'C') || matches!(rec[1], b'R' | b'C')) && let Some(orig) = records.next() {
            dirty_paths.push(parse_git_z_path(orig.strip_suffix(b"/").unwrap_or(orig)));
        }
    }
    unbacked_files.iter().filter(|p| p.strip_prefix(root).is_ok_and(|rel| !dirty_paths.iter().any(|d| rel == d || rel.starts_with(d)))).cloned().collect()
}

fn capture_ro_snapshot(root: PathBuf, skip_build_dirs: bool, exempt: Vec<PathBuf>) -> WorkspaceRoSnapshot {
    let root = canonicalize_best_effort(&root);
    let is_git = skip_build_dirs && root.join(".git").exists();
    let (mut entries, mut dirs, mut dir_modes, mut queue, mut backup_used) = (HashMap::new(), BTreeSet::new(), HashMap::new(), VecDeque::from([root.clone()]), 0usize);
    if let Ok(meta) = fs::symlink_metadata(&root) && let Some(m) = unix_file_mode(&meta) { dir_modes.insert(root.clone(), m); }
    let (mut unbacked_files, mut truncated) = (Vec::new(), false);
    'walk: while let Some(dir) = queue.pop_front() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        children.sort();
        for p in children {
            if ro_is_skipped(&p, skip_build_dirs, &exempt) { continue; }
            let Ok(meta) = fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() {
                if entries.len() >= MAX_RO_SNAPSHOT_ENTRIES { truncated = true; break 'walk; }
                entries.insert(p.clone(), RoFileEntry { len: 0, mtime_ns: 0, mode: None, hash: None, backup: None, symlink_target: fs::read_link(&p).ok() });
            } else if meta.is_dir() {
                if entries.len() >= MAX_RO_SNAPSHOT_ENTRIES { truncated = true; break 'walk; }
                if let Some(m) = unix_file_mode(&meta) { dir_modes.insert(p.clone(), m); }
                dirs.insert(p.clone()); queue.push_back(p);
            } else if meta.is_file() {
                if entries.len() >= MAX_RO_SNAPSHOT_ENTRIES { truncated = true; break 'walk; }
                let len = meta.len();
                let mtime_ns = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                let mode = unix_file_mode(&meta);
                let (hash, backup) = if len <= MAX_RO_BACKUP_FILE_BYTES && backup_used + (len as usize) <= MAX_RO_BACKUP_TOTAL_BYTES {
                    match fs::read(&p) { Ok(b) => { let h = *blake3::hash(&b).as_bytes(); backup_used += b.len(); (Some(h), Some(b)) } Err(_) => (None, None) }
                } else { (None, None) };
                if backup.is_none() { unbacked_files.push(p.clone()); }
                entries.insert(p, RoFileEntry { len, mtime_ns, mode, hash, backup, symlink_target: None });
            }
        }
    }
    let git_clean_unbacked = if is_git { collect_git_head_clean_paths(&root, &unbacked_files) } else { HashSet::new() };
    WorkspaceRoSnapshot { root, skip_build_dirs, writable_exempt: exempt, truncated, entries, dirs, dir_modes, git_clean_unbacked }
}

fn stat_cur_file(p: &Path) -> Option<(u64, u128, Option<u32>, Option<PathBuf>)> {
    let meta = fs::symlink_metadata(p).ok()?;
    if meta.file_type().is_symlink() { Some((0, 0, None, fs::read_link(p).ok())) }
    else if meta.is_file() { Some((meta.len(), meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos()), unix_file_mode(&meta), None)) }
    else { None }
}

fn prepare_file_restore_target(p: &Path) {
    // Remove any conflicting symlink or directory BEFORE writing/checking out so a hostile
    // symlink can never redirect our restore write to an outside victim file.
    if let Ok(m) = fs::symlink_metadata(p) {
        if m.file_type().is_symlink() { let _ = fs::remove_file(p); }
        else if m.is_dir() { make_tree_writable(p); let _ = fs::remove_dir_all(p); }
        else { ensure_file_writable(p); }
    }
}

fn verify_and_revert_ro_snapshot(snap: &WorkspaceRoSnapshot, caller_exempt: &[PathBuf]) -> Vec<String> {
    let is_exempt = |p: &Path| ro_is_skipped(p, snap.skip_build_dirs, &snap.writable_exempt) || is_path_exempt(p, caller_exempt);
    let (mut cur_files, mut cur_dirs, mut queue, mut walk_truncated) = (HashMap::new(), BTreeSet::new(), VecDeque::from([snap.root.clone()]), false);
    'walk: while let Some(dir) = queue.pop_front() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        children.sort();
        for p in children {
            if is_exempt(&p) { continue; }
            let Ok(meta) = fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() {
                if cur_files.len() >= MAX_RO_SNAPSHOT_ENTRIES { walk_truncated = true; break 'walk; }
                cur_files.insert(p.clone(), (0u64, 0u128, None, fs::read_link(&p).ok()));
            } else if meta.is_dir() {
                if cur_files.len() >= MAX_RO_SNAPSHOT_ENTRIES { walk_truncated = true; break 'walk; }
                cur_dirs.insert(p.clone()); queue.push_back(p);
            } else if meta.is_file() {
                if cur_files.len() >= MAX_RO_SNAPSHOT_ENTRIES { walk_truncated = true; break 'walk; }
                let mtime_ns = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                cur_files.insert(p, (meta.len(), mtime_ns, unix_file_mode(&meta), None));
            }
        }
    }
    let (mut touched, mut git_restore, mut saved_dir_modes) = (BTreeSet::new(), Vec::new(), HashMap::new());
    let rel_str = |p: &Path| p.strip_prefix(&snap.root).unwrap_or(p).display().to_string();

    // 1. Delete newly created files/dirs BEFORE restoring files (only when snapshot was complete).
    if !snap.truncated {
        for p in cur_files.keys().filter(|p| !snap.entries.contains_key(*p)) {
            touched.insert(format!("created {}", rel_str(p)));
            ensure_ancestors_writable(p, &snap.root, &snap.dir_modes, &mut saved_dir_modes);
            let _ = fs::remove_file(p);
        }
        let mut new_dirs: Vec<PathBuf> = cur_dirs.difference(&snap.dirs).cloned().collect();
        new_dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
        for d in new_dirs {
            touched.insert(format!("created {}/", rel_str(&d)));
            ensure_ancestors_writable(&d, &snap.root, &snap.dir_modes, &mut saved_dir_modes);
            make_tree_writable(&d); let _ = fs::remove_dir_all(&d);
        }
    }
    // 2. Restore modified or deleted files/symlinks (including Unix permission bits).
    for (p, old) in &snap.entries {
        if is_exempt(p) { continue; }
        let cur_owned = cur_files.get(p).cloned().or_else(|| walk_truncated.then(|| stat_cur_file(p)).flatten());
        let (content_changed, mode_changed) = match &cur_owned {
            None => (true, false),
            Some((_, _, _, sym)) if old.symlink_target.is_some() || sym.is_some() => (old.symlink_target != *sym, false),
            Some((len, mtime_ns, mode, _)) => {
                let c_changed = *len != old.len || *mtime_ns != old.mtime_ns
                    || old.hash.is_some_and(|old_h| fs::read(p).map(|b| *blake3::hash(&b).as_bytes() != old_h).unwrap_or(true));
                (c_changed, old.mode != *mode)
            }
        };
        if !content_changed && !mode_changed { continue; }
        let kind = if cur_owned.is_none() { "deleted" } else if content_changed { "modified" } else { "chmod" };
        touched.insert(format!("{kind} {}", rel_str(p)));
        ensure_ancestors_writable(p, &snap.root, &snap.dir_modes, &mut saved_dir_modes);
        if let Some(target) = &old.symlink_target {
            if let Ok(m) = fs::symlink_metadata(p) {
                if m.is_dir() { make_tree_writable(p); let _ = fs::remove_dir_all(p); } else { let _ = fs::remove_file(p); }
            }
            if let Some(par) = p.parent() { let _ = fs::create_dir_all(par); }
            #[cfg(unix)]
            let _ = std::os::unix::fs::symlink(target, p);
        } else if content_changed {
            if let Some(bytes) = &old.backup {
                prepare_file_restore_target(p);
                if let Some(par) = p.parent() { let _ = fs::create_dir_all(par); }
                let _ = fs::write(p, bytes); restore_unix_mode(p, old.mode);
            } else if snap.git_clean_unbacked.contains(p) && let Ok(rel) = p.strip_prefix(&snap.root) {
                prepare_file_restore_target(p);
                git_restore.push((rel.to_path_buf(), old.mode));
            }
        } else if mode_changed { restore_unix_mode(p, old.mode); }
    }
    if !git_restore.is_empty() {
        let rels: Vec<&PathBuf> = git_restore.iter().map(|(r, _)| r).collect();
        let _ = crate::worktree::git(&snap.root).args(["checkout", "HEAD", "--"]).args(&rels).output();
        for (rel, mode) in &git_restore { restore_unix_mode(&snap.root.join(rel), *mode); }
    }
    // 3. Restore any directory permissions temporarily loosened during revert (deepest-first).
    let mut restore_dirs: Vec<(PathBuf, u32)> = saved_dir_modes.into_iter().collect();
    restore_dirs.sort_by_key(|(d, _)| std::cmp::Reverse(d.components().count()));
    for (d, mode) in restore_dirs { restore_unix_mode(&d, Some(mode)); }
    touched.into_iter().collect()
}

pub async fn run_bash_sandboxed_ms(
    workspace: impl AsRef<Path>, command: &str, timeout_ms: u64, max_timeout_sec: u64,
    policy: &SandboxPolicy, approver: Option<&dyn PermissionApprover>,
) -> Result<BashToolResult> {
    let clamped_ms = timeout_ms.clamp(50, max_timeout_sec.max(1).saturating_mul(1000));
    let (started, mut extra_once, mut allow_net) = (Instant::now(), Vec::new(), false);
    if !policy.enabled {
        let hidden = crate::sandbox_procage::collect_effective_hidden_paths(policy)?;
        let _ = crate::sandbox_procage::seal_hidden_paths_for_root_uncaged(&hidden)?;
    }
    let ro_leases = acquire_ro_leases(policy).await?;
    let writable_lease = acquire_writable_lease(policy);
    let mut out = run_caged_command_with_net(workspace.as_ref(), command, clamped_ms, policy, &extra_once, allow_net).await?;
    drop(writable_lease);
    if !ro_leases.is_empty()
        && let Some((kind, root, touched)) = verify_and_release_ro_leases(ro_leases).await?.into_iter().next()
    {
        let (elapsed_ms, tag) = (started.elapsed().as_millis(), kind.tag());
        let (agent_label, msg_body) = match kind {
            RoGuardKind::ReadonlyProbe => ("readonly_probe_guard", format!("Probe folder '{}' is read-only for this agent and cannot be modified ({{list}}). All changes were reverted. Run `mochi probe check {} --case <id> --input '<observed_json>'` or `mochi probe run` instead, and place scratch builds in your scratchpad or `/tmp`.", root.display(), root.display())),
            RoGuardKind::WorktreeIsolation => ("worktree_isolation_guard", format!("Original repo '{}' is read-only while working in isolated worktree '{}' ({{list}}). All edits to '{}' were reverted. Edit ONLY files inside your active worktree '{}' (map paths under '{}/...' to '{}/...').", root.display(), policy.project_root.display(), root.display(), policy.project_root.display(), root.display(), policy.project_root.display())),
            RoGuardKind::WorkspaceReadonly => ("workspace_readonly_guard", format!("This agent has read-only access to workspace '{}' and cannot modify files ({{list}}). All workspace edits were reverted. Write ONLY to `probes/`, scratchpad, or `/tmp`.", root.display())),
        };
        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::SandboxEvent {
            agent: agent_label.into(), command: command.chars().take(160).collect(),
            denied_paths: touched.len(), denied_network: false, decision: "reverted_denied".into(),
        });
        let list = touched.iter().take(12).cloned().collect::<Vec<_>>().join(", ");
        let extra = if touched.len() > 12 { format!(" (+{} more)", touched.len() - 12) } else { String::new() };
        let msg = format!("SANDBOX DENIED [{tag}]: {}", msg_body.replace("{list}", &format!("{list}{extra}")));
        return Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: Some(1), timed_out: false, stdout: String::new(), stderr: msg, elapsed_ms, sandbox_denied: true });
    }
    let (mut denied_banner, can_esc_net) = (None::<String>, out.denied_network && !policy.is_network_allowed());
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
    let (mut stderr, sandbox_denied) = (format_inline_stream(&stderr_raw, out.stderr_dropped), denied_banner.is_some());
    if let Some(msg) = denied_banner { if !stderr.is_empty() { stderr.push('\n'); } stderr.push_str(&msg); }
    if !out.timed_out && out.exit_code != Some(0) && !out.violation_notes.is_empty() {
        stderr.push_str(&format!("\n[procage sandbox denials: {}]", out.violation_notes.join("; ")));
    }
    Ok(BashToolResult { command: command.into(), timeout_ms: clamped_ms, exit_code: out.exit_code, timed_out: out.timed_out, stdout: format_inline_stream(&stdout_raw, out.stdout_dropped), stderr, elapsed_ms, sandbox_denied })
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
    while let Some(joined) = set.join_next().await { let (idx, res) = joined.context("parallel bash task panicked")?; ordered[idx] = Some(res?); }
    Ok(ordered.into_iter().flatten().collect())
}

pub fn snapshot_probe_hashes(paths: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
    paths.iter().map(|p| Ok((p.clone(), crate::rust_probe::hash_probe_tree(p).with_context(|| format!("hash probe {} for integrity check", p.display()))?))).collect()
}
