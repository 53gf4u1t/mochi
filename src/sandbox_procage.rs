use crate::sandbox::{SandboxBackend, SandboxPolicy, canonicalize_best_effort};
use anyhow::{Result, anyhow};
use std::{path::{Path, PathBuf}, process::Stdio, sync::OnceLock, time::Duration};
use tokio::{io::{AsyncRead, AsyncReadExt, AsyncWriteExt}, process::Command};

const MAX_PIPE_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
type PipeBuf = (Vec<u8>, usize);

#[derive(Debug, Clone)]
pub struct CagedRunOutput {
    pub exit_code: Option<i32>, pub timed_out: bool, pub stdout_bytes: Vec<u8>, pub stderr_bytes: Vec<u8>,
    pub stdout_dropped: usize, pub stderr_dropped: usize, pub denied_paths: Vec<PathBuf>, pub denied_network: bool, pub violation_notes: Vec<String>,
}

pub fn detect_sandbox_backend() -> SandboxBackend {
    static BACKEND: OnceLock<SandboxBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_os = "macos")]
        { if !procage::native::is_sandboxed().unwrap_or(false) { SandboxBackend::Procage } else { SandboxBackend::PolicyOnly } }
        #[cfg(target_os = "linux")]
        { SandboxBackend::Procage }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        { SandboxBackend::PolicyOnly }
    })
}

async fn read_capped<R: AsyncRead + Unpin>(mut reader: R, max_bytes: usize) -> Result<PipeBuf> {
    let (mut out, mut dropped, mut buf) = (Vec::with_capacity(4096.min(max_bytes)), 0usize, [0u8; 8192]);
    loop {
        let n = reader.read(&mut buf).await?; if n == 0 { return Ok((out, dropped)); }
        let take = max_bytes.saturating_sub(out.len()).min(n);
        out.extend_from_slice(&buf[..take]); dropped = dropped.saturating_add(n - take);
    }
}

async fn await_pipes<O: AsyncRead + Unpin, E: AsyncRead + Unpin, W: tokio::io::AsyncWrite + Unpin, S, WE: Into<anyhow::Error>>(
    stdin: Option<(W, &[u8])>, o: O, e: E, wait: impl std::future::Future<Output = std::result::Result<S, WE>>, timeout_ms: u64,
) -> Option<Result<(PipeBuf, PipeBuf, S)>> {
    tokio::time::timeout(Duration::from_millis(timeout_ms), async {
        let write_fut = async {
            if let Some((mut si, bytes)) = stdin {
                let _ = si.write_all(bytes).await;
                let _ = si.shutdown().await;
            }
        };
        let (_, out, err, st) = tokio::join!(write_fut, read_capped(o, MAX_PIPE_CAPTURE_BYTES), read_capped(e, MAX_PIPE_CAPTURE_BYTES), wait);
        Ok((out?, err?, st.map_err(Into::into)?))
    }).await.ok()
}

fn make_output(exit_code: Option<i32>, timed_out: bool, (stdout_bytes, stdout_dropped): PipeBuf, (stderr_bytes, stderr_dropped): PipeBuf, (denied_paths, denied_network, violation_notes): (Vec<PathBuf>, bool, Vec<String>)) -> CagedRunOutput {
    CagedRunOutput { exit_code, timed_out, stdout_bytes, stderr_bytes, stdout_dropped, stderr_dropped, denied_paths, denied_network, violation_notes }
}
fn timeout_output(ms: u64) -> CagedRunOutput {
    make_output(None, true, (Vec::new(), 0), (format!("command timed out after {ms}ms and was killed").into_bytes(), 0), (Vec::new(), false, Vec::new()))
}
fn mochi_bin_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bin = if cfg!(windows) { "mochi.exe" } else { "mochi" };
    exe.ancestors().skip(1).take(6).find(|a| a.join(bin).is_file()).or_else(|| exe.parent()).map(Path::to_path_buf)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn abs_path(p: &Path) -> Result<procage::policy::AbsPath> { procage::policy::AbsPath::new(p.as_os_str().as_encoded_bytes()).map_err(|e| anyhow!("abs path {}: {e}", p.display())) }
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(test, feature = "test-support")))]
pub fn build_procage_policy(policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<procage::policy::Policy> { build_procage_policy_with_net(policy, extra_once, false) }

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn standard_toolchain_ro_dirs_for_home(home: Option<&Path>) -> Vec<PathBuf> {
    let mut ro_dirs = vec![
        PathBuf::from("/Library/Developer/CommandLineTools"),
        PathBuf::from("/Applications/Xcode.app/Contents/Developer"),
        PathBuf::from("/opt/homebrew"),
        PathBuf::from("/usr/local"),
        PathBuf::from("/Library/Frameworks"),
        PathBuf::from("/Applications/Google Chrome.app"),
        PathBuf::from("/Applications/Chromium.app"),
        PathBuf::from("/opt/google/chrome"),
        PathBuf::from("/opt/chromium"),
    ];
    if let Some(home) = home {
        ro_dirs.extend(
            [
                ".rustup", ".cargo", ".local/bin", ".pyenv", ".nvm", ".volta", ".asdf", ".bun", ".deno", ".uv",
                "Library/Caches/ms-playwright", "Library/Caches/puppeteer",
                ".cache/ms-playwright", ".cache/puppeteer",
            ]
            .map(|s| home.join(s)),
        );
    }
    for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(v) = std::env::var(env_key) && !v.trim().is_empty() {
            ro_dirs.push(PathBuf::from(v));
        }
    }
    if let Some(dir) = mochi_bin_dir() { ro_dirs.push(dir); }
    ro_dirs
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn standard_toolchain_ro_dirs() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    standard_toolchain_ro_dirs_for_home(home.as_deref())
}

fn is_secret_or_bridge_env(key: &str) -> bool {
    let up = key.to_ascii_uppercase();
    up.starts_with("MOCHI_BRIDGE_")
        || up.ends_with("_API_KEY")
        || up.ends_with("_SECRET")
        || up.ends_with("_SECRET_KEY")
        || matches!(
            up.as_str(),
            "AWS_SESSION_TOKEN" | "GH_TOKEN" | "GITHUB_TOKEN" | "NPM_TOKEN" | "CARGO_REGISTRY_TOKEN" | "PYPI_API_TOKEN" | "HF_TOKEN"
        )
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn push_protect_excluding(
    rules: &mut Vec<procage::policy::FsRule>,
    target: &Path,
    writable_carveouts: &[PathBuf],
) -> Result<()> {
    use procage::policy::{Access, FsRule, FsTarget};
    use std::fs;
    let canon = canonicalize_best_effort(target);
    let Ok(meta) = fs::symlink_metadata(&canon) else { return Ok(()); };
    if !meta.is_dir() {
        rules.push(FsRule::new(Access::Protect, FsTarget::Literal(abs_path(&canon)?)));
        return Ok(());
    }
    let nested: Vec<&PathBuf> = writable_carveouts
        .iter()
        .filter(|w| *w != &canon && w.starts_with(&canon))
        .collect();
    if nested.is_empty() {
        rules.push(FsRule::new(Access::Protect, FsTarget::Subpath(abs_path(&canon)?)));
        return Ok(());
    }
    let Ok(rd) = fs::read_dir(&canon) else { return Ok(()); };
    let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    children.sort();
    for child in children {
        let Ok(cm) = fs::symlink_metadata(&child) else { continue; };
        if nested.iter().any(|w| **w == child) {
            continue;
        }
        if cm.is_dir() && nested.iter().any(|w| w.starts_with(&child)) {
            push_protect_excluding(rules, &child, writable_carveouts)?;
        } else if cm.is_dir() {
            rules.push(FsRule::new(Access::Protect, FsTarget::Subpath(abs_path(&child)?)));
        } else {
            rules.push(FsRule::new(Access::Protect, FsTarget::Literal(abs_path(&child)?)));
        }
    }
    Ok(())
}

/// Collects all hidden paths for a `SandboxPolicy`: explicit `hidden_paths` plus every
/// `probes/<slug>/private/` subdirectory when `probes_public_only_dir` is set.
pub(crate) fn collect_effective_hidden_paths(policy: &SandboxPolicy) -> Result<Vec<PathBuf>> {
    use std::fs;
    let mut effective_hidden = policy.hidden_paths.clone();
    if let Some(pdir) = &policy.probes_public_only_dir {
        fs::create_dir_all(pdir)?;
        for ent in fs::read_dir(pdir)?.flatten() {
            let sub = ent.path();
            if !sub.is_dir() { continue; }
            let priv_dir = sub.join("private");
            fs::create_dir_all(&priv_dir)?;
            let c = canonicalize_best_effort(&priv_dir);
            if !effective_hidden.contains(&c) { effective_hidden.push(c); }
        }
    }
    Ok(effective_hidden)
}

/// Collects every `private/` directory that an Adapter process must never read.
pub(crate) fn collect_adapter_private_paths(canon_probe_dir: &Path, probes_dir: Option<&Path>) -> Vec<PathBuf> {
    use std::fs;
    let mut hidden_paths: Vec<PathBuf> = Vec::new();
    let own_priv = canon_probe_dir.join("private");
    let _ = fs::create_dir_all(&own_priv);
    if own_priv.is_dir() { hidden_paths.push(canonicalize_best_effort(&own_priv)); }
    if let Some(pdir) = probes_dir && pdir.is_dir() && let Ok(rd) = fs::read_dir(pdir) {
        for ent in rd.flatten() {
            let sub = ent.path();
            if !sub.is_dir() { continue; }
            let priv_d = sub.join("private");
            if priv_d.is_dir() {
                let c = canonicalize_best_effort(&priv_d);
                if !hidden_paths.contains(&c) { hidden_paths.push(c); }
            }
        }
    }
    hidden_paths
}

/// On Linux root containers running `--no-sandbox` (where Docker seccomp/LinuxKit blocks both
/// `unshare(CLONE_NEWUSER)` and Landlock), seals `private/` directories to an unallocated UID
/// (`65533:65533`) with mode `0000`. Parent Mochi, Specifier, and Exploiter keep `CAP_DAC_OVERRIDE`
/// and access them seamlessly, while Executor and Adapter child processes drop the DAC/chown/setuid
/// capability subset in `pre_exec` and receive hard kernel `EACCES`/`EPERM` on any access attempt.
#[cfg(target_os = "linux")]
pub(crate) fn seal_hidden_paths_for_root_uncaged(paths: &[PathBuf]) -> Result<bool> {
    use std::{ffi::CString, fs, os::unix::{ffi::OsStrExt, fs::MetadataExt}};
    const SEALED_PRIVATE_UID: libc::uid_t = 65533;
    const SEALED_PRIVATE_GID: libc::gid_t = 65533;
    // SAFETY: `geteuid()` is a trivial, thread-safe POSIX syscall with no preconditions.
    if unsafe { libc::geteuid() } != 0 || paths.is_empty() {
        return Ok(false);
    }
    for path in paths {
        if !path.exists() && path.extension().is_none() {
            let _auth = crate::shell::begin_authorized_write(path);
            fs::create_dir_all(path)?;
        }
        let Ok(meta) = fs::symlink_metadata(path) else { continue; };
        if meta.file_type().is_symlink() {
            return Err(anyhow!("refusing to seal symlink hidden path {}", path.display()));
        }
        if meta.uid() == SEALED_PRIVATE_UID && meta.gid() == SEALED_PRIVATE_GID && (meta.mode() & 0o7777) == 0 {
            continue;
        }
        let canon = canonicalize_best_effort(path);
        let c_path = CString::new(canon.as_os_str().as_bytes())
            .map_err(|_| anyhow!("hidden path contains NUL byte: {}", canon.display()))?;
        let _auth = crate::shell::begin_authorized_write(&canon);
        // SAFETY: `c_path` is a valid NUL-terminated path; `lchown` never follows symlinks.
        if unsafe { libc::lchown(c_path.as_ptr(), SEALED_PRIVATE_UID, SEALED_PRIVATE_GID) } != 0 {
            return Err(anyhow!("lchown failed while sealing private path {}: {}", canon.display(), std::io::Error::last_os_error()));
        }
        // SAFETY: `c_path` is a non-symlink regular file/directory verified above.
        if unsafe { libc::chmod(c_path.as_ptr(), 0o000) } != 0 {
            return Err(anyhow!("chmod 0000 failed while sealing private path {}: {}", canon.display(), std::io::Error::last_os_error()));
        }
    }
    Ok(true)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn seal_hidden_paths_for_root_uncaged(_paths: &[PathBuf]) -> Result<bool> {
    Ok(false)
}

#[cfg(target_os = "linux")]
fn drop_root_private_bypass_caps() -> std::io::Result<()> {
    #[repr(C)]
    struct CapUserHeader { version: u32, pid: i32 }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CapUserData { effective: u32, permitted: u32, inheritable: u32 }

    const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;
    const PR_CAPBSET_DROP: libc::c_int = 24;
    const PR_CAP_AMBIENT: libc::c_int = 47;
    const PR_CAP_AMBIENT_CLEAR_ALL: libc::c_ulong = 4;
    // CAP_CHOWN(0), CAP_DAC_OVERRIDE(1), CAP_DAC_READ_SEARCH(2), CAP_FOWNER(3), CAP_SETGID(6), CAP_SETUID(7)
    const DROP_CAPS: [libc::c_ulong; 6] = [0, 1, 2, 3, 6, 7];
    const DROP_MASK: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7);

    // SAFETY: Async-signal-safe raw Linux syscalls only (no heap allocation, locks, or stdio).
    unsafe {
        let _ = libc::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0);
        for &cap in &DROP_CAPS {
            if libc::prctl(PR_CAPBSET_DROP, cap, 0, 0, 0) != 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::EINVAL) {
                    return Err(err);
                }
            }
        }
        let mut hdr = CapUserHeader { version: LINUX_CAPABILITY_VERSION_3, pid: 0 };
        let mut data = [CapUserData::default(); 2];
        if libc::syscall(libc::SYS_capget, &mut hdr as *mut CapUserHeader, data.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        data[0].effective &= !DROP_MASK;
        data[0].permitted &= !DROP_MASK;
        data[0].inheritable &= !DROP_MASK;
        if libc::syscall(libc::SYS_capset, &hdr as *const CapUserHeader, data.as_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn apply_uncaged_cap_drop(cmd: &mut Command) {
    // SAFETY: `drop_root_private_bypass_caps` performs only async-signal-safe raw syscalls.
    unsafe { cmd.pre_exec(drop_root_private_bypass_caps); }
}

#[cfg(not(target_os = "linux"))]
fn apply_uncaged_cap_drop(_cmd: &mut Command) {}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy_with_net(policy: &SandboxPolicy, extra_once: &[PathBuf], allow_network_once: bool) -> Result<procage::policy::Policy> {
    use procage::policy::{Access, EnvPolicy, FsRule, FsTarget, Network, Port, Ports, presets};
    use std::{collections::BTreeSet, fs};
    fn push_fs(rules: &mut Vec<FsRule>, tgt: FsTarget, accs: impl IntoIterator<Item = Access>) { for acc in accs { rules.push(FsRule::new(acc, tgt.clone())); } }
    for d in [&policy.project_root, &policy.project_scratchpad, &policy.conv_scratchpad, &policy.conv_assets] { let _ = fs::create_dir_all(d); }
    let root_ap = abs_path(&policy.project_root)?;
    let mut p = if policy.workspace_readonly { presets::agent_readonly::v3(&root_ap) } else { presets::build::v3(&root_ap) };
    if policy.is_network_allowed() || allow_network_once { p.net = Network::Ip; }
    else if let Some((_, port, _)) = &policy.bridge && let Ok(bp) = Port::new(*port) { p.net = Network::Loopback(Ports::List(BTreeSet::from([bp]))); }
    let mut explicit_rw = vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), policy.conv_assets.clone()];
    if policy.extensions_writable { for d in [&policy.extensions_dir, &policy.ephemeral_extensions_dir].into_iter().flatten() { let _ = fs::create_dir_all(d); explicit_rw.push(d.clone()); } }
    if let Ok(g) = policy.extra_allowed.read() { explicit_rw.extend(g.iter().cloned()); }
    explicit_rw.extend(extra_once.iter().cloned());
    let mut rw_roots = explicit_rw.clone();
    rw_roots.extend([PathBuf::from("/tmp"), PathBuf::from("/private/tmp")]);
    // Security invariant: NEVER widen a nonexistent path to its parent directory.
    for root in rw_roots {
        let c = canonicalize_best_effort(&root);
        if let Ok(ap) = abs_path(&c) { push_fs(&mut p.fs, if c.is_dir() { FsTarget::Subpath(ap) } else { FsTarget::Literal(ap) }, [Access::Read, Access::Write, Access::Exec]); }
    }
    for d in standard_toolchain_ro_dirs().into_iter().filter(|d| d.is_dir()) { if let Ok(ap) = abs_path(&canonicalize_best_effort(&d)) { push_fs(&mut p.fs, FsTarget::Subpath(ap), [Access::Read, Access::Exec]); } }
    for ro in [&policy.tool_outputs_dir, &policy.attachments_dir] {
        if ro.exists() && let Ok(ap) = abs_path(&canonicalize_best_effort(ro)) { p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap))); }
    }
    for ro in &policy.readonly_paths {
        if !ro.exists() && ro.extension().is_none() { let _ = fs::create_dir_all(ro); }
        if ro.exists() {
            let ap = abs_path(&canonicalize_best_effort(ro))?;
            push_fs(&mut p.fs, if ro.is_file() { FsTarget::Literal(ap) } else { FsTarget::Subpath(ap) }, [Access::Read, Access::Protect]);
        }
    }
    let mut writable_carveouts: Vec<PathBuf> = explicit_rw.iter().map(|r| canonicalize_best_effort(r)).collect();
    if !policy.workspace_readonly {
        writable_carveouts.push(canonicalize_best_effort(&policy.project_root));
    }
    writable_carveouts.sort();
    writable_carveouts.dedup();
    if policy.workspace_readonly {
        push_protect_excluding(&mut p.fs, &policy.project_root, &writable_carveouts)?;
    }
    if let Some(orig) = &policy.protected_repo_root {
        let (canon_orig, canon_ws) = (canonicalize_best_effort(orig), canonicalize_best_effort(&policy.project_root));
        if canon_orig != canon_ws {
            push_protect_excluding(&mut p.fs, &canon_orig, &writable_carveouts)?;
        }
    }
    for pdir in &policy.protected_probe_dirs {
        push_protect_excluding(&mut p.fs, pdir, &writable_carveouts)?;
    }
    if let Some(pdir) = &policy.probes_public_only_dir {
        fs::create_dir_all(pdir)?;
        let ap = abs_path(&canonicalize_best_effort(pdir))?;
        push_fs(&mut p.fs, FsTarget::Subpath(ap), [Access::Read, Access::Protect]);
    }
    let effective_hidden = collect_effective_hidden_paths(policy)?;
    for hidden in &effective_hidden {
        if !hidden.exists() && hidden.extension().is_none() { fs::create_dir_all(hidden)?; }
        if !hidden.exists() {
            return Err(anyhow!("hidden sandbox path does not exist and cannot be protected: {}", hidden.display()));
        }
        let ap = abs_path(&canonicalize_best_effort(hidden))?;
        p.fs.push(FsRule::new(Access::Hide, if hidden.is_file() { FsTarget::Literal(ap) } else { FsTarget::Subpath(ap) }));
    }
    if let EnvPolicy::Allowlist(vars) = &mut p.env {
        for k in ["HOME", "RUSTUP_HOME", "CARGO_HOME", "DEVELOPER_DIR", "SDKROOT", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "PYTHONDONTWRITEBYTECODE", "MOCHI_PROJECT_DIR", "MOCHI_PROJECT_SCRATCHPAD", "MOCHI_CONV_DIR", "MOCHI_CONV_SCRATCHPAD", "MOCHI_CONV_ASSETS", "MOCHI_EXTENSIONS_DIR", "MOCHI_EPHEMERAL_EXTENSIONS_DIR", crate::agent_bridge::BRIDGE_ADDR_ENV, crate::agent_bridge::BRIDGE_TOKEN_ENV] { if !vars.iter().any(|v| v == k) { vars.push(k.into()); } }
    }
    Ok(p)
}

fn configure_bash_cmd(cmd: &mut Command, workspace: &Path, command: &str, policy: &SandboxPolicy) {
    cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").env("MOCHI_PROJECT_DIR", &policy.project_root)
        .env("MOCHI_PROJECT_SCRATCHPAD", &policy.project_scratchpad).env("MOCHI_CONV_DIR", &policy.conv_dir)
        .env("MOCHI_CONV_SCRATCHPAD", &policy.conv_scratchpad).env("MOCHI_CONV_ASSETS", &policy.conv_assets);
    if policy.workspace_readonly { cmd.env("PYTHONDONTWRITEBYTECODE", "1"); }
    if let Some(d) = &policy.extensions_dir { cmd.env("MOCHI_EXTENSIONS_DIR", d); }
    if let Some(d) = &policy.ephemeral_extensions_dir { cmd.env("MOCHI_EPHEMERAL_EXTENSIONS_DIR", d); }
    if let Some(dir) = mochi_bin_dir() {
        let (mut prefix, cur) = (std::ffi::OsString::from(dir.as_os_str()), std::env::var_os("PATH").unwrap_or_default());
        if !cur.is_empty() { prefix.push(":"); prefix.push(cur); }
        cmd.env("PATH", prefix);
    }
    if let Some((addr, _, token)) = &policy.bridge { cmd.env(crate::agent_bridge::BRIDGE_ADDR_ENV, addr).env(crate::agent_bridge::BRIDGE_TOKEN_ENV, token); }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn classify_violation_entry(
    operation: &str,
    target: Option<&str>,
    is_path_ok: &impl Fn(&Path) -> bool,
    denied_paths: &mut Vec<PathBuf>,
    denied_net: &mut bool,
) {
    let (op, tgt) = (operation.to_ascii_lowercase(), target.unwrap_or(""));
    if op.contains("network") || op.contains("connect") {
        if !is_benign_os_metadata(tgt) { *denied_net = true; }
    } else if let Some(t) = target && Path::new(t).is_absolute() && !is_benign_os_metadata(t) {
        let tp = canonicalize_best_effort(Path::new(t));
        if !is_path_ok(&tp) && !denied_paths.contains(&tp) { denied_paths.push(tp); }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn collect_violations<'a>(
    violations: impl IntoIterator<Item = &'a procage::Violation>,
    is_path_ok: impl Fn(&Path) -> bool,
    note_fn: impl Fn(&procage::Violation) -> Option<String>,
) -> (Vec<PathBuf>, bool, Vec<String>) {
    let (mut denied_paths, mut denied_net, mut notes) = (Vec::new(), false, Vec::new());
    for v in violations {
        classify_violation_entry(&v.operation, v.target.as_deref(), &is_path_ok, &mut denied_paths, &mut denied_net);
        if let Some(n) = note_fn(v) { notes.push(n); }
    }
    (denied_paths, denied_net, notes)
}

#[cfg(unix)]
struct PgidGuard(Option<libc::pid_t>);

#[cfg(unix)]
impl PgidGuard {
    fn new(pid: Option<u32>) -> Self {
        Self(pid.and_then(|p| libc::pid_t::try_from(p).ok()).filter(|&p| p > 1))
    }

    fn kill_now(&mut self) {
        if let Some(pgid) = self.0.take() {
            // SAFETY: `pgid > 1` is the process group led by the child spawned via `ProcessGroup::leader()`.
            // Passing `-pgid` signals only that process group (never PID 0 / -1 / init).
            unsafe {
                let _ = libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
}

#[cfg(unix)]
impl Drop for PgidGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

async fn spawn_uncaged(
    prog: impl AsRef<std::ffi::OsStr>,
    configure: impl FnOnce(&mut Command),
    stdin_bytes: Option<&[u8]>,
    timeout_ms: u64,
    label: &str,
) -> Result<CagedRunOutput> {
    use process_wrap::tokio::{CommandWrap, KillOnDrop};
    #[cfg(unix)]
    use process_wrap::tokio::ProcessGroup;
    let mut wrap = CommandWrap::with_new(prog, configure);
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);
    let mut child = wrap.spawn().map_err(|e| anyhow!("spawn {label}: {e}"))?;
    #[cfg(unix)]
    let mut pgid_guard = PgidGuard::new(child.id());
    let stdin_job = stdin_bytes.and_then(|b| child.stdin().take().map(|si| (si, b)));
    let (out_rx, err_rx) = (child.stdout().take().expect("piped"), child.stderr().take().expect("piped"));
    let Some(res) = await_pipes(stdin_job, out_rx, err_rx, child.wait(), timeout_ms).await else {
        #[cfg(unix)]
        pgid_guard.kill_now();
        let _ = Box::into_pin(child.kill()).await;
        return Ok(timeout_output(timeout_ms));
    };
    let (out, err, st) = res?;
    #[cfg(unix)]
    pgid_guard.kill_now();
    Ok(make_output(st.code(), false, out, err, (Vec::new(), false, Vec::new())))
}

#[cfg(any(test, feature = "test-support"))]
pub async fn run_caged_command(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<CagedRunOutput> {
    run_caged_command_with_net(workspace, command, timeout_ms, policy, extra_once, false).await
}

pub async fn run_caged_command_with_net(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf], allow_network_once: bool) -> Result<CagedRunOutput> {
    if !policy.enabled {
        let hidden = collect_effective_hidden_paths(policy)?;
        let drop_caps = seal_hidden_paths_for_root_uncaged(&hidden)?;
        return spawn_uncaged("bash", |cmd| {
            configure_bash_cmd(cmd, workspace, command, policy);
            if drop_caps { apply_uncaged_cap_drop(cmd); }
        }, None, timeout_ms, "bash").await;
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        if detect_sandbox_backend() != SandboxBackend::Procage { return Err(anyhow!("OS kernel sandbox (procage) is unavailable in this environment (already sandboxed or unsupported). Pass `--no-sandbox` explicitly if you want to run commands uncaged.")); }
        use procage::{native::{Cage, CageOptions, Grants}, policy::Relax};
        let mut cmd = Command::new("bash"); configure_bash_cmd(&mut cmd, workspace, command, policy);
        let procage_pol = build_procage_policy_with_net(policy, extra_once, allow_network_once)?;
        let mut opts = CageOptions::default(); opts.violations = true; opts.lower = opts.lower.accept_spawn_snapshot();
        let has_hidden = !policy.hidden_paths.is_empty() || procage_pol.fs.iter().any(|r| r.access == procage::policy::Access::Hide);
        let has_protect = !policy.readonly_paths.is_empty()
            || policy.probes_public_only_dir.is_some()
            || policy.workspace_readonly
            || policy.protected_repo_root.is_some()
            || !policy.protected_probe_dirs.is_empty()
            || procage_pol.fs.iter().any(|r| r.access == procage::policy::Access::Protect);
        let relax = Relax::new().signals_same_user();
        let relax = if !has_hidden { relax.leave_out_hide() } else { relax };
        let relax = if !has_protect { relax.leave_out_protect() } else { relax };
        let (cage, _) = Cage::fit(&procage_pol, &opts, &relax).map_err(|e| anyhow!("OS kernel sandbox refused to initialize ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let mut child = cage.spawn_async(&mut cmd, &Grants::new()).map_err(|e| anyhow!("OS kernel sandbox failed to spawn command ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let (out_rx, err_rx) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let Some(res) = await_pipes::<_, _, tokio::process::ChildStdin, _, _>(None, out_rx, err_rx, child.wait(), timeout_ms).await else { let _ = child.kill_all().await; return Ok(timeout_output(timeout_ms)); };
        let (out, err, status) = res?;
        let viols = collect_violations(child.violations().iter(), |tp| policy.is_path_allowed(tp, extra_once), |v| procage::suggest(&procage_pol, v).map(|s| format!("{}: {s}", v.operation)));
        let _ = child.kill_all().await;
        Ok(make_output(status.code(), false, out, err, viols))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { Err(anyhow!("OS kernel sandboxing is not supported on this platform; pass `--no-sandbox` explicitly to run uncaged.")) }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn is_benign_os_metadata(raw: &str) -> bool {
    raw.starts_with("/dev") || raw.starts_with("/Library/Preferences") || raw.ends_with("vfs.disk-space")
        || raw.contains("/Library/Preferences/.GlobalPreferences") || raw.contains("/Library/Preferences/ByHost/.GlobalPreferences")
        || raw == "/private/var/run/syslog" || raw == "/var/run/syslog"
}

/// Runs a compiled Rust Probe binary (`--describe` or `--check`) inside a zero-workspace,
/// zero-network `procage` cage (`presets::minimal::v3()`), failing closed when sandboxing is on.
pub async fn run_pure_probe_binary(binary: &Path, args: &[&str], stdin_bytes: Option<&[u8]>, timeout_ms: u64, sandbox_enabled: bool) -> Result<CagedRunOutput> {
    let isolated_cwd = tempfile::tempdir().map_err(|e| anyhow!("create isolated temp dir for pure probe: {e}"))?;
    let eff_timeout = timeout_ms.max(50);
    if !sandbox_enabled {
        let label = format!("pure probe `{}`", binary.display());
        return spawn_uncaged(binary, |cmd| {
            cmd.args(args).current_dir(isolated_cwd.path()).stdin(if stdin_bytes.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
            for (k, _) in std::env::vars_os() { if k.to_string_lossy().starts_with("MOCHI_") { cmd.env_remove(k); } }
        }, stdin_bytes, eff_timeout, &label).await;
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        if detect_sandbox_backend() != SandboxBackend::Procage {
            return Err(anyhow!("OS kernel sandbox (procage) is unavailable for pure probe execution. Pass `--no-sandbox` explicitly to run uncaged."));
        }
        use procage::{native::{Cage, CageOptions, Grants}, policy::{Access, EnvPolicy, FsRule, FsTarget, Network, Relax, presets}};
        let (canon_bin, canon_cwd) = (canonicalize_best_effort(binary), canonicalize_best_effort(isolated_cwd.path()));
        let (bin_ap, cwd_ap) = (abs_path(&canon_bin)?, abs_path(&canon_cwd)?);
        let mut p = presets::minimal::v3();
        p.net = Network::None;
        p.fs.extend([
            FsRule::new(Access::Read, FsTarget::Literal(bin_ap.clone())), FsRule::new(Access::Exec, FsTarget::Literal(bin_ap)),
            FsRule::new(Access::Read, FsTarget::Subpath(cwd_ap.clone())), FsRule::new(Access::Write, FsTarget::Subpath(cwd_ap)),
        ]);
        p.env = EnvPolicy::Allowlist(vec!["LANG".into(), "LC_ALL".into()]);
        let mut cmd = Command::new(&canon_bin);
        cmd.args(args).current_dir(&canon_cwd).stdin(if stdin_bytes.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut opts = CageOptions::default(); opts.violations = true; opts.lower = opts.lower.accept_spawn_snapshot();
        let (cage, _) = Cage::fit(&p, &opts, &Relax::new().signals_same_user()).map_err(|e| anyhow!("pure probe sandbox refused to initialize ({e})"))?;
        let mut child = cage.spawn_async(&mut cmd, &Grants::new()).map_err(|e| anyhow!("pure probe sandbox failed to spawn `{}` ({e})", binary.display()))?;
        let stdin_job = stdin_bytes.and_then(|b| child.stdin.take().map(|si| (si, b)));
        let (out_rx, err_rx) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let Some(res) = await_pipes(stdin_job, out_rx, err_rx, child.wait(), eff_timeout).await else { let _ = child.kill_all().await; return Ok(timeout_output(eff_timeout)); };
        let (out, err, status) = res?;
        let viols = collect_violations(child.violations().iter(), |tp| tp.starts_with(&canon_cwd) || tp == canon_bin, |v| Some(format!("{} {}", v.operation, v.target.as_deref().unwrap_or(""))));
        let _ = child.kill_all().await;
        Ok(make_output(status.code(), false, out, err, viols))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { Err(anyhow!("OS kernel sandboxing is not supported on this platform; pass `--no-sandbox` explicitly to run uncaged.")) }
}

/// Blocking wrapper over `run_pure_probe_binary` for sync Probe loading (`--describe`).
pub fn run_pure_probe_binary_sync(binary: &Path, args: &[&str], stdin_bytes: Option<&[u8]>, timeout_ms: u64, sandbox_enabled: bool) -> Result<CagedRunOutput> {
    let run_once = || tokio::runtime::Builder::new_current_thread().enable_all().build()?.block_on(run_pure_probe_binary(binary, args, stdin_bytes, timeout_ms, sandbox_enabled));
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| s.spawn(run_once).join().map_err(|_| anyhow!("pure probe sync runner thread panicked"))?)
    } else { run_once() }
}

/// Uncaged streaming Adapter child with an explicit Unix process-group kill guard.
pub struct UncagedAdapterChild {
    #[cfg(unix)]
    pgid_guard: PgidGuard,
    child: Box<dyn process_wrap::tokio::ChildWrapper>,
}

/// Interactive streaming child handle for a Specifier-owned `probes/<slug>/adapter` process.
pub enum AdapterChild {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Caged(Box<procage::native::AsyncChild>),
    Uncaged(UncagedAdapterChild),
}

impl AdapterChild {
    pub fn take_stdin(&mut self) -> Option<tokio::process::ChildStdin> {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Caged(c) => c.stdin.take(),
            Self::Uncaged(u) => u.child.stdin().take(),
        }
    }
    pub fn take_stdout(&mut self) -> Option<tokio::process::ChildStdout> {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Caged(c) => c.stdout.take(),
            Self::Uncaged(u) => u.child.stdout().take(),
        }
    }
    pub fn take_stderr(&mut self) -> Option<tokio::process::ChildStderr> {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Caged(c) => c.stderr.take(),
            Self::Uncaged(u) => u.child.stderr().take(),
        }
    }
    pub async fn wait_brief(&mut self, timeout: Duration) {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Caged(c) => { let _ = tokio::time::timeout(timeout, c.wait()).await; }
            Self::Uncaged(u) => { let _ = tokio::time::timeout(timeout, u.child.wait()).await; }
        }
    }
    pub async fn kill_all(&mut self) {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Caged(c) => { let _ = c.kill_all().await; }
            Self::Uncaged(u) => {
                #[cfg(unix)]
                u.pgid_guard.kill_now();
                let _ = Box::into_pin(u.child.kill()).await;
            }
        }
    }
}

/// Spawns a Specifier-owned `probes/<slug>/adapter` process. Always sets `cwd` and `MOCHI_WORKSPACE` to
/// `workspace`. When `sandbox_enabled` is true, cages the Adapter (and any untrusted Executor workspace code
/// it invokes) under `procage` with `workspace` RW+Exec, `Network::Ip`, `probe_dir` RO+Exec+Protect,
/// **`probes/*/private/` kernel-hidden (`Access::Hide`)**, original repo source entries hidden whenever
/// running in an isolated worktree/copy (`hidden_repo_root`), and API secrets + bridge tokens stripped from env.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn collect_hidden_repo_entries(
    dir: &Path, canon_ws: &Path, canon_probe_dir: &Path, skip_meta: bool,
    exec_only_links: &[PathBuf], depth: usize, out: &mut Vec<PathBuf>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if skip_meta && matches!(name.to_str(), Some(".git" | ".mochi")) { continue; }
        let c = canonicalize_best_effort(&ent.path());
        if canon_ws == c || canon_ws.starts_with(&c) || canon_probe_dir.starts_with(&c) { continue; }
        if exec_only_links.iter().any(|l| l == &c) { continue; }
        if depth < 16 && c.is_dir() && exec_only_links.iter().any(|l| l.starts_with(&c)) {
            collect_hidden_repo_entries(&c, canon_ws, canon_probe_dir, false, exec_only_links, depth + 1, out);
            continue;
        }
        if !out.contains(&c) { out.push(c); }
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn spawn_adapter_process(
    program: &str,
    args: &[String],
    workspace: &Path,
    probe_dir: &Path,
    probes_dir: Option<&Path>,
    hidden_repo_root: Option<&Path>,
    exec_only_links: &[PathBuf],
    sandbox_enabled: bool,
) -> Result<AdapterChild> {
    let strip_secrets = |cmd: &mut Command| {
        for (k, _) in std::env::vars_os() {
            if let Some(s) = k.to_str() && is_secret_or_bridge_env(s) { cmd.env_remove(k); }
        }
    };
    let _ = exec_only_links;
    let canon_ws = canonicalize_best_effort(workspace);
    let canon_probe_dir = canonicalize_best_effort(probe_dir);
    if !sandbox_enabled {
        let priv_paths = collect_adapter_private_paths(&canon_probe_dir, probes_dir);
        let drop_caps = seal_hidden_paths_for_root_uncaged(&priv_paths)?;
        use process_wrap::tokio::{CommandWrap, KillOnDrop};
        #[cfg(unix)]
        use process_wrap::tokio::ProcessGroup;
        let mut wrap = CommandWrap::with_new(program, |cmd| {
            cmd.args(args)
                .current_dir(&canon_ws)
                .env("MOCHI_WORKSPACE", &canon_ws)
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            strip_secrets(cmd);
            if drop_caps { apply_uncaged_cap_drop(cmd); }
        });
        #[cfg(unix)]
        wrap.wrap(ProcessGroup::leader());
        wrap.wrap(KillOnDrop);
        let child = wrap.spawn().map_err(|e| anyhow!("spawn adapter `{program}`: {e}"))?;
        #[cfg(unix)]
        let pgid_guard = PgidGuard::new(child.id());
        return Ok(AdapterChild::Uncaged(UncagedAdapterChild {
            #[cfg(unix)]
            pgid_guard,
            child,
        }));
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        if detect_sandbox_backend() != SandboxBackend::Procage {
            return Err(anyhow!("OS kernel sandbox (procage) is unavailable for adapter execution. Pass `--no-sandbox` explicitly to run uncaged."));
        }
        use procage::{native::{Cage, CageOptions, Grants}, policy::{Access, EnvPolicy, FsRule, FsTarget, Network, Relax, presets}};
        let root_ap = abs_path(&canon_ws)?;
        let mut p = presets::build::v3(&root_ap);
        p.net = Network::Ip;
        for tmp_dir in [PathBuf::from("/tmp"), PathBuf::from("/private/tmp")] {
            let c = canonicalize_best_effort(&tmp_dir);
            if let Ok(ap) = abs_path(&c) {
                for acc in [Access::Read, Access::Write, Access::Exec] {
                    p.fs.push(FsRule::new(acc, FsTarget::Subpath(ap.clone())));
                }
            }
        }
        for d in standard_toolchain_ro_dirs().into_iter().filter(|d| d.is_dir()) {
            if let Ok(ap) = abs_path(&canonicalize_best_effort(&d)) {
                p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap.clone())));
                p.fs.push(FsRule::new(Access::Exec, FsTarget::Subpath(ap)));
            }
        }
        if let Ok(ap) = abs_path(&canon_probe_dir) {
            for acc in [Access::Read, Access::Exec, Access::Protect] {
                p.fs.push(FsRule::new(acc, FsTarget::Subpath(ap.clone())));
            }
        }
        let mut hidden_paths = collect_adapter_private_paths(&canon_probe_dir, probes_dir);
        let canon_exec_links: Vec<PathBuf> = exec_only_links.iter().map(|p| canonicalize_best_effort(p)).collect();
        if let Some(repo) = hidden_repo_root {
            let canon_repo = canonicalize_best_effort(repo);
            if canon_repo != canon_ws && canon_repo.is_dir() {
                let git_dir = canon_repo.join(".git");
                if git_dir.is_dir() && let Ok(ap) = abs_path(&canonicalize_best_effort(&git_dir)) {
                    p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap)));
                }
                collect_hidden_repo_entries(&canon_repo, &canon_ws, &canon_probe_dir, true, &canon_exec_links, 0, &mut hidden_paths);
                for link in &canon_exec_links {
                    if link.starts_with(&canon_repo) && let Ok(ap) = abs_path(link) {
                        for acc in [Access::Read, Access::Exec, Access::Protect] {
                            p.fs.push(FsRule::new(acc, FsTarget::Literal(ap.clone())));
                        }
                    }
                }
            }
        }
        for hd in &hidden_paths {
            let ap = abs_path(hd)?;
            p.fs.push(FsRule::new(Access::Hide, if hd.is_file() { FsTarget::Literal(ap) } else { FsTarget::Subpath(ap) }));
        }
        let mut allow_env: Vec<String> = std::env::vars()
            .map(|(k, _)| k)
            .filter(|k| !is_secret_or_bridge_env(k))
            .collect();
        allow_env.extend(["MOCHI_WORKSPACE", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "PYTHONDONTWRITEBYTECODE"].into_iter().map(String::from));
        allow_env.sort();
        allow_env.dedup();
        p.env = EnvPolicy::Allowlist(allow_env);

        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(&canon_ws)
            .env("MOCHI_WORKSPACE", &canon_ws)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        strip_secrets(&mut cmd);
        let mut opts = CageOptions::default();
        opts.lower = opts.lower.accept_spawn_snapshot();
        let mut relax = Relax::new().signals_same_user();
        if hidden_paths.is_empty() { relax = relax.leave_out_hide(); }
        let (cage, _) = Cage::fit(&p, &opts, &relax).map_err(|e| anyhow!("adapter sandbox refused to initialize ({e})"))?;
        let child = cage.spawn_async(&mut cmd, &Grants::new()).map_err(|e| anyhow!("adapter sandbox failed to spawn `{program}` ({e})"))?;
        Ok(AdapterChild::Caged(Box::new(child)))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { Err(anyhow!("OS kernel sandboxing is not supported on this platform; pass `--no-sandbox` explicitly to run uncaged.")) }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn standard_toolchain_ro_dirs_includes_browser_and_playwright_puppeteer_paths() {
        let home = Path::new("/tmp/test-home");
        let dirs = standard_toolchain_ro_dirs_for_home(Some(home));
        for expected in [
            PathBuf::from("/Applications/Google Chrome.app"),
            PathBuf::from("/Applications/Chromium.app"),
            PathBuf::from("/opt/google/chrome"),
            PathBuf::from("/opt/chromium"),
            home.join("Library/Caches/ms-playwright"),
            home.join("Library/Caches/puppeteer"),
            home.join(".cache/ms-playwright"),
            home.join(".cache/puppeteer"),
        ] {
            assert!(dirs.contains(&expected), "missing expected RO+Exec browser dir: {}", expected.display());
        }
    }

    #[test]
    fn collect_violations_ignores_non_path_mach_services_for_denied_paths() {
        let (mut paths, mut net) = (Vec::new(), false);
        classify_violation_entry("mach-lookup", Some("com.apple.windowserver.active"), &|_| false, &mut paths, &mut net);
        classify_violation_entry("file-read-data", Some("/etc/shadow"), &|_| false, &mut paths, &mut net);
        assert!(!net);
        assert_eq!(paths, vec![canonicalize_best_effort(Path::new("/etc/shadow"))]);

        classify_violation_entry("network-outbound", Some("127.0.0.1:9222"), &|_| false, &mut paths, &mut net);
        assert!(net);
    }
}
