use crate::sandbox::{SandboxBackend, SandboxPolicy, canonicalize_best_effort};
use anyhow::{Result, anyhow};
use std::{path::{Path, PathBuf}, process::Stdio, sync::OnceLock, time::Duration};
use tokio::{io::{AsyncRead, AsyncReadExt}, process::Command};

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

async fn await_pipes<O: AsyncRead + Unpin, E: AsyncRead + Unpin, S, WE: Into<anyhow::Error>>(
    o: O, e: E, wait: impl std::future::Future<Output = std::result::Result<S, WE>>, timeout_ms: u64,
) -> Option<Result<(PipeBuf, PipeBuf, S)>> {
    tokio::time::timeout(Duration::from_millis(timeout_ms), async {
        let (out, err, st) = tokio::join!(read_capped(o, MAX_PIPE_CAPTURE_BYTES), read_capped(e, MAX_PIPE_CAPTURE_BYTES), wait);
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
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy(policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<procage::policy::Policy> { build_procage_policy_with_net(policy, extra_once, false) }

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy_with_net(policy: &SandboxPolicy, extra_once: &[PathBuf], allow_network_once: bool) -> Result<procage::policy::Policy> {
    use procage::policy::{Access, EnvPolicy, FsRule, FsTarget, Network, Port, Ports, presets};
    use std::{collections::BTreeSet, fs};
    fn push_fs(rules: &mut Vec<FsRule>, tgt: FsTarget, accs: impl IntoIterator<Item = Access>) { for acc in accs { rules.push(FsRule::new(acc, tgt.clone())); } }
    for d in [&policy.project_root, &policy.project_data_dir, &policy.project_scratchpad, &policy.conv_scratchpad, &policy.conv_assets] { let _ = fs::create_dir_all(d); }
    let root_ap = abs_path(&policy.project_root)?;
    let mut p = if policy.workspace_readonly { presets::agent_readonly::v3(&root_ap) } else { presets::build::v3(&root_ap) };
    if policy.is_network_allowed() || allow_network_once { p.net = Network::Ip; }
    else if let Some((_, port, _)) = &policy.bridge && let Ok(bp) = Port::new(*port) { p.net = Network::Loopback(Ports::List(BTreeSet::from([bp]))); }
    let mut rw_roots = if policy.scratchpad_only_writes { vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")] }
    else { vec![policy.project_data_dir.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")] };
    if policy.extensions_writable { for d in [&policy.extensions_dir, &policy.ephemeral_extensions_dir].into_iter().flatten() { let _ = fs::create_dir_all(d); rw_roots.push(d.clone()); } }
    if let Ok(g) = policy.extra_allowed.read() { rw_roots.extend(g.iter().cloned()); }
    rw_roots.extend(extra_once.iter().cloned());
    if policy.scratchpad_only_writes && let Ok(ap) = abs_path(&canonicalize_best_effort(&policy.project_data_dir)) { p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap))); }
    for wf in &policy.writable_files {
        if let Some(par) = wf.parent() { let _ = fs::create_dir_all(par); }
        if !wf.exists() { let _ = fs::OpenOptions::new().create(true).write(true).truncate(false).open(wf); }
        if let Ok(ap) = abs_path(&canonicalize_best_effort(wf)) { p.fs.push(FsRule::new(Access::Write, FsTarget::Literal(ap))); }
    }
    // Security invariant: NEVER widen a nonexistent path to its parent directory.
    for root in rw_roots {
        let c = canonicalize_best_effort(&root);
        if let Ok(ap) = abs_path(&c) { push_fs(&mut p.fs, if c.is_dir() { FsTarget::Subpath(ap) } else { FsTarget::Literal(ap) }, [Access::Read, Access::Write, Access::Exec]); }
    }
    let mut ro_dirs = vec![PathBuf::from("/Library/Developer/CommandLineTools"), PathBuf::from("/Applications/Xcode.app/Contents/Developer")];
    if let Ok(home) = std::env::var("HOME") { ro_dirs.extend([".rustup", ".cargo", ".local/bin", ".pyenv", ".nvm", ".volta", ".asdf", ".bun", ".deno", ".uv"].map(|s| Path::new(&home).join(s))); }
    if let Some(dir) = mochi_bin_dir() { ro_dirs.push(dir); }
    for d in ro_dirs.into_iter().filter(|d| d.exists()) { if let Ok(ap) = abs_path(&canonicalize_best_effort(&d)) { push_fs(&mut p.fs, FsTarget::Subpath(ap), [Access::Read, Access::Exec]); } }
    for ro in &policy.readonly_paths { if ro.exists() && let Ok(ap) = abs_path(&canonicalize_best_effort(ro)) { push_fs(&mut p.fs, if ro.is_file() { FsTarget::Literal(ap) } else { FsTarget::Subpath(ap) }, [Access::Read, Access::Protect]); } }
    if let EnvPolicy::Allowlist(vars) = &mut p.env {
        for k in ["HOME", "RUSTUP_HOME", "CARGO_HOME", "DEVELOPER_DIR", "SDKROOT", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "MOCHI_PROJECT_DIR", "MOCHI_PROJECT_SCRATCHPAD", "MOCHI_CONV_DIR", "MOCHI_CONV_SCRATCHPAD", "MOCHI_CONV_ASSETS", "MOCHI_EXTENSIONS_DIR", "MOCHI_EPHEMERAL_EXTENSIONS_DIR", crate::agent_bridge::BRIDGE_ADDR_ENV, crate::agent_bridge::BRIDGE_TOKEN_ENV] { if !vars.iter().any(|v| v == k) { vars.push(k.into()); } }
    }
    Ok(p)
}

fn configure_bash_cmd(cmd: &mut Command, workspace: &Path, command: &str, policy: &SandboxPolicy) {
    cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").env("MOCHI_PROJECT_DIR", &policy.project_root)
        .env("MOCHI_PROJECT_SCRATCHPAD", &policy.project_scratchpad).env("MOCHI_CONV_DIR", &policy.conv_dir)
        .env("MOCHI_CONV_SCRATCHPAD", &policy.conv_scratchpad).env("MOCHI_CONV_ASSETS", &policy.conv_assets);
    if let Some(d) = &policy.extensions_dir { cmd.env("MOCHI_EXTENSIONS_DIR", d); }
    if let Some(d) = &policy.ephemeral_extensions_dir { cmd.env("MOCHI_EPHEMERAL_EXTENSIONS_DIR", d); }
    if let Some(dir) = mochi_bin_dir() {
        let (mut prefix, cur) = (std::ffi::OsString::from(dir.as_os_str()), std::env::var_os("PATH").unwrap_or_default());
        if !cur.is_empty() { prefix.push(":"); prefix.push(cur); }
        cmd.env("PATH", prefix);
    }
    if let Some((addr, _, token)) = &policy.bridge { cmd.env(crate::agent_bridge::BRIDGE_ADDR_ENV, addr).env(crate::agent_bridge::BRIDGE_TOKEN_ENV, token); }
}

pub async fn run_caged_command(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<CagedRunOutput> {
    run_caged_command_with_net(workspace, command, timeout_ms, policy, extra_once, false).await
}

pub async fn run_caged_command_with_net(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf], allow_network_once: bool) -> Result<CagedRunOutput> {
    if !policy.enabled { return run_uncaged(workspace, command, timeout_ms, policy).await; }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        if detect_sandbox_backend() != SandboxBackend::Procage { return Err(anyhow!("OS kernel sandbox (procage) is unavailable in this environment (already sandboxed or unsupported). Pass `--no-sandbox` explicitly if you want to run commands uncaged.")); }
        use procage::{native::{Cage, CageOptions, Grants}, policy::Relax};
        let mut cmd = Command::new("bash"); configure_bash_cmd(&mut cmd, workspace, command, policy);
        let procage_pol = build_procage_policy_with_net(policy, extra_once, allow_network_once)?;
        let mut opts = CageOptions::default(); opts.violations = true; opts.lower = opts.lower.accept_spawn_snapshot();
        // Fail closed on Protect whenever explicit readonly_paths are requested.
        let relax = Relax::new().leave_out_hide().signals_same_user();
        let relax = if policy.readonly_paths.is_empty() { relax.leave_out_protect() } else { relax };
        let (cage, _) = Cage::fit(&procage_pol, &opts, &relax).map_err(|e| anyhow!("OS kernel sandbox refused to initialize ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let mut child = cage.spawn_async(&mut cmd, &Grants::new()).map_err(|e| anyhow!("OS kernel sandbox failed to spawn command ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let (out_rx, err_rx) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let Some(res) = await_pipes(out_rx, err_rx, child.wait(), timeout_ms).await else { let _ = child.kill_all().await; return Ok(timeout_output(timeout_ms)); };
        let (out, err, status) = res?;
        let (mut denied_paths, mut denied_net, mut notes) = (Vec::new(), false, Vec::new());
        for v in child.violations().iter() {
            let op = v.operation.to_ascii_lowercase();
            if op.contains("network") || op.contains("connect") { denied_net = true; }
            else if let Some(t) = &v.target {
                let tp = canonicalize_best_effort(Path::new(t));
                if !policy.is_path_allowed(&tp, extra_once) && !is_benign_os_metadata(t) && !denied_paths.contains(&tp) { denied_paths.push(tp); }
            }
            if let Some(sug) = procage::suggest(&procage_pol, v) { notes.push(format!("{}: {sug}", v.operation)); }
        }
        let _ = child.kill_all().await;
        Ok(make_output(status.code(), false, out, err, (denied_paths, denied_net, notes)))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { Err(anyhow!("OS kernel sandboxing is not supported on this platform; pass `--no-sandbox` explicitly to run uncaged.")) }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn is_benign_os_metadata(raw: &str) -> bool {
    raw.starts_with("/dev") || raw.starts_with("/Library/Preferences") || raw.ends_with("vfs.disk-space")
        || raw.contains("/Library/Preferences/.GlobalPreferences") || raw.contains("/Library/Preferences/ByHost/.GlobalPreferences")
}

async fn run_uncaged(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy) -> Result<CagedRunOutput> {
    use process_wrap::tokio::{CommandWrap, KillOnDrop};
    #[cfg(unix)]
    use process_wrap::tokio::ProcessGroup;
    let mut wrap = CommandWrap::with_new("bash", |cmd| configure_bash_cmd(cmd, workspace, command, policy));
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);
    let mut child = wrap.spawn()?;
    let (out_rx, err_rx) = (child.stdout().take().expect("piped"), child.stderr().take().expect("piped"));
    let Some(res) = await_pipes(out_rx, err_rx, child.wait(), timeout_ms).await else { let _ = Box::into_pin(child.kill()).await; return Ok(timeout_output(timeout_ms)); };
    let (out, err, st) = res?; Ok(make_output(st.code(), false, out, err, (Vec::new(), false, Vec::new())))
}
