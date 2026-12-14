use crate::sandbox::{SandboxBackend, SandboxPolicy, canonicalize_best_effort};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

const MAX_STREAM_HEAD: usize = 8 * 1024;
const MAX_STREAM_TAIL: usize = 16 * 1024;

#[derive(Debug, Clone)]
pub struct CagedRunOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout_bytes: Vec<u8>,
    pub stderr_bytes: Vec<u8>,
    pub denied_paths: Vec<PathBuf>,
    pub denied_network: bool,
    pub violation_notes: Vec<String>,
}

pub fn detect_sandbox_backend() -> SandboxBackend {
    static BACKEND: OnceLock<SandboxBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            if !procage::native::is_sandboxed().unwrap_or(false) { SandboxBackend::Procage } else { SandboxBackend::PolicyOnly }
        }
        #[cfg(target_os = "linux")]
        { SandboxBackend::Procage }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        { SandboxBackend::PolicyOnly }
    })
}

/// Streams an async pipe keeping at most `head + tail` bytes in memory (prevents OOM on noisy commands).
async fn read_bounded_stream<R: AsyncRead + Unpin>(mut reader: R, head_cap: usize, tail_cap: usize) -> Result<Vec<u8>> {
    let mut head = Vec::with_capacity(head_cap.min(4096));
    let mut tail: VecDeque<u8> = VecDeque::new();
    let mut dropped = 0usize;
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 { break; }
        let mut slice = &buf[..n];
        if head.len() < head_cap {
            let take = (head_cap - head.len()).min(slice.len());
            head.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
        }
        if !slice.is_empty() && tail_cap > 0 {
            if slice.len() >= tail_cap {
                dropped += tail.len() + (slice.len() - tail_cap);
                tail.clear();
                tail.extend(&slice[slice.len() - tail_cap..]);
            } else {
                let overflow = (tail.len() + slice.len()).saturating_sub(tail_cap);
                if overflow > 0 {
                    tail.drain(..overflow);
                    dropped += overflow;
                }
                tail.extend(slice);
            }
        } else {
            dropped += slice.len();
        }
    }
    if dropped > 0 {
        let marker = format!("\n... [stream truncated {dropped} bytes] ...\n");
        head.extend_from_slice(marker.as_bytes());
    }
    head.extend(tail);
    Ok(head)
}

fn mochi_bin_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bin_name = if cfg!(windows) { "mochi.exe" } else { "mochi" };
    for anc in exe.ancestors().skip(1).take(6) {
        if anc.join(bin_name).is_file() {
            return Some(anc.to_path_buf());
        }
    }
    exe.parent().map(Path::to_path_buf)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn abs_path(p: &Path) -> Result<procage::policy::AbsPath> {
    procage::policy::AbsPath::new(p.as_os_str().as_encoded_bytes()).map_err(|e| anyhow!("abs path {}: {e}", p.display()))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy(policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<procage::policy::Policy> {
    build_procage_policy_with_net(policy, extra_once, false)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy_with_net(
    policy: &SandboxPolicy,
    extra_once: &[PathBuf],
    allow_network_once: bool,
) -> Result<procage::policy::Policy> {
    use procage::policy::{Access, EnvPolicy, FsRule, FsTarget, Network, Port, Ports, presets};
    use std::collections::BTreeSet;
    for d in [&policy.project_root, &policy.project_data_dir, &policy.project_scratchpad, &policy.conv_scratchpad, &policy.conv_assets] {
        let _ = fs::create_dir_all(d);
    }
    let mut p = if policy.workspace_readonly {
        presets::agent_readonly::v3(&abs_path(&policy.project_root)?)
    } else {
        presets::build::v3(&abs_path(&policy.project_root)?)
    };
    if !policy.workspace_readonly && (policy.is_network_allowed() || allow_network_once) {
        p.net = Network::Ip;
    } else if let Some((_, port, _)) = &policy.bridge
        && let Ok(bp) = Port::new(*port)
    {
        p.net = Network::Loopback(Ports::List(BTreeSet::from([bp])));
    }
    let mut rw_roots = if policy.scratchpad_only_writes {
        vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")]
    } else {
        vec![policy.project_data_dir.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")]
    };
    if policy.extensions_writable {
        if let Some(ext_dir) = &policy.extensions_dir {
            let _ = fs::create_dir_all(ext_dir);
            rw_roots.push(ext_dir.clone());
        }
        if let Some(eph_dir) = &policy.ephemeral_extensions_dir {
            let _ = fs::create_dir_all(eph_dir);
            rw_roots.push(eph_dir.clone());
        }
    }
    if let Ok(guard) = policy.extra_allowed.read() { rw_roots.extend(guard.iter().cloned()); }
    rw_roots.extend(extra_once.iter().cloned());
    if policy.scratchpad_only_writes
        && let Ok(ap) = abs_path(&canonicalize_best_effort(&policy.project_data_dir))
    {
        p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap)));
    }
    for wf in &policy.writable_files {
        if let Some(par) = wf.parent() { let _ = fs::create_dir_all(par); }
        if !wf.exists() { let _ = fs::OpenOptions::new().create(true).write(true).truncate(false).open(wf); }
        if let Ok(ap) = abs_path(&canonicalize_best_effort(wf)) {
            p.fs.push(FsRule::new(Access::Write, FsTarget::Literal(ap)));
        }
    }
    // Security invariant: NEVER widen a nonexistent path to its parent directory (prevents $HOME escalation).
    for root in rw_roots {
        let c = canonicalize_best_effort(&root);
        let target_rule = if c.is_file() {
            abs_path(&c).ok().map(FsTarget::Literal)
        } else if c.is_dir() {
            abs_path(&c).ok().map(FsTarget::Subpath)
        } else {
            // Nonexistent path: allow only the exact literal path (never parent Subpath).
            abs_path(&c).ok().map(FsTarget::Literal)
        };
        if let Some(tgt) = target_rule {
            p.fs.push(FsRule::new(Access::Read, tgt.clone()));
            p.fs.push(FsRule::new(Access::Write, tgt.clone()));
            p.fs.push(FsRule::new(Access::Exec, tgt));
        }
    }
    let mut ro_dirs = vec![PathBuf::from("/Library/Developer/CommandLineTools"), PathBuf::from("/Applications/Xcode.app/Contents/Developer")];
    if let Ok(home) = std::env::var("HOME") {
        for sub in [".rustup", ".cargo", ".local/bin", ".pyenv", ".nvm", ".volta", ".asdf", ".bun", ".deno", ".uv"] {
            ro_dirs.push(Path::new(&home).join(sub));
        }
    }
    if let Some(dir) = mochi_bin_dir() {
        ro_dirs.push(dir);
    }
    for d in ro_dirs.into_iter().filter(|d| d.exists()) {
        if let Ok(ap) = abs_path(&canonicalize_best_effort(&d)) {
            p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap.clone())));
            p.fs.push(FsRule::new(Access::Exec, FsTarget::Subpath(ap)));
        }
    }
    for ro in &policy.readonly_paths {
        if ro.exists() && let Ok(ap) = abs_path(&canonicalize_best_effort(ro)) {
            let tgt = if ro.is_file() {
                FsTarget::Literal(ap)
            } else {
                FsTarget::Subpath(ap)
            };
            p.fs.push(FsRule::new(Access::Read, tgt.clone()));
            p.fs.push(FsRule::new(Access::Protect, tgt));
        }
    }
    if let EnvPolicy::Allowlist(vars) = &mut p.env {
        for k in ["HOME", "RUSTUP_HOME", "CARGO_HOME", "DEVELOPER_DIR", "SDKROOT", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "MOCHI_PROJECT_DIR", "MOCHI_PROJECT_SCRATCHPAD", "MOCHI_CONV_DIR", "MOCHI_CONV_SCRATCHPAD", "MOCHI_CONV_ASSETS", "MOCHI_EXTENSIONS_DIR", "MOCHI_EPHEMERAL_EXTENSIONS_DIR", crate::agent_bridge::BRIDGE_ADDR_ENV, crate::agent_bridge::BRIDGE_TOKEN_ENV] {
            if !vars.iter().any(|v| v == k) { vars.push(k.into()); }
        }
    }
    Ok(p)
}

fn apply_sandbox_env(cmd: &mut Command, policy: &SandboxPolicy) {
    cmd.env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("MOCHI_PROJECT_DIR", &policy.project_root)
        .env("MOCHI_PROJECT_SCRATCHPAD", &policy.project_scratchpad)
        .env("MOCHI_CONV_DIR", &policy.conv_dir)
        .env("MOCHI_CONV_SCRATCHPAD", &policy.conv_scratchpad)
        .env("MOCHI_CONV_ASSETS", &policy.conv_assets);
    if let Some(ext_dir) = &policy.extensions_dir {
        cmd.env("MOCHI_EXTENSIONS_DIR", ext_dir);
    }
    if let Some(eph_dir) = &policy.ephemeral_extensions_dir {
        cmd.env("MOCHI_EPHEMERAL_EXTENSIONS_DIR", eph_dir);
    }
    if let Some(dir) = mochi_bin_dir() {
        let mut prefix = std::ffi::OsString::from(dir.as_os_str());
        let cur_path = std::env::var_os("PATH").unwrap_or_default();
        if !cur_path.is_empty() {
            prefix.push(":");
            prefix.push(cur_path);
        }
        cmd.env("PATH", prefix);
    }
    if let Some((addr, _, token)) = &policy.bridge {
        cmd.env(crate::agent_bridge::BRIDGE_ADDR_ENV, addr)
            .env(crate::agent_bridge::BRIDGE_TOKEN_ENV, token);
    }
}

pub async fn run_caged_command(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<CagedRunOutput> {
    run_caged_command_with_net(workspace, command, timeout_ms, policy, extra_once, false).await
}

pub async fn run_caged_command_with_net(
    workspace: &Path,
    command: &str,
    timeout_ms: u64,
    policy: &SandboxPolicy,
    extra_once: &[PathBuf],
    allow_network_once: bool,
) -> Result<CagedRunOutput> {
    if !policy.enabled {
        return run_uncaged(workspace, command, timeout_ms, policy).await;
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        if detect_sandbox_backend() != SandboxBackend::Procage {
            return Err(anyhow!(
                "OS kernel sandbox (procage) is unavailable in this environment (already sandboxed or unsupported). Pass `--no-sandbox` explicitly if you want to run commands uncaged."
            ));
        }
        use procage::native::{Cage, CageOptions, Grants};
        use procage::policy::Relax;
        let mut cmd = Command::new("bash");
        cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_sandbox_env(&mut cmd, policy);
        let procage_pol = build_procage_policy_with_net(policy, extra_once, allow_network_once)?;
        let mut opts = CageOptions::default();
        opts.violations = true;
        opts.lower = opts.lower.accept_spawn_snapshot();
        // Only relax Protect when no explicit readonly_paths were requested (fail closed on probe protection!).
        let relax = if policy.readonly_paths.is_empty() {
            Relax::new().leave_out_protect().leave_out_hide().signals_same_user()
        } else {
            Relax::new().leave_out_hide().signals_same_user()
        };
        let (cage, _) = Cage::fit(&procage_pol, &opts, &relax)
            .map_err(|e| anyhow!("OS kernel sandbox refused to initialize ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let mut child = cage.spawn_async(&mut cmd, &Grants::new())
            .map_err(|e| anyhow!("OS kernel sandbox failed to spawn command ({e}). Pass `--no-sandbox` explicitly to run uncaged."))?;
        let out_rx = child.stdout.take().expect("piped");
        let err_rx = child.stderr.take().expect("piped");
        let io_fut = async {
            tokio::try_join!(
                read_bounded_stream(out_rx, MAX_STREAM_HEAD, MAX_STREAM_TAIL),
                read_bounded_stream(err_rx, MAX_STREAM_HEAD, MAX_STREAM_TAIL),
            )
        };
        let res = tokio::time::timeout(Duration::from_millis(timeout_ms), async { tokio::join!(io_fut, child.wait()) }).await;
        match res {
            Ok((io_res, wait_res)) => {
                let (stdout_bytes, stderr_bytes) = io_res?;
                let status = wait_res?;
                let (mut denied_paths, mut denied_network, mut violation_notes) = (Vec::new(), false, Vec::new());
                for v in child.violations().iter() {
                    let op_lower = v.operation.to_ascii_lowercase();
                    if op_lower.contains("network") || op_lower.contains("connect") {
                        denied_network = true;
                    } else if let Some(t) = &v.target {
                        let tp = canonicalize_best_effort(Path::new(t));
                        if !policy.is_path_allowed(&tp, extra_once) && !is_benign_os_metadata(t) && !denied_paths.contains(&tp) {
                            denied_paths.push(tp);
                        }
                    }
                    if let Some(sug) = procage::suggest(&procage_pol, v) { violation_notes.push(format!("{}: {sug}", v.operation)); }
                }
                let _ = child.kill_all().await;
                Ok(CagedRunOutput { exit_code: status.code(), timed_out: false, stdout_bytes, stderr_bytes, denied_paths, denied_network, violation_notes })
            }
            Err(_) => {
                let _ = child.kill_all().await;
                Ok(CagedRunOutput { exit_code: None, timed_out: true, stdout_bytes: Vec::new(), stderr_bytes: format!("command timed out after {timeout_ms}ms and was killed").into_bytes(), denied_paths: Vec::new(), denied_network: false, violation_notes: Vec::new() })
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        Err(anyhow!("OS kernel sandboxing is not supported on this platform; pass `--no-sandbox` explicitly to run uncaged."))
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn is_benign_os_metadata(raw: &str) -> bool {
    raw.starts_with("/dev")
        || raw.starts_with("/Library/Preferences")
        || raw.ends_with("vfs.disk-space")
        || raw.contains("/Library/Preferences/.GlobalPreferences")
        || raw.contains("/Library/Preferences/ByHost/.GlobalPreferences")
}

/// Explicitly uncaged execution (only called when `policy.enabled == false`), with process-group cleanup & bounded streams.
async fn run_uncaged(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy) -> Result<CagedRunOutput> {
    use process_wrap::tokio::{CommandWrap, KillOnDrop, ProcessGroup};
    let mut wrap = CommandWrap::with_new("bash", |cmd| {
        cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_sandbox_env(cmd, policy);
    });
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);
    let mut child = wrap.spawn()?;
    let out_rx = child.stdout().take().expect("piped");
    let err_rx = child.stderr().take().expect("piped");
    let io_fut = async {
        tokio::try_join!(
            read_bounded_stream(out_rx, MAX_STREAM_HEAD, MAX_STREAM_TAIL),
            read_bounded_stream(err_rx, MAX_STREAM_HEAD, MAX_STREAM_TAIL),
        )
    };
    match tokio::time::timeout(Duration::from_millis(timeout_ms), async { tokio::join!(io_fut, child.wait()) }).await {
        Ok((io_res, wait_res)) => {
            let (stdout_bytes, stderr_bytes) = io_res?;
            let status = wait_res?;
            Ok(CagedRunOutput { exit_code: status.code(), timed_out: false, stdout_bytes, stderr_bytes, denied_paths: Vec::new(), denied_network: false, violation_notes: Vec::new() })
        }
        Err(_) => {
            let _ = Box::into_pin(child.kill()).await;
            Ok(CagedRunOutput { exit_code: None, timed_out: true, stdout_bytes: Vec::new(), stderr_bytes: format!("command timed out after {timeout_ms}ms and was killed").into_bytes(), denied_paths: Vec::new(), denied_network: false, violation_notes: Vec::new() })
        }
    }
}
