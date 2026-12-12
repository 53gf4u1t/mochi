use crate::sandbox::{SandboxBackend, SandboxPolicy, canonicalize_best_effort};
use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

#[derive(Debug, Clone)]
pub struct CagedRunOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout_bytes: Vec<u8>,
    pub stderr_bytes: Vec<u8>,
    pub denied_paths: Vec<PathBuf>,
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

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn abs_path(p: &Path) -> Result<procage::policy::AbsPath> {
    procage::policy::AbsPath::new(p.as_os_str().as_encoded_bytes()).map_err(|e| anyhow::anyhow!("abs path {}: {e}", p.display()))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn build_procage_policy(policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<procage::policy::Policy> {
    use procage::policy::{Access, EnvPolicy, FsRule, FsTarget, presets};
    for d in [&policy.project_root, &policy.project_data_dir, &policy.project_scratchpad, &policy.conv_scratchpad, &policy.conv_assets] {
        let _ = fs::create_dir_all(d);
    }
    let mut p = if policy.workspace_readonly {
        presets::agent_readonly::v3(&abs_path(&policy.project_root)?)
    } else {
        presets::build::v3(&abs_path(&policy.project_root)?)
    };
    let mut rw_roots = if policy.scratchpad_only_writes {
        vec![policy.project_scratchpad.clone(), policy.conv_scratchpad.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")]
    } else {
        vec![policy.project_data_dir.clone(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp")]
    };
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
    for root in rw_roots {
        let c = canonicalize_best_effort(&root);
        let target = if c.exists() { c } else if let Some(par) = c.parent().filter(|pp| pp.exists()) { par.to_path_buf() } else { continue; };
        if let Ok(ap) = abs_path(&target) {
            p.fs.push(FsRule::new(Access::Write, FsTarget::Subpath(ap.clone())));
            p.fs.push(FsRule::new(Access::Exec, FsTarget::Subpath(ap)));
        }
    }
    let mut ro_dirs = vec![PathBuf::from("/Library/Developer/CommandLineTools"), PathBuf::from("/Applications/Xcode.app/Contents/Developer")];
    if let Ok(home) = std::env::var("HOME") {
        for sub in [".rustup", ".cargo", ".local/bin", ".pyenv", ".nvm", ".volta", ".asdf", ".bun", ".deno", ".uv"] {
            ro_dirs.push(Path::new(&home).join(sub));
        }
    }
    for d in ro_dirs.into_iter().filter(|d| d.exists()) {
        if let Ok(ap) = abs_path(&canonicalize_best_effort(&d)) {
            p.fs.push(FsRule::new(Access::Read, FsTarget::Subpath(ap.clone())));
            p.fs.push(FsRule::new(Access::Exec, FsTarget::Subpath(ap)));
        }
    }
    for ro in &policy.readonly_paths {
        if ro.exists() && let Ok(ap) = abs_path(&canonicalize_best_effort(ro)) {
            p.fs.push(FsRule::new(Access::Protect, FsTarget::Subpath(ap)));
        }
    }
    if let EnvPolicy::Allowlist(vars) = &mut p.env {
        for k in ["HOME", "RUSTUP_HOME", "CARGO_HOME", "DEVELOPER_DIR", "SDKROOT", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "MOCHI_PROJECT_DIR", "MOCHI_PROJECT_SCRATCHPAD", "MOCHI_CONV_DIR", "MOCHI_CONV_SCRATCHPAD", "MOCHI_CONV_ASSETS"] {
            if !vars.iter().any(|v| v == k) { vars.push(k.into()); }
        }
    }
    Ok(p)
}

pub async fn run_caged_command(workspace: &Path, command: &str, timeout_ms: u64, policy: &SandboxPolicy, extra_once: &[PathBuf]) -> Result<CagedRunOutput> {
    let mut cmd = Command::new("bash");
    cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1")
        .env("MOCHI_PROJECT_DIR", &policy.project_root).env("MOCHI_PROJECT_SCRATCHPAD", &policy.project_scratchpad)
        .env("MOCHI_CONV_DIR", &policy.conv_dir).env("MOCHI_CONV_SCRATCHPAD", &policy.conv_scratchpad).env("MOCHI_CONV_ASSETS", &policy.conv_assets);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if policy.enabled && detect_sandbox_backend() == SandboxBackend::Procage {
        use procage::native::{Cage, CageOptions, Grants, SpawnError};
        use procage::policy::Relax;
        let procage_pol = build_procage_policy(policy, extra_once)?;
        let mut opts = CageOptions::default();
        opts.violations = true;
        opts.lower = opts.lower.accept_spawn_snapshot();
        let relax = Relax::new().leave_out_protect().leave_out_hide().signals_same_user();
        let cage = match Cage::fit(&procage_pol, &opts, &relax) {
            Ok((c, _)) => c,
            #[cfg(target_os = "macos")]
            Err(SpawnError::AlreadySandboxed) => return run_uncaged(cmd, timeout_ms).await,
            Err(SpawnError::Unsupported(_)) | Err(SpawnError::Lower(_)) => return run_uncaged(cmd, timeout_ms).await,
            Err(e) => return Err(anyhow::anyhow!("procage policy init failed: {e}")),
        };
        let mut child = match cage.spawn_async(&mut cmd, &Grants::new()) {
            Ok(c) => c,
            #[cfg(target_os = "macos")]
            Err(SpawnError::AlreadySandboxed) => return run_uncaged(cmd, timeout_ms).await,
            Err(SpawnError::Unsupported(_)) | Err(SpawnError::Lower(_)) => return run_uncaged(cmd, timeout_ms).await,
            Err(e) => return Err(anyhow::anyhow!("procage spawn failed: {e}")),
        };
        let mut out_rx = child.stdout.take().expect("piped");
        let mut err_rx = child.stderr.take().expect("piped");
        let (mut stdout_bytes, mut stderr_bytes) = (Vec::new(), Vec::new());
        let io_fut = async { tokio::try_join!(out_rx.read_to_end(&mut stdout_bytes), err_rx.read_to_end(&mut stderr_bytes)) };
        let res = tokio::time::timeout(Duration::from_millis(timeout_ms), async { tokio::join!(io_fut, child.wait()) }).await;
        return match res {
            Ok((io_res, wait_res)) => {
                io_res?;
                let status = wait_res?;
                let (mut denied_paths, mut violation_notes) = (Vec::new(), Vec::new());
                for v in child.violations().iter() {
                    if let Some(t) = &v.target {
                        let tp = canonicalize_best_effort(Path::new(t));
                        if !policy.is_path_allowed(&tp, extra_once) && !is_benign_os_metadata(t) && !denied_paths.contains(&tp) {
                            denied_paths.push(tp);
                        }
                    }
                    if let Some(sug) = procage::suggest(&procage_pol, v) { violation_notes.push(format!("{}: {sug}", v.operation)); }
                }
                let _ = child.kill_all().await;
                Ok(CagedRunOutput { exit_code: status.code(), timed_out: false, stdout_bytes, stderr_bytes, denied_paths, violation_notes })
            }
            Err(_) => {
                let _ = child.kill_all().await;
                Ok(CagedRunOutput { exit_code: None, timed_out: true, stdout_bytes: Vec::new(), stderr_bytes: format!("command timed out after {timeout_ms}ms and was killed").into_bytes(), denied_paths: Vec::new(), violation_notes: Vec::new() })
            }
        };
    }
    run_uncaged(cmd, timeout_ms).await
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn is_benign_os_metadata(raw: &str) -> bool {
    raw.starts_with("/dev")
        || raw.starts_with("/Library/Preferences")
        || raw.ends_with("vfs.disk-space")
        || raw.contains("/Library/Preferences/.GlobalPreferences")
        || raw.contains("/Library/Preferences/ByHost/.GlobalPreferences")
}

async fn run_uncaged(mut cmd: Command, timeout_ms: u64) -> Result<CagedRunOutput> {
    cmd.kill_on_drop(true);
    let child = cmd.spawn()?;
    match tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output()).await {
        Ok(res) => { let o = res?; Ok(CagedRunOutput { exit_code: o.status.code(), timed_out: false, stdout_bytes: o.stdout, stderr_bytes: o.stderr, denied_paths: Vec::new(), violation_notes: Vec::new() }) }
        Err(_) => Ok(CagedRunOutput { exit_code: None, timed_out: true, stdout_bytes: Vec::new(), stderr_bytes: format!("command timed out after {timeout_ms}ms and was killed").into_bytes(), denied_paths: Vec::new(), violation_notes: Vec::new() }),
    }
}
