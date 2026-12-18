use crate::{
    banner::CliFmt, config::{DEFAULT_COMPANION_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, UserSettings},
    embedder_policy::{hardware_has_gpu, install_single_embedder, is_embedder_installed, preferred_embedder_for_hardware_in},
    setup_wizard::run_interactive_setup_wizard, vl_embedder::Qwen3VlEmbedder,
    web_search::{ensure_rustxng_config, find_rustxng_binary, install_rustxng},
};
use anyhow::{Context, Result};
use std::{fs, io::{self, BufRead, BufReader, IsTerminal, Write}, path::{Path, PathBuf}, process::{Command, Stdio}};

const CLONE_FILES: &[(&str, &str)] = &[("pyproject.toml", include_str!("../clone/pyproject.toml")), ("serve_clone.py", include_str!("../clone/serve_clone.py")), ("train_clone.py", include_str!("../clone/train_clone.py"))];
const STREAM_PREFIXES: &[&str] = &["Updating ", "Downloading ", "Compiling ", "Installing ", "Installed ", "Resolved ", "Prepared ", "Audited ", "error"];

pub fn resources_dir(data_dir: &Path) -> PathBuf { data_dir.join("resources") }
pub fn models_dir(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("models") }
pub fn clone_runtime_dir(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("clone") }
pub fn find_in_path(bin: &str) -> bool { which::which(bin).is_ok() }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SetupReadiness {
    pub config_exists: bool, pub api_key_set: bool, pub provider_valid: bool, pub has_rustc: bool, pub has_git: bool,
    pub has_uv: bool, pub embedding_model_installed: bool, pub clone_runtime_synced: bool, pub rustxng_enabled: bool, pub rustxng_installed: bool,
}
impl SetupReadiness {
    pub fn is_complete(&self) -> bool { self.config_exists && self.api_key_set && self.provider_valid && self.has_rustc && self.has_git && self.has_uv && self.embedding_model_installed && self.clone_runtime_synced && (!self.rustxng_enabled || self.rustxng_installed) }
    pub fn missing_items(&self) -> Vec<&'static str> { [(self.config_exists, "config.json missing"), (self.provider_valid, "invalid provider/model config"), (self.api_key_set, "provider credentials unset (run `mochi auth login`)"), (self.has_rustc, "rustc not on PATH"), (self.has_git, "git not on PATH"), (self.has_uv, "uv not on PATH"), (self.embedding_model_installed, "RAG embedding model not installed"), (self.clone_runtime_synced, "Clone runtime (.venv) not synced"), (!self.rustxng_enabled || self.rustxng_installed, "RustXNG web search not installed")].into_iter().filter_map(|(ok, msg)| (!ok).then_some(msg)).collect() }
    pub fn checklist_lines(&self) -> Vec<String> {
        let (mark, tools_ok) = (|ok: bool| if ok { "[x]" } else { "[ ]" }, self.has_rustc && self.has_git && self.has_uv);
        let tools = if tools_ok { "rustc, git, uv".into() } else { format!("missing: {}", [(!self.has_rustc, "rustc"), (!self.has_git, "git"), (!self.has_uv, "uv")].into_iter().filter_map(|(m, n)| m.then_some(n)).collect::<Vec<_>>().join(", ")) };
        let mut lines = vec![format!("{} Config & provider credentials", mark(self.config_exists && self.provider_valid && self.api_key_set)), format!("{} Host tools ({tools})", mark(tools_ok)), format!("{} Local memory embedder", mark(self.embedding_model_installed)), format!("{} Local Clone runtime", mark(self.clone_runtime_synced))];
        if self.rustxng_enabled { lines.push(format!("{} Local web search (RustXNG — opt-in)", mark(self.rustxng_installed))); }
        lines
    }
}

pub fn check_readiness(cfg_path: &Path, data_dir: &Path, settings: &UserSettings) -> SetupReadiness {
    let (mdir, cdir) = (models_dir(data_dir), clone_runtime_dir(data_dir));
    SetupReadiness {
        config_exists: cfg_path.is_file(), api_key_set: settings.has_any_credential(), provider_valid: settings.validate().is_ok(),
        has_rustc: find_in_path("rustc"), has_git: find_in_path("git"), has_uv: find_in_path("uv"), embedding_model_installed: is_embedder_installed(&mdir),
        clone_runtime_synced: CLONE_FILES.iter().all(|&(n, _)| cdir.join(n).is_file()) && cdir.join(".venv").is_dir(),
        rustxng_enabled: settings.rustxng_enabled, rustxng_installed: settings.web_search_url.is_some() || find_rustxng_binary(data_dir).is_some(),
    }
}

pub fn ensure_clone_runtime_dir(data_dir: &Path) -> Result<PathBuf> {
    let dir = clone_runtime_dir(data_dir);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    for &(name, content) in CLONE_FILES {
        let p = dir.join(name);
        if fs::read_to_string(&p).map(|cur| cur != content).unwrap_or(true) { fs::write(&p, content).with_context(|| format!("write {}", p.display()))?; }
    }
    Ok(dir)
}

pub(crate) fn run_command_streaming(cmd: &mut Command, label: &str, on_line: &mut dyn FnMut(&str)) -> Result<()> {
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().with_context(|| format!("spawn {label}"))?;
    let stdout = child.stdout.take();
    let out_drain = std::thread::spawn(move || { if let Some(mut s) = stdout { let _ = io::copy(&mut s, &mut io::sink()); } });
    let mut tail = Vec::new();
    if let Some(err) = child.stderr.take() {
        let (mut r, mut line) = (BufReader::new(err), String::new());
        while r.read_line(&mut line).unwrap_or(0) > 0 {
            for seg in line.split('\r') {
                let clean = seg.trim();
                if clean.is_empty() || clean.starts_with("Building [") { continue; }
                let clipped: String = clean.chars().take(120).collect();
                tail.push(clipped.clone()); if tail.len() > 6 { tail.remove(0); }
                if STREAM_PREFIXES.iter().any(|p| clean.starts_with(p)) { on_line(&clipped); }
            }
            line.clear();
        }
    }
    let _ = out_drain.join();
    let status = child.wait().with_context(|| format!("wait for {label}"))?;
    if !status.success() { let detail = tail.join(" | "); anyhow::bail!("{label} failed: {}", if detail.is_empty() { format!("exit {status}") } else { detail }); }
    Ok(())
}

pub fn sync_clone_venv(clone_dir: &Path, on_step: &mut dyn FnMut(&str)) -> Result<()> {
    let mut cmd = Command::new("uv");
    cmd.args(["sync", "--no-progress", "--project"]).arg(clone_dir);
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) { cmd.args(["--extra", "mlx"]); } else if find_in_path("nvidia-smi") { cmd.args(["--extra", "cuda"]); }
    run_command_streaming(&mut cmd, &format!("`uv sync` in {}", clone_dir.display()), on_step)
}

pub fn ensure_user_bin_symlink() -> Option<PathBuf> {
    #[cfg(unix)] {
        if std::env::var("MOCHI_DATA_DIR").is_ok() || std::env::var("MOCHI_CONFIG_DIR").is_ok() { return None; }
        let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
        if exe.file_name()?.to_str()? != "mochi" { return None; }
        let bin_dir = PathBuf::from(std::env::var_os("HOME")?).join(".local/bin");
        let link = bin_dir.join("mochi");
        if link == exe { return Some(link); }
        fs::create_dir_all(&bin_dir).ok()?;
        if let Ok(meta) = fs::symlink_metadata(&link) { if !meta.file_type().is_symlink() || fs::read_link(&link).ok().as_ref() == Some(&exe) { return Some(link); } let _ = fs::remove_file(&link); }
        std::os::unix::fs::symlink(&exe, &link).ok()?; Some(link)
    }
    #[cfg(not(unix))] { None }
}

fn ensure_git_installed(on_step: &mut dyn FnMut(&str)) {
    if find_in_path("git") { return; }
    on_step("Installing git runtime requirement...");
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") { &[("brew", &["install", "git"]), ("xcode-select", &["--install"])] }
    else if cfg!(target_os = "linux") { &[("apt-get", &["install", "-y", "-qq", "git"]), ("dnf", &["install", "-y", "-q", "git"]), ("pacman", &["-S", "--noconfirm", "--needed", "git"]), ("apk", &["add", "--no-cache", "git"]), ("zypper", &["--non-interactive", "install", "git"])] }
    else { &[("winget", &["install", "--id", "Git.Git", "-e", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements"])] };
    for &(bin, args) in candidates { if find_in_path(bin) && run_command_streaming(Command::new(bin).args(args), &format!("install git via {bin}"), on_step).is_ok() && find_in_path("git") { return; } }
    on_step("git is still missing — install git on your system PATH to enable worktrees and fast-path branches.");
}

pub fn bootstrap_resources(cfg_path: &Path, data_dir: &Path, settings: &UserSettings, skip_downloads: bool, on_step: &mut dyn FnMut(&str)) -> Result<SetupReadiness> {
    if let Some(link) = ensure_user_bin_symlink() { on_step(&format!("Linked CLI command at {}", link.display())); }
    on_step("Preparing local Clone runtime...");
    let cdir = ensure_clone_runtime_dir(data_dir)?;
    if settings.rustxng_enabled { let _ = ensure_rustxng_config(data_dir, settings.web_search_port); }
    let r0 = check_readiness(cfg_path, data_dir, settings);
    if !skip_downloads {
        if !r0.has_git { ensure_git_installed(on_step); }
        if r0.has_uv && !r0.clone_runtime_synced { on_step("Syncing local Clone Python environment via uv..."); sync_clone_venv(&cdir, on_step)?; }
        if !r0.embedding_model_installed {
            let mdir = models_dir(data_dir);
            if hardware_has_gpu() && Qwen3VlEmbedder::find_binary_in(Some(&mdir)).is_none() {
                on_step("Downloading local GPU runtime — this may take a moment…");
                if let Err(e) = Qwen3VlEmbedder::ensure_llama_server(&mdir) { on_step(&format!("GPU runtime unavailable ({e:#}); using CPU memory embedder instead…")); }
            }
            let target = preferred_embedder_for_hardware_in(&mdir);
            on_step(&format!("Downloading local memory model ({}) — this may take a minute…", target.label()));
            let _ = install_single_embedder(&mdir, target, settings.embed_dim)?;
        }
        if settings.rustxng_enabled && !r0.rustxng_installed { let _ = install_rustxng(data_dir, settings.web_search_port, on_step)?; }
    }
    Ok(check_readiness(cfg_path, data_dir, settings))
}

fn prompt_line(prompt: &str) -> Result<String> { print!("{prompt}"); io::stdout().flush()?; let mut b = String::new(); io::stdin().read_line(&mut b)?; Ok(b) }
pub(crate) fn read_secret_line() -> Result<String> { if io::stdin().is_terminal() && io::stderr().is_terminal() { return Ok(console::Term::stderr().read_secure_line()?); } let mut out = String::new(); io::stdin().read_line(&mut out)?; Ok(out.trim_end_matches(['\r', '\n']).to_string()) }

pub fn run_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool, non_interactive: bool) -> Result<bool> {
    if !non_interactive && io::stdin().is_terminal() && io::stdout().is_terminal() { return run_interactive_setup_wizard(cfg_path, data_dir, skip_downloads); }
    let mut settings = if cfg_path.exists() { UserSettings::load_from(cfg_path)? } else { UserSettings::default() };
    let f = CliFmt::auto();
    let show = |r: &SetupReadiness| for l in r.checklist_lines() { if let Some(rest) = l.strip_prefix("[x] ") { f.ok(rest); } else { f.warn(l.trim_start_matches("[ ] ")); } };
    f.heading("Mochi Setup"); f.kv("Defaults", format!("Comp/Spec {DEFAULT_COMPANION_MODEL} · Exec {DEFAULT_EXECUTOR_MODEL} · Decider {DEFAULT_DECIDER_MODEL}")); println!();
    show(&check_readiness(cfg_path, data_dir, &settings));
    if io::stdin().is_terminal() {
        let p = prompt_line(&format!("\nProvider (openrouter / opencode / freellmapi) [current: {}] (Enter to keep): ", settings.provider))?.trim().to_ascii_lowercase();
        if matches!(p.as_str(), "openrouter" | "opencode" | "freellmapi") && p != settings.provider { settings.apply_provider_defaults(&p); }
        let cur = settings.credential_for(&settings.provider).map(|c| c.summary()).unwrap_or_else(|| "(unset)".into());
        let mut did_oauth = false;
        if settings.provider == "opencode" && crate::auth::opencode_oauth_enabled() && matches!(prompt_line(&format!("OpenCode auth method (api-key / oauth) [current: {cur}] (Enter for api-key): "))?.trim().to_ascii_lowercase().as_str(), "oauth" | "browser" | "login") {
            let (rt, cancel) = (tokio::runtime::Builder::new_current_thread().enable_all().build()?, std::sync::atomic::AtomicBool::new(false));
            let tokens = rt.block_on(crate::auth::run_device_login(None, Some(&cancel), &|url, code| { println!("Open this URL to sign in:\n  {url}\nThen enter code: {code}"); crate::auth::open_browser(url); }))?;
            settings.set_oauth_for("opencode", &tokens); did_oauth = true;
        }
        if !did_oauth {
            print!("{} API key [current: {cur}] (hidden, Enter to keep): ", settings.provider_label()); io::stdout().flush()?;
            let key = read_secret_line()?; println!();
            if !key.trim().is_empty() { settings.set_api_key(key.trim().to_string()); }
        }
    }
    settings.save_to(cfg_path)?;
    f.ok(format!("Saved configuration ({}) with 0600 permissions", settings.credential_for(&settings.provider).map(|c| c.summary()).unwrap_or_else(|| "unset".into())));
    let final_state = bootstrap_resources(cfg_path, data_dir, &settings, skip_downloads, &mut |msg| f.info(msg))?;
    f.heading("Readiness"); show(&final_state); println!();
    if final_state.is_complete() { f.ok("Mochi is ready. Launch with `mochi`."); } else { f.warn(format!("Remaining: {}", final_state.missing_items().join(", "))); }
    println!(); Ok(false)
}

pub fn uninstall_dirs(cfg_dir: &Path, data_dir: &Path, include_os_cache_dirs: bool, delete_models: bool, delete_data: bool) -> Result<Vec<PathBuf>> {
    let mut removed = Vec::new();
    let rm = |p: &Path, out: &mut Vec<PathBuf>| -> Result<()> { if p.exists() { if p.is_dir() { fs::remove_dir_all(p)?; } else { fs::remove_file(p)?; } out.push(p.to_path_buf()); } Ok(()) };
    let rm_empty = |d: &Path, out: &mut Vec<PathBuf>| -> Result<()> { if d.is_dir() && fs::read_dir(d)?.next().is_none() { rm(d, out)?; } Ok(()) };
    if include_os_cache_dirs {
        let mut os_dirs: Vec<_> = directories::ProjectDirs::from("", "", "mochi").map(|pd| pd.cache_dir().to_path_buf()).into_iter().collect();
        if let Some(bd) = directories::BaseDirs::new() { let h = bd.home_dir(); os_dirs.push(h.join(".cache/mochi")); if delete_data { os_dirs.extend([h.join(".config/mochi"), h.join(".local/share/mochi")].into_iter().filter(|p| p != cfg_dir && p != data_dir)); } }
        os_dirs.sort(); os_dirs.dedup(); for p in os_dirs { rm(&p, &mut removed)?; }
    }
    if delete_models && delete_data { rm(data_dir, &mut removed)?; if cfg_dir != data_dir { rm(cfg_dir, &mut removed)?; } return Ok(removed); }
    if delete_models { for p in [models_dir(data_dir), resources_dir(data_dir).join("llama"), resources_dir(data_dir).join("ort")] { rm(&p, &mut removed)?; } rm_empty(&resources_dir(data_dir), &mut removed)?; }
    if delete_data {
        if data_dir.is_dir() {
            for ent in fs::read_dir(data_dir)? { let p = ent?.path(); if p == resources_dir(data_dir) { rm(&clone_runtime_dir(data_dir), &mut removed)?; rm_empty(&p, &mut removed)?; } else { rm(&p, &mut removed)?; } }
            rm_empty(data_dir, &mut removed)?;
        }
        if cfg_dir != data_dir { rm(cfg_dir, &mut removed)?; }
    }
    Ok(removed)
}

pub fn run_uninstall_cmd(yes: bool, all: bool, delete_models: bool, delete_data: bool) -> Result<()> {
    let ((del_m, del_d), (cfg_dir, data_dir)) = ((all || delete_models, all || delete_data), (UserSettings::config_dir(), UserSettings::data_dir()));
    let custom_env = std::env::var("MOCHI_CONFIG_DIR").is_ok() || std::env::var("MOCHI_DATA_DIR").is_ok();
    if !yes && !matches!(prompt_line(&format!("Uninstall Mochi binary & caches (delete_models={del_m}, delete_data={del_d})? [y/N]: "))?.trim().to_ascii_lowercase().as_str(), "y" | "yes") { println!("Aborted."); return Ok(()); }
    for p in uninstall_dirs(&cfg_dir, &data_dir, !custom_env, del_m, del_d)? { println!("Removed {}", p.display()); }
    if !custom_env && let Ok(home) = std::env::var("HOME") {
        for bin in [PathBuf::from(&home).join(".cargo/bin/mochi"), PathBuf::from(&home).join(".local/bin/mochi")] {
            if bin.symlink_metadata().is_ok() {
                fs::remove_file(&bin).with_context(|| format!("remove installed binary {}", bin.display()))?;
                println!("Removed {}", bin.display());
            }
        }
    }
    println!("Mochi uninstall complete."); Ok(())
}
