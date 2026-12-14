use crate::banner::CliFmt;
use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_COMPANION_MODEL, UserSettings};
use crate::embedder_policy::{hardware_has_gpu, install_single_embedder, is_embedder_installed, preferred_embedder_for_hardware_in};
use crate::setup_wizard::run_interactive_setup_wizard;
use crate::vl_embedder::Qwen3VlEmbedder;
use crate::web_search::{ensure_rustxng_config, find_rustxng_binary, install_rustxng};
use anyhow::{Context, Result};
use std::fs;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CLONE_PYPROJECT: &str = include_str!("../clone/pyproject.toml");
const CLONE_SERVE_PY: &str = include_str!("../clone/serve_clone.py");
const CLONE_TRAIN_PY: &str = include_str!("../clone/train_clone.py");

pub fn resources_dir(data_dir: &Path) -> PathBuf { data_dir.join("resources") }
pub fn models_dir(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("models") }
pub fn clone_runtime_dir(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("clone") }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SetupReadiness {
    pub config_exists: bool, pub api_key_set: bool, pub provider_valid: bool,
    pub has_rustc: bool, pub has_git: bool, pub has_uv: bool,
    pub embedding_model_installed: bool, pub clone_runtime_synced: bool,
    pub rustxng_enabled: bool, pub rustxng_installed: bool,
}

impl SetupReadiness {
    pub fn is_complete(&self) -> bool {
        self.config_exists && self.api_key_set && self.provider_valid && self.has_rustc && self.has_git && self.has_uv
            && self.embedding_model_installed && self.clone_runtime_synced
            && (!self.rustxng_enabled || self.rustxng_installed)
    }
    pub fn missing_items(&self) -> Vec<&'static str> {
        [
            (self.config_exists, "config.json missing"), (self.provider_valid, "invalid provider/model config"),
            (self.api_key_set, "provider credentials unset (run `mochi auth login`)"), (self.has_rustc, "rustc not on PATH"),
            (self.has_git, "git not on PATH"), (self.has_uv, "uv not on PATH"),
            (self.embedding_model_installed, "RAG embedding model not installed"),
            (self.clone_runtime_synced, "Clone runtime (.venv) not synced"),
            (!self.rustxng_enabled || self.rustxng_installed, "RustXNG web search not installed"),
        ].into_iter().filter_map(|(ok, msg)| (!ok).then_some(msg)).collect()
    }
    pub fn checklist_lines(&self) -> Vec<String> {
        let mark = |ok: bool| if ok { "[x]" } else { "[ ]" };
        let tools_ok = self.has_rustc && self.has_git && self.has_uv;
        let tools_detail = if tools_ok {
            "rustc, git, uv".into()
        } else {
            let missing: Vec<&str> = [(!self.has_rustc, "rustc"), (!self.has_git, "git"), (!self.has_uv, "uv")]
                .into_iter().filter_map(|(m, n)| m.then_some(n)).collect();
            format!("missing: {}", missing.join(", "))
        };
        let mut lines = vec![
            format!("{} Config & provider credentials", mark(self.config_exists && self.provider_valid && self.api_key_set)),
            format!("{} Host tools ({tools_detail})", mark(tools_ok)),
            format!("{} Local memory embedder", mark(self.embedding_model_installed)),
            format!("{} Local Clone runtime", mark(self.clone_runtime_synced)),
        ];
        if self.rustxng_enabled {
            lines.push(format!("{} Local web search (RustXNG — opt-in)", mark(self.rustxng_installed)));
        }
        lines
    }
}

pub fn find_in_path(bin: &str) -> bool {
    which::which(bin).is_ok()
}

pub fn check_readiness(cfg_path: &Path, data_dir: &Path, settings: &UserSettings) -> SetupReadiness {
    let mdir = models_dir(data_dir);
    let cdir = clone_runtime_dir(data_dir);
    let has_model = is_embedder_installed(&mdir);
    let clone_ok = cdir.join("pyproject.toml").is_file()
        && cdir.join("serve_clone.py").is_file()
        && cdir.join("train_clone.py").is_file()
        && cdir.join(".venv").is_dir();
    SetupReadiness {
        config_exists: cfg_path.is_file(),
        api_key_set: settings.has_any_credential(),
        provider_valid: settings.validate().is_ok(),
        has_rustc: find_in_path("rustc"),
        has_git: find_in_path("git"),
        has_uv: find_in_path("uv"),
        embedding_model_installed: has_model,
        clone_runtime_synced: clone_ok,
        rustxng_enabled: settings.rustxng_enabled,
        rustxng_installed: settings.web_search_url.is_some() || find_rustxng_binary(data_dir).is_some(),
    }
}

pub fn ensure_clone_runtime_dir(data_dir: &Path) -> Result<PathBuf> {
    let dir = clone_runtime_dir(data_dir);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    for (name, content) in [("pyproject.toml", CLONE_PYPROJECT), ("serve_clone.py", CLONE_SERVE_PY), ("train_clone.py", CLONE_TRAIN_PY)] {
        let p = dir.join(name);
        let needs_write = fs::read_to_string(&p).map(|cur| cur != content).unwrap_or(true);
        if needs_write {
            fs::write(&p, content).with_context(|| format!("write {}", p.display()))?;
        }
    }
    Ok(dir)
}

/// Runs a child process with stdio fully captured (never leaking into an active TUI),
/// forwarding concise progress lines to `on_line` and surfacing stderr context on failure.
pub(crate) fn run_command_streaming(
    cmd: &mut Command,
    label: &str,
    on_line: &mut dyn FnMut(&str),
) -> Result<()> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn {label}"))?;
    let stdout = child.stdout.take();
    let out_drain = std::thread::spawn(move || {
        if let Some(mut s) = stdout {
            let _ = io::copy(&mut s, &mut io::sink());
        }
    });
    let mut tail: Vec<String> = Vec::new();
    if let Some(err) = child.stderr.take() {
        let mut r = BufReader::new(err);
        let mut line = String::new();
        while r.read_line(&mut line).unwrap_or(0) > 0 {
            for seg in line.split('\r') {
                let clean = seg.trim();
                if clean.is_empty() || clean.starts_with("Building [") { continue; }
                let clipped: String = clean.chars().take(120).collect();
                tail.push(clipped.clone());
                if tail.len() > 6 { tail.remove(0); }
                if clean.starts_with("Updating ") || clean.starts_with("Downloading ")
                    || clean.starts_with("Compiling ") || clean.starts_with("Installing ")
                    || clean.starts_with("Installed ") || clean.starts_with("Resolved ")
                    || clean.starts_with("Prepared ") || clean.starts_with("Audited ")
                    || clean.starts_with("error")
                {
                    on_line(&clipped);
                }
            }
            line.clear();
        }
    }
    let _ = out_drain.join();
    let status = child.wait().with_context(|| format!("wait for {label}"))?;
    if !status.success() {
        let detail = tail.join(" | ");
        anyhow::bail!("{label} failed: {}", if detail.is_empty() { format!("exit {status}") } else { detail });
    }
    Ok(())
}

pub fn sync_clone_venv(clone_dir: &Path, on_step: &mut dyn FnMut(&str)) -> Result<()> {
    let mut cmd = Command::new("uv");
    cmd.args(["sync", "--no-progress", "--project"]).arg(clone_dir);
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) { cmd.args(["--extra", "mlx"]); }
    else if find_in_path("nvidia-smi") { cmd.args(["--extra", "cuda"]); }
    run_command_streaming(&mut cmd, &format!("`uv sync` in {}", clone_dir.display()), on_step)
}

/// Ensures `~/.local/bin/mochi` symlinks to the running release/installed binary (Unix, XDG user-bin standard, zero sudo).
pub fn ensure_user_bin_symlink() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        if std::env::var("MOCHI_DATA_DIR").is_ok() || std::env::var("MOCHI_CONFIG_DIR").is_ok() { return None; }
        let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
        let name = exe.file_name()?.to_str()?;
        if name != "mochi" { return None; }
        let home = std::env::var_os("HOME")?;
        let bin_dir = PathBuf::from(home).join(".local/bin");
        let link = bin_dir.join("mochi");
        if link == exe { return Some(link); }
        fs::create_dir_all(&bin_dir).ok()?;
        if let Ok(meta) = fs::symlink_metadata(&link) {
            if meta.file_type().is_symlink() {
                if fs::read_link(&link).ok().as_ref() == Some(&exe) { return Some(link); }
                let _ = fs::remove_file(&link);
            } else {
                return Some(link);
            }
        }
        std::os::unix::fs::symlink(&exe, &link).ok()?;
        Some(link)
    }
    #[cfg(not(unix))]
    { None }
}

/// On GPU machines (Apple Silicon Metal / NVIDIA CUDA), downloads the self-contained official
/// `llama-server` release directly into `<resources>/llama/` (zero Homebrew or system install).
fn ensure_llama_server_for_gpu(models_dir: &Path, on_step: &mut dyn FnMut(&str)) {
    if !hardware_has_gpu() || Qwen3VlEmbedder::find_binary_in(Some(models_dir)).is_some() {
        return;
    }
    on_step("Downloading local GPU runtime — this may take a moment…");
    if let Err(e) = Qwen3VlEmbedder::ensure_llama_server(models_dir) {
        on_step(&format!("GPU runtime unavailable ({e:#}); using CPU memory embedder instead…"));
    }
}

/// Best-effort non-interactive `git` runtime installation when `git` is missing from PATH.
fn ensure_git_installed(on_step: &mut dyn FnMut(&str)) {
    if find_in_path("git") {
        return;
    }
    on_step("Installing git runtime requirement...");
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("brew", &["install", "git"]), ("xcode-select", &["--install"])]
    } else if cfg!(target_os = "linux") {
        &[
            ("apt-get", &["install", "-y", "-qq", "git"]),
            ("dnf", &["install", "-y", "-q", "git"]),
            ("pacman", &["-S", "--noconfirm", "--needed", "git"]),
            ("apk", &["add", "--no-cache", "git"]),
            ("zypper", &["--non-interactive", "install", "git"]),
        ]
    } else {
        &[("winget", &["install", "--id", "Git.Git", "-e", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements"])]
    };
    for (bin, args) in candidates {
        if find_in_path(bin) {
            let mut cmd = Command::new(bin);
            cmd.args(*args);
            if run_command_streaming(&mut cmd, &format!("install git via {bin}"), on_step).is_ok()
                && find_in_path("git")
            {
                return;
            }
        }
    }
    on_step("git is still missing — install git on your system PATH to enable worktrees and fast-path branches.");
}

pub fn bootstrap_resources(
    cfg_path: &Path,
    data_dir: &Path,
    settings: &UserSettings,
    skip_downloads: bool,
    on_step: &mut dyn FnMut(&str),
) -> Result<SetupReadiness> {
    if let Some(link) = ensure_user_bin_symlink() {
        on_step(&format!("Linked CLI command at {}", link.display()));
    }
    on_step("Preparing local Clone runtime...");
    let cdir = ensure_clone_runtime_dir(data_dir)?;
    if settings.rustxng_enabled {
        let _ = ensure_rustxng_config(data_dir, settings.web_search_port);
    }
    let r0 = check_readiness(cfg_path, data_dir, settings);
    if !skip_downloads {
        if !r0.has_git { ensure_git_installed(on_step); }
        if r0.has_uv && !r0.clone_runtime_synced { on_step("Syncing local Clone Python environment via uv..."); sync_clone_venv(&cdir, on_step)?; }
        if !r0.embedding_model_installed {
            let mdir = models_dir(data_dir);
            ensure_llama_server_for_gpu(&mdir, on_step);
            let target = preferred_embedder_for_hardware_in(&mdir);
            on_step(&format!("Downloading local memory model ({}) — this may take a minute…", target.label()));
            let _ = install_single_embedder(&mdir, target, settings.embed_dim)?;
        }
        if settings.rustxng_enabled && !r0.rustxng_installed { let _ = install_rustxng(data_dir, settings.web_search_port, on_step)?; }
    }
    Ok(check_readiness(cfg_path, data_dir, settings))
}

pub fn run_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool, non_interactive: bool) -> Result<bool> {
    if !non_interactive && io::stdin().is_terminal() && io::stdout().is_terminal() {
        return run_interactive_setup_wizard(cfg_path, data_dir, skip_downloads);
    }
    let f = CliFmt::auto();
    let mut settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    let initial = check_readiness(cfg_path, data_dir, &settings);
    f.heading("Mochi Setup");
    f.kv("Defaults", format!("Comp/Spec {DEFAULT_COMPANION_MODEL} · Exec {DEFAULT_EXECUTOR_MODEL} · Decider {DEFAULT_DECIDER_MODEL}"));
    println!();
    for line in initial.checklist_lines() {
        if let Some(rest) = line.strip_prefix("[x] ") { f.ok(rest); }
        else { f.warn(line.trim_start_matches("[ ] ")); }
    }

    if io::stdin().is_terminal() {
        print!("\nProvider (openrouter / opencode) [current: {}] (Enter to keep): ", settings.provider);
        io::stdout().flush()?;
        let mut pbuf = String::new(); io::stdin().read_line(&mut pbuf)?;
        let p = pbuf.trim().to_ascii_lowercase();
        if matches!(p.as_str(), "openrouter" | "opencode") && p != settings.provider { settings.apply_provider_defaults(&p); }
        let cur = settings.credential_for(&settings.provider).map(|c| c.summary()).unwrap_or_else(|| "(unset)".into());
        let mut did_oauth = false;
        if settings.provider == "opencode" && crate::auth::opencode_oauth_enabled() {
            print!("OpenCode auth method (api-key / oauth) [current: {cur}] (Enter for api-key): ");
            io::stdout().flush()?;
            let mut mbuf = String::new(); io::stdin().read_line(&mut mbuf)?;
            if matches!(mbuf.trim().to_ascii_lowercase().as_str(), "oauth" | "browser" | "login") {
                let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let tokens = rt.block_on(crate::auth::run_device_login(None, Some(&cancel), &|url, code| {
                    println!("Open this URL to sign in:\n  {url}\nThen enter code: {code}");
                    crate::auth::open_browser(url);
                }))?;
                settings.set_oauth_for("opencode", &tokens);
                did_oauth = true;
            }
        }
        if !did_oauth {
            print!("{} API key [current: {cur}] (hidden, Enter to keep): ", settings.provider_label());
            io::stdout().flush()?;
            let key = read_secret_line()?;
            println!();
            if !key.trim().is_empty() { settings.set_api_key(key.trim().to_string()); }
        }
    }
    settings.save_to(cfg_path)?;
    let key_label = settings.credential_for(&settings.provider).map(|c| c.summary()).unwrap_or_else(|| "unset".into());
    f.ok(format!("Saved configuration ({key_label}) with 0600 permissions"));

    let final_state = bootstrap_resources(cfg_path, data_dir, &settings, skip_downloads, &mut |msg| f.info(msg))?;
    f.heading("Readiness");
    for line in final_state.checklist_lines() {
        if let Some(rest) = line.strip_prefix("[x] ") { f.ok(rest); }
        else { f.warn(line.trim_start_matches("[ ] ")); }
    }
    println!();
    if final_state.is_complete() { f.ok("Mochi is ready. Launch with `mochi`."); }
    else { f.warn(format!("Remaining: {}", final_state.missing_items().join(", "))); }
    println!();
    Ok(false)
}

pub(crate) fn read_secret_line() -> Result<String> {
    if io::stdin().is_terminal() && io::stderr().is_terminal() {
        return Ok(console::Term::stderr().read_secure_line()?);
    }
    let mut out = String::new();
    io::stdin().read_line(&mut out)?;
    Ok(out.trim_end_matches(['\r', '\n']).to_string())
}

pub fn uninstall_dirs(cfg_dir: &Path, data_dir: &Path, include_legacy: bool, delete_models: bool, delete_data: bool) -> Result<Vec<PathBuf>> {
    let mut removed = Vec::new();
    let rm = |p: &Path, out: &mut Vec<PathBuf>| -> Result<()> {
        if !p.exists() { return Ok(()); }
        if p.is_dir() { fs::remove_dir_all(p)?; } else { fs::remove_file(p)?; }
        out.push(p.to_path_buf());
        Ok(())
    };
    if include_legacy {
        let mut cache_legacy = Vec::new();
        if let Some(pd) = directories::ProjectDirs::from("", "", "mochi") { cache_legacy.push(pd.cache_dir().to_path_buf()); }
        if let Some(bd) = directories::BaseDirs::new() {
            let h = bd.home_dir();
            cache_legacy.push(h.join(".cache/mochi"));
            if delete_data {
                for p in [h.join(".config/mochi"), h.join(".local/share/mochi")] {
                    if p != cfg_dir && p != data_dir { cache_legacy.push(p); }
                }
            }
        }
        cache_legacy.sort(); cache_legacy.dedup();
        for p in cache_legacy { rm(&p, &mut removed)?; }
    }
    if delete_models && delete_data {
        rm(data_dir, &mut removed)?;
        if cfg_dir != data_dir { rm(cfg_dir, &mut removed)?; }
        return Ok(removed);
    }
    let rm_if_empty = |d: &Path, out: &mut Vec<PathBuf>| -> Result<()> {
        if d.is_dir() && fs::read_dir(d)?.next().is_none() { rm(d, out)?; }
        Ok(())
    };
    if delete_models {
        rm(&models_dir(data_dir), &mut removed)?;
        rm(&resources_dir(data_dir).join("llama"), &mut removed)?;
        rm(&resources_dir(data_dir).join("ort"), &mut removed)?;
        rm_if_empty(&resources_dir(data_dir), &mut removed)?;
    }
    if delete_data {
        if data_dir.is_dir() {
            for ent in fs::read_dir(data_dir)? {
                let p = ent?.path();
                if p == resources_dir(data_dir) { rm(&clone_runtime_dir(data_dir), &mut removed)?; rm_if_empty(&p, &mut removed)?; }
                else { rm(&p, &mut removed)?; }
            }
            rm_if_empty(data_dir, &mut removed)?;
        }
        if cfg_dir != data_dir { rm(cfg_dir, &mut removed)?; }
    }
    Ok(removed)
}

pub fn run_uninstall_cmd(yes: bool, all: bool, delete_models: bool, delete_data: bool) -> Result<()> {
    let (del_m, del_d) = (all || delete_models, all || delete_data);
    let (cfg_dir, data_dir) = (UserSettings::config_dir(), UserSettings::data_dir());
    let custom_env = std::env::var("MOCHI_CONFIG_DIR").is_ok() || std::env::var("MOCHI_DATA_DIR").is_ok();
    if !yes {
        print!("Uninstall Mochi binary & caches (delete_models={del_m}, delete_data={del_d})? [y/N]: ");
        io::stdout().flush()?;
        let mut ans = String::new();
        io::stdin().read_line(&mut ans)?;
        if !matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") { println!("Aborted."); return Ok(()); }
    }
    for p in uninstall_dirs(&cfg_dir, &data_dir, !custom_env, del_m, del_d)? { println!("Removed {}", p.display()); }
    if !custom_env && let Ok(home) = std::env::var("HOME") {
        for bin in [PathBuf::from(&home).join(".cargo/bin/mochi"), PathBuf::from(&home).join(".local/bin/mochi")] {
            if bin.symlink_metadata().is_ok() { let _ = fs::remove_file(&bin); println!("Removed {}", bin.display()); }
        }
    }
    println!("Mochi uninstall complete.");
    Ok(())
}
