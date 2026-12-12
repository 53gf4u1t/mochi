use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, UserSettings};
use crate::embedder_policy::{install_single_embedder, is_embedder_installed, preferred_embedder_for_hardware};
use crate::setup_wizard::run_interactive_setup_wizard;
use crate::web_search::{ensure_rustxng_config, find_rustxng_binary, install_rustxng};
use anyhow::{Context, Result};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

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
    pub embedding_model_installed: bool, pub clone_runtime_synced: bool, pub rustxng_installed: bool,
}

impl SetupReadiness {
    pub fn is_complete(&self) -> bool {
        self.config_exists && self.api_key_set && self.provider_valid && self.has_rustc && self.has_git && self.has_uv
            && self.embedding_model_installed && self.clone_runtime_synced && self.rustxng_installed
    }
    pub fn missing_items(&self) -> Vec<&'static str> {
        [
            (self.config_exists, "config.json missing"), (self.provider_valid, "invalid provider/model config"),
            (self.api_key_set, "provider credentials unset (run `mochi auth login`)"), (self.has_rustc, "rustc not on PATH"),
            (self.has_git, "git not on PATH"), (self.has_uv, "uv not on PATH"),
            (self.embedding_model_installed, "RAG embedding model not installed"),
            (self.clone_runtime_synced, "Clone runtime (.venv) not synced"),
            (self.rustxng_installed, "RustXNG web search not installed"),
        ].into_iter().filter_map(|(ok, msg)| (!ok).then_some(msg)).collect()
    }
    pub fn checklist_lines(&self) -> Vec<String> {
        let mark = |ok: bool| if ok { "[x]" } else { "[ ]" };
        vec![
            format!("{} Config & provider credentials", mark(self.config_exists && self.provider_valid && self.api_key_set)),
            format!("{} Host tools (rustc={}, git={}, uv={})", mark(self.has_rustc && self.has_git && self.has_uv), mark(self.has_rustc), mark(self.has_git), mark(self.has_uv)),
            format!("{} RAG embedding model (resources/models/)", mark(self.embedding_model_installed)),
            format!("{} Local Clone runtime (resources/clone/.venv)", mark(self.clone_runtime_synced)),
            format!("{} RustXNG metasearch engine (resources/bin/rustxng)", mark(self.rustxng_installed)),
        ]
    }
}

pub fn find_in_path(bin: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file() || d.join(format!("{bin}.exe")).is_file()))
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
        api_key_set: settings.has_enabled_credential(),
        provider_valid: settings.validate().is_ok(),
        has_rustc: find_in_path("rustc"),
        has_git: find_in_path("git"),
        has_uv: find_in_path("uv"),
        embedding_model_installed: has_model,
        clone_runtime_synced: clone_ok,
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

pub fn sync_clone_venv(clone_dir: &Path) -> Result<()> {
    let mut cmd = Command::new("uv");
    cmd.args(["sync", "--project"]).arg(clone_dir);
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) { cmd.args(["--extra", "mlx"]); }
    else if find_in_path("nvidia-smi") { cmd.args(["--extra", "cuda"]); }
    if !cmd.status().context("run `uv sync` for Clone runtime")?.success() {
        anyhow::bail!("`uv sync` failed for Clone runtime in {}", clone_dir.display());
    }
    Ok(())
}

pub fn bootstrap_resources(
    cfg_path: &Path,
    data_dir: &Path,
    settings: &UserSettings,
    skip_downloads: bool,
    on_step: &mut dyn FnMut(&str),
) -> Result<SetupReadiness> {
    on_step("Materializing Clone runtime scripts & RustXNG config into app data resources...");
    let cdir = ensure_clone_runtime_dir(data_dir)?;
    let _ = ensure_rustxng_config(data_dir, settings.web_search_port);
    let r0 = check_readiness(cfg_path, data_dir, settings);
    if !skip_downloads {
        if r0.has_uv && !r0.clone_runtime_synced { on_step("Syncing local Clone Python environment via uv..."); sync_clone_venv(&cdir)?; }
        if !r0.embedding_model_installed {
            let target = preferred_embedder_for_hardware();
            on_step(&format!("Installing single multimodal RAG embedder: {}...", target.label()));
            let _ = install_single_embedder(&models_dir(data_dir), target, settings.embed_dim)?;
        }
        if !r0.rustxng_installed { let _ = install_rustxng(data_dir, settings.web_search_port, on_step)?; }
    }
    Ok(check_readiness(cfg_path, data_dir, settings))
}

pub fn run_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool, non_interactive: bool) -> Result<()> {
    if !non_interactive && io::stdin().is_terminal() && io::stdout().is_terminal() {
        return run_interactive_setup_wizard(cfg_path, data_dir, skip_downloads);
    }
    let mut settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    let initial = check_readiness(cfg_path, data_dir, &settings);
    println!("Mochi Setup Wizard\n------------------");
    println!("Config:    {}\nResources: {}", cfg_path.display(), resources_dir(data_dir).display());
    println!("Defaults:  Orch/Spec={DEFAULT_ORCHESTRATOR_MODEL} | Exec={DEFAULT_EXECUTOR_MODEL} | Decider={DEFAULT_DECIDER_MODEL}");
    for line in initial.checklist_lines() { println!("  {line}"); }

    if io::stdin().is_terminal() {
        print!("\nProvider (openrouter / opencode) [current: {}] (Enter to keep): ", settings.provider);
        io::stdout().flush()?;
        let mut pbuf = String::new(); io::stdin().read_line(&mut pbuf)?;
        let p = pbuf.trim().to_ascii_lowercase();
        if matches!(p.as_str(), "openrouter" | "opencode") && p != settings.provider { settings.apply_provider_defaults(&p); }
        let cur = settings.credential_for(&settings.provider.clone()).map(|c| c.summary()).unwrap_or_else(|| "(unset)".into());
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
                settings.auth.set_oauth("opencode", &tokens);
                settings.clear_legacy_key_for("opencode");
                settings.set_provider_enabled("opencode", true);
                did_oauth = true;
            }
        }
        if !did_oauth {
            print!("{} API key [current: {cur}] (hidden, Enter to keep): ", settings.provider_label());
            io::stdout().flush()?;
            let key = read_secret_line()?;
            println!();
            if !key.trim().is_empty() { settings.set_api_key(key.trim().to_string()); let prov = settings.provider.clone(); if settings.has_credential_for(&prov) { settings.set_provider_enabled(&prov, true); } }
        }
    }
    settings.save_to(cfg_path)?;
    let key_label = settings.credential_for(&settings.provider.clone()).map(|c| c.summary()).unwrap_or_else(|| "(unset)".into());
    println!("Saved {} ({key_label}) with 0600 permissions.\nCredentials: {} (0600)", cfg_path.display(), UserSettings::auth_file_path_for(cfg_path).display());

    let final_state = bootstrap_resources(cfg_path, data_dir, &settings, skip_downloads, &mut |msg| println!("-> {msg}"))?;
    println!("\nReadiness:");
    for line in final_state.checklist_lines() { println!("  {line}"); }
    if final_state.is_complete() { println!("\nMochi is fully configured. Launch with `mochi`."); }
    else { println!("\nRemaining items: {}", final_state.missing_items().join(", ")); }
    Ok(())
}

pub(crate) fn read_secret_line() -> Result<String> {
    #[cfg(unix)]
    let _guard = {
        struct EchoGuard(bool);
        impl Drop for EchoGuard {
            fn drop(&mut self) { if self.0 { let _ = Command::new("stty").arg("echo").status(); } }
        }
        let ok = Command::new("stty").arg("-echo").status().is_ok_and(|s| s.success());
        EchoGuard(ok)
    };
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
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home);
            for p in [h.join(".cache/mochi"), h.join(".config/mochi"), h.join(".local/share/mochi")] {
                if p != cfg_dir && p != data_dir { cache_legacy.push(p); }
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
    if delete_models { rm(&models_dir(data_dir), &mut removed)?; rm_if_empty(&resources_dir(data_dir), &mut removed)?; }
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
            if bin.is_file() { let _ = fs::remove_file(&bin); println!("Removed {}", bin.display()); }
        }
    }
    println!("Mochi uninstall complete.");
    Ok(())
}
