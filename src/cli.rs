use crate::{
    banner::{CliFmt, cli_color_enabled},
    bg_worker::{build_clone_judge, build_executor, effective_embed_dim, escalation_from_outcome, prepare_probe_exec, terminal_or_deny_approver},
    cache::SpecCache,
    cli_stateful::{PendingCliState, SavedEscalation},
    clone_data::{dataset_breakdown, record_contradiction_resolution},
    companion::Companion,
    config::{DeciderKind, MochiConfig, ModelRole, PERSONA_WRITING_GUIDE, UserSettings, format_model_ref, load_persona, mask_api_key, parse_model_ref, save_persona},
    executor::{ExecutorEvent, ExecutorOutcome},
    llm::{LlmClient, ResponseItem, ResponseRequest},
    model_picker::format_role_model_badge,
    probe::{CheckKind, SubjectiveEvaluator},
    probe_hub::PlanEvent,
    probe_runner::ProbeRunner,
    provider_chain::{ProviderChainClient, format_provider_chain},
    rag::RagStore,
    ragd::SharedEmbedder,
    rust_probe::{load_rust_probe_async_caged, load_rust_probe_caged},
    setup::{check_readiness, ensure_clone_runtime_dir},
    system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals, default_log_path, global_log, read_system_log_filtered, summarize_system_log_file},
    worktree::{WorktreeEventCb, run_parallel_worktrees, should_use_worktrees},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::{fs, io::{self, IsTerminal, Read, Write}, path::{Path, PathBuf}, process::Command, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, time::Instant};

#[derive(Subcommand)]
pub enum ProfileCommands {
    #[command(about = "List all saved Model Profiles")] List,
    #[command(about = "Switch all 6 role models at once to a Profile")] Use { name: String },
    #[command(about = "Create a new named Profile seeded from the current role models")] Create { name: String },
    #[command(about = "Save (create or update) the current 6 role models + decider kind as a named Profile")] Save { name: String },
    #[command(about = "Rename an existing Profile")] Rename { old: String, new: String },
    #[command(about = "Delete a saved Profile (cannot delete the last remaining profile)")] Delete { name: String },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ConfigCommands {
    Show, Path, Reset,
    Set {
        #[arg(long)] profile: Option<String>, #[arg(long)] provider: Option<String>, #[arg(long)] api_key: Option<String>,
        #[arg(long)] companion_model: Option<String>,
        #[arg(long)] specifier_model: Option<String>, #[arg(long)] executor_model: Option<String>,
        #[arg(long)] decider_model: Option<String>, #[arg(long)] decider_kind: Option<String>,
        #[arg(long)] research_model: Option<String>,
        #[arg(long)] enhancer_model: Option<String>,
        #[arg(long)] web_search_url: Option<String>,
        #[arg(long)] tinyfish_api_key: Option<String>, #[arg(long)] enable_tinyfish: bool, #[arg(long)] disable_tinyfish: bool,
        #[arg(long)] firecrawl_api_key: Option<String>, #[arg(long)] enable_firecrawl: bool, #[arg(long)] disable_firecrawl: bool,
        #[arg(long)] exa_api_key: Option<String>, #[arg(long)] enable_exa: bool, #[arg(long)] disable_exa: bool,
        #[arg(long)] freellmapi_url: Option<String>, #[arg(long)] enable_freellmapi_search: bool, #[arg(long)] disable_freellmapi_search: bool,
        #[arg(long)] enable_rustxng: bool, #[arg(long)] disable_rustxng: bool,
        #[arg(long)] clone_model: Option<String>, #[arg(long)] confidence_threshold: Option<f32>,
        #[arg(long)] context_ratio: Option<f32>, #[arg(long)] context_limit: Option<usize>,
        #[arg(long)] max_specifier_turns: Option<usize>, #[arg(long)] max_executor_turns: Option<usize>,
        #[arg(long, help = "Maximum bash tool command timeout in seconds (>= 1; default 300)")] max_timeout_sec: Option<u64>,
        #[arg(long, conflicts_with = "deny_network", help = "Allow outbound & localhost network inside sandbox by default")] allow_network: bool,
        #[arg(long, conflicts_with = "allow_network", help = "Block outbound & localhost network inside sandbox by default")] deny_network: bool,
    },
}

#[derive(Subcommand)]
pub enum AuthCommands {
    Status,
    Login {
        #[arg(value_parser = ["opencode", "openrouter", "freellmapi"])] provider: Option<String>,
        #[arg(long)] api_key: Option<String>, #[arg(long, hide = true)] oauth: bool,
        #[arg(long)] server: Option<String>, #[arg(long, hide = true)] no_browser: bool,
    },
    Logout { #[arg(value_parser = ["opencode", "openrouter", "freellmapi"])] provider: Option<String>, #[arg(long)] all: bool },
}

#[derive(Subcommand)]
pub enum PersonaCommands { Show, Path, Guide, Set { #[arg(long, allow_hyphen_values = true)] text: String } }

#[derive(Subcommand)]
pub enum RagCommands {
    Add {
        #[arg(long, allow_hyphen_values = true)] prompt: String, #[arg(long)] verdict: String,
        #[arg(long, allow_hyphen_values = true)] reasoning: String, #[arg(long, default_value = "manual")] source: String,
        #[arg(long, default_value = "global")] project: String, #[arg(long, default_value = "default")] chat: String,
    },
    Query { #[arg(long, allow_hyphen_values = true)] text: String, #[arg(long, default_value_t = 5)] top_k: usize, #[arg(long)] project: Option<String> },
    Compact, Stats,
}

#[derive(Subcommand)]
pub enum CloneCommands {
    Status, Dataset, Stop,
    Serve { #[arg(long)] dry_run: bool, #[arg(long)] daemon: bool, #[arg(long, default_value = "auto")] backend: String },
    Train { #[arg(long)] dry_run: bool, #[arg(long, default_value_t = 40)] max_steps: usize, #[arg(long, default_value = "auto")] backend: String },
}

#[derive(Subcommand)]
pub enum ProbeCommands {
    #[command(about = "Compile a Rust Probe folder (`probes/<slug>/`), validate `meta.json`/`//!` metadata + `--describe` + `public/`/`private/` cases, and optionally run `--check <case>`")]
    Check {
        #[arg(default_value = ".", help = "Path to the Probe folder (`probes/<slug>`) or `probe.rs` (defaults to `.`)")] path: PathBuf,
        #[arg(long = "case", help = "Optional case ID from `public/` or `private/` to test via `--check <case>`")] case_id: Option<String>,
        #[arg(long, help = "Optional observed JSON string for `--check <case>` (or batch JSON/NDJSON when `--batch` is set)")] input: Option<String>,
        #[arg(long, help = "Read NDJSON lines or a JSON array of `{\"case_id\",\"observed\"}` from stdin (or `--input`), compile once, and run all checks in parallel")] batch: bool,
    },
    #[command(about = "Execute Probe(s) against their stdio Adapter(s) and report pass/fail diagnostics")]
    Run {
        #[arg(help = "Optional Probe name or path to a Probe folder (`probes/<slug>`)")] target: Option<String>,
        #[arg(long, help = "Optional Probe name stem to run only one Probe")] probe: Option<String>,
        #[arg(long, help = "Optional explicit path to a Probe folder (`probes/<slug>`) or `probe.rs`")] spec: Option<PathBuf>,
        #[arg(long, help = "Output machine-readable JSON")] json: bool,
    },
}

fn probe_slug_from_path(path: &Path) -> Option<String> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(path) };
    let dir = if abs.file_name().and_then(|n| n.to_str()) == Some("probe.rs") { abs.parent()? } else { abs.as_path() };
    let stem = dir.file_name().and_then(|n| n.to_str())?.trim();
    (!stem.is_empty()).then(|| stem.to_string())
}

/// Resolves `--probe`, `--spec`, or positional `[target]` into a Probe slug filter for agent-bridge runs.
pub fn probe_filter_from_run_args(target: Option<&str>, probe: Option<&str>, spec: Option<&Path>) -> Option<String> {
    if let Some(p) = probe.map(str::trim).filter(|s| !s.is_empty()) { return Some(p.to_string()); }
    if let Some(sp) = spec { return probe_slug_from_path(sp); }
    let t = target.map(str::trim).filter(|s| !s.is_empty())?;
    if t == "." || t.contains('/') || t.ends_with(".rs") {
        probe_slug_from_path(Path::new(t))
    } else {
        Some(t.to_string())
    }
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread().enable_all().build().expect("build runtime").block_on(fut)
}

fn credential_description(settings: &UserSettings, provider: &str) -> String {
    if let Some(k) = settings.auth.api_key(provider) { return format!("API key {}", mask_api_key(&k)); }
    if provider == "opencode" && crate::auth::opencode_oauth_enabled() && let Some(t) = settings.auth.oauth_tokens(provider) {
        return format!("OAuth ({})", t.email.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| "account".into()));
    }
    let env = UserSettings::provider_env_var(provider);
    match std::env::var(env) { Ok(v) if !v.trim().is_empty() => format!("API key via env {env}"), _ => "unset".into() }
}

fn set_trimmed_opt(dst: &mut Option<String>, src: Option<String>) -> bool {
    let Some(v) = src else { return false };
    let t = v.trim();
    *dst = (!t.is_empty()).then(|| t.to_string());
    dst.is_some()
}

fn apply_toggle(flag: &mut bool, en: bool, dis: bool) { if dis { *flag = false; } else if en { *flag = true; } }

pub fn run_profile_cmd(cfg_path: &Path, settings: &UserSettings, action: Option<ProfileCommands>) -> Result<()> {
    let (f, mut next) = (CliFmt::auto(), settings.clone());
    match action.unwrap_or(ProfileCommands::List) {
        ProfileCommands::List => {
            f.heading("Model Profiles"); next.ensure_default_profile();
            let (fb, active) = (next.active_provider(), next.active_profile_name());
            for (name, prof) in next.available_profiles() {
                let dot = if active.eq_ignore_ascii_case(&name) { f.pill("Active", (166, 227, 161)) } else { f.badge("Saved") };
                let provs = prof.providers_used(fb).into_iter().map(UserSettings::provider_label_for).collect::<Vec<_>>().join(" + ");
                println!("  {}{name:<18}{} {dot}  {}({provs}){}", f.bold, f.reset, f.dim, f.reset);
                for (lbl, m) in [("Companion", &prof.companion_model), ("Specifier", &prof.specifier_model), ("Executor ", &prof.executor_model), ("Decider  ", &prof.decider_model), ("Research ", &prof.research_model), ("Enhancer ", &prof.enhancer_model)] { println!("    {}{lbl}{}  {}", f.dim, f.reset, format_role_model_badge(m, fb)); }
                println!();
            }
        }
        ProfileCommands::Use { name } => {
            let applied = next.apply_profile(&name).map_err(|e| anyhow::anyhow!("{e}. Run `mochi profile list` to inspect available profiles."))?;
            next.save_to(cfg_path)?; f.ok(format!("Switched to profile '{applied}'"));
            let fb = next.active_provider();
            for (lbl, m) in [("Companion", &next.companion_model), ("Specifier", &next.specifier_model), ("Executor", &next.executor_model), ("Decider", &next.decider_model), ("Research", &next.research_model), ("Enhancer", &next.enhancer_model)] { f.kv(lbl, format_role_model_badge(m, fb)); }
        }
        ProfileCommands::Create { name } => { let c = next.create_profile(&name, None)?; next.save_to(cfg_path)?; f.ok(format!("Created profile '{c}'")); }
        ProfileCommands::Save { name } => { let s = next.save_current_as_profile(&name)?; next.save_to(cfg_path)?; f.ok(format!("Saved current role models as profile '{s}'")); }
        ProfileCommands::Rename { old, new } => { let r = next.rename_profile(&old, &new)?; next.save_to(cfg_path)?; f.ok(format!("Renamed profile '{old}' → '{r}'")); }
        ProfileCommands::Delete { name } => { let r = next.delete_profile(&name)?; next.save_to(cfg_path)?; f.ok(format!("Deleted profile '{r}'")); }
    }
    Ok(())
}

pub fn run_auth_cmd(cfg_path: &Path, settings: &UserSettings, action: AuthCommands) -> Result<()> {
    let (f, mut next) = (CliFmt::auto(), settings.clone());
    match action {
        AuthCommands::Status => {
            f.heading("Provider Credentials");
            for p in UserSettings::ALL_PROVIDERS {
                let lbl = UserSettings::provider_label_for(p);
                if next.has_credential_for(p) { println!("  {}{lbl:<12}{} {}   {}{}{}", f.bold, f.reset, f.pill("Connected", (166, 227, 161)), f.dim, credential_description(&next, p), f.reset); }
                else { println!("  {}{lbl:<12}{} {}  ", f.bold, f.reset, f.badge("Not set")); }
            }
            println!();
            f.kv("Profile", f.pill(&next.active_profile_name(), (148, 226, 213)));
            f.kv("Store", format!("{} (0600)", UserSettings::auth_file_path_for(cfg_path).display()));
            println!();
        }
        AuthCommands::Login { provider, api_key, oauth, server, no_browser } => {
            let target = provider.unwrap_or_else(|| next.provider.clone());
            let was_empty = !next.has_any_credential();
            if oauth {
                if !crate::auth::opencode_oauth_enabled() { anyhow::bail!("OpenCode OAuth is not available in this build. Set {}=1 to enable the dev preview.", crate::auth::OPENCODE_OAUTH_ENV); }
                if target != "opencode" { anyhow::bail!("OAuth login is only supported for opencode (got '{target}')"); }
                let cancel = AtomicBool::new(false);
                let tokens = block_on(crate::auth::run_device_login(server.as_deref(), Some(&cancel), &move |url, code| {
                    f.heading("OpenCode Sign-In"); f.kv("URL", url); f.kv("Code", format!("{}{code}{}", f.bold, f.reset)); println!();
                    if !no_browser { crate::auth::open_browser(url); }
                }))?;
                next.set_oauth_for("opencode", &tokens);
                if was_empty { next.apply_provider_defaults("opencode"); }
                next.save_to(cfg_path)?;
                match &tokens.email {
                    Some(e) if !e.is_empty() => f.ok(format!("Signed in to OpenCode ({e}) — API key cleared for single-method consistency")),
                    _ => f.ok("Signed in to OpenCode (OAuth)"),
                }
            } else {
                let raw = match api_key {
                    Some(k) => k,
                    None => { print!("  {} API key (hidden): ", UserSettings::provider_label_for(&target)); io::stdout().flush()?; let k = crate::setup::read_secret_line()?; println!(); k }
                };
                let key = raw.trim().to_string();
                if key.is_empty() { anyhow::bail!("empty API key; login cancelled"); }
                if target == "freellmapi" && let Some(u) = server.as_deref().map(str::trim).filter(|s| !s.is_empty()) { next.freellmapi_url = Some(u.to_string()); }
                next.set_api_key_for(&target, key);
                if was_empty { next.apply_provider_defaults(&target); }
                next.save_to(cfg_path)?;
                f.ok(format!("Saved {} API key in {} (0600)", UserSettings::provider_label_for(&target), UserSettings::auth_file_path_for(cfg_path).display()));
            }
        }
        AuthCommands::Logout { provider, all } => {
            let targets: Vec<String> = if all { UserSettings::ALL_PROVIDERS.iter().map(|p| (*p).to_string()).collect() } else { vec![provider.unwrap_or_else(|| next.active_provider().to_string())] };
            for p in &targets {
                next.clear_credential_for(p);
                let (env_name, lbl) = (UserSettings::provider_env_var(p), UserSettings::provider_label_for(p));
                if next.has_credential_for(p) { f.warn(format!("{lbl}: removed stored credential (still available via env {env_name})")); }
                else { f.ok(format!("{lbl}: signed out")); }
            }
            next.save_to(cfg_path)?;
        }
    }
    Ok(())
}

pub fn run_persona_cmd(persona_path: &Path, action: Option<PersonaCommands>) -> Result<()> {
    let f = CliFmt::auto();
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => { f.heading("PERSONA.md Writing Guide"); println!("{}{PERSONA_WRITING_GUIDE}{}", f.text, f.reset); }
        PersonaCommands::Show => {
            let content = load_persona(persona_path);
            f.heading("PERSONA.md"); f.kv("File", persona_path.display()); println!();
            if content.trim().is_empty() {
                f.info("Empty — set with `mochi persona set --text \"...\"` or Settings → PERSONA.md in TUI.");
                println!("\n{}{PERSONA_WRITING_GUIDE}{}", f.dim, f.reset);
            } else { println!("{}{content}{}", f.text, f.reset); }
        }
        PersonaCommands::Set { text } => { save_persona(persona_path, &text)?; f.ok(format!("Saved persona to {}", persona_path.display())); }
    }
    Ok(())
}

pub fn run_config_cmd(cfg_path: &Path, settings: &UserSettings, action: Option<ConfigCommands>) -> Result<()> {
    match action.unwrap_or(ConfigCommands::Show) {
        ConfigCommands::Path => println!("{}", cfg_path.display()),
        ConfigCommands::Reset => if cfg_path.exists() { fs::remove_file(cfg_path)?; println!("Removed {}", cfg_path.display()); } else { println!("No config file at {}", cfg_path.display()); },
        ConfigCommands::Set {
            profile, provider, api_key, companion_model, specifier_model, executor_model, decider_model, decider_kind,
            research_model, enhancer_model, web_search_url, tinyfish_api_key, enable_tinyfish, disable_tinyfish,
            firecrawl_api_key, enable_firecrawl, disable_firecrawl, exa_api_key, enable_exa, disable_exa,
            freellmapi_url, enable_freellmapi_search, disable_freellmapi_search, enable_rustxng, disable_rustxng,
            clone_model, confidence_threshold, context_ratio, context_limit, max_specifier_turns, max_executor_turns,
            max_timeout_sec, allow_network, deny_network,
        } => {
            let mut next = settings.clone();
            if let Some(p) = &provider {
                let p = p.trim().to_ascii_lowercase();
                if !UserSettings::ALL_PROVIDERS.contains(&p.as_str()) { anyhow::bail!("invalid --provider '{p}' (expected 'openrouter', 'opencode', or 'freellmapi')"); }
                next.apply_provider_defaults(&p);
            }
            if let Some(prof) = &profile { next.apply_profile(prof).map_err(|e| anyhow::anyhow!("{e} (run `mochi profile list`)"))?; }
            if let Some(k) = api_key && !k.trim().is_empty() {
                let target = provider.as_deref().map(|s| s.trim().to_ascii_lowercase()).unwrap_or_else(|| next.provider.clone());
                next.set_api_key_for(&target, k.trim().to_string());
            }
            let mut customized_role = false;
            for (dst, src) in [(&mut next.companion_model, companion_model), (&mut next.specifier_model, specifier_model), (&mut next.executor_model, executor_model), (&mut next.decider_model, decider_model), (&mut next.research_model, research_model), (&mut next.enhancer_model, enhancer_model)] {
                if let Some(m) = src { *dst = m; customized_role = true; }
            }
            if let Some(m) = clone_model { next.clone_model = m; }
            if let Some(u) = web_search_url { next.web_search_url = (!u.trim().is_empty()).then_some(u); }
            for (k_dst, k_src, flg, en, dis) in [(&mut next.tinyfish_api_key, tinyfish_api_key, &mut next.tinyfish_enabled, enable_tinyfish, disable_tinyfish), (&mut next.exa_api_key, exa_api_key, &mut next.exa_enabled, enable_exa, disable_exa)] {
                if set_trimmed_opt(k_dst, k_src) { *flg = true; }
                apply_toggle(flg, en, dis);
            }
            if set_trimmed_opt(&mut next.firecrawl_api_key, firecrawl_api_key) { next.firecrawl_enabled = Some(true); }
            if enable_firecrawl { next.firecrawl_enabled = Some(true); }
            if disable_firecrawl { next.firecrawl_enabled = Some(false); }
            set_trimmed_opt(&mut next.freellmapi_url, freellmapi_url);
            apply_toggle(&mut next.freellmapi_search_enabled, enable_freellmapi_search, disable_freellmapi_search);
            apply_toggle(&mut next.rustxng_enabled, enable_rustxng, disable_rustxng);
            if let Some(k) = decider_kind {
                next.decider_kind = match k.to_ascii_lowercase().as_str() {
                    "decision" | "decisions" => DeciderKind::Decision,
                    "llm" | "chat" | "responses" => DeciderKind::Llm,
                    _ => anyhow::bail!("invalid --decider-kind '{k}' (expected 'decision' or 'llm')"),
                };
                customized_role = true;
            }
            if customized_role { next.sync_active_profile_from_current(); }
            if let Some(t) = confidence_threshold { next.confidence_threshold = t; }
            if let Some(r) = context_ratio { next.context_budget_ratio = r.clamp(0.1, 1.0); }
            if let Some(l) = context_limit { next.context_limit_override = (l > 0).then_some(l); }
            if let Some(t) = max_specifier_turns { next.max_specifier_turns = t; }
            if let Some(t) = max_executor_turns { next.max_executor_turns = t; }
            if let Some(sec) = max_timeout_sec {
                if sec == 0 { anyhow::bail!("--max-timeout-sec must be >= 1"); }
                next.max_timeout_sec = Some(sec);
            }
            apply_toggle(&mut next.allow_network, allow_network, deny_network);
            next.save_to(cfg_path)?;
            let (f, fb) = (CliFmt::auto(), next.active_provider());
            f.ok(format!("Updated {}", cfg_path.display()));
            f.kv("Providers", format_provider_chain(&next));
            f.kv("Profile", next.active_profile_name());
            f.kv("Models", format!("{} · {} · {}", format_role_model_badge(&next.companion_model, fb), format_role_model_badge(&next.specifier_model, fb), format_role_model_badge(&next.executor_model, fb)));
        }
        ConfigCommands::Show => {
            let (f, data_dir) = (CliFmt::auto(), UserSettings::data_dir());
            let (r, fb) = (check_readiness(cfg_path, &data_dir, settings), settings.active_provider());
            let setup_str = if r.is_complete() { f.pill("Ready", (166, 227, 161)) } else { format!("{} {}({}){}", f.pill("Incomplete", (249, 226, 175)), f.dim, r.missing_items().join(", "), f.reset) };
            let ctx_str = settings.context_limit_override.map(|n| format!("override {n} tok")).unwrap_or_else(|| format!("auto ({:.0}% of model context)", settings.context_budget_ratio * 100.0));
            let fmt_key = |k: Option<String>, on: bool| k.map(|k| format!("{} ({})", mask_api_key(&k), if on { "on" } else { "off" })).unwrap_or_else(|| "unset".into());
            let tf_m = fmt_key(settings.resolve_tinyfish_api_key(), settings.tinyfish_enabled);
            let fc_m = match settings.resolve_firecrawl_api_key() {
                Some(k) => format!("{} ({})", mask_api_key(&k), if settings.is_firecrawl_active() { "on" } else { "off" }),
                None if settings.is_firecrawl_active() => "keyless (on)".into(),
                None => "unset".into(),
            };
            let exa_m = fmt_key(settings.resolve_exa_api_key(), settings.exa_enabled);
            let fl_m = settings.api_key_for("freellmapi").map(|k| format!("{} ({} @ {})", mask_api_key(&k), if settings.freellmapi_search_enabled { "on" } else { "off" }, settings.freellmapi_base_url())).unwrap_or_else(|| "unset".into());
            let rx_m = if settings.rustxng_enabled { "enabled (lazy local)" } else if settings.web_search_url.is_some() { "external URL" } else { "off (default)" };
            let ft = |n: usize| if n == 0 { "Unlimited".into() } else { n.to_string() };
            let provs_fmt: Vec<_> = UserSettings::ALL_PROVIDERS.iter().map(|p| {
                let lbl = UserSettings::provider_label_for(p);
                if settings.has_credential_for(p) { format!("{}{lbl}{} {}", f.bold, f.reset, f.pill("Connected", (166, 227, 161))) } else { format!("{}{lbl}{} {}", f.dim, f.reset, f.badge("Not set")) }
            }).collect();
            f.heading("Mochi Configuration");
            f.kv("Setup", setup_str); f.kv("Providers", provs_fmt.join("   "));
            f.kv("Profile", f.pill(&settings.active_profile_name(), (148, 226, 213)));
            f.kv("Web Search", format!("{}  (TinyFish: {tf_m} · Firecrawl: {fc_m} · Exa: {exa_m} · FreeLLMApi: {fl_m} · RustXNG: {rx_m})", settings.active_search_summary()));
            println!();
            for (lbl, m) in [("Companion", settings.companion_model.as_str()), ("Specifier", settings.specifier_model.as_str()), ("Executor", settings.executor_model.as_str())] { f.kv(lbl, format_role_model_badge(m, fb)); }
            f.kv("Decider", format!("{} ({:?})", format_role_model_badge(&settings.decider_model, fb), settings.decider_kind));
            f.kv("Research", format!("{} · {}", format_role_model_badge(&settings.research_model, fb), settings.active_search_summary()));
            f.kv("Enhancer", format_role_model_badge(settings.effective_enhancer_model(), fb));
            f.kv("Extensions", format!("{} · evolve={} · mcp_confirm={}", settings.extensions.enabled_sources_summary(), if settings.extensions.auto_evolve { "auto" } else { "manual" }, if settings.extensions.confirm_new_mcps { "ask" } else { "auto" }));
            f.kv("Clone", format!("{} ({} · {})", settings.clone_model, settings.clone_tune.preset.label(), if settings.clone_tune.paused { "paused" } else { "active" }));
            println!();
            f.kv("Turn Budget", format!("spec {} · exec {}", ft(settings.max_specifier_turns), ft(settings.max_executor_turns)));
            f.kv("Sandbox", format!("cmd timeout default {}s / max {}s · network={}", crate::shell::default_cmd_timeout(), settings.max_timeout_sec.unwrap_or(300), if settings.allow_network { "allow" } else { "restricted" }));
            f.kv("Context", format!("{ctx_str} · dim {} · conf {:.2}", settings.embed_dim, settings.confidence_threshold));
            f.kv("Config", cfg_path.display()); f.kv("Auth", UserSettings::auth_file_path_for(cfg_path).display()); f.kv("Data", data_dir.display());
            println!();
        }
    }
    Ok(())
}

pub fn run_update_cmd(check_only: bool) -> Result<()> {
    let f = CliFmt::auto();
    let cur = env!("CARGO_PKG_VERSION");
    f.heading("Mochi"); f.kv("Version", format!("v{cur}"));
    f.kv("Repository", "https://github.com/53gf4u1t/mochi");
    let latest_url = "https://api.github.com/repos/53gf4u1t/mochi/releases/latest";
    match crate::fs_util::shared_blocking_http().get(latest_url).header("User-Agent", format!("mochi/{cur}")).header("Accept", "application/vnd.github+json").call() {
        Ok(resp) => {
            let mut body = Vec::new();
            let _ = resp.into_body().into_reader().take(256 * 1024).read_to_end(&mut body);
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) && let Some(tag) = v.get("tag_name").and_then(|t| t.as_str()) {
                let latest_s = tag.trim_start_matches('v');
                match (semver::Version::parse(cur), semver::Version::parse(latest_s)) {
                    (Ok(cv), Ok(lv)) if lv > cv => f.warn(format!("Update available: v{cur} → v{latest_s}")),
                    (Ok(_), Ok(_)) => f.ok(format!("Up to date (latest release: v{latest_s})")),
                    _ => f.info(format!("Latest release tag: {tag}")),
                }
            }
        }
        Err(ureq::Error::StatusCode(404)) => f.info("No GitHub release published yet (track `main` branch)."),
        Err(e) if check_only => anyhow::bail!("failed to check latest release at {latest_url}: {e}"),
        Err(e) => f.warn(format!("Could not check latest release: {e}")),
    }
    if !check_only {
        f.kv("Upgrade", "curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh");
    }
    println!(); Ok(())
}

pub fn run_clone_cmd(cfg: &MochiConfig, action: CloneCommands) -> Result<()> {
    let data_dir = UserSettings::data_dir();
    let (jsonl, py_dir, pid_file) = (cfg.training_jsonl_path(), ensure_clone_runtime_dir(&data_dir)?, data_dir.join("run/clone_server.pid"));
    let uv_py = |script: &str| { let mut c = Command::new("uv"); c.args(["run", "--project"]).arg(&py_dir).arg("python").arg(py_dir.join(script)); c };
    match action {
        CloneCommands::Status => {
            let (f, bd) = (CliFmt::auto(), dataset_breakdown(&jsonl)?);
            f.heading("Local User Clone");
            f.kv("Model", format!("{}{}{}", f.accent, cfg.clone_model, f.reset));
            f.kv("Endpoint", &cfg.clone_url);
            f.kv("Dataset", format!("{} ({} records: qa={}, esc={}, contra={}, <think>={})", jsonl.display(), bd.total, bd.companion_qa, bd.escalation_verdict, bd.contradiction_resolution, bd.with_causal_think));
            println!();
            let _ = uv_py("serve_clone.py").args(["--status", "--pid-file"]).arg(&pid_file).args(["--model", &cfg.clone_model]).status();
        }
        CloneCommands::Dataset => {
            let (f, bd) = (CliFmt::auto(), dataset_breakdown(&jsonl)?);
            f.heading("Clone Training Dataset"); f.kv("File", jsonl.display());
            f.kv("Total", format!("{}{}{}", f.green, bd.total, f.reset));
            f.kv("Causal <think>", bd.with_causal_think); f.kv("Companion Q&A", bd.companion_qa);
            f.kv("Judge Verdicts", bd.escalation_verdict); f.kv("Contradictions", bd.contradiction_resolution);
            println!();
        }
        CloneCommands::Stop => if !uv_py("serve_clone.py").args(["--stop", "--pid-file"]).arg(&pid_file).status()?.success() { anyhow::bail!("serve_clone.py --stop exited non-zero"); },
        CloneCommands::Serve { dry_run, daemon, backend } => {
            let mut cmd = uv_py("serve_clone.py");
            cmd.args(["--backend", &backend, "--model", &cfg.clone_model, "--pid-file"]).arg(&pid_file);
            if let Some(ad) = &cfg.clone_adapter { cmd.args(["--adapter", ad]); }
            if daemon { cmd.arg("--daemon"); }
            if dry_run { cmd.arg("--dry-run"); }
            if !cmd.status()?.success() { anyhow::bail!("serve_clone.py exited non-zero"); }
        }
        CloneCommands::Train { dry_run, max_steps, backend } => {
            let mut cmd = uv_py("train_clone.py");
            cmd.arg("--dataset").arg(&jsonl).args(["--backend", &backend, "--model", &cfg.clone_model, "--max-steps", &max_steps.to_string()]);
            if dry_run { cmd.arg("--dry-run"); }
            if !cmd.status()?.success() { anyhow::bail!("train_clone.py exited non-zero"); }
        }
    }
    Ok(())
}

pub async fn run_rust_build_cmd(cfg: &MochiConfig, src_path: &Path, out_path: &Path) -> Result<()> {
    println!("{}", crate::agent_bridge::build_rust_binary_locally_with_spill(src_path, out_path, &cfg.cache_dir.join("probe_bins"), Some(&cfg.tool_outputs_dir())).await?);
    Ok(())
}

pub async fn run_probe_check_cmd(cfg: &MochiConfig, probe_path: &Path, case_id: Option<&str>, input: Option<&str>, batch: bool) -> Result<()> {
    let owned_stdin = if (case_id.is_some() || batch) && input.is_none() && !io::stdin().is_terminal() {
        let cap = if batch { 1024 * 1024 } else { 256 * 1024 };
        tokio::task::spawn_blocking(move || crate::fs_util::read_bounded_stdin(cap)).await.context("read stdin panicked")?
    } else { None };
    println!("{}", crate::agent_bridge::check_probe_locally_caged(probe_path, &cfg.cache_dir.join("probe_bins"), case_id, input.or(owned_stdin.as_deref()), batch, Some(&cfg.tool_outputs_dir()), Some(&cfg.workspace_dir), cfg.sandbox_enabled).await?);
    Ok(())
}

pub async fn run_probe_report(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<crate::probe::ProbeReport> {
    let spec = load_rust_probe_async_caged(spec_path.to_path_buf(), cfg.cache_dir.join("probe_bins"), Some(cfg.tool_outputs_dir()), cfg.sandbox_enabled).await?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &cfg.workspace_dir)
        .with_probes_dir(cfg.probes_dir())
        .with_tool_outputs_dir(cfg.tool_outputs_dir())
        .with_sandbox_enabled(cfg.sandbox_enabled)
        .with_redact_private(false);
    if spec.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. })) {
        let decider = ProviderChainClient::from_settings(settings, Some(&cfg.responses_url)).map(|c| Arc::new(c) as Arc<dyn LlmClient>);
        let judge = build_clone_judge(cfg, settings, decider, "probe_cli")?;
        runner.run(&spec, Some(&judge as &dyn SubjectiveEvaluator)).await
    } else {
        runner.run(&spec, None).await
    }
}

pub async fn run_probe_cmd(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<()> {
    let report = run_probe_report(cfg, settings, spec_path).await?;
    print!("{}", report.format_summary());
    if let Some(warn) = crate::probe::slow_probe_warning(report.elapsed_ms, report.outcomes.len()) {
        println!("{warn}");
    }
    if !report.all_passed() { anyhow::bail!("One or more probes failed"); }
    Ok(())
}

pub fn run_rag_cmd(cfg: &MochiConfig, settings: &UserSettings, action: RagCommands) -> Result<()> {
    let (dim, f) = (effective_embed_dim(settings), CliFmt::auto());
    let mut store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), dim)?;
    match action {
        RagCommands::Stats => {
            let s = store.stats()?;
            f.heading("RAG Memory Store (USearch LSM-HNSW + FTS5 + SQLite WAL)");
            f.kv("Database", format!("{} ({} B)", cfg.rag_db_path().display(), s.db_bytes));
            f.kv("Vector Index", format!("{} ({} B)", cfg.rag_index_path().display(), s.base_index_bytes));
            f.kv("Messages", format!("{} (base_mmap={}, delta_ram={})", s.total_messages, s.base_vectors, s.delta_vectors));
            f.kv("Dim / SIMD", format!("{} / {}", s.dim, s.hardware_accel));
            f.kv("Index RAM", format!("{} B", s.memory_usage_bytes));
            println!();
        }
        RagCommands::Compact => {
            let (merged, s) = (store.compact_index()?, store.stats()?);
            f.ok(format!("Compacted {merged} delta vectors into {} (base_mmap={}, delta_ram={}, {} B)", cfg.rag_index_path().display(), s.base_vectors, s.delta_vectors, s.base_index_bytes));
        }
        RagCommands::Add { prompt, verdict, reasoning, source, project, chat } => {
            let rowid = store.add_message(&SharedEmbedder::default_shared(dim), &project, &chat, &prompt, &verdict, &reasoning, &source)?;
            f.ok(format!("Added RAG message #{rowid} [{project} / {chat}] (total={})", store.count()?));
        }
        RagCommands::Query { text, top_k, project } => {
            let (confidence, hits) = store.confidence_score_scoped(&SharedEmbedder::default_shared(dim), &text, top_k, project.as_deref())?;
            f.heading(&format!("RAG Query · \"{text}\""));
            f.kv("Scope", project.as_deref().unwrap_or("global"));
            f.kv("Confidence", format!("{}{confidence:.4}{} (threshold {:.2} · {} messages)", if confidence >= cfg.confidence_threshold { f.green } else { f.peach }, f.reset, cfg.confidence_threshold, store.count()?));
            println!();
            for (idx, h) in hits.iter().enumerate() {
                let lex = if h.lexical_match { "+fts" } else { "" };
                println!("  {}{:>2}.{} {}[sim={:.3} hyb={:.3}{lex}]{} {}{}/{} {} {}{}{} → {}", f.accent, idx + 1, f.reset, f.dim, h.similarity, h.hybrid_score, f.reset, f.blue, h.example.project, h.example.chat_id, f.reset, f.bold, h.example.verdict, f.reset, h.example.prompt);
            }
            println!();
        }
    }
    Ok(())
}

pub async fn run_headless_cmd(cfg: &MochiConfig, settings: &UserSettings, task: &str, specs_in: &[PathBuf], parallel: bool, auto_spec: bool, log_out: Option<&Path>) -> Result<()> {
    let sys_log = global_log();
    if let Some(p) = log_out { sys_log.add_mirror(p.to_path_buf())?; }
    let (mut cur_settings, mut cur_cfg) = (settings.clone(), cfg.clone());
    loop {
        let started = Instant::now();
        let chain = ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.responses_url)).context("No provider credentials found. Run `mochi auth login` or `mochi setup`.")?;
        let counter = Arc::new(
            SystemLogLlmClient::with_shared_and_log(Arc::new(chain), Arc::new(Mutex::new(TokenUsageTotals::default())), Arc::clone(&sys_log))
                .with_run_context(started, cur_cfg.executor_model.clone(), cur_cfg.conversation_dir.clone(), cur_cfg.project_id.clone(), cur_cfg.conversation_id.clone()),
        );
        let (llm, approver) = (counter.clone() as Arc<dyn LlmClient>, terminal_or_deny_approver(&cur_cfg, !auto_spec));
        let spec_t0 = Instant::now();
        let (loaded_res, active_hub, fast_done): (Result<Vec<(Option<PathBuf>, _)>>, _, _) = if specs_in.is_empty() {
            let mut companion = Companion::new(cur_cfg.clone(), Arc::clone(&llm), None).with_headless(true).with_approver(Arc::clone(&approver));
            let res = companion.run_headless_plan(task, |ev| {
                match ev {
                    PlanEvent::TurnStarted { turn, meter } => println!("[plan] Turn {turn}: {meter}"),
                    PlanEvent::HardeningStarted { probes } => println!("[plan] Authoring {} probe(s): {}", probes.len(), probes.join(", ")),
                    PlanEvent::FastPathStarted { summary } => println!("[plan] Fast path: {summary}"),
                    PlanEvent::FastPathReviewing { failing_count } => println!("[plan] Fast path reviewing {failing_count} regression(s)"),
                    PlanEvent::ValidationFailed { errors } => println!("[plan] Validation failed: {}", errors.join(" | ")),
                    PlanEvent::Finished { summary, probes_found } => println!("[plan] Done ({probes_found} probe(s)): {summary}"),
                    _ => {}
                }
                let _ = io::stdout().flush();
            }).await.map(|(_, ps)| ps.into_iter().map(|(p, s)| (Some(p), s)).collect());
            (res, companion.take_probe_hub(), companion.take_fast_path_summary())
        } else {
            let (specs_owned, cache_bins, sandbox) = (specs_in.to_vec(), cur_cfg.cache_dir.join("probe_bins"), cur_cfg.sandbox_enabled);
            let res = tokio::task::spawn_blocking(move || {
                specs_owned.into_iter().map(|p| load_rust_probe_caged(&p, &cache_bins, None, sandbox).map(|s| (Some(p), s))).collect()
            }).await.context("load probes panicked")?;
            (res, None, None)
        };
        let spec_ms = spec_t0.elapsed().as_millis() as u64;
        let loaded = match loaded_res {
            Ok(v) => v,
            Err(e) => {
                if !auto_spec && let Some(next_s) = prompt_model_error_recovery(&cur_settings, ModelRole::Specifier, &e) { cur_cfg = cur_cfg.with_settings(&next_s); cur_settings = next_s; continue; }
                counter.emit_summary(format!("error: {e}"), cur_cfg.executor_model.clone(), 0, 0, 0, 0, started, spec_ms, 0, &cur_cfg.conversation_dir);
                return Err(e);
            }
        };
        let (probes_total, exec_t0) = (loaded.len(), Instant::now());
        let specs_for_report: Vec<crate::probe::ProbeSpec> = loaded.iter().map(|(_, s)| s.clone()).collect();
        let mut judge_for_report: Option<Arc<dyn SubjectiveEvaluator>> = None;
        let exec_res: Result<(String, String, usize, usize, usize)> = if let Some(msg) = fast_done {
            println!("{msg}"); Ok(("done".into(), msg, 1, 0, probes_total))
        } else {
            let (hub, specifier, judge) = prepare_probe_exec(&cur_cfg, &cur_settings, &llm, active_hub, &loaded, specs_in.is_empty());
            judge_for_report = judge.clone();
            if should_use_worktrees(&cur_cfg.workspace_dir, loaded.len(), parallel) {
                let (mut tot_t, mut tot_p, mut passed, mut escalated) = (0, 0, 0, false);
                let mut wt_notes = Vec::new();
                let wt_ev: WorktreeEventCb = Arc::new(|pname, ev| {
                    if let ExecutorEvent::TurnStarted { turn, meter } = ev {
                        println!("[{pname}] Turn {turn}: {meter}");
                        let _ = io::stdout().flush();
                    }
                });
                run_parallel_worktrees(&cur_cfg, Arc::clone(&llm), loaded, judge, specifier, task, 4, Some(approver), Some(hub), Some(wt_ev)).await.map(|rs| {
                    for r in rs {
                        println!("[worktree {}] branch={} merged={} outcome={:?} conflict={:?}", r.probe_name, r.branch, r.merged, r.outcome, r.merge_conflict);
                        match &r.outcome {
                            ExecutorOutcome::Done { summary, turns, self_prunes, .. } => {
                                tot_t += turns; tot_p += self_prunes;
                                if r.merged { passed += 1; }
                                wt_notes.push(format!("{}: {summary}", r.probe_name));
                            }
                            ExecutorOutcome::EscalatedToUser { turns, .. } => {
                                tot_t += turns;
                                if !escalated && let Some((esc, _)) = escalation_from_outcome(&r.outcome) {
                                    let mut st = PendingCliState::load(&cur_cfg);
                                    st.pending_escalation = Some(SavedEscalation::from_pending(esc));
                                    let _ = st.save(&cur_cfg);
                                }
                                wt_notes.push(format!("{}: escalated to user", r.probe_name));
                                escalated = true;
                            }
                            ExecutorOutcome::MaxTurnsReached { turns } => {
                                tot_t += turns;
                                wt_notes.push(format!("{}: reached max_turns={turns}", r.probe_name));
                            }
                        }
                    }
                    let status = if passed == probes_total { "done" } else if escalated { "escalated" } else { "partial" };
                    let summary_txt = if wt_notes.is_empty() { format!("Parallel worktrees finished ({passed}/{probes_total} merged)") } else { wt_notes.join("\n") };
                    (status.into(), summary_txt, tot_t, tot_p, passed)
                })
            } else {
                let mut executor = build_executor(&cur_cfg, &llm, &specifier, judge, approver, &loaded, hub);
                let conv_id = cur_cfg.conversation_id.as_deref().unwrap_or("default");
                match executor.run(task, &mut |ev| if let ExecutorEvent::TurnStarted { turn, meter } = ev { println!("Turn {turn}: {meter}"); }).await {
                    Ok(ExecutorOutcome::Done { summary, turns, self_prunes, .. }) => { println!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"); Ok(("done".into(), summary, turns, self_prunes, probes_total)) }
                    Ok(out @ ExecutorOutcome::EscalatedToUser { .. }) => {
                        let (esc, turns) = escalation_from_outcome(&out).expect("escalated");
                        let mut st = PendingCliState::load(&cur_cfg);
                        st.pending_escalation = Some(SavedEscalation::from_pending(esc.clone()));
                        let _ = st.save(&cur_cfg);
                        println!("ESCALATED ({} {}/{}) at turn {turns}: {}\nDetail: {}", esc.kind, esc.probe_name, esc.request_id, esc.question, esc.contradiction);
                        if !auto_spec && io::stdin().is_terminal() {
                            print!("Resolution/Verdict + reasoning (Enter to skip): "); io::stdout().flush()?;
                            let line = tokio::task::spawn_blocking(|| -> Result<String> {
                                let mut s = String::new();
                                io::stdin().read_line(&mut s)?;
                                Ok(s)
                            }).await.context("read resolution panicked")??;
                            if !line.trim().is_empty() { record_contradiction_resolution(None, &cur_cfg.training_jsonl_path(), &cur_cfg.project_name, conv_id, &esc.question, &esc.contradiction, line.trim(), line.trim())?; }
                        }
                        Ok(("escalated".into(), format!("Escalated ({} {}/{}): {}", esc.kind, esc.probe_name, esc.request_id, esc.question), turns, 0, 0))
                    }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => { println!("Stopped at max_turns={turns}"); Ok(("max_turns".into(), format!("Stopped at max_turns={turns}"), turns, 0, 0)) }
                    Err(e) => Err(e),
                }
            }
        };
        let exec_ms = exec_t0.elapsed().as_millis() as u64;
        match exec_res {
            Ok((outcome_s, run_summary_text, turns, self_prunes, probes_passed)) => {
                let usage = counter.snapshot();
                let escalated = outcome_s == "escalated";
                let tel = crate::report::RunTelemetrySnapshot {
                    turns,
                    wall_ms: started.elapsed().as_millis() as u64,
                    input_tokens: usage.input_tokens,
                    cached_tokens: usage.cached_tokens,
                    cache_hit_pct: usage.cache_hit_pct(),
                    output_tokens: usage.output_tokens,
                    reasoning_tokens: usage.reasoning_tokens,
                    cost_usd: usage.cost_usd,
                    self_prunes: self_prunes.max(usage.self_prunes),
                    model: cur_cfg.executor_model.clone(),
                };
                match crate::report::finalize_run_walkthrough(
                    &cur_cfg, task.to_string(), run_summary_text, escalated, false, &specs_for_report, judge_for_report, tel,
                ).await {
                    Ok(rep) => println!("[report] {} ({}/{} probes, {} visual proofs) · {}", rep.verdict.label(), rep.probes_passed(), rep.probes.len(), rep.visual_proof_count(), rep.html_path.display()),
                    Err(e) => eprintln!("[report] Warning: failed to generate walkthrough report: {e:#}"),
                }
                counter.emit_summary(outcome_s, cur_cfg.executor_model.clone(), turns, self_prunes, probes_total, probes_passed, started, spec_ms, exec_ms, &cur_cfg.conversation_dir);
                return Ok(());
            }
            Err(e) => {
                if !auto_spec && let Some(next_s) = prompt_model_error_recovery(&cur_settings, ModelRole::Executor, &e) { cur_cfg = cur_cfg.with_settings(&next_s); cur_settings = next_s; continue; }
                counter.emit_summary(format!("error: {e}"), cur_cfg.executor_model.clone(), 0, 0, probes_total, 0, started, spec_ms, exec_ms, &cur_cfg.conversation_dir);
                return Err(e);
            }
        }
    }
}

/// Surfaces the exact failing `(role, provider, model)` error and, when interactive, offers recovery choices.
pub fn prompt_model_error_recovery(settings: &UserSettings, role: ModelRole, err: &anyhow::Error) -> Option<UserSettings> {
    let (f, (prov, bare)) = (CliFmt::stderr(), parse_model_ref(settings.model_for_role(role), settings.active_provider()));
    eprintln!();
    f.err(format!("{} error ({bare} on {}): {err}", role.label(), UserSettings::provider_label_for(prov)));
    if !io::stdin().is_terminal() {
        eprintln!("  To switch profile: mochi profile use <name>  (or `mochi config set --{}-model <provider>:<model>`)", role.label().to_ascii_lowercase());
        return None;
    }
    eprintln!("  [1] Change {} model only   [2] Switch Profile   [3] Retry same model   [4] Stop", role.label());
    let read_err = |prompt: &str| -> Option<String> { eprint!("{prompt}"); let _ = io::stderr().flush(); let mut s = String::new(); io::stdin().read_line(&mut s).ok().map(|_| s) };
    match read_err("  Choose [1/2/3/4]: ")?.trim().to_ascii_lowercase().as_str() {
        "1" | "m" | "model" => {
            let m = read_err(&format!("  New {} model (<provider>:<model>, e.g. openrouter:z-ai/glm-5.1, opencode:muse-ember-1.1-free, or freellmapi:auto): ", role.label()))?;
            let raw = m.trim();
            if raw.is_empty() { return None; }
            let normalized = if raw.contains(':') { raw.to_string() } else { format_model_ref(prov, raw) };
            let mut next = settings.clone();
            next.set_model_for_role(role, normalized.clone());
            if let Err(se) = next.save_to(UserSettings::config_file_path()) { f.err(format!("Failed to save config: {se}")); return None; }
            eprintln!("  Updated {} model to {normalized}.", role.label());
            Some(next)
        }
        "2" | "p" | "profile" => {
            let profiles = settings.available_profiles();
            for (i, (name, _)) in profiles.iter().enumerate() { eprintln!("    {}. {name}", i + 1); }
            let raw = read_err("  Profile name or number: ")?;
            let raw = raw.trim();
            let picked = raw.parse::<usize>().ok().and_then(|n| n.checked_sub(1)).and_then(|i| profiles.get(i).map(|(n, _)| n.clone())).unwrap_or_else(|| raw.to_string());
            let mut next = settings.clone();
            match next.apply_profile(&picked) {
                Ok(applied) => {
                    if let Err(se) = next.save_to(UserSettings::config_file_path()) { f.err(format!("Failed to save config: {se}")); return None; }
                    eprintln!("  Switched to profile '{applied}'.");
                    Some(next)
                }
                Err(e) => { f.err(e.to_string()); None }
            }
        }
        "3" | "r" | "retry" => Some(settings.clone()),
        _ => None,
    }
}

pub async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let (f, mut cur_settings) = (CliFmt::auto(), settings.clone());
    loop {
        let cur_cfg = cfg.clone().with_settings(&cur_settings);
        let Some(raw_client) = ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.responses_url)) else {
            anyhow::bail!("No provider credentials configured. Run `mochi setup` or `mochi auth login`.");
        };
        let client = SystemLogLlmClient::new(Arc::new(raw_client));
        f.heading(&format!("Provider Smoke Test · {}", cur_settings.active_profile_name()));
        let mut failed: Option<(ModelRole, anyhow::Error)> = None;
        for (role, model) in [(ModelRole::Companion, cur_cfg.companion_model.as_str()), (ModelRole::Executor, cur_cfg.executor_model.as_str())] {
            let sid = format!("mochi:cli:smoke:smoke:{}", role.label().to_ascii_lowercase());
            print!("  {}◆{} {}{:<10}{} {}{:<36}{} →  ", f.accent, f.reset, f.bold, role.label(), f.reset, f.blue, model, f.reset);
            let _ = io::stdout().flush();
            let streamed_any = Arc::new(AtomicBool::new(false));
            let sa = Arc::clone(&streamed_any);
            let on_delta: crate::llm::TextDeltaCallback = Arc::new(move |delta: &str| { sa.store(true, Ordering::Relaxed); print!("{}", delta.replace('\n', " ")); let _ = io::stdout().flush(); });
            match client.respond(ResponseRequest::new(model, &[ResponseItem::user("Reply with OK")]).with_session_id(&sid).with_on_text_delta(on_delta)).await {
                Ok(resp) => {
                    if !streamed_any.load(Ordering::Relaxed) { print!("{}", resp.output_text().trim()); }
                    println!("  {}({} · tok={}/{} cached={} ${:.5}){}", f.dim, resp.model, resp.input_tokens, resp.output_tokens, resp.cached_tokens, resp.cost_usd, f.reset);
                }
                Err(e) => { println!(); failed = Some((role, e)); break; }
            }
        }
        if let Some((role, err)) = failed {
            if let Some(next_s) = prompt_model_error_recovery(&cur_settings, role, &err) { cur_settings = next_s; continue; }
            return Err(err);
        }
        println!();
        return Ok(());
    }
}

pub async fn run_learn_cmd(cfg: &MochiConfig, settings: &UserSettings, focus: Option<&str>) -> Result<()> {
    let f = CliFmt::auto();
    let chain = ProviderChainClient::from_settings(settings, Some(&cfg.responses_url))
        .context("No provider credentials configured. Run `mochi auth login` or `mochi setup`.")?;
    let llm: Arc<dyn LlmClient> = Arc::new(
        SystemLogLlmClient::with_shared_and_log(Arc::new(chain), Arc::new(Mutex::new(TokenUsageTotals::default())), global_log())
            .with_run_context(Instant::now(), cfg.enhancer_model.clone(), cfg.conversation_dir.clone(), cfg.project_id.clone(), cfg.conversation_id.clone()),
    );
    f.info("Running SystemEnhancer `/learn` review on active conversation...");
    let outcome = crate::ext_maintainer::run_learn_from_conversation(cfg, llm, focus).await?;
    f.ok(outcome);
    Ok(())
}

pub fn run_log_cmd(tail: usize, kind: Option<&str>, agent: Option<&str>, summary: bool, json_out: bool, file: Option<&Path>) -> Result<()> {
    let path = file.map(PathBuf::from).unwrap_or_else(|| default_log_path(&UserSettings::data_dir()));
    if summary {
        let agg = summarize_system_log_file(&path, kind, agent)?;
        if json_out { println!("{}", serde_json::to_string_pretty(&agg)?); return Ok(()); }
        let (f, u64v, gs) = (CliFmt::auto(), |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or(0), &agg["guard_summary"]);
        f.heading("Mochi System Log Summary"); f.kv("File", path.display()); f.kv("Events", u64v(&agg, "total_events"));
        if let Some(ms) = agg["startup_ms"].as_u64() { f.kv("Last startup", format!("{ms}ms")); }
        f.kv("LLM / Decider", format!("{} LLM calls · {} Decider calls · {} in ({:.1}% cached) · {} out · ${:.4}", u64v(&agg, "llm_calls"), u64v(&agg, "decider_calls"), u64v(&agg, "input_tokens"), agg["cache_hit_pct"].as_f64().unwrap_or(0.0), u64v(&agg, "output_tokens"), agg["cost_usd"].as_f64().unwrap_or(0.0)));
        f.kv("ToolGuard", format!("{} checks · {} allowed · {} stage1 blocked · {} stage2 blocked", u64v(gs, "total_checks"), u64v(gs, "allowed"), u64v(gs, "stage1_blocked"), u64v(gs, "stage2_blocked")));
        if let Some(modes) = gs["by_mode_failures"].as_object() && !modes.is_empty() { f.kv("Guard modes", modes.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")); }
        println!(); return Ok(());
    }
    let events = read_system_log_filtered(&path, kind, agent, if tail == 0 { None } else { Some(tail) })?;
    if json_out { for ev in &events { println!("{}", serde_json::to_string(ev)?); } return Ok(()); }
    if events.is_empty() { CliFmt::auto().info(format!("No matching system log events in {}", path.display())); return Ok(()); }
    for ev in &events {
        let detail = match &ev.kind {
            SystemEventKind::Startup { mode, init_ms, settings_ms, .. } => format!("mode={mode} init={init_ms}ms settings={settings_ms}ms"),
            SystemEventKind::Shutdown { exit_code, wall_ms, resources } => format!("exit={exit_code} wall={wall_ms}ms rss={:.1}MB", resources.self_peak_rss_mb),
            SystemEventKind::CliCommand { command, ok, duration_ms, detail } => format!("{command} ok={ok} {duration_ms}ms {detail}"),
            SystemEventKind::TuiEvent { action, tab, detail } => format!("{action} [{tab}] {detail}"),
            SystemEventKind::SettingsChanged { field, old_summary, new_summary, source } => format!("{field}: {old_summary} -> {new_summary} ({source})"),
            SystemEventKind::AuthEvent { provider, action, ok, detail } => format!("{provider} {action} ok={ok} {detail}"),
            SystemEventKind::DownloadEvent { target, status, bytes, duration_ms, .. } => format!("{target} {status} {bytes}B {duration_ms}ms"),
            SystemEventKind::ExtensionEvent { action, kind, name, ok, detail } => format!("{action} {kind}:{name} ok={ok} {detail}"),
            SystemEventKind::SandboxEvent { command, denied_paths, denied_network, decision, .. } => format!("{decision} denied_paths={denied_paths} net={denied_network} cmd={}", command.chars().take(60).collect::<String>()),
            SystemEventKind::ToolGuard(g) => format!("tool={} stage={} {} scores={:?} {}ms {}", g.tool, g.stage, if g.passed { "ALLOW" } else { "BLOCK" }, g.scores, g.latency_ms, if g.failed_modes.is_empty() { String::new() } else { format!("failed={:?}", g.failed_modes) }),
            SystemEventKind::LlmCall(c) => format!("model={} in={} cached={}({:.0}%) out={} {}ms ${:.4}{}", c.model, c.input_tokens, c.cached_tokens, c.cache_hit_pct, c.output_tokens, c.latency_ms, c.cost_usd, c.error.as_deref().map(|e| format!(" err={e}")).unwrap_or_default()),
            SystemEventKind::DeciderCall { model, mode_count, latency_ms, scores, backend, .. } => format!("{backend} model={model} modes={mode_count} {latency_ms}ms scores={scores:?}"),
            SystemEventKind::ToolExec { tool, ok, duration_ms, out_chars, withheld_budget, .. } => format!("{tool} ok={ok} {duration_ms}ms out={out_chars}c{}", if *withheld_budget { " [budget_withheld]" } else { "" }),
            SystemEventKind::RunSummary(s) => format!("outcome={} turns={} probes={}/{} llm={} decider={} cached={:.1}% cost=${:.4} wall={:.1}s", s.outcome, s.turns, s.probes_passed, s.probes_total, s.llm_calls, s.decider_calls, s.cache_hit_pct, s.cost_usd, s.wall_sec),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        println!("{} {:<18} {:<14} {}", ev.ts, ev.kind.kind_name(), ev.kind.agent_name().unwrap_or("-"), detail);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_stats_cmd(
    data_dir: &Path, workspace: &Path, project_only: bool, range: &str,
    json_out: bool, card: bool, export: Option<&Path>, open_after: bool,
) -> Result<()> {
    use crate::usage_card::{export_share_card, render_cli_dashboard, render_share_card_text};
    use crate::usage_stats::{UsageFilter, UsageRange, load_usage_report};
    let parsed_range = UsageRange::parse(range)?;
    let (project_id, scope_label) = if project_only {
        let store = crate::session::SessionStore::new(data_dir.to_path_buf());
        let canon_ws = crate::session::canonicalize_abs(workspace);
        match store.list_projects()?.into_iter().find(|p| crate::session::canonicalize_abs(&p.root_path) == canon_ws) {
            Some(p) => (Some(p.id), Some(p.name)),
            None => {
                let name = canon_ws.file_name().and_then(|n| n.to_str()).unwrap_or("workspace").to_string();
                (Some(format!("__missing__:{}", canon_ws.display())), Some(name))
            }
        }
    } else {
        (None, None)
    };
    let report = load_usage_report(data_dir, UsageFilter { range: parsed_range, project_id, scope_label, today: None })?;
    let f = CliFmt::auto();
    let mut exported_path: Option<PathBuf> = None;
    if let Some(dest) = export {
        let saved = export_share_card(&report, dest)?;
        if !json_out { f.ok(format!("Exported usage share card to {}", saved.display())); }
        exported_path = Some(saved);
    } else if open_after {
        let dest = data_dir.join("exports").join(format!("mochi-usage-{}.svg", report.range.short_label().to_ascii_lowercase()));
        let saved = export_share_card(&report, &dest)?;
        if !json_out { f.ok(format!("Saved shareable SVG card to {}", saved.display())); }
        exported_path = Some(saved);
    }
    if open_after && let Some(ref p) = exported_path {
        open::that(p).with_context(|| format!("open {}", p.display()))?;
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if card {
        print!("{}", render_share_card_text(&report));
    } else if export.is_none() || open_after {
        print!("{}", render_cli_dashboard(&report, cli_color_enabled()));
    }
    Ok(())
}

pub async fn run_report_cmd(
    cfg: &MochiConfig, run_id: Option<&str>, list: bool, open_after: bool,
    verify: bool, export: Option<&Path>, json_out: bool,
) -> Result<()> {
    use crate::report::{
        export_walkthrough, list_walkthroughs, load_latest_walkthrough, load_walkthrough,
        render_walkthrough_terminal, verify_walkthrough_live,
    };
    let f = CliFmt::auto();
    if list {
        let entries = list_walkthroughs(&cfg.conversation_dir)?;
        if json_out { println!("{}", serde_json::to_string_pretty(&entries)?); return Ok(()); }
        if entries.is_empty() {
            f.info(format!("No walkthrough reports yet for conversation '{}'.", cfg.conversation_title));
            return Ok(());
        }
        f.heading(&format!("Walkthrough Reports · {}", cfg.conversation_title));
        for e in &entries {
            println!("  {:<26} [{:<13}]  probes {}/{} · {} proof(s)  {}", e.run_id, e.verdict.label(), e.probes_passed, e.probes_total, e.visual_proofs, e.goal_preview);
        }
        println!();
        return Ok(());
    }
    let report = match run_id {
        Some(id) => load_walkthrough(&cfg.conversation_dir, id)?,
        None => match load_latest_walkthrough(&cfg.conversation_dir)? {
            Some(r) => r,
            None => {
                if json_out { println!("null"); } else { f.info(format!("No walkthrough report yet for conversation '{}'. Run a task first.", cfg.conversation_title)); }
                return Ok(());
            }
        },
    };
    let mut exported_html: Option<PathBuf> = None;
    if let Some(dest) = export {
        let saved = export_walkthrough(&report, dest)?;
        if !json_out { f.ok(format!("Exported walkthrough report to {}", saved.display())); }
        if saved.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("html")) {
            exported_html = Some(saved);
        } else if saved.is_dir() && saved.join("walkthrough.html").is_file() {
            exported_html = Some(saved.join("walkthrough.html"));
        }
    }
    if open_after {
        let target = exported_html.as_ref().unwrap_or(&report.html_path);
        open::that(target).with_context(|| format!("open {}", target.display()))?;
    }
    if verify {
        let live = verify_walkthrough_live(&report, &cfg.probes_dir(), &cfg.cache_dir, cfg.sandbox_enabled).await?;
        if json_out {
            println!("{}", serde_json::to_string_pretty(&live)?);
        } else {
            let status = if live.matches_report && live.all_passed_now {
                f.pill("MATCHES REPORT", (166, 227, 161))
            } else {
                f.pill("DRIFTED", (243, 139, 168))
            };
            f.heading(&format!("Live Report Verification · {}", report.run_id));
            f.kv("Status", status);
            for p in &live.probes {
                let tag = if p.missing { "MISSING" } else if p.live_passed { "PASS" } else { "FAIL" };
                let hash_note = if p.source_hash_matched { "hash=ok" } else { "hash=DRIFTED" };
                println!("  [{tag:<7}] {:<24} ({hash_note})  {}", p.name, p.detail);
            }
            println!();
        }
        if !live.matches_report || !live.all_passed_now {
            anyhow::bail!("live verification drifted from recorded report '{}'", report.run_id);
        }
        return Ok(());
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if export.is_none() || open_after {
        print!("{}", render_walkthrough_terminal(&report, cli_color_enabled()));
    }
    Ok(())
}
