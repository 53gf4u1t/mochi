use crate::{
    banner::{CliFmt, cli_color_enabled},
    cache::SpecCache,
    cli_stateful::PendingCliState,
    clone::{build_clone_judge, effective_embed_dim},
    clone_data::dataset_breakdown,
    config::{DeciderKind, MochiConfig, ModelRole, PERSONA_WRITING_GUIDE, UserSettings, format_model_ref, load_persona, mask_api_key, parse_model_ref, save_persona},
    executor::ExecutorEvent,
    executor_pool::{ExecutorPool, FinalizeOutcome, PoolEvent},
    llm::{LlmClient, ResponseItem, ResponseRequest},
    model_picker::format_role_model_badge,
    probe::{CheckKind, SubjectiveEvaluator},
    probe_runner::ProbeRunner,
    provider_chain::{ProviderChainClient, format_provider_chain},
    rag::RagStore,
    ragd::SharedEmbedder,
    rust_probe::{load_rust_probe_async_caged, load_rust_probe_caged},
    sandbox::terminal_or_deny_approver,
    setup::{check_readiness, ensure_clone_runtime_dir},
    specifier::{Specifier, SpecifierEvent},
    system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals, default_log_path, global_log, read_system_log_filtered, summarize_system_log_file},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::{fs, io::{self, IsTerminal, Read, Write}, path::{Path, PathBuf}, process::Command, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, time::Instant};

#[derive(Subcommand)]
pub enum ProfileCommands {
    #[command(about = "List all saved Model Profiles")] List,
    #[command(about = "Switch all 5 role models at once to a Profile")] Use { name: String },
    #[command(about = "Create a new named Profile seeded from the current role models")] Create { name: String },
    #[command(about = "Save (create or update) the current 5 role models + decider kind as a named Profile")] Save { name: String },
    #[command(about = "Rename an existing Profile")] Rename { old: String, new: String },
    #[command(about = "Delete a saved Profile (cannot delete the last remaining profile)")] Delete { name: String },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ConfigCommands {
    Show, Path, Reset,
    Set {
        #[arg(long)] profile: Option<String>, #[arg(long)] provider: Option<String>, #[arg(long)] api_key: Option<String>,
        #[arg(long)] specifier_model: Option<String>, #[arg(long)] hardener_model: Option<String>, #[arg(long)] executor_model: Option<String>,
        #[arg(long)] decider_model: Option<String>, #[arg(long)] decider_kind: Option<String>, #[arg(long)] research_model: Option<String>,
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
    if t == "." || t.contains('/') || t.ends_with(".rs") { probe_slug_from_path(Path::new(t)) } else { Some(t.to_string()) }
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

fn save_pending_escalation(cfg: &MochiConfig, esc: crate::clone::JudgeEscalation) {
    let mut st = PendingCliState::load(cfg);
    st.pending_escalation = Some(esc);
    let _ = st.save(cfg);
}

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
                for (lbl, m) in [("Specifier", prof.specifier_model.as_str()), ("Hardener ", prof.effective_hardener_model()), ("Executor ", prof.executor_model.as_str()), ("Decider  ", prof.decider_model.as_str()), ("Research ", prof.research_model.as_str())] { println!("    {}{lbl}{}  {}", f.dim, f.reset, format_role_model_badge(m, fb)); }
                println!();
            }
        }
        ProfileCommands::Use { name } => {
            let applied = next.apply_profile(&name).map_err(|e| anyhow::anyhow!("{e}. Run `mochi profile list` to inspect available profiles."))?;
            next.save_to(cfg_path)?; f.ok(format!("Switched to profile '{applied}'"));
            let fb = next.active_provider();
            for (lbl, m) in [("Specifier", next.specifier_model.as_str()), ("Hardener", next.effective_hardener_model()), ("Executor", next.executor_model.as_str()), ("Decider", next.decider_model.as_str()), ("Research", next.research_model.as_str())] { f.kv(lbl, format_role_model_badge(m, fb)); }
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
            let (target, was_empty) = (provider.unwrap_or_else(|| next.provider.clone()), !next.has_any_credential());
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
            profile, provider, api_key, specifier_model, hardener_model, executor_model, decider_model, decider_kind,
            research_model, web_search_url, tinyfish_api_key, enable_tinyfish, disable_tinyfish,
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
            for (dst, src) in [(&mut next.specifier_model, specifier_model), (&mut next.hardener_model, hardener_model), (&mut next.executor_model, executor_model), (&mut next.decider_model, decider_model), (&mut next.research_model, research_model)] {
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
            f.kv("Providers", format_provider_chain(&next)); f.kv("Profile", next.active_profile_name());
            f.kv("Models", format!("{} · {} · {}", format_role_model_badge(&next.specifier_model, fb), format_role_model_badge(next.effective_hardener_model(), fb), format_role_model_badge(&next.executor_model, fb)));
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
            f.kv("Setup", setup_str); f.kv("Providers", provs_fmt.join("   ")); f.kv("Profile", f.pill(&settings.active_profile_name(), (148, 226, 213)));
            f.kv("Web Search", format!("{}  (TinyFish: {tf_m} · Firecrawl: {fc_m} · Exa: {exa_m} · FreeLLMApi: {fl_m} · RustXNG: {rx_m})", settings.active_search_summary()));
            println!();
            for (lbl, m) in [("Specifier", settings.specifier_model.as_str()), ("Hardener", settings.effective_hardener_model()), ("Executor", settings.executor_model.as_str())] { f.kv(lbl, format_role_model_badge(m, fb)); }
            f.kv("Decider", format!("{} ({:?})", format_role_model_badge(&settings.decider_model, fb), settings.decider_kind));
            f.kv("Research", format!("{} · {}", format_role_model_badge(&settings.research_model, fb), settings.active_search_summary()));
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
    let (f, cur, latest_url) = (CliFmt::auto(), env!("CARGO_PKG_VERSION"), "https://api.github.com/repos/53gf4u1t/mochi/releases/latest");
    f.heading("Mochi"); f.kv("Version", format!("v{cur}")); f.kv("Repository", "https://github.com/53gf4u1t/mochi");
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
    if !check_only { f.kv("Upgrade", "curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh"); }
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
            f.kv("Dataset", format!("{} ({} records: qa={}, esc={}, <think>={})", jsonl.display(), bd.total, bd.specifier_qa, bd.escalation_verdict, bd.with_causal_think));
            println!();
            let _ = uv_py("serve_clone.py").args(["--status", "--pid-file"]).arg(&pid_file).args(["--model", &cfg.clone_model]).status();
        }
        CloneCommands::Dataset => {
            let (f, bd) = (CliFmt::auto(), dataset_breakdown(&jsonl)?);
            f.heading("Clone Training Dataset"); f.kv("File", jsonl.display()); f.kv("Total", format!("{}{}{}", f.green, bd.total, f.reset));
            f.kv("Causal <think>", bd.with_causal_think); f.kv("Specifier Q&A", bd.specifier_qa); f.kv("Judge Verdicts", bd.escalation_verdict);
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
        .with_probes_dir(cfg.probes_dir()).with_tool_outputs_dir(cfg.tool_outputs_dir()).with_sandbox_enabled(cfg.sandbox_enabled).with_redact_private(false);
    if spec.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. })) {
        let decider = ProviderChainClient::from_settings(settings, Some(&cfg.responses_url)).map(|c| Arc::new(c) as Arc<dyn LlmClient>);
        let judge = build_clone_judge(cfg, settings, decider, "probe_cli")?;
        runner.run(&spec, Some(&judge as &dyn SubjectiveEvaluator)).await
    } else { runner.run(&spec, None).await }
}

pub async fn run_probe_cmd(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<()> {
    let report = run_probe_report(cfg, settings, spec_path).await?;
    print!("{}", report.format_summary());
    if let Some(warn) = crate::probe::slow_probe_warning(report.elapsed_ms, report.outcomes.len()) { println!("{warn}"); }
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

pub async fn run_headless_cmd(cfg: &MochiConfig, settings: &UserSettings, task: &str, specs_in: &[PathBuf], _parallel: bool, auto_spec: bool, log_out: Option<&Path>) -> Result<()> {
    let sys_log = global_log();
    if let Some(p) = log_out { sys_log.add_mirror(p.to_path_buf())?; }
    let (mut cur_settings, mut cur_cfg) = (settings.clone(), cfg.clone());
    loop {
        let started = Instant::now();
        let chain = ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.responses_url)).context("No provider credentials found. Run `mochi auth login` or `mochi setup`.")?;
        let usage_totals = Arc::new(Mutex::new(TokenUsageTotals::default()));
        let counter = Arc::new(
            SystemLogLlmClient::with_shared_and_log(Arc::new(chain), Arc::clone(&usage_totals), Arc::clone(&sys_log))
                .with_run_context(started, cur_cfg.specifier_model.clone(), cur_cfg.conversation_dir.clone(), cur_cfg.project_id.clone(), cur_cfg.conversation_id.clone()),
        );
        let (llm, approver) = (counter.clone() as Arc<dyn LlmClient>, terminal_or_deny_approver(&cur_cfg, !auto_spec));

        if specs_in.is_empty() {
            let mut spec = Specifier::new(cur_cfg.clone(), cur_settings.clone(), Arc::clone(&llm))?
                .with_headless(true).with_approver(approver).with_shared_usage(usage_totals)
                .with_event_callback(Arc::new(|ev| {
                    match ev {
                        SpecifierEvent::Status(s) => println!("[specifier] {s}"),
                        SpecifierEvent::ProbePublished { probe_name, is_update } => println!("[probe] {} `{probe_name}`", if is_update { "Updated" } else { "Published" }),
                        SpecifierEvent::ExecutorEvent { probe_name, event: ExecutorEvent::TurnStarted { turn, meter } } => println!("[{probe_name}] Turn {turn}: {meter}"),
                        SpecifierEvent::ExecutorFinished { probe_name, passed, merged, summary } => println!("[{probe_name}] passed={passed} merged={merged}: {summary}"),
                        SpecifierEvent::WalkthroughReady(rep) => println!("[report] {} ({}/{} probes, {} visual proofs) · {}", rep.verdict.label(), rep.probes_passed(), rep.probes.len(), rep.visual_proof_count(), rep.html_path.display()),
                        _ => {}
                    }
                    let _ = io::stdout().flush();
                }));
            match spec.run_user_message(task, &[]).await {
                Ok(out) => {
                    if !out.assistant_text.is_empty() { println!("{}", out.assistant_text); }
                    if let Some(esc) = out.escalations.into_iter().next() {
                        println!("ESCALATED ({}/{}): {}", esc.probe_name, esc.request_id, esc.question);
                        save_pending_escalation(&cur_cfg, esc);
                    }
                    let outcome_label = if out.probes_total > 0 && out.probes_passed == out.probes_total { "done" } else { "completed" };
                    counter.emit_summary(outcome_label.into(), cur_cfg.specifier_model.clone(), out.turns, out.self_prunes, out.probes_total, out.probes_passed, started, 0, started.elapsed().as_millis() as u64, &cur_cfg.conversation_dir);
                    return Ok(());
                }
                Err(e) => {
                    if !auto_spec && let Some(next_s) = prompt_model_error_recovery(&cur_settings, ModelRole::Specifier, &e) { cur_cfg = cur_cfg.with_settings(&next_s); cur_settings = next_s; continue; }
                    counter.emit_summary(format!("error: {e}"), cur_cfg.specifier_model.clone(), 0, 0, 0, 0, started, 0, 0, &cur_cfg.conversation_dir);
                    return Err(e);
                }
            }
        }

        // Explicit `--spec` mode: load supplied Probes and execute via unified `ExecutorPool`.
        let (specs_owned, cache_bins, sandbox) = (specs_in.to_vec(), cur_cfg.cache_dir.join("probe_bins"), cur_cfg.sandbox_enabled);
        let loaded: Vec<(PathBuf, crate::probe::ProbeSpec)> = tokio::task::spawn_blocking(move || {
            specs_owned.into_iter().map(|p| load_rust_probe_caged(&p, &cache_bins, None, sandbox).map(|s| (p, s))).collect::<Result<Vec<_>>>()
        }).await.context("load probes panicked")??;
        let probes_total = loaded.len();
        let mut pool = ExecutorPool::new(cur_cfg.clone(), cur_settings.clone(), Arc::clone(&llm), Some(approver), 4).with_shared_usage(usage_totals);
        for (pdir, spec) in loaded { let pname = spec.name.clone(); pool.spawn_or_update(&pname, spec, pdir, task.to_string())?; }
        let mut escalated = None;
        while let Some(ev) = pool.recv_event().await {
            match ev {
                PoolEvent::ExecutorEvent { probe_name, event: ExecutorEvent::TurnStarted { turn, meter } } => { println!("[{probe_name}] Turn {turn}: {meter}"); let _ = io::stdout().flush(); }
                PoolEvent::ExecutorFinished { probe_name, passed, merged, summary, .. } => println!("[{probe_name}] passed={passed} merged={merged}: {summary}"),
                PoolEvent::ExecutorEscalated { escalation, .. } => {
                    println!("ESCALATED ({}/{}): {}", escalation.probe_name, escalation.request_id, escalation.question);
                    if escalated.is_none() { escalated = Some(escalation); }
                }
                PoolEvent::ExecutorFailed { probe_name, error } => eprintln!("[{probe_name}] error: {error}"),
                _ => {}
            }
        }
        if let Some(esc) = escalated {
            save_pending_escalation(&cur_cfg, esc);
            counter.emit_summary("escalated".into(), cur_cfg.executor_model.clone(), 0, 0, probes_total, 0, started, 0, started.elapsed().as_millis() as u64, &cur_cfg.conversation_dir);
            return Ok(());
        }
        let (tot, passed) = pool.probe_counts();
        if pool.all_passed() {
            match pool.finalize_all(task).await? {
                FinalizeOutcome::Verified(rep) => println!("[report] {} ({}/{} probes, {} visual proofs) · {}", rep.verdict.label(), rep.probes_passed(), rep.probes.len(), rep.visual_proof_count(), rep.html_path.display()),
                FinalizeOutcome::Escalated(esc) => save_pending_escalation(&cur_cfg, esc),
                FinalizeOutcome::Unresolved(detail) => eprintln!("[reconcile] unresolved: {detail}"),
            }
        }
        let outcome = if passed == tot && tot > 0 { "done" } else { "partial" };
        counter.emit_summary(outcome.into(), cur_cfg.executor_model.clone(), 0, 0, tot, passed, started, 0, started.elapsed().as_millis() as u64, &cur_cfg.conversation_dir);
        return Ok(());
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
                    eprintln!("  Switched to profile '{applied}'."); Some(next)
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
        for (role, model) in [(ModelRole::Specifier, cur_cfg.specifier_model.as_str()), (ModelRole::Executor, cur_cfg.executor_model.as_str())] {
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
        println!(); return Ok(());
    }
}

pub async fn run_learn_cmd(cfg: &MochiConfig, settings: &UserSettings, focus: Option<&str>) -> Result<()> {
    let f = CliFmt::auto();
    let chain = ProviderChainClient::from_settings(settings, Some(&cfg.responses_url)).context("No provider credentials configured. Run `mochi auth login` or `mochi setup`.")?;
    let llm: Arc<dyn LlmClient> = Arc::new(
        SystemLogLlmClient::with_shared_and_log(Arc::new(chain), Arc::new(Mutex::new(TokenUsageTotals::default())), global_log())
            .with_run_context(Instant::now(), cfg.specifier_model.clone(), cfg.conversation_dir.clone(), cfg.project_id.clone(), cfg.conversation_id.clone()),
    );
    f.info("Running SystemEnhancer `/learn` review on active conversation...");
    f.ok(crate::ext_maintainer::run_learn_from_conversation(cfg, llm, focus).await?);
    Ok(())
}

pub fn run_log_cmd(tail: usize, kind: Option<&str>, agent: Option<&str>, summary: bool, json_out: bool, file: Option<&Path>) -> Result<()> {
    let path = file.map(PathBuf::from).unwrap_or_else(|| default_log_path(&UserSettings::data_dir()));
    if summary {
        let agg = summarize_system_log_file(&path, kind, agent)?;
        if json_out { println!("{}", serde_json::to_string_pretty(&agg)?); return Ok(()); }
        let (f, u64v) = (CliFmt::auto(), |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or(0));
        f.heading("Mochi System Log Summary"); f.kv("File", path.display()); f.kv("Events", u64v(&agg, "total_events"));
        if let Some(ms) = agg["startup_ms"].as_u64() { f.kv("Last startup", format!("{ms}ms")); }
        f.kv("LLM / Decider", format!("{} LLM calls · {} Decider calls · {} in ({:.1}% cached) · {} out · ${:.4}", u64v(&agg, "llm_calls"), u64v(&agg, "decider_calls"), u64v(&agg, "input_tokens"), agg["cache_hit_pct"].as_f64().unwrap_or(0.0), u64v(&agg, "output_tokens"), agg["cost_usd"].as_f64().unwrap_or(0.0)));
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
            SystemEventKind::LlmCall(c) => format!("model={} in={} cached={}({:.0}%) out={} {}ms ${:.4}{}", c.model, c.input_tokens, c.cached_tokens, c.cache_hit_pct, c.output_tokens, c.latency_ms, c.cost_usd, c.error.as_deref().map(|e| format!(" err={e}")).unwrap_or_default()),
            SystemEventKind::DeciderCall { model, mode_count, latency_ms, scores, backend, .. } => format!("{backend} model={model} modes={mode_count} {latency_ms}ms scores={scores:?}"),
            SystemEventKind::ToolExec { tool, ok, duration_ms, out_chars, .. } => format!("{tool} ok={ok} {duration_ms}ms out={out_chars}c"),
            SystemEventKind::RunSummary(s) => format!("outcome={} turns={} probes={}/{} llm={} decider={} cached={:.1}% cost=${:.4} wall={:.1}s", s.outcome, s.turns, s.probes_passed, s.probes_total, s.llm_calls, s.decider_calls, s.cache_hit_pct, s.cost_usd, s.wall_sec),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        println!("{} {:<18} {:<14} {}", ev.ts, ev.kind.kind_name(), ev.kind.agent_name().unwrap_or("-"), detail);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_stats_cmd(data_dir: &Path, workspace: &Path, project_only: bool, range: &str, json_out: bool, card: bool, export: Option<&Path>, open_after: bool) -> Result<()> {
    use crate::usage_card::{export_share_card, render_cli_dashboard, render_share_card_text};
    use crate::usage_stats::{UsageFilter, UsageRange, load_usage_report};
    let parsed_range = UsageRange::parse(range)?;
    let (project_id, scope_label) = if project_only {
        let (store, canon_ws) = (crate::session::SessionStore::new(data_dir.to_path_buf()), crate::session::canonicalize_abs(workspace));
        match store.list_projects()?.into_iter().find(|p| crate::session::canonicalize_abs(&p.root_path) == canon_ws) {
            Some(p) => (Some(p.id), Some(p.name)),
            None => (Some(format!("__missing__:{}", canon_ws.display())), Some(canon_ws.file_name().and_then(|n| n.to_str()).unwrap_or("workspace").to_string())),
        }
    } else { (None, None) };
    let (report, f) = (load_usage_report(data_dir, UsageFilter { range: parsed_range, project_id, scope_label, today: None })?, CliFmt::auto());
    let exported_path = if let Some(dest) = export {
        let saved = export_share_card(&report, dest)?;
        if !json_out { f.ok(format!("Exported usage share card to {}", saved.display())); }
        Some(saved)
    } else if open_after {
        let dest = data_dir.join("exports").join(format!("mochi-usage-{}.svg", report.range.short_label().to_ascii_lowercase()));
        let saved = export_share_card(&report, &dest)?;
        if !json_out { f.ok(format!("Saved shareable SVG card to {}", saved.display())); }
        Some(saved)
    } else { None };
    if open_after && let Some(ref p) = exported_path { open::that(p).with_context(|| format!("open {}", p.display()))?; }
    if json_out { println!("{}", serde_json::to_string_pretty(&report)?); }
    else if card { print!("{}", render_share_card_text(&report)); }
    else if export.is_none() || open_after { print!("{}", render_cli_dashboard(&report, cli_color_enabled())); }
    Ok(())
}

pub async fn run_report_cmd(cfg: &MochiConfig, run_id: Option<&str>, list: bool, open_after: bool, verify: bool, export: Option<&Path>, json_out: bool) -> Result<()> {
    use crate::report::{export_walkthrough, list_walkthroughs, load_latest_walkthrough, load_walkthrough, render_walkthrough_terminal, verify_walkthrough_live};
    let f = CliFmt::auto();
    if list {
        let entries = list_walkthroughs(&cfg.conversation_dir)?;
        if json_out { println!("{}", serde_json::to_string_pretty(&entries)?); return Ok(()); }
        if entries.is_empty() { f.info(format!("No walkthrough reports yet for conversation '{}'.", cfg.conversation_title)); return Ok(()); }
        f.heading(&format!("Walkthrough Reports · {}", cfg.conversation_title));
        for e in &entries { println!("  {:<26} [{:<13}]  probes {}/{} · {} proof(s)  {}", e.run_id, e.verdict.label(), e.probes_passed, e.probes_total, e.visual_proofs, e.goal_preview); }
        println!(); return Ok(());
    }
    let report = match run_id {
        Some(id) => load_walkthrough(&cfg.conversation_dir, id)?,
        None => match load_latest_walkthrough(&cfg.conversation_dir)? {
            Some(r) => r,
            None => { if json_out { println!("null"); } else { f.info(format!("No walkthrough report yet for conversation '{}'. Run a task first.", cfg.conversation_title)); } return Ok(()); }
        },
    };
    let mut exported_html: Option<PathBuf> = None;
    if let Some(dest) = export {
        let saved = export_walkthrough(&report, dest)?;
        if !json_out { f.ok(format!("Exported walkthrough report to {}", saved.display())); }
        if saved.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("html")) { exported_html = Some(saved); }
        else if saved.is_dir() && saved.join("walkthrough.html").is_file() { exported_html = Some(saved.join("walkthrough.html")); }
    }
    if open_after {
        let target = exported_html.as_ref().unwrap_or(&report.html_path);
        open::that(target).with_context(|| format!("open {}", target.display()))?;
    }
    if verify {
        let live = verify_walkthrough_live(&report, &cfg.probes_dir(), &cfg.cache_dir, cfg.sandbox_enabled).await?;
        if json_out { println!("{}", serde_json::to_string_pretty(&live)?); } else {
            let status = if live.matches_report && live.all_passed_now { f.pill("MATCHES REPORT", (166, 227, 161)) } else { f.pill("DRIFTED", (243, 139, 168)) };
            f.heading(&format!("Live Report Verification · {}", report.run_id)); f.kv("Status", status);
            for p in &live.probes {
                let tag = if p.missing { "MISSING" } else if p.live_passed { "PASS" } else { "FAIL" };
                let hash_note = if p.source_hash_matched { "hash=ok" } else { "hash=DRIFTED" };
                println!("  [{tag:<7}] {:<24} ({hash_note})  {}", p.name, p.detail);
            }
            println!();
        }
        if !live.matches_report || !live.all_passed_now { anyhow::bail!("live verification drifted from recorded report '{}'", report.run_id); }
        return Ok(());
    }
    if json_out { println!("{}", serde_json::to_string_pretty(&report)?); }
    else if export.is_none() || open_after { print!("{}", render_walkthrough_terminal(&report, cli_color_enabled())); }
    Ok(())
}
