use crate::{
    banner::CliFmt,
    bg_worker::build_subjective_judge,
    cache::SpecCache,
    cli_stateful::{PendingCliState, SavedEscalation},
    clone::{CloneJudge, OptiqCloneClient},
    clone_data::{dataset_breakdown, record_contradiction_resolution},
    companion::Companion,
    config::{
        DeciderKind, MochiConfig, ModelRole, PERSONA_WRITING_GUIDE, UserSettings, format_model_ref,
        load_persona, mask_api_key, parse_model_ref, save_persona,
    },
    embedder::{DEFAULT_EMBED_DIM, Embedder},
    executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome},
    llm::{LlmClient, ResponseItem, ResponseRequest},
    model_picker::format_role_model_badge,
    probe::{CheckKind, SubjectiveEvaluator},
    probe_hub::{PlanEvent, ProbeHub},
    probe_runner::ProbeRunner,
    provider_chain::{ProviderChainClient, format_provider_chain},
    rag::RagStore,
    ragd::SharedEmbedder,
    rust_probe::load_rust_probe,
    sandbox::{DenyAllApprover, PermissionApprover, TerminalApprover},
    session::SessionStore,
    setup::{check_readiness, ensure_clone_runtime_dir},
    system_log::{
        SystemEventKind, SystemLogLlmClient, default_log_path, global_log,
        read_system_log_filtered, summarize_system_log,
    },
    worktree::{is_git_workspace, run_parallel_worktrees},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::{
    fs,
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

#[derive(Subcommand)]
pub enum ProfileCommands {
    /// List all saved Model Profiles
    List,
    /// Switch all 5 role models at once to a Profile
    Use { name: String },
    /// Create a new named Profile seeded from the current role models
    Create { name: String },
    /// Save (create or update) the current 5 role models + decider kind as a named Profile
    Save { name: String },
    /// Rename an existing Profile
    Rename { old: String, new: String },
    /// Delete a saved Profile (cannot delete the last remaining profile)
    Delete { name: String },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ConfigCommands {
    Show,
    Path,
    Reset,
    Set {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, alias = "orchestrator-model")]
        companion_model: Option<String>,
        #[arg(long)]
        specifier_model: Option<String>,
        #[arg(long)]
        executor_model: Option<String>,
        #[arg(long)]
        decider_model: Option<String>,
        #[arg(long)]
        decider_kind: Option<String>,
        #[arg(long)]
        research_model: Option<String>,
        #[arg(long, alias = "system-enhancer-model")]
        enhancer_model: Option<String>,
        #[arg(long)]
        web_search_url: Option<String>,
        #[arg(long)]
        tinyfish_api_key: Option<String>,
        #[arg(long)]
        enable_tinyfish: bool,
        #[arg(long)]
        disable_tinyfish: bool,
        #[arg(long)]
        firecrawl_api_key: Option<String>,
        #[arg(long)]
        enable_firecrawl: bool,
        #[arg(long)]
        disable_firecrawl: bool,
        #[arg(long)]
        exa_api_key: Option<String>,
        #[arg(long)]
        enable_exa: bool,
        #[arg(long)]
        disable_exa: bool,
        #[arg(long)]
        freellmapi_url: Option<String>,
        #[arg(long)]
        enable_freellmapi_search: bool,
        #[arg(long)]
        disable_freellmapi_search: bool,
        #[arg(long)]
        enable_rustxng: bool,
        #[arg(long)]
        disable_rustxng: bool,
        #[arg(long)]
        clone_model: Option<String>,
        #[arg(long)]
        confidence_threshold: Option<f32>,
        #[arg(long)]
        context_ratio: Option<f32>,
        #[arg(long)]
        context_limit: Option<usize>,
        #[arg(long)]
        max_specifier_turns: Option<usize>,
        #[arg(long)]
        max_executor_turns: Option<usize>,
    },
}
#[derive(Subcommand)]
pub enum AuthCommands {
    Status,
    Login {
        #[arg(value_parser = ["opencode", "openrouter", "freellmapi"])]
        provider: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, hide = true)]
        oauth: bool,
        #[arg(long)]
        server: Option<String>,
        #[arg(long, hide = true)]
        no_browser: bool,
    },
    Logout {
        #[arg(value_parser = ["opencode", "openrouter", "freellmapi"])]
        provider: Option<String>,
        #[arg(long)]
        all: bool,
    },
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime")
        .block_on(fut)
}

fn credential_description(settings: &UserSettings, provider: &str) -> String {
    if let Some(k) = settings.auth.api_key(provider) {
        return format!("API key {}", mask_api_key(&k));
    }
    if provider == "opencode"
        && crate::auth::opencode_oauth_enabled()
        && let Some(t) = settings.auth.oauth_tokens(provider)
    {
        let label = t
            .email
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "account".into());
        return format!("OAuth ({label})");
    }
    let legacy = match provider {
        "opencode" => settings.opencode_api_key.as_deref(),
        "openrouter" => settings.openrouter_api_key.as_deref(),
        _ => None,
    };
    if let Some(k) = legacy.filter(|s| !s.trim().is_empty()) {
        return format!("API key {} (config.json)", mask_api_key(k));
    }
    let env = UserSettings::provider_env_var(provider);
    match std::env::var(env) {
        Ok(v) if !v.trim().is_empty() => format!("API key via env {env}"),
        _ => "unset".into(),
    }
}

pub fn run_profile_cmd(
    cfg_path: &Path,
    settings: &UserSettings,
    action: Option<ProfileCommands>,
) -> Result<()> {
    let f = CliFmt::auto();
    let mut next = settings.clone();
    match action.unwrap_or(ProfileCommands::List) {
        ProfileCommands::List => {
            f.heading("Model Profiles");
            next.ensure_default_profile();
            let fb = next.active_provider();
            let active = next.active_profile_name();
            for (name, prof) in next.available_profiles() {
                let is_cur = active.eq_ignore_ascii_case(&name);
                let dot = if is_cur {
                    f.pill("Active", (166, 227, 161))
                } else {
                    f.badge("Saved")
                };
                let provs = prof
                    .providers_used(fb)
                    .into_iter()
                    .map(UserSettings::provider_label_for)
                    .collect::<Vec<_>>()
                    .join(" + ");
                println!(
                    "  {}{name:<18}{} {dot}  {}({provs}){}",
                    f.bold, f.reset, f.dim, f.reset
                );
                println!(
                    "    {}Companion{}  {}",
                    f.dim, f.reset, format_role_model_badge(&prof.companion_model, fb),
                );
                println!(
                    "    {}Specifier{}  {}",
                    f.dim, f.reset, format_role_model_badge(&prof.specifier_model, fb),
                );
                println!(
                    "    {}Executor {}  {}\n",
                    f.dim, f.reset, format_role_model_badge(&prof.executor_model, fb),
                );
            }
        }
        ProfileCommands::Use { name } => {
            let applied = next.apply_profile(&name).map_err(|e| {
                anyhow::anyhow!("{e}. Run `mochi profile list` to inspect available profiles.")
            })?;
            next.save_to(cfg_path)?;
            f.ok(format!("Switched to profile '{applied}'"));
            let fb = next.active_provider();
            f.kv(
                "Companion",
                format_role_model_badge(&next.companion_model, fb),
            );
            f.kv(
                "Specifier",
                format_role_model_badge(&next.specifier_model, fb),
            );
            f.kv(
                "Executor",
                format_role_model_badge(&next.executor_model, fb),
            );
        }
        ProfileCommands::Create { name } => {
            let created = next.create_profile(&name, None)?;
            next.save_to(cfg_path)?;
            f.ok(format!("Created profile '{created}'"));
        }
        ProfileCommands::Save { name } => {
            let saved = next.save_current_as_profile(&name)?;
            next.save_to(cfg_path)?;
            f.ok(format!("Saved current role models as profile '{saved}'"));
        }
        ProfileCommands::Rename { old, new } => {
            let renamed = next.rename_profile(&old, &new)?;
            next.save_to(cfg_path)?;
            f.ok(format!("Renamed profile '{old}' → '{renamed}'"));
        }
        ProfileCommands::Delete { name } => {
            let removed = next.delete_profile(&name)?;
            next.save_to(cfg_path)?;
            f.ok(format!("Deleted profile '{removed}'"));
        }
    }
    Ok(())
}

pub fn run_auth_cmd(cfg_path: &Path, settings: &UserSettings, action: AuthCommands) -> Result<()> {
    let f = CliFmt::auto();
    let mut next = settings.clone();
    match action {
        AuthCommands::Status => {
            f.heading("Provider Credentials");
            for p in UserSettings::ALL_PROVIDERS {
                let lbl = UserSettings::provider_label_for(p);
                let connected = next.has_credential_for(p);
                let (state, detail) = if connected {
                    (f.pill("Connected", (166, 227, 161)), credential_description(&next, p))
                } else {
                    (format!("{}  ", f.badge("Not set")), String::new())
                };
                if detail.is_empty() {
                    println!("  {}{lbl:<12}{} {state}", f.bold, f.reset);
                } else {
                    println!(
                        "  {}{lbl:<12}{} {state}   {}{detail}{}",
                        f.bold, f.reset, f.dim, f.reset
                    );
                }
            }
            println!();
            f.kv("Profile", f.pill(&next.active_profile_name(), (148, 226, 213)));
            f.kv(
                "Store",
                format!(
                    "{} (0600)",
                    UserSettings::auth_file_path_for(cfg_path).display()
                ),
            );
            println!();
        }
        AuthCommands::Login {
            provider,
            api_key,
            oauth,
            server,
            no_browser,
        } => {
            let target = provider.clone().unwrap_or_else(|| next.provider.clone());
            if oauth {
                if !crate::auth::opencode_oauth_enabled() {
                    anyhow::bail!(
                        "OpenCode OAuth is not available in this build. Set {}=1 to enable the dev preview.",
                        crate::auth::OPENCODE_OAUTH_ENV
                    );
                }
                if target != "opencode" {
                    anyhow::bail!("OAuth login is only supported for opencode (got '{target}')");
                }
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let tokens = block_on(crate::auth::run_device_login(
                    server.as_deref(),
                    Some(&cancel),
                    &move |url: &str, code: &str| {
                        f.heading("OpenCode Sign-In");
                        f.kv("URL", url);
                        f.kv("Code", format!("{}{code}{}", f.bold, f.reset));
                        println!();
                        if !no_browser {
                            crate::auth::open_browser(url);
                        }
                    },
                ))?;
                let was_empty = !next.has_any_credential();
                next.set_oauth_for("opencode", &tokens);
                if was_empty {
                    next.apply_provider_defaults("opencode");
                }
                next.save_to(cfg_path)?;
                match &tokens.email {
                    Some(e) if !e.is_empty() => f.ok(format!(
                        "Signed in to OpenCode ({e}) — API key cleared for single-method consistency"
                    )),
                    _ => f.ok("Signed in to OpenCode (OAuth)"),
                }
            } else {
                let key = match api_key {
                    Some(k) => k,
                    None => {
                        print!(
                            "  {} API key (hidden): ",
                            UserSettings::provider_label_for(&target)
                        );
                        io::stdout().flush()?;
                        let k = crate::setup::read_secret_line()?;
                        println!();
                        k
                    }
                };
                let key = key.trim().to_string();
                if key.is_empty() {
                    anyhow::bail!("empty API key; login cancelled");
                }
                let was_empty = !next.has_any_credential();
                if target == "freellmapi"
                    && let Some(u) = server.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    next.freellmapi_url = Some(u.to_string());
                }
                next.set_api_key_for(&target, key);
                if was_empty {
                    next.apply_provider_defaults(&target);
                }
                next.save_to(cfg_path)?;
                f.ok(format!(
                    "Saved {} API key in {} (0600)",
                    UserSettings::provider_label_for(&target),
                    UserSettings::auth_file_path_for(cfg_path).display()
                ));
            }
        }
        AuthCommands::Logout { provider, all } => {
            let targets: Vec<String> = if all {
                UserSettings::ALL_PROVIDERS
                    .iter()
                    .map(|p| (*p).to_string())
                    .collect()
            } else {
                vec![
                    provider
                        .clone()
                        .unwrap_or_else(|| next.active_provider().to_string()),
                ]
            };
            for p in &targets {
                next.clear_credential_for(p);
                let env_name = UserSettings::provider_env_var(p);
                let lbl = UserSettings::provider_label_for(p);
                if next.has_credential_for(p) {
                    f.warn(format!(
                        "{lbl}: removed stored credential (still available via env {env_name})"
                    ));
                } else {
                    f.ok(format!("{lbl}: signed out"));
                }
            }
            next.save_to(cfg_path)?;
        }
    }
    Ok(())
}

#[derive(Subcommand)]
pub enum PersonaCommands {
    Show,
    Path,
    Guide,
    Set {
        #[arg(long, allow_hyphen_values = true)]
        text: String,
    },
}
#[derive(Subcommand)]
pub enum RagCommands {
    Add {
        #[arg(long, allow_hyphen_values = true)]
        prompt: String,
        #[arg(long)]
        verdict: String,
        #[arg(long, allow_hyphen_values = true)]
        reasoning: String,
        #[arg(long, default_value = "manual")]
        source: String,
        #[arg(long, default_value = "global")]
        project: String,
        #[arg(long, default_value = "default")]
        chat: String,
    },
    Query {
        #[arg(long, allow_hyphen_values = true)]
        text: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long)]
        project: Option<String>,
    },
    Compact,
    Stats,
}
#[derive(Subcommand)]
pub enum CloneCommands {
    Status,
    Dataset,
    Stop,
    Serve {
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        daemon: bool,
        #[arg(long, default_value = "auto")]
        backend: String,
    },
    Train {
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value_t = 40)]
        max_steps: usize,
        #[arg(long, default_value = "auto")]
        backend: String,
    },
}

pub fn run_persona_cmd(persona_path: &Path, action: Option<PersonaCommands>) -> Result<()> {
    let f = CliFmt::auto();
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => {
            f.heading("PERSONA.md Writing Guide");
            println!("{}{PERSONA_WRITING_GUIDE}{}", f.text, f.reset);
        }
        PersonaCommands::Show => {
            let content = load_persona(persona_path);
            f.heading("PERSONA.md");
            f.kv("File", persona_path.display());
            println!();
            if content.trim().is_empty() {
                f.info("Empty — set with `mochi persona set --text \"...\"` or Settings → PERSONA.md in TUI.");
                println!("\n{}{PERSONA_WRITING_GUIDE}{}", f.dim, f.reset);
            } else {
                println!("{}{content}{}", f.text, f.reset);
            }
        }
        PersonaCommands::Set { text } => {
            save_persona(persona_path, &text)?;
            f.ok(format!("Saved persona to {}", persona_path.display()));
        }
    }
    Ok(())
}

pub fn run_config_cmd(
    cfg_path: &Path,
    settings: &UserSettings,
    action: Option<ConfigCommands>,
) -> Result<()> {
    match action.unwrap_or(ConfigCommands::Show) {
        ConfigCommands::Path => println!("{}", cfg_path.display()),
        ConfigCommands::Reset => {
            if cfg_path.exists() {
                fs::remove_file(cfg_path)?;
                println!("Removed {}", cfg_path.display());
            } else {
                println!("No config file at {}", cfg_path.display());
            }
        }
        ConfigCommands::Set {
            profile,
            provider,
            api_key,
            companion_model,
            specifier_model,
            executor_model,
            decider_model,
            decider_kind,
            research_model,
            enhancer_model,
            web_search_url,
            tinyfish_api_key,
            enable_tinyfish,
            disable_tinyfish,
            firecrawl_api_key,
            enable_firecrawl,
            disable_firecrawl,
            exa_api_key,
            enable_exa,
            disable_exa,
            freellmapi_url,
            enable_freellmapi_search,
            disable_freellmapi_search,
            enable_rustxng,
            disable_rustxng,
            clone_model,
            confidence_threshold,
            context_ratio,
            context_limit,
            max_specifier_turns,
            max_executor_turns,
        } => {
            let mut next = settings.clone();
            if let Some(p) = &provider {
                let p = p.trim().to_ascii_lowercase();
                if !UserSettings::ALL_PROVIDERS.contains(&p.as_str()) {
                    anyhow::bail!("invalid --provider '{p}' (expected 'openrouter', 'opencode', or 'freellmapi')");
                }
                next.apply_provider_defaults(&p);
            }
            if let Some(prof) = &profile {
                next.apply_profile(prof)
                    .map_err(|e| anyhow::anyhow!("{e} (run `mochi profile list`)"))?;
            }
            if let Some(k) = api_key
                && !k.trim().is_empty()
            {
                let target = provider
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_else(|| next.provider.clone());
                next.set_api_key_for(&target, k.trim().to_string());
            }
            let mut customized_role = false;
            for (dst, src) in [
                (&mut next.companion_model, companion_model),
                (&mut next.specifier_model, specifier_model),
                (&mut next.executor_model, executor_model),
                (&mut next.decider_model, decider_model),
                (&mut next.research_model, research_model),
                (&mut next.enhancer_model, enhancer_model),
            ] {
                if let Some(m) = src {
                    *dst = m;
                    customized_role = true;
                }
            }
            if customized_role {
                next.sync_active_profile_from_current();
            }
            if let Some(m) = clone_model {
                next.clone_model = m;
            }
            if let Some(u) = web_search_url {
                next.web_search_url = (!u.trim().is_empty()).then_some(u);
            }
            if let Some(k) = tinyfish_api_key {
                next.tinyfish_api_key = (!k.trim().is_empty()).then_some(k.trim().to_string());
                if next.tinyfish_api_key.is_some() {
                    next.tinyfish_enabled = true;
                }
            }
            if enable_tinyfish {
                next.tinyfish_enabled = true;
            }
            if disable_tinyfish {
                next.tinyfish_enabled = false;
            }
            if let Some(k) = firecrawl_api_key {
                next.firecrawl_api_key = (!k.trim().is_empty()).then_some(k.trim().to_string());
                if next.firecrawl_api_key.is_some() {
                    next.firecrawl_enabled = Some(true);
                }
            }
            if enable_firecrawl {
                next.firecrawl_enabled = Some(true);
            }
            if disable_firecrawl {
                next.firecrawl_enabled = Some(false);
            }
            if let Some(k) = exa_api_key {
                next.exa_api_key = (!k.trim().is_empty()).then_some(k.trim().to_string());
                if next.exa_api_key.is_some() {
                    next.exa_enabled = true;
                }
            }
            if enable_exa {
                next.exa_enabled = true;
            }
            if disable_exa {
                next.exa_enabled = false;
            }
            if let Some(u) = freellmapi_url {
                next.freellmapi_url = (!u.trim().is_empty()).then_some(u.trim().to_string());
            }
            if enable_freellmapi_search {
                next.freellmapi_search_enabled = true;
            }
            if disable_freellmapi_search {
                next.freellmapi_search_enabled = false;
            }
            if enable_rustxng {
                next.rustxng_enabled = true;
            }
            if disable_rustxng {
                next.rustxng_enabled = false;
            }
            if let Some(k) = decider_kind {
                next.decider_kind = match k.to_ascii_lowercase().as_str() {
                    "decision" | "decisions" => DeciderKind::Decision,
                    "llm" | "chat" | "responses" => DeciderKind::Llm,
                    _ => {
                        anyhow::bail!("invalid --decider-kind '{k}' (expected 'decision' or 'llm')")
                    }
                };
            }
            if let Some(t) = confidence_threshold {
                next.confidence_threshold = t;
            }
            if let Some(r) = context_ratio {
                next.context_budget_ratio = r.clamp(0.1, 1.0);
            }
            if let Some(l) = context_limit {
                next.context_limit_override = (l > 0).then_some(l);
            }
            if let Some(t) = max_specifier_turns {
                next.max_specifier_turns = t;
            }
            if let Some(t) = max_executor_turns {
                next.max_executor_turns = t;
            }
            next.save_to(cfg_path)?;
            let f = CliFmt::auto();
            let fb = next.active_provider();
            f.ok(format!("Updated {}", cfg_path.display()));
            f.kv("Providers", format_provider_chain(&next));
            f.kv("Profile", next.active_profile_name());
            f.kv(
                "Models",
                format!(
                    "{} · {} · {}",
                    format_role_model_badge(&next.companion_model, fb),
                    format_role_model_badge(&next.specifier_model, fb),
                    format_role_model_badge(&next.executor_model, fb)
                ),
            );
        }
        ConfigCommands::Show => {
            let f = CliFmt::auto();
            let (data_dir, r) = (
                UserSettings::data_dir(),
                check_readiness(cfg_path, &UserSettings::data_dir(), settings),
            );
            let setup_str = if r.is_complete() {
                f.pill("Ready", (166, 227, 161))
            } else {
                format!(
                    "{} {}({}){}",
                    f.pill("Incomplete", (249, 226, 175)),
                    f.dim,
                    r.missing_items().join(", "),
                    f.reset
                )
            };
            let fb = settings.active_provider();
            let ctx_str = settings
                .context_limit_override
                .map(|n| format!("override {n} tok"))
                .unwrap_or_else(|| {
                    format!(
                        "auto ({:.0}% of model context)",
                        settings.context_budget_ratio * 100.0
                    )
                });
            let tf_m = settings
                .resolve_tinyfish_api_key()
                .map(|k| {
                    format!(
                        "{} ({})",
                        mask_api_key(&k),
                        if settings.tinyfish_enabled {
                            "on"
                        } else {
                            "off"
                        }
                    )
                })
                .unwrap_or_else(|| "unset".into());
            let fc_m = match settings.resolve_firecrawl_api_key() {
                Some(k) => format!(
                    "{} ({})",
                    mask_api_key(&k),
                    if settings.is_firecrawl_active() { "on" } else { "off" }
                ),
                None if settings.is_firecrawl_active() => "keyless (on)".into(),
                None => "unset".into(),
            };
            let exa_m = settings
                .resolve_exa_api_key()
                .map(|k| {
                    format!(
                        "{} ({})",
                        mask_api_key(&k),
                        if settings.exa_enabled { "on" } else { "off" }
                    )
                })
                .unwrap_or_else(|| "unset".into());
            let fl_m = settings
                .api_key_for("freellmapi")
                .map(|k| {
                    format!(
                        "{} ({} @ {})",
                        mask_api_key(&k),
                        if settings.freellmapi_search_enabled { "on" } else { "off" },
                        settings.freellmapi_base_url()
                    )
                })
                .unwrap_or_else(|| "unset".into());
            let rx_m = if settings.rustxng_enabled {
                "enabled (lazy local)"
            } else if settings.web_search_url.is_some() {
                "external URL"
            } else {
                "off (default)"
            };
            let ft = |n: usize| {
                if n == 0 {
                    "Unlimited".into()
                } else {
                    n.to_string()
                }
            };
            let provs_fmt: Vec<String> = UserSettings::ALL_PROVIDERS
                .iter()
                .map(|p| {
                    let lbl = UserSettings::provider_label_for(p);
                    if settings.has_credential_for(p) {
                        format!("{}{lbl}{} {}", f.bold, f.reset, f.pill("Connected", (166, 227, 161)))
                    } else {
                        format!("{}{lbl}{} {}", f.dim, f.reset, f.badge("Not set"))
                    }
                })
                .collect();
            f.heading("Mochi Configuration");
            f.kv("Setup", setup_str);
            f.kv("Providers", provs_fmt.join("   "));
            f.kv(
                "Profile",
                f.pill(&settings.active_profile_name(), (148, 226, 213)),
            );
            f.kv(
                "Web Search",
                format!(
                    "{}  (TinyFish: {tf_m} · Firecrawl: {fc_m} · Exa: {exa_m} · FreeLLMApi: {fl_m} · RustXNG: {rx_m})",
                    settings.active_search_summary()
                ),
            );
            println!();
            f.kv(
                "Companion",
                format_role_model_badge(&settings.companion_model, fb),
            );
            f.kv(
                "Specifier",
                format_role_model_badge(&settings.specifier_model, fb),
            );
            f.kv(
                "Executor",
                format_role_model_badge(&settings.executor_model, fb),
            );
            f.kv(
                "Decider",
                format!(
                    "{} ({:?})",
                    format_role_model_badge(&settings.decider_model, fb),
                    settings.decider_kind
                ),
            );
            f.kv(
                "Research",
                format!(
                    "{} · {}",
                    format_role_model_badge(&settings.research_model, fb),
                    settings.active_search_summary()
                ),
            );
            f.kv(
                "Enhancer",
                format_role_model_badge(settings.effective_enhancer_model(), fb),
            );
            f.kv(
                "Extensions",
                format!(
                    "{} · evolve={} · mcp_confirm={}",
                    settings.extensions.enabled_sources_summary(),
                    if settings.extensions.auto_evolve { "auto" } else { "manual" },
                    if settings.extensions.confirm_new_mcps { "ask" } else { "auto" },
                ),
            );
            f.kv(
                "Clone",
                format!(
                    "{} ({} · {})",
                    settings.clone_model,
                    settings.clone_tune.preset.label(),
                    if settings.clone_tune.paused {
                        "paused"
                    } else {
                        "active"
                    }
                ),
            );
            println!();
            f.kv(
                "Turn Budget",
                format!(
                    "spec {} · exec {}",
                    ft(settings.max_specifier_turns),
                    ft(settings.max_executor_turns)
                ),
            );
            f.kv(
                "Context",
                format!(
                    "{ctx_str} · dim {} · conf {:.2}",
                    settings.embed_dim, settings.confidence_threshold
                ),
            );
            f.kv("Config", cfg_path.display());
            f.kv("Auth", UserSettings::auth_file_path_for(cfg_path).display());
            f.kv("Data", data_dir.display());
            println!();
        }
    }
    Ok(())
}

pub fn run_update_cmd(_check_only: bool) -> Result<()> {
    let f = CliFmt::auto();
    f.heading("Mochi");
    f.kv("Version", format!("v{}", env!("CARGO_PKG_VERSION")));
    f.kv("Repository", "https://github.com/53gf4u1t/mochi");
    f.kv(
        "Upgrade",
        "curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh",
    );
    println!();
    Ok(())
}

pub fn run_clone_cmd(cfg: &MochiConfig, action: CloneCommands) -> Result<()> {
    let data_dir = UserSettings::data_dir();
    let (jsonl, py_dir, pid_file) = (
        cfg.training_jsonl_path(),
        ensure_clone_runtime_dir(&data_dir)?,
        data_dir.join("run/clone_server.pid"),
    );
    let uv_py = |script: &str| {
        let mut c = Command::new("uv");
        c.args(["run", "--project"])
            .arg(&py_dir)
            .arg("python")
            .arg(py_dir.join(script));
        c
    };
    match action {
        CloneCommands::Status => {
            let f = CliFmt::auto();
            let bd = dataset_breakdown(&jsonl)?;
            f.heading("Local User Clone");
            f.kv(
                "Model",
                format!("{}{}{}", f.accent, cfg.clone_model, f.reset),
            );
            f.kv("Endpoint", &cfg.clone_url);
            f.kv(
                "Dataset",
                format!(
                    "{} ({} records: qa={}, esc={}, contra={}, <think>={})",
                    jsonl.display(),
                    bd.total,
                    bd.companion_qa,
                    bd.escalation_verdict,
                    bd.contradiction_resolution,
                    bd.with_causal_think
                ),
            );
            println!();
            let _ = uv_py("serve_clone.py")
                .args(["--status", "--pid-file"])
                .arg(&pid_file)
                .args(["--model", &cfg.clone_model])
                .status();
        }
        CloneCommands::Dataset => {
            let f = CliFmt::auto();
            let bd = dataset_breakdown(&jsonl)?;
            f.heading("Clone Training Dataset");
            f.kv("File", jsonl.display());
            f.kv("Total", format!("{}{}{}", f.green, bd.total, f.reset));
            f.kv("Causal <think>", bd.with_causal_think);
            f.kv("Companion Q&A", bd.companion_qa);
            f.kv("Judge Verdicts", bd.escalation_verdict);
            f.kv("Contradictions", bd.contradiction_resolution);
            println!();
        }
        CloneCommands::Stop => {
            if !uv_py("serve_clone.py")
                .args(["--stop", "--pid-file"])
                .arg(&pid_file)
                .status()?
                .success()
            {
                anyhow::bail!("serve_clone.py --stop exited non-zero");
            }
        }
        CloneCommands::Serve {
            dry_run,
            daemon,
            backend,
        } => {
            let mut cmd = uv_py("serve_clone.py");
            cmd.args([
                "--backend",
                &backend,
                "--model",
                &cfg.clone_model,
                "--pid-file",
            ])
            .arg(&pid_file);
            if let Some(ad) = &cfg.clone_adapter {
                cmd.args(["--adapter", ad]);
            }
            if daemon {
                cmd.arg("--daemon");
            }
            if dry_run {
                cmd.arg("--dry-run");
            }
            if !cmd.status()?.success() {
                anyhow::bail!("serve_clone.py exited non-zero");
            }
        }
        CloneCommands::Train {
            dry_run,
            max_steps,
            backend,
        } => {
            let mut cmd = uv_py("train_clone.py");
            cmd.arg("--dataset").arg(&jsonl).args([
                "--backend",
                &backend,
                "--model",
                &cfg.clone_model,
                "--max-steps",
                &max_steps.to_string(),
            ]);
            if dry_run {
                cmd.arg("--dry-run");
            }
            if !cmd.status()?.success() {
                anyhow::bail!("train_clone.py exited non-zero");
            }
        }
    }
    Ok(())
}

#[derive(Subcommand)]
pub enum ProbeCommands {
    /// Compile a Rust Probe via unified cargo, validate `//!` metadata + `--describe`, and optionally run `--check <req>`
    Check {
        /// Path to the `.rs` Probe file
        path: PathBuf,
        /// Optional request ID to test via `<probe_bin> --check <req>`
        #[arg(long)]
        req: Option<String>,
        /// Optional JSON string for `--check <req>` stdin (defaults to reading stdin if piped, else `{}`)
        #[arg(long)]
        input: Option<String>,
    },
    /// Execute Probe(s) against their stdio Adapter(s) and report pass/fail diagnostics
    Run {
        /// Optional Probe name stem to run only one Probe
        #[arg(long)]
        probe: Option<String>,
        /// Optional explicit path to a `.rs` Probe file
        #[arg(long)]
        spec: Option<PathBuf>,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

pub async fn run_rust_build_cmd(
    cfg: &MochiConfig,
    src_path: &Path,
    out_path: &Path,
) -> Result<()> {
    let out = crate::agent_bridge::build_rust_binary_locally(
        src_path,
        out_path,
        &cfg.cache_dir.join("probe_bins"),
    )
    .await?;
    println!("{out}");
    Ok(())
}

pub async fn run_probe_check_cmd(
    cfg: &MochiConfig,
    probe_path: &Path,
    req: Option<&str>,
    input: Option<&str>,
) -> Result<()> {
    let owned_stdin = if req.is_some() && input.is_none() && !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        use std::io::Read;
        let mut s = String::new();
        let _ = std::io::stdin().take(256 * 1024).read_to_string(&mut s);
        let t = s.trim().to_string();
        (!t.is_empty()).then_some(t)
    } else {
        None
    };
    let effective_input = input.or(owned_stdin.as_deref());
    let out = crate::agent_bridge::check_probe_locally(
        probe_path,
        &cfg.workspace_dir,
        &cfg.cache_dir.join("probe_bins"),
        req,
        effective_input,
    )
    .await?;
    println!("{out}");
    Ok(())
}

pub async fn run_probe_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    spec_path: &Path,
) -> Result<()> {
    let spec = load_rust_probe(
        spec_path,
        &cfg.workspace_dir,
        &cfg.cache_dir.join("probe_bins"),
    )?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &cfg.workspace_dir)
        .with_adapters_dir(cfg.adapters_dir());
    let report = if spec
        .requests
        .iter()
        .any(|r| matches!(r.check, CheckKind::Subjective { .. }))
    {
        let embedder = SharedEmbedder::default_shared(settings.embed_dim);
        let store = RagStore::open_with_index_path(
            cfg.rag_db_path(),
            cfg.rag_index_path(),
            embedder.dim(),
        )?;
        let mut judge = CloneJudge::new(
            store,
            embedder,
            OptiqCloneClient::new(
                cfg.clone_url.clone(),
                cfg.clone_model.clone(),
                cfg.clone_adapter.clone(),
            ),
            load_persona(&cfg.persona_path),
            cfg.confidence_threshold,
        );
        if let Some(chain) =
            ProviderChainClient::from_settings(settings, Some(&cfg.openrouter_url))
        {
            judge = judge
                .with_decider(
                    Arc::new(chain),
                    cfg.decider_model.clone(),
                    cfg.decider_kind,
                    cfg.executor_model.clone(),
                )
                .with_session_id(cfg.session_id("clone_verdict", "probe_cli"));
        }
        runner
            .run(&spec, Some(&judge as &dyn SubjectiveEvaluator))
            .await?
    } else {
        runner.run(&spec, None).await?
    };
    print!("{}", report.format_summary());
    if !report.all_passed() {
        anyhow::bail!("One or more probes failed");
    }
    Ok(())
}

pub fn run_rag_cmd(cfg: &MochiConfig, settings: &UserSettings, action: RagCommands) -> Result<()> {
    let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
    let mut store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), dim)?;
    let f = CliFmt::auto();
    match action {
        RagCommands::Stats => {
            let s = store.stats()?;
            f.heading("RAG Memory Store (USearch LSM-HNSW + FTS5 + SQLite WAL)");
            f.kv(
                "Database",
                format!("{} ({} B)", cfg.rag_db_path().display(), s.db_bytes),
            );
            f.kv(
                "Vector Index",
                format!(
                    "{} ({} B)",
                    cfg.rag_index_path().display(),
                    s.base_index_bytes
                ),
            );
            f.kv(
                "Messages",
                format!(
                    "{} (base_mmap={}, delta_ram={})",
                    s.total_messages, s.base_vectors, s.delta_vectors
                ),
            );
            f.kv("Dim / SIMD", format!("{} / {}", s.dim, s.hardware_accel));
            f.kv("Index RAM", format!("{} B", s.memory_usage_bytes));
            println!();
        }
        RagCommands::Compact => {
            let merged = store.compact_index()?;
            let s = store.stats()?;
            f.ok(format!(
                "Compacted {merged} delta vectors into {} (base_mmap={}, delta_ram={}, {} B)",
                cfg.rag_index_path().display(),
                s.base_vectors,
                s.delta_vectors,
                s.base_index_bytes
            ));
        }
        RagCommands::Add {
            prompt,
            verdict,
            reasoning,
            source,
            project,
            chat,
        } => {
            let embedder = SharedEmbedder::default_shared(dim);
            let rowid = store.add_message(
                &embedder, &project, &chat, &prompt, &verdict, &reasoning, &source,
            )?;
            f.ok(format!(
                "Added RAG message #{rowid} [{project} / {chat}] (total={})",
                store.count()?
            ));
        }
        RagCommands::Query {
            text,
            top_k,
            project,
        } => {
            let embedder = SharedEmbedder::default_shared(dim);
            let (confidence, hits) =
                store.confidence_score_scoped(&embedder, &text, top_k, project.as_deref())?;
            f.heading(&format!("RAG Query · \"{}\"", text));
            f.kv("Scope", project.as_deref().unwrap_or("global"));
            f.kv(
                "Confidence",
                format!(
                    "{}{confidence:.4}{} (threshold {:.2} · {} messages)",
                    if confidence >= cfg.confidence_threshold {
                        f.green
                    } else {
                        f.peach
                    },
                    f.reset,
                    cfg.confidence_threshold,
                    store.count()?
                ),
            );
            println!();
            for (idx, h) in hits.iter().enumerate() {
                let lex = if h.lexical_match { "+fts" } else { "" };
                println!(
                    "  {}{:>2}.{} {}[sim={:.3} hyb={:.3}{lex}]{} {}{}/{} {} {}{}{} → {}",
                    f.accent,
                    idx + 1,
                    f.reset,
                    f.dim,
                    h.similarity,
                    h.hybrid_score,
                    f.reset,
                    f.blue,
                    h.example.project,
                    h.example.chat_id,
                    f.reset,
                    f.bold,
                    h.example.verdict,
                    f.reset,
                    h.example.prompt
                );
            }
            println!();
        }
    }
    Ok(())
}

pub async fn run_headless_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    task: &str,
    specs_in: &[PathBuf],
    parallel: bool,
    auto_spec: bool,
    log_out: Option<&Path>,
) -> Result<()> {
    let sys_log = global_log();
    if let Some(p) = log_out {
        sys_log.add_mirror(p.to_path_buf())?;
    }
    let mut cur_settings = settings.clone();
    let mut cur_cfg = cfg.clone();
    loop {
        let started = std::time::Instant::now();
        let chain =
            ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.openrouter_url))
                .context(
                    "No provider credentials found. Run `mochi auth login` or `mochi setup`.",
                )?;
        let counter = Arc::new(
            SystemLogLlmClient::with_shared_and_log(
                Arc::new(chain),
                Arc::new(std::sync::Mutex::new(
                    crate::system_log::TokenUsageTotals::default(),
                )),
                Arc::clone(&sys_log),
            )
            .with_run_context(
                started,
                cur_cfg.executor_model.clone(),
                cur_cfg.conversation_dir.clone(),
                cur_cfg.project_id.clone(),
                cur_cfg.conversation_id.clone(),
            ),
        );
        let llm: Arc<dyn LlmClient> = counter.clone();
        let approver: Arc<dyn PermissionApprover> = if !auto_spec && io::stdin().is_terminal() {
            Arc::new(TerminalApprover {
                store: SessionStore::from_project_data_dir(&cur_cfg.project_data_dir),
                project_id: cur_cfg.project_id.clone(),
                conversation_id: cur_cfg.conversation_id.clone(),
            })
        } else {
            Arc::new(DenyAllApprover)
        };
        let mut companion = Companion::new(cur_cfg.clone(), Arc::clone(&llm), None)
            .with_headless(true)
            .with_approver(Arc::clone(&approver));
        let spec_t0 = std::time::Instant::now();
        let loaded_res: Result<Vec<(Option<PathBuf>, _)>> = if specs_in.is_empty() {
            companion
                .run_headless_plan(task, |ev| {
                    match ev {
                        PlanEvent::TurnStarted { turn, meter } => {
                            println!("[plan] Turn {turn}: {meter}")
                        }
                        PlanEvent::HardeningStarted { probes } => println!(
                            "[plan] Authoring {} probe(s): {}",
                            probes.len(),
                            probes.join(", ")
                        ),
                        PlanEvent::FastPathStarted { summary } => {
                            println!("[plan] Fast path: {summary}")
                        }
                        PlanEvent::FastPathReviewing { failing_count } => {
                            println!("[plan] Fast path reviewing {failing_count} regression(s)")
                        }
                        PlanEvent::ValidationFailed { errors } => {
                            println!("[plan] Validation failed: {}", errors.join(" | "))
                        }
                        PlanEvent::Finished {
                            summary,
                            probes_found,
                        } => println!("[plan] Done ({probes_found} probe(s)): {summary}"),
                        _ => {}
                    }
                    let _ = io::stdout().flush();
                })
                .await
                .map(|(_, ps)| ps.into_iter().map(|(p, s)| (Some(p), s)).collect())
        } else {
            specs_in
                .iter()
                .map(|p| {
                    load_rust_probe(
                        p,
                        &cur_cfg.workspace_dir,
                        &cur_cfg.cache_dir.join("probe_bins"),
                    )
                    .map(|s| (Some(p.clone()), s))
                })
                .collect()
        };
        let spec_ms = spec_t0.elapsed().as_millis() as u64;
        let loaded = match loaded_res {
            Ok(v) => v,
            Err(e) => {
                if !auto_spec
                    && let Some(next_settings) =
                        prompt_model_error_recovery(&cur_settings, ModelRole::Specifier, &e)
                {
                    cur_cfg = cur_cfg.with_settings(&next_settings);
                    cur_settings = next_settings;
                    continue;
                }
                counter.emit_summary(
                    format!("error: {e}"),
                    cur_cfg.executor_model.clone(),
                    0,
                    0,
                    0,
                    0,
                    started,
                    spec_ms,
                    0,
                    &cur_cfg.conversation_dir,
                );
                return Err(e);
            }
        };
        let active_hub = companion.take_probe_hub();
        let fast_done = companion.take_fast_path_summary();
        let probes_only: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
        let adjudicator_hub = active_hub.clone().unwrap_or_else(ProbeHub::new);
        let specifier = Arc::new(adjudicator_hub.adjudicator(cur_cfg.clone(), Arc::clone(&llm)));
        let (probes_total, judge, exec_t0) = (
            probes_only.len(),
            build_subjective_judge(&cur_cfg, &cur_settings, Arc::clone(&llm)),
            std::time::Instant::now(),
        );
        let (outcome_s, turns, self_prunes, probes_passed) = if let Some(msg) = fast_done {
            println!("{msg}");
            ("done".into(), 1, 0, probes_total)
        } else if (parallel || loaded.len() > 1) && is_git_workspace(&cur_cfg.workspace_dir) {
            let (mut tot_t, mut tot_p, mut passed, mut wt_cfg) =
                (0usize, 0usize, 0usize, cur_cfg.clone());
            if !specs_in.is_empty() {
                wt_cfg.max_hardening_rounds = 0;
            }
            match run_parallel_worktrees(
                &wt_cfg,
                Arc::clone(&llm),
                loaded,
                judge,
                specifier,
                task,
                4,
                Some(Arc::clone(&approver)),
                active_hub,
            )
            .await
            {
                Ok(results) => {
                    for r in results {
                        println!(
                            "[worktree {}] branch={} merged={} outcome={:?} conflict={:?}",
                            r.probe_name, r.branch, r.merged, r.outcome, r.merge_conflict
                        );
                        if let ExecutorOutcome::Done {
                            turns, self_prunes, ..
                        } = r.outcome
                        {
                            tot_t += turns;
                            tot_p += self_prunes;
                            if r.merged {
                                passed += 1;
                            }
                        }
                    }
                    (
                        if passed == probes_total {
                            "done"
                        } else {
                            "partial"
                        }
                        .into(),
                        tot_t,
                        tot_p,
                        passed,
                    )
                }
                Err(e) => {
                    if !auto_spec
                        && let Some(next_settings) =
                            prompt_model_error_recovery(&cur_settings, ModelRole::Executor, &e)
                    {
                        cur_cfg = cur_cfg.with_settings(&next_settings);
                        cur_settings = next_settings;
                        continue;
                    }
                    counter.emit_summary(
                        format!("error: {e}"),
                        cur_cfg.executor_model.clone(),
                        0,
                        0,
                        probes_total,
                        0,
                        started,
                        spec_ms,
                        exec_t0.elapsed().as_millis() as u64,
                        &cur_cfg.conversation_dir,
                    );
                    return Err(e);
                }
            }
        } else {
            let (ro, pairs): (Vec<_>, Vec<_>) = (
                loaded.iter().filter_map(|(p, _)| p.clone()).collect(),
                loaded
                    .iter()
                    .filter_map(|(p, s)| p.as_ref().map(|pp| (pp.clone(), s.clone())))
                    .collect(),
            );
            let mut executor = ExecutorLoop::new(
                &cur_cfg,
                llm.as_ref(),
                probes_only,
                judge,
                specifier.as_ref(),
            )
            .with_approver(approver)
            .with_web_research(Arc::clone(&llm))
            .with_readonly_probe_paths(ro);
            if let Some(hub) = active_hub.or_else(|| {
                (specs_in.is_empty() && !pairs.is_empty() && cur_cfg.max_hardening_rounds > 0)
                    .then(|| ProbeHub::spawn_all(cur_cfg.clone(), Arc::clone(&llm), &pairs))
            }) {
                executor = executor.with_probe_hub(hub);
            }
            let conv_id = cur_cfg.conversation_id.as_deref().unwrap_or("default");
            match executor
                .run(task, &mut |ev| {
                    if let ExecutorEvent::TurnStarted { turn, meter } = ev {
                        println!("Turn {turn}: {meter}");
                    }
                })
                .await
            {
                Ok(ExecutorOutcome::Done {
                    summary,
                    turns,
                    self_prunes,
                    ..
                }) => {
                    println!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}");
                    ("done".into(), turns, self_prunes, probes_total)
                }
                Ok(ExecutorOutcome::EscalatedToUser {
                    kind,
                    probe_name,
                    request_id,
                    question,
                    contradiction,
                    cache_key,
                    media_paths,
                    turns,
                }) => {
                    let mut st = PendingCliState::load(&cur_cfg);
                    st.pending_escalation = Some(SavedEscalation {
                        kind: kind.clone(),
                        probe_name: probe_name.clone(),
                        request_id: request_id.clone(),
                        question: question.clone(),
                        contradiction: contradiction.clone(),
                        cache_key,
                        media_paths,
                    });
                    let _ = st.save(&cur_cfg);
                    println!(
                        "ESCALATED ({kind} {probe_name}/{request_id}) at turn {turns}: {question}\nDetail: {contradiction}"
                    );
                    if !auto_spec && io::stdin().is_terminal() {
                        print!("Resolution/Verdict + reasoning (Enter to skip): ");
                        io::stdout().flush()?;
                        let mut line = String::new();
                        io::stdin().read_line(&mut line)?;
                        if !line.trim().is_empty() {
                            record_contradiction_resolution(
                                None,
                                &cur_cfg.training_jsonl_path(),
                                &cur_cfg.project_name,
                                conv_id,
                                &question,
                                &contradiction,
                                line.trim(),
                                line.trim(),
                            )?;
                        }
                    }
                    ("escalated".into(), turns, 0, 0)
                }
                Ok(ExecutorOutcome::MaxTurnsReached { turns }) => {
                    println!("Stopped at max_turns={turns}");
                    ("max_turns".into(), turns, 0, 0)
                }
                Err(e) => {
                    if !auto_spec
                        && let Some(next_settings) =
                            prompt_model_error_recovery(&cur_settings, ModelRole::Executor, &e)
                    {
                        cur_cfg = cur_cfg.with_settings(&next_settings);
                        cur_settings = next_settings;
                        continue;
                    }
                    counter.emit_summary(
                        format!("error: {e}"),
                        cur_cfg.executor_model.clone(),
                        0,
                        0,
                        probes_total,
                        0,
                        started,
                        spec_ms,
                        exec_t0.elapsed().as_millis() as u64,
                        &cur_cfg.conversation_dir,
                    );
                    return Err(e);
                }
            }
        };
        let exec_ms = exec_t0.elapsed().as_millis() as u64;
        counter.emit_summary(
            outcome_s,
            cur_cfg.executor_model.clone(),
            turns,
            self_prunes,
            probes_total,
            probes_passed,
            started,
            spec_ms,
            exec_ms,
            &cur_cfg.conversation_dir,
        );
        return Ok(());
    }
}

/// Surfaces the exact failing `(role, provider, model)` error and, when interactive, offers:
/// `[1] Change <role> model`, `[2] Switch Profile`, `[3] Retry same model`, `[4] Stop`.
/// Never falls back silently between providers.
pub fn prompt_model_error_recovery(
    settings: &UserSettings,
    role: ModelRole,
    err: &anyhow::Error,
) -> Option<UserSettings> {
    let f = CliFmt::stderr();
    let (prov, bare) = parse_model_ref(settings.model_for_role(role), settings.active_provider());
    let prov_lbl = UserSettings::provider_label_for(prov);
    eprintln!();
    f.err(format!(
        "{} error ({bare} on {prov_lbl}): {err}",
        role.label()
    ));
    if !io::stdin().is_terminal() {
        eprintln!(
            "  To switch profile: mochi profile use <name>  (or `mochi config set --{}-model <provider>:<model>`)",
            role.label().to_ascii_lowercase()
        );
        return None;
    }
    eprintln!(
        "  [1] Change {} model only   [2] Switch Profile   [3] Retry same model   [4] Stop",
        role.label()
    );
    eprint!("  Choose [1/2/3/4]: ");
    let _ = io::stderr().flush();
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return None;
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "1" | "m" | "model" => {
            eprint!(
                "  New {} model (<provider>:<model>, e.g. openrouter:z-ai/glm-5.1, opencode:muse-ember-1.1, or freellmapi:auto): ",
                role.label()
            );
            let _ = io::stderr().flush();
            let mut m = String::new();
            if io::stdin().read_line(&mut m).is_ok() && !m.trim().is_empty() {
                let mut next = settings.clone();
                let raw = m.trim();
                let normalized = if raw.contains(':') {
                    raw.to_string()
                } else {
                    format_model_ref(prov, raw)
                };
                next.set_model_for_role(role, normalized.clone());
                if let Err(se) = next.save_to(UserSettings::config_file_path()) {
                    f.err(format!("Failed to save config: {se}"));
                    return None;
                }
                eprintln!("  Updated {} model to {normalized}.", role.label());
                return Some(next);
            }
            None
        }
        "2" | "p" | "profile" => {
            let profiles = settings.available_profiles();
            for (i, (name, _)) in profiles.iter().enumerate() {
                eprintln!("    {}. {name}", i + 1);
            }
            eprint!("  Profile name or number: ");
            let _ = io::stderr().flush();
            let mut pbuf = String::new();
            if io::stdin().read_line(&mut pbuf).is_ok() {
                let raw = pbuf.trim();
                let picked = raw
                    .parse::<usize>()
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .and_then(|i| profiles.get(i).map(|(n, _)| n.clone()))
                    .unwrap_or_else(|| raw.to_string());
                let mut next = settings.clone();
                match next.apply_profile(&picked) {
                    Ok(applied) => {
                        if let Err(se) = next.save_to(UserSettings::config_file_path()) {
                            f.err(format!("Failed to save config: {se}"));
                            return None;
                        }
                        eprintln!("  Switched to profile '{applied}'.");
                        return Some(next);
                    }
                    Err(e) => f.err(e.to_string()),
                }
            }
            None
        }
        "3" | "r" | "retry" => Some(settings.clone()),
        _ => None,
    }
}

pub async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let f = CliFmt::auto();
    let mut cur_settings = settings.clone();
    loop {
        let cur_cfg = cfg.clone().with_settings(&cur_settings);
        let Some(raw_client) =
            ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.openrouter_url))
        else {
            f.warn("No provider credentials configured. Run `mochi setup` or `mochi auth login`.");
            return Ok(());
        };
        let client = SystemLogLlmClient::new(Arc::new(raw_client));
        f.heading(&format!(
            "Provider Smoke Test · {}",
            cur_settings.active_profile_name()
        ));
        let mut failed: Option<(ModelRole, anyhow::Error)> = None;
        for (role, model) in [
            (ModelRole::Companion, cur_cfg.companion_model.as_str()),
            (ModelRole::Executor, cur_cfg.executor_model.as_str()),
        ] {
            let sid = format!(
                "mochi:cli:smoke:smoke:{}",
                role.label().to_ascii_lowercase()
            );
            print!(
                "  {}◆{} {}{:<10}{} {}{:<36}{} →  ",
                f.accent,
                f.reset,
                f.bold,
                role.label(),
                f.reset,
                f.blue,
                model,
                f.reset
            );
            let _ = io::stdout().flush();
            let streamed_any = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let sa = Arc::clone(&streamed_any);
            let on_delta: crate::llm::TextDeltaCallback = Arc::new(move |delta: &str| {
                sa.store(true, std::sync::atomic::Ordering::Relaxed);
                print!("{}", delta.replace('\n', " "));
                let _ = io::stdout().flush();
            });
            match client
                .respond(
                    ResponseRequest::new(model, &[ResponseItem::user("Reply with OK")])
                        .with_max_output_tokens(128)
                        .with_session_id(&sid)
                        .with_on_text_delta(on_delta),
                )
                .await
            {
                Ok(resp) => {
                    if !streamed_any.load(std::sync::atomic::Ordering::Relaxed) {
                        print!("{}", resp.output_text().trim());
                    }
                    println!(
                        "  {}({} · tok={}/{} cached={} ${:.5}){}",
                        f.dim,
                        resp.model,
                        resp.input_tokens,
                        resp.output_tokens,
                        resp.cached_tokens,
                        resp.cost_usd,
                        f.reset
                    );
                }
                Err(e) => {
                    println!();
                    failed = Some((role, e));
                    break;
                }
            }
        }
        if let Some((role, err)) = failed {
            if let Some(next_settings) = prompt_model_error_recovery(&cur_settings, role, &err) {
                cur_settings = next_settings;
                continue;
            }
            return Err(err);
        }
        println!();
        return Ok(());
    }
}

/// Inspects the unified System Log (`<data_dir>/logs/system.jsonl` or `--file`).
pub fn run_log_cmd(
    tail: usize,
    kind: Option<&str>,
    agent: Option<&str>,
    summary: bool,
    json_out: bool,
    file: Option<&Path>,
) -> Result<()> {
    let path = file
        .map(PathBuf::from)
        .unwrap_or_else(|| default_log_path(&UserSettings::data_dir()));
    let max_tail = if summary || tail == 0 { None } else { Some(tail) };
    let events = read_system_log_filtered(&path, kind, agent, max_tail)?;
    if summary {
        let agg = summarize_system_log(&events);
        if json_out {
            println!("{}", serde_json::to_string_pretty(&agg)?);
        } else {
            let f = CliFmt::auto();
            f.heading("Mochi System Log Summary");
            f.kv("File", path.display());
            f.kv("Events", agg["total_events"].as_u64().unwrap_or(0));
            if let Some(ms) = agg["startup_ms"].as_u64() {
                f.kv("Last startup", format!("{ms}ms"));
            }
            f.kv(
                "LLM / Decider",
                format!(
                    "{} LLM calls · {} Decider calls · {} in ({:.1}% cached) · {} out · ${:.4}",
                    agg["llm_calls"].as_u64().unwrap_or(0),
                    agg["decider_calls"].as_u64().unwrap_or(0),
                    agg["input_tokens"].as_u64().unwrap_or(0),
                    agg["cache_hit_pct"].as_f64().unwrap_or(0.0),
                    agg["output_tokens"].as_u64().unwrap_or(0),
                    agg["cost_usd"].as_f64().unwrap_or(0.0),
                ),
            );
            let gs = &agg["guard_summary"];
            f.kv(
                "ToolGuard",
                format!(
                    "{} checks · {} allowed · {} stage1 blocked · {} stage2 blocked",
                    gs["total_checks"].as_u64().unwrap_or(0),
                    gs["allowed"].as_u64().unwrap_or(0),
                    gs["stage1_blocked"].as_u64().unwrap_or(0),
                    gs["stage2_blocked"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(modes) = gs["by_mode_failures"].as_object()
                && !modes.is_empty()
            {
                let top: Vec<String> = modes.iter().map(|(k, v)| format!("{k}={v}")).collect();
                f.kv("Guard modes", top.join(", "));
            }
            println!();
        }
        return Ok(());
    }
    if json_out {
        for ev in &events {
            println!("{}", serde_json::to_string(ev)?);
        }
        return Ok(());
    }
    let f = CliFmt::auto();
    if events.is_empty() {
        f.info(format!("No matching system log events in {}", path.display()));
        return Ok(());
    }
    for ev in &events {
        let kind_s = ev.kind.kind_name();
        let agent_s = ev.kind.agent_name().unwrap_or("-");
        let detail = match &ev.kind {
            SystemEventKind::Startup { mode, init_ms, settings_ms, .. } => {
                format!("mode={mode} init={init_ms}ms settings={settings_ms}ms")
            }
            SystemEventKind::Shutdown { exit_code, wall_ms, resources } => {
                format!("exit={exit_code} wall={wall_ms}ms rss={:.1}MB", resources.self_peak_rss_mb)
            }
            SystemEventKind::CliCommand { command, ok, duration_ms, detail } => {
                format!("{command} ok={ok} {duration_ms}ms {detail}")
            }
            SystemEventKind::TuiEvent { action, tab, detail } => {
                format!("{action} [{tab}] {detail}")
            }
            SystemEventKind::SettingsChanged { field, old_summary, new_summary, source } => {
                format!("{field}: {old_summary} -> {new_summary} ({source})")
            }
            SystemEventKind::AuthEvent { provider, action, ok, detail } => {
                format!("{provider} {action} ok={ok} {detail}")
            }
            SystemEventKind::DownloadEvent { target, status, bytes, duration_ms, .. } => {
                format!("{target} {status} {bytes}B {duration_ms}ms")
            }
            SystemEventKind::ExtensionEvent { action, kind, name, ok, detail } => {
                format!("{action} {kind}:{name} ok={ok} {detail}")
            }
            SystemEventKind::SandboxEvent { command, denied_paths, denied_network, decision, .. } => {
                format!("{decision} denied_paths={denied_paths} net={denied_network} cmd={}", command.chars().take(60).collect::<String>())
            }
            SystemEventKind::ToolGuard(g) => {
                format!(
                    "tool={} stage={} {} scores={:?} {}ms {}",
                    g.tool,
                    g.stage,
                    if g.passed { "ALLOW" } else { "BLOCK" },
                    g.scores,
                    g.latency_ms,
                    if g.failed_modes.is_empty() { String::new() } else { format!("failed={:?}", g.failed_modes) },
                )
            }
            SystemEventKind::LlmCall(c) => {
                format!(
                    "model={} in={} cached={}({:.0}%) out={} {}ms ${:.4}{}",
                    c.model, c.input_tokens, c.cached_tokens, c.cache_hit_pct, c.output_tokens, c.latency_ms, c.cost_usd,
                    c.error.as_deref().map(|e| format!(" err={e}")).unwrap_or_default()
                )
            }
            SystemEventKind::DeciderCall { model, mode_count, latency_ms, scores, backend, .. } => {
                format!("{backend} model={model} modes={mode_count} {latency_ms}ms scores={scores:?}")
            }
            SystemEventKind::ToolExec { tool, ok, duration_ms, out_chars, withheld_budget, .. } => {
                format!("{tool} ok={ok} {duration_ms}ms out={out_chars}c{}", if *withheld_budget { " [budget_withheld]" } else { "" })
            }
            SystemEventKind::RunSummary(s) => {
                format!(
                    "outcome={} turns={} probes={}/{} llm={} decider={} cached={:.1}% cost=${:.4} wall={:.1}s",
                    s.outcome, s.turns, s.probes_passed, s.probes_total, s.llm_calls, s.decider_calls, s.cache_hit_pct, s.cost_usd, s.wall_sec
                )
            }
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        println!(
            "{} {:<18} {:<14} {}",
            ev.ts, kind_s, agent_s, detail
        );
    }
    Ok(())
}
