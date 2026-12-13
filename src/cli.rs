use crate::{
    banner::CliFmt,
    bench_metrics::{BenchMetrics, CountingLlmClient}, bg_worker::build_subjective_judge, cache::SpecCache, cli_stateful::{PendingCliState, SavedEscalation},
    clone::{CloneJudge, OptiqCloneClient}, clone_data::{dataset_breakdown, record_contradiction_resolution},
    config::{DeciderKind, MochiConfig, PERSONA_WRITING_GUIDE, UserSettings, load_persona, mask_api_key, save_persona},
    embedder::{DEFAULT_EMBED_DIM, Embedder},
    executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome}, llm::{LlmClient, ResponseItem, ResponseRequest},
    probe::{CheckKind, SubjectiveEvaluator}, probe_hub::ProbeHub, probe_runner::ProbeRunner, provider_chain::{ProviderChainClient, format_provider_chain}, rag::RagStore, ragd::SharedEmbedder, rust_probe::load_rust_probe,
    sandbox::{DenyAllApprover, PermissionApprover, TerminalApprover}, session::SessionStore,
    setup::{check_readiness, ensure_clone_runtime_dir}, specifier::{Specifier, SpecifierEvent, SpecifierSession},
    worktree::{is_git_workspace, run_probes_in_parallel_worktrees_with_hub},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::{fs, io::{self, IsTerminal, Write}, path::{Path, PathBuf}, process::Command, sync::Arc};

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ConfigCommands {
    Show, Path, Reset,
    Set {
        #[arg(long)] provider: Option<String>, #[arg(long)] api_key: Option<String>,
        #[arg(long, alias = "orchestrator-model")] companion_model: Option<String>, #[arg(long)] specifier_model: Option<String>,
        #[arg(long)] executor_model: Option<String>, #[arg(long)] decider_model: Option<String>,
        #[arg(long)] decider_kind: Option<String>, #[arg(long)] research_model: Option<String>,
        #[arg(long)] web_search_url: Option<String>,
        #[arg(long)] tinyfish_api_key: Option<String>, #[arg(long)] enable_tinyfish: bool, #[arg(long)] disable_tinyfish: bool,
        #[arg(long)] exa_api_key: Option<String>, #[arg(long)] enable_exa: bool, #[arg(long)] disable_exa: bool,
        #[arg(long)] enable_rustxng: bool, #[arg(long)] disable_rustxng: bool,
        #[arg(long)] clone_model: Option<String>, #[arg(long)] confidence_threshold: Option<f32>,
        #[arg(long)] context_ratio: Option<f32>, #[arg(long)] context_limit: Option<usize>,
        #[arg(long)] max_specifier_turns: Option<usize>, #[arg(long)] max_executor_turns: Option<usize>,
    },
}
#[derive(Subcommand)]
pub enum AuthCommands {
    Status,
    Login {
        #[arg(value_parser = ["opencode", "openrouter"])] provider: Option<String>,
        #[arg(long)] api_key: Option<String>,
        #[arg(long, hide = true)] oauth: bool,
        #[arg(long, hide = true)] server: Option<String>,
        #[arg(long, hide = true)] no_browser: bool,
    },
    Logout {
        #[arg(value_parser = ["opencode", "openrouter"])] provider: Option<String>,
        #[arg(long)] all: bool,
    },
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread().enable_all().build().expect("build runtime").block_on(fut)
}

fn credential_description(settings: &UserSettings, provider: &str) -> String {
    if let Some(k) = settings.auth.api_key(provider) { return format!("API key {}", mask_api_key(&k)); }
    if provider == "opencode" && crate::auth::opencode_oauth_enabled() && let Some(t) = settings.auth.oauth_tokens(provider) {
            let label = t.email.clone().filter(|s| !s.is_empty()).or_else(|| t.org_name.clone()).unwrap_or_else(|| "account".into());
            return format!("OAuth ({label})");
    }
    let legacy = if provider == "opencode" { settings.opencode_api_key.as_deref() } else { settings.openrouter_api_key.as_deref() };
    if let Some(k) = legacy.filter(|s| !s.trim().is_empty()) { return format!("API key {} (config.json)", mask_api_key(k)); }
    let env = if provider == "opencode" { "OPENCODE_API_KEY" } else { "OPENROUTER_API_KEY" };
    match std::env::var(env) {
        Ok(v) if !v.trim().is_empty() => format!("API key via env {env}"),
        _ => "unset".into(),
    }
}

pub fn run_auth_cmd(cfg_path: &Path, settings: &UserSettings, action: AuthCommands) -> Result<()> {
    let f = CliFmt::auto();
    let mut next = settings.clone();
    match action {
        AuthCommands::Status => {
            f.heading("Provider Credentials");
            for p in UserSettings::ALL_PROVIDERS {
                let lbl = UserSettings::provider_label_for(p);
                let active = next.is_active_provider(p);
                let role = if active { format!("{}● Active {}", f.green, f.reset) } else { format!("{}○ Standby{}", f.dim, f.reset) };
                println!("  {}{lbl:<12}{} {role}   {}{}{}", f.bold, f.reset, f.dim, credential_description(&next, p), f.reset);
            }
            println!();
            f.kv("Active", next.provider_label());
            f.kv("Store", format!("{} (0600)", UserSettings::auth_file_path_for(cfg_path).display()));
            println!();
        }
        AuthCommands::Login { provider, api_key, oauth, server, no_browser } => {
            let target = provider.clone().unwrap_or_else(|| next.provider.clone());
            if oauth {
                if !crate::auth::opencode_oauth_enabled() { anyhow::bail!("OpenCode OAuth is not available in this build. Set {}=1 to enable the dev preview.", crate::auth::OPENCODE_OAUTH_ENV); }
                if target != "opencode" { anyhow::bail!("OAuth login is only supported for opencode (got '{target}')"); }
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let tokens = block_on(crate::auth::run_device_login(server.as_deref(), Some(&cancel), &move |url: &str, code: &str| {
                    f.heading("OpenCode Sign-In");
                    f.kv("URL", url);
                    f.kv("Code", format!("{}{code}{}", f.bold, f.reset));
                    println!();
                    if !no_browser { crate::auth::open_browser(url); }
                }))?;
                let was_inactive = !next.has_enabled_credential();
                next.auth.set_oauth("opencode", &tokens);
                next.clear_legacy_key_for("opencode");
                if was_inactive { next.apply_provider_defaults("opencode"); }
                next.save_to(cfg_path)?;
                match &tokens.email {
                    Some(e) if !e.is_empty() => f.ok(format!("Signed in to OpenCode ({e})")),
                    _ => f.ok("Signed in to OpenCode"),
                }
            } else {
                let key = match api_key {
                    Some(k) => k,
                    None => {
                        print!("  {} API key (hidden): ", UserSettings::provider_label_for(&target));
                        io::stdout().flush()?;
                        let k = crate::setup::read_secret_line()?;
                        println!();
                        k
                    }
                };
                let key = key.trim().to_string();
                if key.is_empty() { anyhow::bail!("empty API key; login cancelled"); }
                let was_inactive = !next.has_enabled_credential();
                next.set_api_key_for(&target, key);
                if was_inactive { next.apply_provider_defaults(&target); }
                next.save_to(cfg_path)?;
                f.ok(format!("Saved {} API key in {} (0600)", UserSettings::provider_label_for(&target), UserSettings::auth_file_path_for(cfg_path).display()));
            }
        }
        AuthCommands::Logout { provider, all } => {
            let targets: Vec<String> = if all { vec!["opencode".into(), "openrouter".into()] } else { vec![provider.clone().unwrap_or_else(|| next.active_provider().to_string())] };
            for p in &targets {
                next.clear_credential_for(p);
                let env_name = if p == "opencode" { "OPENCODE_API_KEY" } else { "OPENROUTER_API_KEY" };
                let lbl = UserSettings::provider_label_for(p);
                if next.has_credential_for(p) {
                    f.warn(format!("{lbl}: removed stored credential (still available via env {env_name})"));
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
pub enum PersonaCommands { Show, Path, Guide, Set { #[arg(long, allow_hyphen_values = true)] text: String } }
#[derive(Subcommand)]
pub enum RagCommands {
    Add {
        #[arg(long, allow_hyphen_values = true)] prompt: String,
        #[arg(long)] verdict: String,
        #[arg(long, allow_hyphen_values = true)] reasoning: String,
        #[arg(long, default_value = "manual")] source: String,
        #[arg(long, default_value = "global")] project: String,
        #[arg(long, default_value = "default")] chat: String,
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

pub fn run_persona_cmd(persona_path: &Path, action: Option<PersonaCommands>) -> Result<()> {
    let f = CliFmt::auto();
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => { f.heading("PERSONA.md Writing Guide"); println!("{}{PERSONA_WRITING_GUIDE}{}", f.text, f.reset); }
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
        PersonaCommands::Set { text } => { save_persona(persona_path, &text)?; f.ok(format!("Saved persona to {}", persona_path.display())); }
    }
    Ok(())
}

pub fn run_config_cmd(cfg_path: &Path, settings: &UserSettings, action: Option<ConfigCommands>) -> Result<()> {
    match action.unwrap_or(ConfigCommands::Show) {
        ConfigCommands::Path => println!("{}", cfg_path.display()),
        ConfigCommands::Reset => if cfg_path.exists() { fs::remove_file(cfg_path)?; println!("Removed {}", cfg_path.display()); } else { println!("No config file at {}", cfg_path.display()); },
        ConfigCommands::Set { provider, api_key, companion_model, specifier_model, executor_model, decider_model, decider_kind, research_model, web_search_url, tinyfish_api_key, enable_tinyfish, disable_tinyfish, exa_api_key, enable_exa, disable_exa, enable_rustxng, disable_rustxng, clone_model, confidence_threshold, context_ratio, context_limit, max_specifier_turns, max_executor_turns } => {
            let mut next = settings.clone();
            if let Some(p) = &provider { let p = p.trim().to_ascii_lowercase(); if p != next.provider { next.apply_provider_defaults(&p); } }
            if let Some(k) = api_key && !k.trim().is_empty() { let target = provider.as_deref().map(|s| s.trim().to_ascii_lowercase()).unwrap_or_else(|| next.provider.clone()); next.set_api_key_for(&target, k.trim().to_string()); }
            for (dst, src) in [(&mut next.companion_model, companion_model), (&mut next.specifier_model, specifier_model), (&mut next.executor_model, executor_model), (&mut next.decider_model, decider_model), (&mut next.research_model, research_model), (&mut next.clone_model, clone_model)] { if let Some(m) = src { *dst = m; } }
            if let Some(u) = web_search_url { next.web_search_url = (!u.trim().is_empty()).then_some(u); }
            if let Some(k) = tinyfish_api_key { next.tinyfish_api_key = (!k.trim().is_empty()).then_some(k.trim().to_string()); if next.tinyfish_api_key.is_some() { next.tinyfish_enabled = true; } }
            if enable_tinyfish { next.tinyfish_enabled = true; }
            if disable_tinyfish { next.tinyfish_enabled = false; }
            if let Some(k) = exa_api_key { next.exa_api_key = (!k.trim().is_empty()).then_some(k.trim().to_string()); if next.exa_api_key.is_some() { next.exa_enabled = true; } }
            if enable_exa { next.exa_enabled = true; }
            if disable_exa { next.exa_enabled = false; }
            if enable_rustxng { next.rustxng_enabled = true; }
            if disable_rustxng { next.rustxng_enabled = false; }
            if let Some(k) = decider_kind { next.decider_kind = match k.to_ascii_lowercase().as_str() { "decision" | "decisions" => DeciderKind::Decision, "llm" | "chat" | "responses" => DeciderKind::Llm, _ => anyhow::bail!("invalid --decider-kind '{k}' (expected 'decision' or 'llm')") }; }
            if let Some(t) = confidence_threshold { next.confidence_threshold = t; }
            if let Some(r) = context_ratio { next.context_budget_ratio = r.clamp(0.1, 1.0); }
            if let Some(l) = context_limit { next.context_limit_override = (l > 0).then_some(l); }
            if let Some(t) = max_specifier_turns { next.max_specifier_turns = t; }
            if let Some(t) = max_executor_turns { next.max_executor_turns = t; }
            next.save_to(cfg_path)?;
            let f = CliFmt::auto();
            f.ok(format!("Updated {}", cfg_path.display()));
            f.kv("Provider", format_provider_chain(&next));
            f.kv("Models", format!("{} · {} · {}", next.companion_model, next.specifier_model, next.executor_model));
        }
        ConfigCommands::Show => {
            let f = CliFmt::auto();
            let (data_dir, r) = (UserSettings::data_dir(), check_readiness(cfg_path, &UserSettings::data_dir(), settings));
            let setup_str = if r.is_complete() { format!("{}● Ready{}", f.green, f.reset) } else { format!("{}○ Incomplete{} ({})", f.yellow, f.reset, r.missing_items().join(", ")) };
            let ctx_str = settings.context_limit_override.map(|n| format!("override {n} tok")).unwrap_or_else(|| format!("auto ({:.0}% of {} context)", settings.context_budget_ratio * 100.0, settings.provider_label()));
            let tf_m = settings.resolve_tinyfish_api_key().map(|k| format!("{} ({})", mask_api_key(&k), if settings.tinyfish_enabled { "on" } else { "off" })).unwrap_or_else(|| "unset".into());
            let exa_m = settings.resolve_exa_api_key().map(|k| format!("{} ({})", mask_api_key(&k), if settings.exa_enabled { "on" } else { "off" })).unwrap_or_else(|| "unset".into());
            let rx_m = if settings.rustxng_enabled { "enabled (lazy local)" } else if settings.web_search_url.is_some() { "external URL" } else { "off (default)" };
            let ft = |n: usize| if n == 0 { "Unlimited".into() } else { n.to_string() };
            f.heading("Mochi Configuration");
            f.kv("Setup", setup_str);
            f.kv("Provider", format_provider_chain(settings));
            f.kv("Web Search", format!("{}  (TinyFish: {tf_m} · Exa: {exa_m} · RustXNG: {rx_m})", settings.active_search_summary()));
            println!();
            f.kv("Companion", &settings.companion_model);
            f.kv("Specifier", &settings.specifier_model);
            f.kv("Executor", &settings.executor_model);
            f.kv("Decider", format!("{} ({:?})", settings.decider_model, settings.decider_kind));
            f.kv("Research", format!("{} · {}", settings.research_model, settings.active_search_summary()));
            f.kv("Clone", format!("{} ({} · {})", settings.clone_model, settings.clone_tune.preset.label(), if settings.clone_tune.paused { "paused" } else { "active" }));
            println!();
            f.kv("Turn Budget", format!("spec {} · exec {}", ft(settings.max_specifier_turns), ft(settings.max_executor_turns)));
            f.kv("Context", format!("{ctx_str} · dim {} · conf {:.2}", settings.embed_dim, settings.confidence_threshold));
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
    f.kv("Upgrade", "cargo install --git https://github.com/53gf4u1t/mochi --force");
    println!();
    Ok(())
}

pub fn run_clone_cmd(cfg: &MochiConfig, action: CloneCommands) -> Result<()> {
    let data_dir = UserSettings::data_dir();
    let (jsonl, py_dir, pid_file) = (cfg.training_jsonl_path(), ensure_clone_runtime_dir(&data_dir)?, data_dir.join("run/clone_server.pid"));
    let uv_py = |script: &str| { let mut c = Command::new("uv"); c.args(["run", "--project"]).arg(&py_dir).arg("python").arg(py_dir.join(script)); c };
    match action {
        CloneCommands::Status => {
            let f = CliFmt::auto();
            let bd = dataset_breakdown(&jsonl)?;
            f.heading("Local User Clone");
            f.kv("Model", format!("{}{}{}", f.accent, cfg.clone_model, f.reset));
            f.kv("Endpoint", &cfg.clone_url);
            f.kv("Dataset", format!("{} ({} records: qa={}, esc={}, contra={}, <think>={})", jsonl.display(), bd.total, bd.companion_qa, bd.escalation_verdict, bd.contradiction_resolution, bd.with_causal_think));
            println!();
            let _ = uv_py("serve_clone.py").args(["--status", "--pid-file"]).arg(&pid_file).args(["--model", &cfg.clone_model]).status();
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

pub async fn run_probe_cmd(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<()> {
    let spec = load_rust_probe(spec_path, &cfg.workspace_dir, &cfg.cache_dir.join("probe_bins"))?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &cfg.workspace_dir).with_adapters_dir(cfg.adapters_dir());
    let report = if spec.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. })) {
        let embedder = SharedEmbedder::default_shared(settings.embed_dim);
        let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), embedder.dim())?;
        let mut judge = CloneJudge::new(store, embedder, OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone()), load_persona(&cfg.persona_path), cfg.confidence_threshold);
        if let Some(chain) = ProviderChainClient::from_settings(settings, Some(&cfg.openrouter_url)) {
            judge = judge.with_decider(Arc::new(chain), cfg.decider_model.clone(), cfg.decider_kind, cfg.executor_model.clone()).with_session_id(cfg.session_id("clone_verdict", "probe_cli"));
        }
        runner.run(&spec, Some(&judge as &dyn SubjectiveEvaluator)).await?
    } else { runner.run(&spec, None).await? };
    print!("{}", report.format_summary());
    if !report.all_passed() { std::process::exit(1); }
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
            f.kv("Database", format!("{} ({} B)", cfg.rag_db_path().display(), s.db_bytes));
            f.kv("Vector Index", format!("{} ({} B)", cfg.rag_index_path().display(), s.base_index_bytes));
            f.kv("Messages", format!("{} (base_mmap={}, delta_ram={})", s.total_messages, s.base_vectors, s.delta_vectors));
            f.kv("Dim / SIMD", format!("{} / {}", s.dim, s.hardware_accel));
            f.kv("Index RAM", format!("{} B", s.memory_usage_bytes));
            println!();
        }
        RagCommands::Compact => {
            let merged = store.compact_index()?;
            let s = store.stats()?;
            f.ok(format!("Compacted {merged} delta vectors into {} (base_mmap={}, delta_ram={}, {} B)", cfg.rag_index_path().display(), s.base_vectors, s.delta_vectors, s.base_index_bytes));
        }
        RagCommands::Add { prompt, verdict, reasoning, source, project, chat } => {
            let embedder = SharedEmbedder::default_shared(dim);
            let rowid = store.add_message(&embedder, &project, &chat, &prompt, &verdict, &reasoning, &source)?;
            f.ok(format!("Added RAG message #{rowid} [{project} / {chat}] (total={})", store.count()?));
        }
        RagCommands::Query { text, top_k, project } => {
            let embedder = SharedEmbedder::default_shared(dim);
            let (confidence, hits) = store.confidence_score_scoped(&embedder, &text, top_k, project.as_deref())?;
            f.heading(&format!("RAG Query · \"{}\"", text));
            f.kv("Scope", project.as_deref().unwrap_or("global"));
            f.kv("Confidence", format!("{}{confidence:.4}{} (threshold {:.2} · {} messages)", if confidence >= cfg.confidence_threshold { f.green } else { f.peach }, f.reset, cfg.confidence_threshold, store.count()?));
            println!();
            for (idx, h) in hits.iter().enumerate() {
                let lex = if h.lexical_match { "+fts" } else { "" };
                println!("  {}{:>2}.{} {}[sim={:.3} hyb={:.3}{lex}]{} {}{}/{} {} {}{}{} → {}",
                    f.accent, idx + 1, f.reset, f.dim, h.similarity, h.hybrid_score, f.reset,
                    f.blue, h.example.project, h.example.chat_id, f.reset, f.bold, h.example.verdict, f.reset, h.example.prompt);
            }
            println!();
        }
    }
    Ok(())
}

pub async fn run_headless_cmd(cfg: &MochiConfig, settings: &UserSettings, task: &str, specs_in: &[PathBuf], parallel: bool, auto_spec: bool, metrics_out: Option<&Path>) -> Result<()> {
    let started = std::time::Instant::now();
    let chain = ProviderChainClient::from_settings(settings, Some(&cfg.openrouter_url)).context("No enabled provider credentials found. Run `mochi auth login` or `mochi setup`.")?;
    let c_raw = CountingLlmClient::new(Arc::new(chain));
    let counter = Arc::new(match metrics_out { Some(p) => c_raw.with_live_sink(p.to_path_buf(), started, cfg.executor_model.clone(), cfg.conversation_dir.clone()), None => c_raw });
    let llm: Arc<dyn LlmClient> = counter.clone();
    let approver: Arc<dyn PermissionApprover> = if !auto_spec && io::stdin().is_terminal() {
        Arc::new(TerminalApprover { store: SessionStore::from_project_data_dir(&cfg.project_data_dir), project_id: cfg.project_id.clone(), conversation_id: cfg.conversation_id.clone() })
    } else { Arc::new(DenyAllApprover) };
    let spec_sess = Arc::new(tokio::sync::Mutex::new(SpecifierSession::new(cfg.clone(), Arc::clone(&llm))?.with_approver(Arc::clone(&approver))));
    let specifier = Arc::new(Specifier::from_session(Arc::clone(&spec_sess)));
    let spec_t0 = std::time::Instant::now();
    let loaded_res: Result<Vec<(Option<PathBuf>, _)>> = if specs_in.is_empty() {
        spec_sess.lock().await.ingest_companion_turn(task, &mut |ev| {
            match ev {
                SpecifierEvent::TurnStarted { turn, meter } => println!("[spec] Turn {turn}: {meter}"),
                SpecifierEvent::HardeningStarted { probes } => println!("[spec] Authoring {} probe(s): {}", probes.len(), probes.join(", ")),
                SpecifierEvent::FastPathStarted { summary } => println!("[spec] Fast path: {summary}"),
                SpecifierEvent::FastPathReviewing { failing_count } => println!("[spec] Fast path reviewing {failing_count} regression(s)"),
                SpecifierEvent::ValidationFailed { errors } => println!("[spec] Validation failed: {}", errors.join(" | ")),
                SpecifierEvent::Finished { summary, probes_found } => println!("[spec] Done ({probes_found} probe(s)): {summary}"),
                _ => {}
            }
            let _ = io::stdout().flush();
        }).await.map(|(_, ps)| ps.into_iter().map(|(p, s)| (Some(p), s)).collect())
    } else {
        specs_in.iter().map(|p| load_rust_probe(p, &cfg.workspace_dir, &cfg.cache_dir.join("probe_bins")).map(|s| (Some(p.clone()), s))).collect()
    };
    let spec_ms = spec_t0.elapsed().as_millis() as u64;
    let loaded = match loaded_res {
        Ok(v) => v,
        Err(e) => {
            if let Some(p) = metrics_out { let _ = BenchMetrics::build(format!("error: {e}"), cfg.executor_model.clone(), 0, 0, 0, 0, &counter.snapshot(), counter.traces(), started, spec_ms, 0, &cfg.conversation_dir).write_json(p); }
            let _ = prompt_switch_provider_on_error(settings, &e);
            return Err(e);
        }
    };
    let (active_hub, fast_done, probes_only): (Option<Arc<ProbeHub>>, Option<String>, Vec<_>) = {
        let mut g = spec_sess.lock().await; (g.take_probe_hub(), g.take_fast_path_summary(), loaded.iter().map(|(_, s)| s.clone()).collect())
    };
    let (probes_total, judge, exec_t0) = (probes_only.len(), build_subjective_judge(cfg, settings, Arc::clone(&llm)), std::time::Instant::now());
    let (outcome_s, turns, self_prunes, probes_passed) = if let Some(msg) = fast_done { println!("{msg}"); ("done".into(), 1, 0, probes_total) } else if (parallel || loaded.len() > 1) && is_git_workspace(&cfg.workspace_dir) {
        let (mut tot_t, mut tot_p, mut passed, mut wt_cfg) = (0usize, 0usize, 0usize, cfg.clone());
        if !specs_in.is_empty() { wt_cfg.max_hardening_rounds = 0; }
        for r in run_probes_in_parallel_worktrees_with_hub(&wt_cfg, Arc::clone(&llm), loaded, judge, specifier, task, 4, Some(Arc::clone(&approver)), active_hub).await? {
            println!("[worktree {}] branch={} merged={} outcome={:?} conflict={:?}", r.probe_name, r.branch, r.merged, r.outcome, r.merge_conflict);
            if let ExecutorOutcome::Done { turns, self_prunes, .. } = r.outcome { tot_t += turns; tot_p += self_prunes; if r.merged { passed += 1; } }
        }
        (if passed == probes_total { "done" } else { "partial" }.into(), tot_t, tot_p, passed)
    } else {
        let (ro, pairs): (Vec<_>, Vec<_>) = (loaded.iter().filter_map(|(p, _)| p.clone()).collect(), loaded.iter().filter_map(|(p, s)| p.as_ref().map(|pp| (pp.clone(), s.clone()))).collect());
        let mut executor = ExecutorLoop::new(cfg, llm.as_ref(), probes_only, judge, specifier.as_ref()).with_approver(approver).with_web_research(Arc::clone(&llm)).with_readonly_probe_paths(ro);
        if let Some(hub) = active_hub.or_else(|| (specs_in.is_empty() && !pairs.is_empty() && cfg.max_hardening_rounds > 0).then(|| ProbeHub::spawn_all(cfg.clone(), Arc::clone(&llm), &pairs))) { executor = executor.with_probe_hub(hub); }
        let conv_id = cfg.conversation_id.as_deref().unwrap_or("default");
        match executor.run(task, &mut |ev| if let ExecutorEvent::TurnStarted { turn, meter } = ev { println!("Turn {turn}: {meter}"); }).await {
            Ok(ExecutorOutcome::Done { summary, turns, self_prunes, .. }) => { println!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"); ("done".into(), turns, self_prunes, probes_total) }
            Ok(ExecutorOutcome::EscalatedToUser { kind, probe_name, request_id, question, contradiction, cache_key, media_paths, turns }) => {
                let mut st = PendingCliState::load(cfg); st.pending_escalation = Some(SavedEscalation { kind: kind.clone(), probe_name: probe_name.clone(), request_id: request_id.clone(), question: question.clone(), contradiction: contradiction.clone(), cache_key, media_paths }); let _ = st.save(cfg);
                println!("ESCALATED ({kind} {probe_name}/{request_id}) at turn {turns}: {question}\nDetail: {contradiction}");
                if !auto_spec && io::stdin().is_terminal() {
                    print!("Resolution/Verdict + reasoning (Enter to skip): "); io::stdout().flush()?;
                    let mut line = String::new(); io::stdin().read_line(&mut line)?;
                    if !line.trim().is_empty() { record_contradiction_resolution(None, &cfg.training_jsonl_path(), &cfg.project_name, conv_id, &question, &contradiction, line.trim(), line.trim())?; }
                }
                ("escalated".into(), turns, 0, 0)
            }
            Ok(ExecutorOutcome::MaxTurnsReached { turns }) => { println!("Stopped at max_turns={turns}"); ("max_turns".into(), turns, 0, 0) }
            Err(e) => {
                if let Some(p) = metrics_out { let _ = BenchMetrics::build(format!("error: {e}"), cfg.executor_model.clone(), 0, 0, probes_total, 0, &counter.snapshot(), counter.traces(), started, spec_ms, exec_t0.elapsed().as_millis() as u64, &cfg.conversation_dir).write_json(p); }
                let _ = prompt_switch_provider_on_error(settings, &e);
                return Err(e);
            }
        }
    };
    let exec_ms = exec_t0.elapsed().as_millis() as u64;
    if let Some(out_path) = metrics_out { BenchMetrics::build(outcome_s, cfg.executor_model.clone(), turns, self_prunes, probes_total, probes_passed, &counter.snapshot(), counter.traces(), started, spec_ms, exec_ms, &cfg.conversation_dir).write_json(out_path)?; }
    Ok(())
}

/// Surfaces the exact active-provider error and, when interactive and another provider is configured,
/// asks whether to switch providers and retry or stop. Never auto-falls back silently.
pub fn prompt_switch_provider_on_error(settings: &UserSettings, err: &anyhow::Error) -> Option<UserSettings> {
    let f = CliFmt::auto();
    let cur = settings.provider_label();
    eprintln!();
    f.err(format!("Provider error ({cur}): {err}"));
    let alt = settings.other_provider();
    let alt_lbl = UserSettings::provider_label_for(alt);
    if settings.has_credential_for(alt) && io::stdin().is_terminal() {
        eprint!("  Switch active provider to {alt_lbl} and retry, or stop? [s] switch & retry / [N] stop: ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_ok() && matches!(line.trim().to_ascii_lowercase().as_str(), "s" | "y" | "yes" | "switch") {
            let mut next = settings.clone();
            next.switch_provider(alt);
            let _ = next.save_to(UserSettings::config_file_path());
            f.ok(format!("Switched active provider to {alt_lbl}"));
            return Some(next);
        }
        return None;
    }
    if settings.has_credential_for(alt) {
        f.info(format!("To switch provider, run: mochi config set --provider {alt}"));
    } else {
        f.info("Configure another provider with: mochi setup");
    }
    None
}

pub async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let f = CliFmt::auto();
    let mut cur_settings = settings.clone();
    loop {
        let cur_cfg = cfg.clone().with_settings(&cur_settings);
        let Some(client) = ProviderChainClient::from_settings(&cur_settings, Some(&cur_cfg.openrouter_url)) else {
            f.warn(format!("No credentials configured for active provider {}. Run `mochi setup` or `mochi auth login`.", cur_settings.provider_label()));
            return Ok(());
        };
        f.heading(&format!("Provider Smoke Test · {}", cur_settings.provider_label()));
        let mut failed: Option<anyhow::Error> = None;
        for (role, model) in [("Companion", cur_cfg.companion_model.as_str()), ("Executor", cur_cfg.executor_model.as_str())] {
            let sid = format!("mochi:cli:smoke:smoke:{}", role.to_ascii_lowercase());
            match client.respond(ResponseRequest::new(model, &[ResponseItem::user("Reply with OK")]).with_max_output_tokens(128).with_session_id(&sid)).await {
                Ok(resp) => f.ok(format!("{}{role:<10}{} {}{:<36}{} {}tok={}/{} cached={} ${:.5}{}  →  {}",
                    f.bold, f.reset, f.blue, resp.model, f.reset, f.dim, resp.input_tokens, resp.output_tokens, resp.cached_tokens, resp.cost_usd, f.reset, resp.output_text().trim())),
                Err(e) => { failed = Some(e); break; }
            }
        }
        if let Some(err) = failed {
            if let Some(switched) = prompt_switch_provider_on_error(&cur_settings, &err) {
                cur_settings = switched;
                continue;
            }
            return Err(err);
        }
        println!();
        return Ok(());
    }
}
