use anyhow::Result;
use clap::{Parser, Subcommand};
use mochi::{
    agent_bridge::{BridgeOp, bridge_env, call_bridge},
    cli::{AuthCommands, CloneCommands, ConfigCommands, PersonaCommands, ProbeCommands, ProfileCommands, RagCommands, run_auth_cmd, run_clone_cmd, run_config_cmd, run_headless_cmd, run_learn_cmd, run_log_cmd, run_persona_cmd, run_probe_check_cmd, run_probe_cmd, run_profile_cmd, run_rag_cmd, run_report_cmd, run_rust_build_cmd, run_smoke_cmd, run_stats_cmd, run_update_cmd},
    cli_stateful::{ThemeCommands, run_answer_cmd, run_ask_cmd, run_probes_cmd, run_resolve_cmd, run_status_cmd, run_theme_cmd},
    config::{MochiConfig, UserSettings},
    embedder_policy::prompt_hardware_embedder_mismatch,
    ext_cli::{ExtCommands, McpCommands, PluginCommands, SkillCommands, WebCommands, run_ext_cli, run_mcp_cli, run_plugin_cli, run_skill_cli, run_web_cli},
    session::SessionStore,
    session_cli::{ChatCommands, ProjectCommands, resolve_session_for_run, run_chat_cmd, run_project_cmd},
    setup::{run_setup_wizard, run_uninstall_cmd},
    system_log::{self, SystemEventKind},
    tui::run_tui,
};
use std::{io::{self, IsTerminal}, path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(name = "mochi", version, styles = mochi::banner::clap_styles(), before_help = mochi::banner::cli_help_banner(), after_help = mochi::banner::cli_after_help(), help_template = "\n{before-help}\n{usage-heading} {usage}\n\n{all-args}\n{after-help}\n")]
struct Cli {
    #[arg(long, default_value = ".")] workspace: PathBuf,
    #[arg(short = 'c', long = "continue", conflicts_with = "new", help = "Continue the most recent active conversation in this project (default)")] continue_conv: bool,
    #[arg(long, help = "Resume a specific conversation by ID, unique prefix, or title")] resume: Option<String>,
    #[arg(long, help = "Start a fresh isolated conversation instead of continuing the active one")] new: bool,
    #[command(subcommand)] command: Option<Commands>,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    #[command(about = "Launch the interactive Mochi terminal UI (default when invoked bare)")] Tui,
    #[command(about = "Start or send a message to the stateful Companion (and optionally run Specifier + Executors)")] Ask { message: String, #[arg(long)] wait: bool, #[arg(long)] json: bool },
    #[command(about = "Answer the active conversation's pending Companion question with optional reasoning note")] Answer { choice: String, #[arg(long)] note: Option<String>, #[arg(long)] wait: bool, #[arg(long)] json: bool },
    #[command(about = "Show active Project/Conversation, LivingLedger, pending Question/Escalation & Clone dataset")] Status { #[arg(long)] json: bool },
    #[command(about = "List compiled Rust Probes and LivingLedger requirements for the active conversation")] Probes { #[arg(long)] json: bool },
    #[command(about = "Resolve a pending high-stake Judge or Contradiction escalation")] Resolve { resolution: String, #[arg(long)] note: Option<String>, #[arg(long)] wait: bool, #[arg(long)] json: bool },
    #[command(about = "Inspect or reset the Catppuccin TUI theme (~/.config/mochi/theme.json)")] Theme { #[command(subcommand)] action: Option<ThemeCommands> },
    #[command(about = "Interactive stepper setup wizard: API key, searchable model picker, Clone preset & runtime install")] Setup { #[arg(long)] skip_downloads: bool, #[arg(long)] non_interactive: bool },
    #[command(about = "Inspect, update, or reset stored user configuration")] Config { #[command(subcommand)] action: Option<ConfigCommands> },
    #[command(about = "Log in to, inspect, or log out of provider credentials (stored in auth.json)")] Auth { #[command(subcommand)] action: Option<AuthCommands> },
    #[command(about = "List, switch, save, or delete preset Model Profiles")] Profile { #[command(subcommand)] action: Option<ProfileCommands> },
    #[command(about = "View, guide, or update your global PERSONA.md")] Persona { #[command(subcommand)] action: Option<PersonaCommands> },
    #[command(about = "Manage the User Clone model, causal-chain dataset, and optiq serving")] Clone { #[command(subcommand)] action: CloneCommands },
    #[command(visible_alias = "conv", about = "Manage isolated conversations within the current workspace's project")] Chat { #[command(subcommand)] action: ChatCommands },
    #[command(about = "Manage projects under Mochi's app data directory")] Project { #[command(subcommand)] action: ProjectCommands },
    #[command(about = "Check for updates or print upgrade command")] Update { #[arg(long)] check: bool },
    #[command(about = "Remove installed binary & caches (keeps config, models & resources by default)")] Uninstall { #[arg(short = 'y', long)] yes: bool, #[arg(long)] all: bool, #[arg(long)] delete_models: bool, #[arg(long)] delete_data: bool },
    #[command(about = "Compile, validate, or run compiled Rust (.rs) Probes")] Probe {
        #[command(subcommand)] action: Option<ProbeCommands>,
        #[arg(long, help = "Shorthand to run a single `.rs` Probe spec directly")] spec: Option<PathBuf>,
    },
    #[command(about = "Compile single-file Rust utilities or Adapters using Mochi's warm shared Cargo crate pool")] Rust { #[command(subcommand)] action: RustCommands },
    #[command(about = "Manage the global USearch LSM-HNSW + FTS5 + SQLite WAL RAG memory store")] Rag { #[command(subcommand)] action: RagCommands },
    #[command(about = "Run headless Specifier/Executor loop on a task (also used by benchmarks)")] Run {
        #[arg(long)] task: String, #[arg(long)] spec: Vec<PathBuf>, #[arg(long)] parallel: bool,
        #[arg(long)] auto_spec: bool, #[arg(long)] max_turns: Option<usize>, #[arg(long)] model: Option<String>,
        #[arg(long)] no_sandbox: bool, #[arg(long)] no_web: bool,
        #[arg(long, help = "Optional mirror file path for the unified system log (JSONL)")] log_out: Option<PathBuf>,
    },
    #[command(about = "Inspect the unified System Log (startup timings, TUI/CLI actions, LLM/Decider calls, ToolGuard verdicts)")] Log {
        #[arg(long, default_value_t = 40, help = "Number of most recent matching events to display (0 for all)")] tail: usize,
        #[arg(long, help = "Filter by event kind (e.g. startup, llm_call, decider_call, tool_guard, tui_event, settings_changed)")] kind: Option<String>,
        #[arg(long, help = "Filter by agent/session name substring")] agent: Option<String>,
        #[arg(long, help = "Show aggregate summary instead of individual events")] summary: bool,
        #[arg(long, help = "Output raw JSON / JSONL")] json: bool,
        #[arg(long, help = "Inspect an explicit system.jsonl file path instead of the default system log")] file: Option<PathBuf>,
    },
    #[command(about = "Show lifetime usage statistics, streaks, top models, 52-week heatmap & shareable summary cards")] Stats {
        #[arg(long, help = "Filter metrics to the current workspace's project only")] project: bool,
        #[arg(long, default_value = "all", help = "Time range: 7d, 30d, 90d, 1y, or all")] range: String,
        #[arg(long, help = "Output machine-readable JSON")] json: bool,
        #[arg(long, help = "Print compact copyable Markdown/Unicode share card")] card: bool,
        #[arg(long, help = "Export shareable summary card (.svg or .md)")] export: Option<PathBuf>,
        #[arg(long, help = "Open the exported SVG card in the default viewer/browser")] open: bool,
    },
    #[command(about = "View, export, open, or live-verify grounded Result Reports / Walk-throughs")] Report {
        #[arg(help = "Optional specific run ID (defaults to latest report in active conversation)")] run_id: Option<String>,
        #[arg(long, help = "List all walkthrough reports saved for the active conversation")] list: bool,
        #[arg(long, help = "Open walkthrough.html in your default browser")] open: bool,
        #[arg(long, help = "Re-run recorded Probes live against the workspace and check for drift")] verify: bool,
        #[arg(long, help = "Export report to a .html file, .md file (+ proof/), or directory")] export: Option<PathBuf>,
        #[arg(long, help = "Output machine-readable JSON")] json: bool,
    },
    #[command(about = "Send 1 small connectivity ping each to configured Companion and Executor models")] Smoke,
    #[command(about = "Distill corrections and setup lessons from the active conversation into persistent skills via SystemEnhancer")] Learn { #[arg(help = "Optional focus hint (e.g. specific correction or tooling discovery to persist)")] focus: Option<String> },
    #[command(visible_alias = "extensions", about = "Unified git-versioned Extensions manager (Skills, MCPs, Plugins, shared sources & self-evolution)")] Ext { #[command(subcommand)] action: Option<ExtCommands> },
    #[command(about = "Manage agentskills.io / openskills Skills")] Skill { #[command(subcommand)] action: Option<SkillCommands> },
    #[command(about = "Manage MCP servers")] Mcp { #[command(subcommand)] action: Option<McpCommands> },
    #[command(about = "Manage Plugins & Marketplaces")] Plugin { #[command(subcommand)] action: Option<PluginCommands> },
    #[command(about = "Query web search (TinyFish / Firecrawl / Exa / RustXNG) or fetch clean Markdown")] Web { #[command(subcommand)] action: WebCommands },
    #[command(about = "Inspect or cancel standing scheduled timers & recurring crons")] Schedule { #[command(subcommand)] action: Option<ScheduleCommands> },
    #[command(hide = true, about = "Internal shared Unix-socket RAG embedding daemon (auto-spawned lazily)")] Ragd { #[arg(long, default_value_t = 256)] dim: usize, #[arg(long, default_value_t = 300)] idle_secs: u64 },
}

#[derive(Subcommand)]
enum RustCommands { #[command(about = "Compile a single `.rs` file (with optional `//! @deps:`) into an executable binary")] Build { src: PathBuf, #[arg(short = 'o', long = "out")] out: PathBuf } }

#[derive(Subcommand)]
enum ScheduleCommands {
    #[command(about = "List standing persisted daemon schedules")] List,
    #[command(about = "Cancel a standing daemon schedule by ID")] Cancel { id: String },
}

fn block_on_lean<F: std::future::Future<Output = Result<()>>>(fut: F) -> Result<()> {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(fut)
}

fn main() {
    system_log::mark_process_boot();
    let res = run_main();
    system_log::emit(None, None, SystemEventKind::Shutdown { exit_code: i32::from(res.is_err()), wall_ms: system_log::process_uptime_ms(), resources: system_log::capture_resource_profile() });
    if let Err(e) = res { mochi::banner::CliFmt::stderr().err(format!("{e:#}")); std::process::exit(1); }
}

fn try_run_via_bridge(cmd: &Commands) -> Option<Result<()>> {
    let (addr, token) = bridge_env()?;
    let op = match cmd {
        Commands::Probe { action: Some(ProbeCommands::Check { path, case_id, input, batch }), .. } => {
            let cwd = std::env::current_dir().unwrap_or_default();
            let abs_path = if path.is_absolute() { path.clone() } else { cwd.join(path) };
            let owned_stdin = if (case_id.is_some() || *batch) && input.is_none() && !io::stdin().is_terminal() {
                let cap = if *batch { 1024 * 1024 } else { 256 * 1024 };
                mochi::fs_util::read_bounded_stdin(cap)
            } else { None };
            BridgeOp::ProbeCheck { probe_path: abs_path, case_id: case_id.clone(), check_input_json: input.clone().or(owned_stdin), batch: *batch }
        }
        Commands::Probe { action: Some(ProbeCommands::Run { target, probe, spec, json }), .. } => {
            let filter = mochi::cli::probe_filter_from_run_args(target.as_deref(), probe.as_deref(), spec.as_deref());
            BridgeOp::ProbeRun { probe_filter: filter, json: *json }
        }
        Commands::Probe { action: None, spec: Some(sp) } => {
            let filter = mochi::cli::probe_filter_from_run_args(None, None, Some(sp.as_path()));
            BridgeOp::ProbeRun { probe_filter: filter, json: false }
        }
        Commands::Rust { action: RustCommands::Build { src, out } } => {
            let cwd = std::env::current_dir().unwrap_or_default();
            let abs = |p: &PathBuf| if p.is_absolute() { p.clone() } else { cwd.join(p) };
            BridgeOp::RustBuild { src_path: abs(src), out_path: abs(out) }
        }
        Commands::Ext { action: Some(ExtCommands::Search { queries, .. }) } => BridgeOp::ExtSearch { queries: queries.clone() },
        Commands::Skill { action: Some(SkillCommands::Read { name, file }) } => BridgeOp::SkillRead { name: name.clone(), file: file.clone() },
        Commands::Mcp { action: Some(McpCommands::Call { server, tool, args }) } => match serde_json::from_str(args) {
            Ok(arguments) => BridgeOp::McpCall { server: server.clone(), tool: tool.clone(), arguments },
            Err(e) => return Some(Err(anyhow::anyhow!("invalid JSON for `mochi mcp call --args`: {e}"))),
        },
        Commands::Mcp { action: Some(McpCommands::Read { server, uri }) } => BridgeOp::McpReadResource { server: server.clone(), uri: uri.clone() },
        _ => return None,
    };
    Some(block_on_lean(async move {
        let resp = call_bridge(&addr, &token, op).await?;
        if !resp.output.is_empty() { println!("{}", resp.output); }
        if !resp.ok { anyhow::bail!("command failed"); }
        Ok(())
    }))
}

fn cmd_mode_label(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Tui => "tui", Commands::Ask { .. } => "ask", Commands::Answer { .. } => "answer", Commands::Status { .. } => "status",
        Commands::Probes { .. } => "probes", Commands::Resolve { .. } => "resolve", Commands::Theme { .. } => "theme", Commands::Setup { .. } => "setup",
        Commands::Config { .. } => "config", Commands::Auth { .. } => "auth", Commands::Profile { .. } => "profile", Commands::Persona { .. } => "persona",
        Commands::Clone { .. } => "clone", Commands::Chat { .. } => "chat", Commands::Project { .. } => "project", Commands::Update { .. } => "update",
        Commands::Uninstall { .. } => "uninstall", Commands::Probe { .. } => "probe", Commands::Rust { .. } => "rust", Commands::Rag { .. } => "rag",
        Commands::Run { .. } => "run", Commands::Log { .. } => "log", Commands::Stats { .. } => "stats", Commands::Report { .. } => "report", Commands::Smoke => "smoke", Commands::Learn { .. } => "learn", Commands::Ext { .. } => "ext",
        Commands::Skill { .. } => "skill", Commands::Mcp { .. } => "mcp", Commands::Plugin { .. } => "plugin", Commands::Web { .. } => "web",
        Commands::Schedule { .. } => "schedule", Commands::Ragd { .. } => "ragd",
    }
}

async fn run_probe_action(c: &MochiConfig, settings: &UserSettings, action: Option<ProbeCommands>, spec: Option<PathBuf>) -> Result<()> {
    match (action, spec) {
        (Some(ProbeCommands::Check { path, case_id, input, batch }), _) => run_probe_check_cmd(c, &path, case_id.as_deref(), input.as_deref(), batch).await,
        (Some(ProbeCommands::Run { spec: Some(sp), json, .. }), _) => {
            if json {
                let rep = mochi::cli::run_probe_report(c, settings, &sp).await?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.all_passed() { anyhow::bail!("One or more probes failed"); }
                Ok(())
            } else {
                run_probe_cmd(c, settings, &sp).await
            }
        }
        (None, Some(sp)) => run_probe_cmd(c, settings, &sp).await,
        (Some(ProbeCommands::Run { target, probe, spec: None, json }), _) => {
            if probe.is_none() && let Some(ref t) = target && std::path::Path::new(t).exists() {
                let sp = PathBuf::from(t);
                return if json {
                    let rep = mochi::cli::run_probe_report(c, settings, &sp).await?;
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                    if !rep.all_passed() { anyhow::bail!("One or more probes failed"); }
                    Ok(())
                } else {
                    run_probe_cmd(c, settings, &sp).await
                };
            }
            let filter = probe.or(target);
            let (pdir, cdir, sandbox) = (c.probes_dir(), c.cache_dir.join("probe_bins"), c.sandbox_enabled);
            let specs = tokio::task::spawn_blocking(move || mochi::rust_probe::discover_probes_in_dir_caged(&pdir, &cdir, sandbox))
                .await.map_err(|e| anyhow::anyhow!("discover probes panicked: {e}"))??;
            let filtered: Vec<_> = specs.into_iter().filter(|(_, p)| filter.as_deref().is_none_or(|f| p.name == f)).collect();
            if filtered.is_empty() { anyhow::bail!("no matching probes found in {}", c.probes_dir().display()); }
            let (mut failed, mut reports) = (false, Vec::new());
            for (path, _) in &filtered {
                if json {
                    let rep = mochi::cli::run_probe_report(c, settings, path).await?;
                    if !rep.all_passed() { failed = true; }
                    reports.push(rep);
                } else if run_probe_cmd(c, settings, path).await.is_err() { failed = true; }
            }
            if json { println!("{}", serde_json::to_string_pretty(&reports)?); }
            if failed { anyhow::bail!("One or more probes failed"); }
            Ok(())
        }
        (None, None) => anyhow::bail!("use `mochi probe check [path]` or `mochi probe run [probe|path]`"),
    }
}

fn run_main() -> Result<()> {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Commands::Tui);
    if let Some(res) = try_run_via_bridge(&cmd) { return res; }
    let mirror_log = match &cmd { Commands::Run { log_out, .. } => log_out.clone(), _ => None };
    let (data_dir, is_log_cmd) = (UserSettings::data_dir(), matches!(cmd, Commands::Log { .. } | Commands::Stats { .. }));
    if !is_log_cmd { system_log::init_global_log(system_log::default_log_path(&data_dir), mirror_log); }
    let (settings_t0, cfg_path) = (Instant::now(), UserSettings::config_file_path());
    let settings = UserSettings::load_from(&cfg_path)?;
    let (settings_ms, init_t0, store) = (settings_t0.elapsed().as_millis() as u64, Instant::now(), SessionStore::default_global());
    let cfg = MochiConfig::for_workspace(&cli.workspace).with_settings(&settings).with_global_user_store();
    cfg.validate()?;
    let (git_init_ms, mode_label) = (init_t0.elapsed().as_millis() as u64, cmd_mode_label(&cmd));
    if !is_log_cmd {
        system_log::emit(cfg.project_id.as_deref(), cfg.conversation_id.as_deref(), SystemEventKind::Startup {
            mode: mode_label.into(), version: env!("CARGO_PKG_VERSION").into(), workspace: cli.workspace.display().to_string(),
            init_ms: system_log::process_uptime_ms(), settings_ms, git_init_ms,
        });
    }
    let attach = |cfg: MochiConfig| -> Result<MochiConfig> {
        let (proj, conv) = resolve_session_for_run(&store, &cli.workspace, cli.new && !cli.continue_conv, cli.resume.as_deref())?;
        Ok(cfg.with_conversation(&store, &proj, &conv))
    };
    let skip_hw_prompt = matches!(cmd,
        Commands::Ragd { .. } | Commands::Log { .. } | Commands::Stats { .. } | Commands::Report { .. }
        | Commands::Probe { .. } | Commands::Rust { .. }
        | Commands::Setup { .. } | Commands::Uninstall { .. } | Commands::Update { .. } | Commands::Config { .. }
        | Commands::Auth { .. } | Commands::Profile { .. } | Commands::Theme { .. }
        | Commands::Ask { json: true, .. } | Commands::Answer { json: true, .. }
        | Commands::Status { json: true } | Commands::Probes { json: true } | Commands::Resolve { json: true, .. }
    );
    if !skip_hw_prompt { prompt_hardware_embedder_mismatch(&data_dir, settings.embed_dim); }
    let (cmd_t0, cfg_dir) = (Instant::now(), UserSettings::config_dir());
    let result = match cmd {
        Commands::Tui => block_on_lean(run_tui(attach(cfg)?, settings, cfg_path)),
        Commands::Ask { message, wait, json } => block_on_lean(async { run_ask_cmd(&attach(cfg)?, &settings, &message, wait, json).await }),
        Commands::Answer { choice, note, wait, json } => block_on_lean(async { run_answer_cmd(&attach(cfg)?, &settings, &choice, note, wait, json).await }),
        Commands::Status { json } => run_status_cmd(&attach(cfg)?, json),
        Commands::Probes { json } => run_probes_cmd(&attach(cfg)?, json),
        Commands::Resolve { resolution, note, wait, json } => block_on_lean(async { run_resolve_cmd(&attach(cfg)?, &settings, &resolution, note, wait, json).await }),
        Commands::Theme { action } => run_theme_cmd(action),
        Commands::Setup { skip_downloads, non_interactive } => if run_setup_wizard(&cfg_path, &data_dir, skip_downloads, non_interactive)? {
            let fresh = UserSettings::load_from(&cfg_path)?;
            block_on_lean(run_tui(attach(MochiConfig::for_workspace(&cli.workspace).with_settings(&fresh).with_global_user_store())?, fresh, cfg_path))
        } else { Ok(()) },
        Commands::Config { action } => run_config_cmd(&cfg_path, &settings, action),
        Commands::Auth { action } => run_auth_cmd(&cfg_path, &settings, action.unwrap_or(AuthCommands::Status)),
        Commands::Profile { action } => run_profile_cmd(&cfg_path, &settings, action),
        Commands::Persona { action } => run_persona_cmd(&cfg.persona_path, action),
        Commands::Clone { action } => run_clone_cmd(&cfg, action),
        Commands::Chat { action } => run_chat_cmd(&store, &cli.workspace, action),
        Commands::Project { action } => run_project_cmd(&store, &cli.workspace, action),
        Commands::Update { check } => run_update_cmd(check),
        Commands::Uninstall { yes, all, delete_models, delete_data } => run_uninstall_cmd(yes, all, delete_models, delete_data),
        Commands::Probe { action, spec } => block_on_lean(async { run_probe_action(&attach(cfg)?, &settings, action, spec).await }),
        Commands::Rust { action: RustCommands::Build { src, out } } => block_on_lean(async { run_rust_build_cmd(&attach(cfg)?, &src, &out).await }),
        Commands::Rag { action } => run_rag_cmd(&cfg, &settings, action),
        Commands::Run { task, spec, parallel, auto_spec, max_turns, model, no_sandbox, no_web, log_out } => block_on_lean(async {
            let mut c = attach(cfg)?;
            if let Some(t) = max_turns { c.max_executor_turns = t; c.max_specifier_turns = t; }
            if let Some(m) = model { c.apply_run_model_override(&m, settings.active_provider()); }
            if no_sandbox { c.sandbox_enabled = false; }
            if no_web { c.web_research_enabled = false; }
            run_headless_cmd(&c, &settings, &task, &spec, parallel, auto_spec, log_out.as_deref()).await
        }),
        Commands::Log { tail, kind, agent, summary, json, file } => run_log_cmd(tail, kind.as_deref(), agent.as_deref(), summary, json, file.as_deref()),
        Commands::Stats { project, range, json, card, export, open } => run_stats_cmd(&data_dir, &cli.workspace, project, &range, json, card, export.as_deref(), open),
        Commands::Report { run_id, list, open, verify, export, json } => block_on_lean(async { run_report_cmd(&attach(cfg)?, run_id.as_deref(), list, open, verify, export.as_deref(), json).await }),
        Commands::Smoke => block_on_lean(run_smoke_cmd(&cfg, &settings)),
        Commands::Learn { focus } => block_on_lean(async { run_learn_cmd(&attach(cfg)?, &settings, focus.as_deref()).await }),
        Commands::Ext { action } => block_on_lean(async { run_ext_cli(action, &cli.workspace, &cfg_dir, &data_dir).await }),
        Commands::Skill { action } => block_on_lean(async { run_skill_cli(action, &cli.workspace, &cfg_dir, &data_dir).await }),
        Commands::Mcp { action } => block_on_lean(async { run_mcp_cli(action, &cli.workspace, &cfg_dir, &data_dir).await }),
        Commands::Plugin { action } => block_on_lean(async { run_plugin_cli(action, &cli.workspace, &cfg_dir, &data_dir).await }),
        Commands::Web { action } => block_on_lean(async { run_web_cli(action, &cfg_dir, &data_dir).await }),
        Commands::Schedule { action } => {
            let (st, f) = (mochi::scheduler::ScheduleStore::new(data_dir), mochi::banner::CliFmt::auto());
            match action.unwrap_or(ScheduleCommands::List) {
                ScheduleCommands::List => {
                    let entries = st.list_all()?;
                    if entries.is_empty() { f.info("No standing schedules."); } else { for e in &entries { println!("{}", mochi::scheduler::format_entry_line(e)); } }
                    Ok(())
                }
                ScheduleCommands::Cancel { id } => if st.remove(&id)? { f.ok(format!("Cancelled schedule {id}")); Ok(()) } else { anyhow::bail!("Schedule not found: {id}") },
            }
        }
        Commands::Ragd { dim, idle_secs } => mochi::ragd::run_ragd_server(&data_dir, &mochi::embedder::default_model_cache_dir(), dim, idle_secs),
    };
    if !is_log_cmd {
        system_log::emit(None, None, SystemEventKind::CliCommand {
            command: mode_label.into(), ok: result.is_ok(), duration_ms: cmd_t0.elapsed().as_millis() as u64,
            detail: result.as_ref().err().map(|e| format!("{e:#}")).unwrap_or_default(),
        });
    }
    result
}
