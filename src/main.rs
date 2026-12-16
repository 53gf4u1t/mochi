use anyhow::Result;
use clap::{Parser, Subcommand};
use mochi::cli::{
    AuthCommands, CloneCommands, ConfigCommands, PersonaCommands, ProbeCommands, ProfileCommands,
    RagCommands, run_auth_cmd, run_clone_cmd, run_config_cmd, run_headless_cmd, run_log_cmd,
    run_persona_cmd, run_probe_check_cmd, run_probe_cmd, run_profile_cmd, run_rag_cmd,
    run_rust_build_cmd, run_smoke_cmd, run_update_cmd,
};
use mochi::cli_stateful::{
    ThemeCommands, run_answer_cmd, run_ask_cmd, run_probes_cmd, run_resolve_cmd, run_status_cmd,
    run_theme_cmd,
};
use mochi::config::{MochiConfig, UserSettings};
use mochi::ext_cli::{
    ExtCommands, McpCommands, PluginCommands, SkillCommands, WebCommands, run_ext_cli,
    run_mcp_cli, run_plugin_cli, run_skill_cli, run_web_cli,
};
use mochi::session::SessionStore;
use mochi::session_cli::{
    ChatCommands, ProjectCommands, resolve_session_for_run, run_chat_cmd, run_project_cmd,
};
use mochi::embedder_policy::prompt_hardware_embedder_mismatch;
use mochi::setup::{run_setup_wizard, run_uninstall_cmd};
use mochi::tui::run_tui;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "mochi",
    version,
    styles = mochi::banner::clap_styles(),
    before_help = mochi::banner::cli_help_banner(),
    after_help = mochi::banner::cli_after_help(),
    help_template = "\n{before-help}\n{usage-heading} {usage}\n\n{all-args}\n{after-help}\n"
)]
struct Cli {
    #[arg(long, default_value = ".")]
    workspace: PathBuf,
    /// Continue the most recent active conversation in this project (default)
    #[arg(short = 'c', long = "continue", conflicts_with = "new")]
    continue_conv: bool,
    /// Resume a specific conversation by ID, unique prefix, or title
    #[arg(long)]
    resume: Option<String>,
    /// Start a fresh isolated conversation instead of continuing the active one
    #[arg(long)]
    new: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Launch the interactive Mochi terminal UI (default when invoked bare)
    Tui,
    /// Start or send a message to the stateful Companion (and optionally run Specifier + Executors)
    Ask {
        message: String,
        #[arg(long)] wait: bool,
        #[arg(long)] json: bool,
    },
    /// Answer the active conversation's pending Companion question with optional reasoning note
    Answer {
        choice: String,
        #[arg(long)] note: Option<String>,
        #[arg(long)] wait: bool,
        #[arg(long)] json: bool,
    },
    /// Show active Project/Conversation, LivingLedger, pending Question/Escalation & Clone dataset
    Status { #[arg(long)] json: bool },
    /// List compiled Rust Probes and LivingLedger requirements for the active conversation
    Probes { #[arg(long)] json: bool },
    /// Resolve a pending high-stake Judge or Contradiction escalation
    Resolve {
        resolution: String,
        #[arg(long)] note: Option<String>,
        #[arg(long)] wait: bool,
        #[arg(long)] json: bool,
    },
    /// Inspect or reset the Catppuccin TUI theme (~/.config/mochi/theme.json)
    Theme { #[command(subcommand)] action: Option<ThemeCommands> },
    /// Interactive stepper setup wizard: API key, searchable model picker, Clone preset & runtime install
    Setup {
        #[arg(long)] skip_downloads: bool,
        #[arg(long)] non_interactive: bool,
    },
    /// Inspect, update, or reset stored user configuration
    Config { #[command(subcommand)] action: Option<ConfigCommands> },
    /// Log in to, inspect, or log out of provider credentials (stored in auth.json)
    Auth { #[command(subcommand)] action: Option<AuthCommands> },
    /// List, switch, save, or delete preset Model Profiles
    Profile { #[command(subcommand)] action: Option<ProfileCommands> },
    /// View, guide, or update your global PERSONA.md
    Persona { #[command(subcommand)] action: Option<PersonaCommands> },
    /// Manage the User Clone model, causal-chain dataset, and optiq serving
    Clone { #[command(subcommand)] action: CloneCommands },
    /// Manage isolated conversations within the current workspace's project
    #[command(visible_alias = "conv")]
    Chat { #[command(subcommand)] action: ChatCommands },
    /// Manage projects under Mochi's app data directory
    Project { #[command(subcommand)] action: ProjectCommands },
    /// Check for updates or print upgrade command
    Update { #[arg(long)] check: bool },
    /// Remove installed binary & caches (keeps config, models & resources by default)
    Uninstall {
        #[arg(short = 'y', long)] yes: bool,
        #[arg(long)] all: bool,
        #[arg(long)] delete_models: bool,
        #[arg(long)] delete_data: bool,
    },
    /// Compile, validate, or run compiled Rust (.rs) Probes
    Probe {
        #[command(subcommand)]
        action: Option<ProbeCommands>,
        /// Shorthand to run a single `.rs` Probe spec directly
        #[arg(long)]
        spec: Option<PathBuf>,
    },
    /// Compile single-file Rust utilities or Adapters using Mochi's warm shared Cargo crate pool
    Rust {
        #[command(subcommand)]
        action: RustCommands,
    },
    /// Manage the global USearch LSM-HNSW + FTS5 + SQLite WAL RAG memory store
    Rag { #[command(subcommand)] action: RagCommands },
    /// Run headless Specifier/Executor loop on a task (also used by benchmarks)
    Run {
        #[arg(long)] task: String,
        #[arg(long)] spec: Vec<PathBuf>,
        #[arg(long)] parallel: bool,
        #[arg(long)] auto_spec: bool,
        #[arg(long)] max_turns: Option<usize>,
        #[arg(long)] model: Option<String>,
        #[arg(long)] no_sandbox: bool,
        #[arg(long)] no_web: bool,
        /// Optional mirror file path for the unified system log (JSONL)
        #[arg(long)] log_out: Option<PathBuf>,
    },
    /// Inspect the unified System Log (startup timings, TUI/CLI actions, LLM/Decider calls, ToolGuard verdicts)
    Log {
        /// Number of most recent matching events to display (0 for all)
        #[arg(long, default_value_t = 40)] tail: usize,
        /// Filter by event kind (e.g. startup, llm_call, decider_call, tool_guard, tui_event, settings_changed)
        #[arg(long)] kind: Option<String>,
        /// Filter by agent/session name substring
        #[arg(long)] agent: Option<String>,
        /// Show aggregate summary instead of individual events
        #[arg(long)] summary: bool,
        /// Output raw JSON / JSONL
        #[arg(long)] json: bool,
        /// Inspect an explicit system.jsonl file path instead of the default system log
        #[arg(long)] file: Option<PathBuf>,
    },
    /// Send 1 small connectivity ping each to configured Companion and Executor models
    Smoke,
    /// Unified git-versioned Extensions manager (Skills, MCPs, Plugins, shared sources & self-evolution)
    #[command(visible_alias = "extensions")]
    Ext { #[command(subcommand)] action: Option<ExtCommands> },
    /// Manage agentskills.io / openskills Skills
    Skill { #[command(subcommand)] action: Option<SkillCommands> },
    /// Manage MCP servers
    Mcp { #[command(subcommand)] action: Option<McpCommands> },
    /// Manage Plugins & Marketplaces
    Plugin { #[command(subcommand)] action: Option<PluginCommands> },
    /// Query web search (TinyFish / Firecrawl / Exa / RustXNG) or fetch clean Markdown
    Web { #[command(subcommand)] action: WebCommands },
    /// Inspect or cancel standing scheduled timers & recurring crons
    Schedule { #[command(subcommand)] action: Option<ScheduleCommands> },
    /// Internal shared Unix-socket RAG embedding daemon (auto-spawned lazily)
    #[command(hide = true)]
    Ragd {
        #[arg(long, default_value_t = 256)] dim: usize,
        #[arg(long, default_value_t = 300)] idle_secs: u64,
    },
}

#[derive(Subcommand)]
enum RustCommands {
    /// Compile a single `.rs` file (with optional `//! @deps:`) into an executable binary
    Build {
        src: PathBuf,
        #[arg(short = 'o', long = "out")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum ScheduleCommands {
    /// List standing persisted daemon schedules
    List,
    /// Cancel a standing daemon schedule by ID
    Cancel { id: String },
}

fn block_on_lean<F: std::future::Future<Output = Result<()>>>(fut: F) -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(fut)
}

fn main() {
    mochi::system_log::mark_process_boot();
    let res = run_main();
    let exit_code = i32::from(res.is_err());
    mochi::system_log::emit(
        None,
        None,
        mochi::system_log::SystemEventKind::Shutdown {
            exit_code,
            wall_ms: mochi::system_log::process_uptime_ms(),
            resources: mochi::system_log::capture_resource_profile(),
        },
    );
    if let Err(e) = res {
        let f = mochi::banner::CliFmt::stderr();
        f.err(format!("{e:#}"));
        std::process::exit(1);
    }
}

fn try_run_via_bridge(cmd: &Commands) -> Option<Result<()>> {
    let (addr, token) = mochi::agent_bridge::bridge_env()?;
    let op = match cmd {
        Commands::Probe { action: Some(ProbeCommands::Check { path, req, input }), .. } => {
            let owned_stdin = if req.is_some() && input.is_none() && !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                use std::io::Read;
                let mut s = String::new();
                let _ = std::io::stdin().take(256 * 1024).read_to_string(&mut s);
                let t = s.trim().to_string();
                (!t.is_empty()).then_some(t)
            } else {
                None
            };
            mochi::agent_bridge::BridgeOp::ProbeCheck {
                probe_path: path.clone(),
                req_id: req.clone(),
                check_input_json: input.clone().or(owned_stdin),
            }
        }
        Commands::Probe { action: Some(ProbeCommands::Run { probe, json, .. }), .. } => {
            mochi::agent_bridge::BridgeOp::ProbeRun {
                probe_filter: probe.clone(),
                json: *json,
            }
        }
        Commands::Rust { action: RustCommands::Build { src, out } } => {
            let cwd = std::env::current_dir().unwrap_or_default();
            let abs_src = if src.is_absolute() { src.clone() } else { cwd.join(src) };
            let abs_out = if out.is_absolute() { out.clone() } else { cwd.join(out) };
            mochi::agent_bridge::BridgeOp::RustBuild {
                src_path: abs_src,
                out_path: abs_out,
            }
        }
        Commands::Skill { action: Some(SkillCommands::Read { name, file }) } => {
            mochi::agent_bridge::BridgeOp::SkillRead {
                name: name.clone(),
                file: file.clone(),
            }
        }
        Commands::Mcp { action: Some(McpCommands::Call { server, tool, args }) } => {
            let parsed: serde_json::Value = serde_json::from_str(args).unwrap_or_else(|_| serde_json::json!({}));
            mochi::agent_bridge::BridgeOp::McpCall {
                server: server.clone(),
                tool: tool.clone(),
                arguments: parsed,
            }
        }
        Commands::Mcp { action: Some(McpCommands::Read { server, uri }) } => {
            mochi::agent_bridge::BridgeOp::McpReadResource {
                server: server.clone(),
                uri: uri.clone(),
            }
        }
        _ => return None,
    };
    Some(block_on_lean(async move {
        let resp = mochi::agent_bridge::call_bridge(&addr, &token, op).await?;
        if !resp.output.is_empty() {
            println!("{}", resp.output);
        }
        if !resp.ok {
            anyhow::bail!("command failed");
        }
        Ok(())
    }))
}

fn cmd_mode_label(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Tui => "tui",
        Commands::Ask { .. } => "ask",
        Commands::Answer { .. } => "answer",
        Commands::Status { .. } => "status",
        Commands::Probes { .. } => "probes",
        Commands::Resolve { .. } => "resolve",
        Commands::Theme { .. } => "theme",
        Commands::Setup { .. } => "setup",
        Commands::Config { .. } => "config",
        Commands::Auth { .. } => "auth",
        Commands::Profile { .. } => "profile",
        Commands::Persona { .. } => "persona",
        Commands::Clone { .. } => "clone",
        Commands::Chat { .. } => "chat",
        Commands::Project { .. } => "project",
        Commands::Update { .. } => "update",
        Commands::Uninstall { .. } => "uninstall",
        Commands::Probe { .. } => "probe",
        Commands::Rust { .. } => "rust",
        Commands::Rag { .. } => "rag",
        Commands::Run { .. } => "run",
        Commands::Log { .. } => "log",
        Commands::Smoke => "smoke",
        Commands::Ext { .. } => "ext",
        Commands::Skill { .. } => "skill",
        Commands::Mcp { .. } => "mcp",
        Commands::Plugin { .. } => "plugin",
        Commands::Web { .. } => "web",
        Commands::Schedule { .. } => "schedule",
        Commands::Ragd { .. } => "ragd",
    }
}

fn run_main() -> Result<()> {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Commands::Tui);
    if let Some(res) = try_run_via_bridge(&cmd) {
        return res;
    }
    let mirror_log = match &cmd {
        Commands::Run { log_out, .. } => log_out.clone(),
        _ => None,
    };
    let data_dir = UserSettings::data_dir();
    if !matches!(cmd, Commands::Log { .. }) {
        mochi::system_log::init_global_log(
            mochi::system_log::default_log_path(&data_dir),
            mirror_log,
        );
    }
    let settings_t0 = std::time::Instant::now();
    let cfg_path = UserSettings::config_file_path();
    let settings = UserSettings::load_from(&cfg_path)?;
    let settings_ms = settings_t0.elapsed().as_millis() as u64;
    let init_t0 = std::time::Instant::now();
    let store = SessionStore::default_global();
    let cfg = MochiConfig::for_workspace(&cli.workspace)
        .with_settings(&settings)
        .with_global_user_store();
    cfg.validate()?;
    let git_init_ms = init_t0.elapsed().as_millis() as u64;
    let mode_label = cmd_mode_label(&cmd);
    if !matches!(cmd, Commands::Log { .. }) {
        mochi::system_log::emit(
            cfg.project_id.as_deref(),
            cfg.conversation_id.as_deref(),
            mochi::system_log::SystemEventKind::Startup {
                mode: mode_label.into(),
                version: env!("CARGO_PKG_VERSION").into(),
                workspace: cli.workspace.display().to_string(),
                init_ms: mochi::system_log::process_uptime_ms(),
                settings_ms,
                git_init_ms,
            },
        );
    }

    let attach = |cfg: MochiConfig| -> Result<MochiConfig> {
        let start_new = cli.new && !cli.continue_conv;
        let (proj, conv) = resolve_session_for_run(&store, &cli.workspace, start_new, cli.resume.as_deref())?;
        Ok(cfg.with_conversation(&store, &proj, &conv))
    };

    let skip_hw_prompt = matches!(
        cmd,
        Commands::Ragd { .. }
            | Commands::Log { .. }
            | Commands::Probe { .. }
            | Commands::Rust { .. }
            | Commands::Setup { .. }
            | Commands::Uninstall { .. }
            | Commands::Update { .. }
            | Commands::Config { .. }
            | Commands::Auth { .. }
            | Commands::Profile { .. }
            | Commands::Theme { .. }
            | Commands::Ask { json: true, .. }
            | Commands::Answer { json: true, .. }
            | Commands::Status { json: true }
            | Commands::Probes { json: true }
            | Commands::Resolve { json: true, .. }
    );
    if !skip_hw_prompt {
        prompt_hardware_embedder_mismatch(&data_dir, settings.embed_dim);
    }

    let cmd_t0 = std::time::Instant::now();
    let is_log_cmd = matches!(cmd, Commands::Log { .. });
    let result = match cmd {
        Commands::Tui => block_on_lean(run_tui(attach(cfg)?, settings, cfg_path)),
        Commands::Ask { message, wait, json } => block_on_lean(async { run_ask_cmd(&attach(cfg)?, &settings, &message, wait, json).await }),
        Commands::Answer { choice, note, wait, json } => block_on_lean(async { run_answer_cmd(&attach(cfg)?, &settings, &choice, note, wait, json).await }),
        Commands::Status { json } => run_status_cmd(&attach(cfg)?, json),
        Commands::Probes { json } => run_probes_cmd(&attach(cfg)?, json),
        Commands::Resolve { resolution, note, wait, json } => block_on_lean(async { run_resolve_cmd(&attach(cfg)?, &settings, &resolution, note, wait, json).await }),
        Commands::Theme { action } => run_theme_cmd(action),
        Commands::Setup { skip_downloads, non_interactive } => {
            if run_setup_wizard(&cfg_path, &UserSettings::data_dir(), skip_downloads, non_interactive)? {
                let fresh = UserSettings::load_from(&cfg_path)?;
                let fresh_cfg = MochiConfig::for_workspace(&cli.workspace).with_settings(&fresh).with_global_user_store();
                block_on_lean(run_tui(attach(fresh_cfg)?, fresh, cfg_path))
            } else {
                Ok(())
            }
        }
        Commands::Config { action } => run_config_cmd(&cfg_path, &settings, action),
        Commands::Auth { action } => run_auth_cmd(&cfg_path, &settings, action.unwrap_or(AuthCommands::Status)),
        Commands::Profile { action } => run_profile_cmd(&cfg_path, &settings, action),
        Commands::Persona { action } => run_persona_cmd(&cfg.persona_path, action),
        Commands::Clone { action } => run_clone_cmd(&cfg, action),
        Commands::Chat { action } => run_chat_cmd(&store, &cli.workspace, action),
        Commands::Project { action } => run_project_cmd(&store, &cli.workspace, action),
        Commands::Update { check } => run_update_cmd(check),
        Commands::Uninstall { yes, all, delete_models, delete_data } => run_uninstall_cmd(yes, all, delete_models, delete_data),
        Commands::Probe { action, spec } => block_on_lean(async {
            let c = attach(cfg)?;
            match (action, spec) {
                (Some(ProbeCommands::Check { path, req, input }), _) => {
                    run_probe_check_cmd(&c, &path, req.as_deref(), input.as_deref()).await
                }
                (Some(ProbeCommands::Run { probe, spec: s, json }), _) => {
                    if let Some(sp) = s {
                        run_probe_cmd(&c, &settings, &sp).await
                    } else {
                        let specs = mochi::rust_probe::discover_probes_in_dir(
                            &c.probes_dir(),
                            &c.workspace_dir,
                            &c.cache_dir.join("probe_bins"),
                        )?;
                        let filtered: Vec<_> = specs
                            .into_iter()
                            .filter(|(_, p)| probe.as_deref().is_none_or(|f| p.name == f))
                            .collect();
                        if filtered.is_empty() {
                            anyhow::bail!("no matching probes found in {}", c.probes_dir().display());
                        }
                        let mut failed = false;
                        let mut reports = Vec::new();
                        for (path, _) in &filtered {
                            if json {
                                let sp = mochi::rust_probe::load_rust_probe(path, &c.workspace_dir, &c.cache_dir.join("probe_bins"))?;
                                let runner = mochi::probe_runner::ProbeRunner::new(mochi::cache::SpecCache::open(&c.cache_dir)?, &c.workspace_dir).with_adapters_dir(c.adapters_dir());
                                let rep = runner.run(&sp, None).await?;
                                if !rep.all_passed() { failed = true; }
                                reports.push(rep);
                            } else if run_probe_cmd(&c, &settings, path).await.is_err() {
                                failed = true;
                            }
                        }
                        if json {
                            println!("{}", serde_json::to_string_pretty(&reports)?);
                        }
                        if failed {
                            anyhow::bail!("One or more probes failed");
                        }
                        Ok(())
                    }
                }
                (None, Some(sp)) => run_probe_cmd(&c, &settings, &sp).await,
                (None, None) => anyhow::bail!("use `mochi probe check <path>`, `mochi probe run`, or `mochi probe --spec <path>`"),
            }
        }),
        Commands::Rust { action: RustCommands::Build { src, out } } => block_on_lean(async {
            let c = attach(cfg)?;
            run_rust_build_cmd(&c, &src, &out).await
        }),
        Commands::Rag { action } => run_rag_cmd(&cfg, &settings, action),
        Commands::Run { task, spec, parallel, auto_spec, max_turns, model, no_sandbox, no_web, log_out } => block_on_lean(async {
            let mut c = attach(cfg)?;
            if let Some(t) = max_turns { c.max_executor_turns = t; c.max_specifier_turns = t; }
            if let Some(m) = model {
                c.companion_model = m.clone();
                c.specifier_model = m.clone();
                c.executor_model = m.clone();
                c.decider_model = m.clone();
                c.research_model = m.clone();
                c.enhancer_model = m;
            }
            if no_sandbox { c.sandbox_enabled = false; }
            if no_web { c.web_research_enabled = false; }
            run_headless_cmd(&c, &settings, &task, &spec, parallel, auto_spec, log_out.as_deref()).await
        }),
        Commands::Log { tail, kind, agent, summary, json, file } => {
            run_log_cmd(tail, kind.as_deref(), agent.as_deref(), summary, json, file.as_deref())
        }
        Commands::Smoke => block_on_lean(run_smoke_cmd(&cfg, &settings)),
        Commands::Ext { action } => block_on_lean(async { run_ext_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Skill { action } => block_on_lean(async { run_skill_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Mcp { action } => block_on_lean(async { run_mcp_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Plugin { action } => block_on_lean(async { run_plugin_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Web { action } => block_on_lean(async { run_web_cli(action, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Schedule { action } => {
            let store = mochi::scheduler::ScheduleStore::new(UserSettings::data_dir());
            let f = mochi::banner::CliFmt::auto();
            match action.unwrap_or(ScheduleCommands::List) {
                ScheduleCommands::List => {
                    let entries = store.list_all()?;
                    if entries.is_empty() {
                        f.info("No standing schedules.");
                    } else {
                        for e in &entries {
                            println!("{}", mochi::scheduler::format_entry_line(e));
                        }
                    }
                    Ok(())
                }
                ScheduleCommands::Cancel { id } => {
                    if store.remove(&id)? {
                        f.ok(format!("Cancelled schedule {id}"));
                        Ok(())
                    } else {
                        anyhow::bail!("Schedule not found: {id}");
                    }
                }
            }
        }
        Commands::Ragd { dim, idle_secs } => {
            mochi::ragd::run_ragd_server(&UserSettings::data_dir(), &mochi::embedder::default_model_cache_dir(), dim, idle_secs)
        }
    };
    if !is_log_cmd {
        mochi::system_log::emit(
            None,
            None,
            mochi::system_log::SystemEventKind::CliCommand {
                command: mode_label.into(),
                ok: result.is_ok(),
                duration_ms: cmd_t0.elapsed().as_millis() as u64,
                detail: result.as_ref().err().map(|e| format!("{e:#}")).unwrap_or_default(),
            },
        );
    }
    result
}
