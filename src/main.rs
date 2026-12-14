use anyhow::Result;
use clap::{Parser, Subcommand};
use mochi::cli::{
    AuthCommands, CloneCommands, ConfigCommands, PersonaCommands, ProfileCommands, RagCommands,
    run_auth_cmd, run_clone_cmd, run_config_cmd, run_headless_cmd, run_persona_cmd, run_probe_cmd,
    run_profile_cmd, run_rag_cmd, run_smoke_cmd, run_update_cmd,
};
use mochi::cli_stateful::{
    ThemeCommands, run_answer_cmd, run_ask_cmd, run_probes_cmd, run_resolve_cmd, run_status_cmd,
    run_theme_cmd,
};
use mochi::config::{MochiConfig, UserSettings};
use mochi::ext_cli::{
    McpCommands, PluginCommands, SkillCommands, WebCommands, run_mcp_cli, run_plugin_cli,
    run_skill_cli, run_web_cli,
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
    /// Run a compiled Rust (.rs) Probe spec against its stdio Adapter
    Probe { #[arg(long)] spec: PathBuf },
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
        #[arg(long)] metrics_out: Option<PathBuf>,
    },
    /// Send 1 small connectivity ping each to configured Companion and Executor models
    Smoke,
    /// Manage agentskills.io / openskills Skills
    Skill { #[command(subcommand)] action: Option<SkillCommands> },
    /// Manage MCP servers
    Mcp { #[command(subcommand)] action: Option<McpCommands> },
    /// Manage Plugins & Marketplaces
    Plugin { #[command(subcommand)] action: Option<PluginCommands> },
    /// Query web search (TinyFish / Exa / RustXNG) or fetch clean Markdown
    Web { #[command(subcommand)] action: WebCommands },
    /// Internal shared Unix-socket RAG embedding daemon (auto-spawned lazily)
    #[command(hide = true)]
    Ragd {
        #[arg(long, default_value_t = 256)] dim: usize,
        #[arg(long, default_value_t = 300)] idle_secs: u64,
    },
}

fn block_on_lean<F: std::future::Future<Output = Result<()>>>(fut: F) -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(fut)
}

fn main() {
    if let Err(e) = run_main() {
        let f = mochi::banner::CliFmt::stderr();
        f.err(format!("{e:#}"));
        std::process::exit(1);
    }
}

fn run_main() -> Result<()> {
    let cli = Cli::parse();
    let cfg_path = UserSettings::config_file_path();
    let settings = UserSettings::load_from(&cfg_path)?;
    let store = SessionStore::default_global();
    let cfg = MochiConfig::for_workspace(&cli.workspace)
        .with_settings(&settings)
        .with_global_user_store();
    cfg.validate()?;

    let attach = |cfg: MochiConfig| -> Result<MochiConfig> {
        let start_new = cli.new && !cli.continue_conv;
        let (proj, conv) = resolve_session_for_run(&store, &cli.workspace, start_new, cli.resume.as_deref())?;
        Ok(cfg.with_conversation(&store, &proj, &conv))
    };

    let cmd = cli.command.unwrap_or(Commands::Tui);
    let skip_hw_prompt = matches!(
        cmd,
        Commands::Ragd { .. }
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
        prompt_hardware_embedder_mismatch(&UserSettings::data_dir(), settings.embed_dim);
    }

    match cmd {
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
        Commands::Probe { spec } => block_on_lean(async { run_probe_cmd(&attach(cfg)?, &settings, &spec).await }),
        Commands::Rag { action } => run_rag_cmd(&cfg, &settings, action),
        Commands::Run { task, spec, parallel, auto_spec, max_turns, model, no_sandbox, no_web, metrics_out } => block_on_lean(async {
            let mut c = attach(cfg)?;
            if let Some(t) = max_turns { c.max_executor_turns = t; c.max_specifier_turns = t; }
            if let Some(m) = model { c.companion_model = m.clone(); c.specifier_model = m.clone(); c.executor_model = m; }
            if no_sandbox { c.sandbox_enabled = false; }
            if no_web { c.web_research_enabled = false; }
            run_headless_cmd(&c, &settings, &task, &spec, parallel, auto_spec, metrics_out.as_deref()).await
        }),
        Commands::Smoke => block_on_lean(run_smoke_cmd(&cfg, &settings)),
        Commands::Skill { action } => block_on_lean(async { run_skill_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Mcp { action } => block_on_lean(async { run_mcp_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Plugin { action } => block_on_lean(async { run_plugin_cli(action, &cli.workspace, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Web { action } => block_on_lean(async { run_web_cli(action, &UserSettings::config_dir(), &UserSettings::data_dir()).await }),
        Commands::Ragd { dim, idle_secs } => {
            mochi::ragd::run_ragd_server(&UserSettings::data_dir(), &mochi::embedder::default_model_cache_dir(), dim, idle_secs)
        }
    }
}
