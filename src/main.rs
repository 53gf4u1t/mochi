use anyhow::Result;
use clap::{Parser, Subcommand};
use mochi::cli::{
    CloneCommands, ConfigCommands, PersonaCommands, RagCommands, run_clone_cmd, run_config_cmd,
    run_headless_cmd, run_persona_cmd, run_probe_cmd, run_rag_cmd, run_smoke_cmd, run_update_cmd,
};
use mochi::config::{MochiConfig, UserSettings};
use mochi::session::SessionStore;
use mochi::session_cli::{
    ChatCommands, ProjectCommands, resolve_session_for_run, run_chat_cmd, run_project_cmd,
};
use mochi::setup::{run_setup_wizard, run_uninstall_cmd};
use mochi::tui::run_tui;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "mochi",
    version,
    about = "Minimal spec-driven AI agent harness (invoke `mochi` with no subcommand for TUI)"
)]
struct Cli {
    #[arg(long, default_value = ".")]
    workspace: PathBuf,
    /// Continue the most recent active conversation in this project (default)
    #[arg(short = 'c', long = "continue")]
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
enum Commands {
    /// Launch the minimal 3-pane terminal UI (default when invoked bare)
    Tui,
    /// Interactive stepper setup wizard: API key, searchable model picker, Clone preset & runtime install
    Setup {
        /// Write config & materialize Clone scripts without downloading models or syncing venv
        #[arg(long)]
        skip_downloads: bool,
        /// Run plain non-interactive CLI setup instead of the full-screen interactive wizard
        #[arg(long)]
        non_interactive: bool,
    },
    /// Inspect, update, or reset stored user configuration
    Config { #[command(subcommand)] action: Option<ConfigCommands> },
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
        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
        /// Shorthand for --delete-models --delete-data (deletes everything)
        #[arg(long)]
        all: bool,
        /// Also delete downloaded models in resources/models/ (keeps config & data)
        #[arg(long)]
        delete_models: bool,
        /// Also delete app data, projects, RAG store, Clone venv & config (keeps models unless --delete-models)
        #[arg(long)]
        delete_data: bool,
    },
    /// Run a Rust (.rs) or JSON Probe spec against its stdio Adapter
    Probe { #[arg(long)] spec: PathBuf },
    /// Manage the global USearch LSM-HNSW + FTS5 + SQLite WAL RAG memory store
    Rag { #[command(subcommand)] action: RagCommands },
    /// Run headless Specifier/Executor loop on a task
    Run {
        #[arg(long)] task: String,
        #[arg(long)] spec: Vec<PathBuf>,
        #[arg(long)] parallel: bool,
        #[arg(long)] max_turns: Option<usize>,
    },
    /// Send 1 small connectivity ping each to configured Orchestrator and Executor models
    Smoke,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg_path = UserSettings::config_file_path();
    let settings = UserSettings::load_from(&cfg_path)?;
    let store = SessionStore::default_global();
    let mut cfg = MochiConfig::for_workspace(&cli.workspace)
        .with_settings(&settings)
        .with_global_user_store();
    cfg.validate()?;

    match cli.command.unwrap_or(Commands::Tui) {
        Commands::Tui => {
            let (proj, conv) = resolve_session_for_run(&store, &cli.workspace, cli.new, cli.resume.as_deref())?;
            cfg = cfg.with_conversation(&store, &proj, &conv);
            run_tui(cfg, settings, cfg_path).await
        }
        Commands::Setup { skip_downloads, non_interactive } => run_setup_wizard(&cfg_path, &UserSettings::data_dir(), skip_downloads, non_interactive),
        Commands::Config { action } => run_config_cmd(&cfg_path, &settings, action),
        Commands::Persona { action } => run_persona_cmd(&cfg.persona_path, action),
        Commands::Clone { action } => run_clone_cmd(&cfg, action),
        Commands::Chat { action } => run_chat_cmd(&store, &cli.workspace, action),
        Commands::Project { action } => run_project_cmd(&store, &cli.workspace, action),
        Commands::Update { check } => run_update_cmd(check),
        Commands::Uninstall { yes, all, delete_models, delete_data } => run_uninstall_cmd(yes, all, delete_models, delete_data),
        Commands::Probe { spec } => run_probe_cmd(&cfg, &settings, &spec).await,
        Commands::Rag { action } => run_rag_cmd(&cfg, &settings, action),
        Commands::Run { task, spec, parallel, max_turns } => {
            let (proj, conv) = resolve_session_for_run(&store, &cli.workspace, cli.new, cli.resume.as_deref())?;
            cfg = cfg.with_conversation(&store, &proj, &conv);
            if let Some(t) = max_turns { cfg.max_executor_turns = t.max(1); }
            run_headless_cmd(&cfg, &settings, &task, &spec, parallel).await
        }
        Commands::Smoke => run_smoke_cmd(&cfg, &settings).await,
    }
}
