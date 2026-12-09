use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use mochi::cache::SpecCache;
use mochi::clone::{CloneJudge, OptiqCloneClient};
use mochi::config::{
    DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, PERSONA_WRITING_GUIDE,
    UserSettings, load_persona, mask_api_key, save_persona,
};
use mochi::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use mochi::ledger::LivingLedger;
use mochi::llm::{ChatMessage, LlmClient, OpenRouterClient};
use mochi::orchestrator::Specifier;
use mochi::probe::{CheckKind, ProbeRunner, ProbeSpec, SubjectiveEvaluator};
use mochi::rag::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, RagStore, default_model_cache_dir};
use mochi::tui::run_tui;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "mochi",
    version,
    about = "Minimal spec-driven AI agent harness (invoke `mochi` with no subcommand for TUI)"
)]
struct Cli {
    #[arg(long, default_value = ".")]
    workspace: PathBuf,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the minimal 3-pane ratatui interface (default when invoked bare)
    Tui,
    /// Interactive setup wizard for OpenRouter API key & :free model defaults (saved 0600)
    Setup,
    /// Inspect or reset stored user configuration
    Config {
        #[command(subcommand)]
        action: Option<ConfigCommands>,
    },
    /// View, guide, or update your global ~/.config/mochi/persona.md
    Persona {
        #[command(subcommand)]
        action: Option<PersonaCommands>,
    },
    /// Check for updates or print upgrade command
    Update {
        #[arg(long)]
        check: bool,
    },
    /// Run a Probe JSON spec against its stdio Adapter
    Probe {
        #[arg(long)]
        spec: PathBuf,
    },
    /// Manage the local Qwen3-Embedding-0.6B + sqlite-vec RAG confidence store
    Rag {
        #[command(subcommand)]
        action: RagCommands,
    },
    /// Run headless Specifier/Executor loop on a task
    Run {
        #[arg(long)]
        task: String,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long)]
        max_turns: Option<usize>,
    },
    /// Send 1 tiny `:free` ping each to Orchestrator and Executor on OpenRouter
    Smoke,
}

#[derive(Subcommand)]
enum ConfigCommands {
    Show,
    Path,
    Reset,
}

#[derive(Subcommand)]
enum PersonaCommands {
    Show,
    Path,
    Guide,
    Set {
        #[arg(long, allow_hyphen_values = true)]
        text: String,
    },
}

#[derive(Subcommand)]
enum RagCommands {
    Add {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        verdict: String,
        #[arg(long)]
        reasoning: String,
        #[arg(long, default_value = "manual")]
        source: String,
    },
    Query {
        #[arg(long)]
        text: String,
        #[arg(long, default_value_t = 3)]
        top_k: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg_path = UserSettings::config_file_path();
    let settings = UserSettings::load_from(&cfg_path)?;
    let mut cfg = MochiConfig::for_workspace(&cli.workspace).with_settings(&settings);
    cfg.validate()?;

    match cli.command.unwrap_or(Commands::Tui) {
        Commands::Tui => run_tui(cfg, settings, cfg_path).await,
        Commands::Setup => run_setup_wizard(&cfg_path),
        Commands::Config { action } => run_config_cmd(&cfg_path, &settings, action),
        Commands::Persona { action } => run_persona_cmd(&cfg.persona_path, action),
        Commands::Update { check } => run_update_cmd(check),
        Commands::Probe { spec } => run_probe_cmd(&cfg, &settings, &spec).await,
        Commands::Rag { action } => run_rag_cmd(&cfg, &settings, action),
        Commands::Run {
            task,
            spec,
            max_turns,
        } => {
            if let Some(t) = max_turns {
                cfg.max_executor_turns = t.max(1);
            }
            run_headless_cmd(&cfg, &settings, &task, spec.as_deref()).await
        }
        Commands::Smoke => run_smoke_cmd(&cfg, &settings).await,
    }
}

fn run_persona_cmd(persona_path: &PathBuf, action: Option<PersonaCommands>) -> Result<()> {
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => println!("{PERSONA_WRITING_GUIDE}"),
        PersonaCommands::Show => {
            let content = load_persona(persona_path);
            println!("Persona path: {}", persona_path.display());
            if content.trim().is_empty() {
                println!("(empty — write with `mochi persona set --text ...` or F3 in TUI)");
                println!("\n{PERSONA_WRITING_GUIDE}");
            } else {
                println!("{content}");
            }
        }
        PersonaCommands::Set { text } => {
            save_persona(persona_path, &text)?;
            println!("Saved persona to {}", persona_path.display());
        }
    }
    Ok(())
}

fn run_setup_wizard(cfg_path: &PathBuf) -> Result<()> {
    println!("Mochi Setup Wizard");
    println!("------------------");
    println!("Provider: OpenRouter (only supported provider; $0.00 :free models enforced)");
    println!("  Orchestrator/Specifier: {DEFAULT_ORCHESTRATOR_MODEL}");
    println!("  Executor:               {DEFAULT_EXECUTOR_MODEL}");
    print!("Enter OpenRouter API key (input hidden, Enter to confirm): ");
    io::stdout().flush()?;

    let key = read_secret_line()?;
    println!();
    if key.trim().is_empty() {
        anyhow::bail!("Aborted: empty API key.");
    }

    let mut settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    settings.openrouter_api_key = Some(key.trim().to_string());
    settings.save_to(cfg_path)?;
    println!(
        "Saved {} ({}) with 0600 permissions.",
        cfg_path.display(),
        mask_api_key(key.trim())
    );
    Ok(())
}

fn read_secret_line() -> Result<String> {
    if enable_raw_mode().is_err() {
        let mut buf = String::new();
        io::stdin().read_line(&mut buf)?;
        return Ok(buf);
    }
    struct RawGuard;
    impl Drop for RawGuard {
        fn drop(&mut self) {
            let _ = disable_raw_mode();
        }
    }
    let _guard = RawGuard;
    let mut out = String::new();
    loop {
        if let Event::Key(k) = event::read()?
            && k.kind == KeyEventKind::Press
        {
            match k.code {
                KeyCode::Enter => break,
                KeyCode::Backspace => {
                    out.pop();
                }
                KeyCode::Esc => {
                    out.clear();
                    break;
                }
                KeyCode::Char(c) => out.push(c),
                _ => {}
            }
        }
    }
    Ok(out)
}

fn run_config_cmd(
    cfg_path: &PathBuf,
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
        ConfigCommands::Show => {
            let masked = settings
                .resolve_api_key()
                .map(|k| mask_api_key(&k))
                .unwrap_or_else(|| "(unset)".into());
            println!("Config path:  {}", cfg_path.display());
            println!("Provider:     {}", settings.provider);
            println!("API key:      {masked}");
            println!("Orchestrator: {}", settings.orchestrator_model);
            println!("Specifier:    {}", settings.specifier_model);
            println!("Executor:     {}", settings.executor_model);
            println!("Embed dim:    {}", settings.embed_dim);
            println!("Conf thresh:  {:.2}", settings.confidence_threshold);
        }
    }
    Ok(())
}

fn run_update_cmd(check_only: bool) -> Result<()> {
    println!("Current version: mochi v{}", env!("CARGO_PKG_VERSION"));
    println!("Repository:      https://github.com/53gf4u1t/mochi");
    if check_only {
        println!("Run `cargo install --git https://github.com/53gf4u1t/mochi --force` to update.");
        return Ok(());
    }
    println!("To update safely from main:");
    println!("  cargo install --git https://github.com/53gf4u1t/mochi --force");
    Ok(())
}

async fn run_probe_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    spec_path: &PathBuf,
) -> Result<()> {
    let raw = fs::read_to_string(spec_path)
        .with_context(|| format!("read probe spec {}", spec_path.display()))?;
    let spec: ProbeSpec = serde_json::from_str(&raw).context("parse ProbeSpec JSON")?;
    let cache = SpecCache::open(&cfg.cache_dir)?;
    let runner = ProbeRunner::new(cache);

    let needs_judge = spec
        .requests
        .iter()
        .any(|r| matches!(r.check, CheckKind::Subjective { .. }));

    let report = if needs_judge {
        let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), settings.embed_dim)?;
        let store = RagStore::open(cfg.rag_db_path(), embedder.dim())?;
        let persona = load_persona(&cfg.persona_path);
        let client = OptiqCloneClient::new(
            cfg.clone_url.clone(),
            "mlx-community/Qwen2.5-3B-Instruct-4bit",
            None,
        );
        let judge = CloneJudge::new(store, embedder, client, persona, cfg.confidence_threshold);
        runner
            .run(&spec, Some(&judge as &dyn SubjectiveEvaluator))
            .await?
    } else {
        runner.run(&spec, None).await?
    };

    print!("{}", report.format_summary());
    if !report.all_passed() {
        std::process::exit(1);
    }
    Ok(())
}

fn run_rag_cmd(cfg: &MochiConfig, settings: &UserSettings, action: RagCommands) -> Result<()> {
    let dim = settings.embed_dim.max(32);
    let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), dim)?;
    let mut store = RagStore::open(cfg.rag_db_path(), DEFAULT_EMBED_DIM.min(dim))?;

    match action {
        RagCommands::Add {
            prompt,
            verdict,
            reasoning,
            source,
        } => {
            let rowid = store.add_example(&embedder, &prompt, &verdict, &reasoning, &source)?;
            println!(
                "Added RAG example #{} (total={}) -> {}",
                rowid,
                store.count()?,
                cfg.rag_db_path().display()
            );
        }
        RagCommands::Query { text, top_k } => {
            let (confidence, hits) = store.confidence_score(&embedder, &text, top_k)?;
            println!(
                "Query: \"{text}\"\nConfidence: {confidence:.4} (threshold={:.2}, total_examples={})",
                cfg.confidence_threshold,
                store.count()?
            );
            for (idx, h) in hits.iter().enumerate() {
                println!(
                    "  {}. [sim={:.4} dist={:.4}] {} -> {} ({})",
                    idx + 1,
                    h.similarity,
                    h.cosine_distance,
                    h.example.verdict,
                    h.example.prompt,
                    h.example.reasoning
                );
            }
        }
    }
    Ok(())
}

async fn run_headless_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    task: &str,
    spec_path: Option<&std::path::Path>,
) -> Result<()> {
    let api_key = settings.resolve_api_key().context(
        "No OpenRouter API key found. Run `mochi setup` or export OPENROUTER_API_KEY.",
    )?;
    let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));
    let specifier = Specifier::new(&cfg.specifier_model, Arc::clone(&llm))?;

    let (probes, readonly_paths) = if let Some(path) = spec_path {
        let raw = fs::read_to_string(path)?;
        let spec: ProbeSpec = serde_json::from_str(&raw)?;
        (vec![spec], vec![path.to_path_buf()])
    } else {
        let ledger = LivingLedger::new(task);
        (specifier.generate_probes(&ledger).await?, Vec::new())
    };
    specifier.set_probes(probes.clone()).await;

    let mut executor = ExecutorLoop::new(cfg, llm.as_ref(), probes, None, &specifier)
        .with_readonly_probe_paths(readonly_paths);
    let outcome = executor
        .run(task, &mut |ev| match ev {
            ExecutorEvent::TurnStarted { turn, meter } => println!("Turn {turn}: {meter}"),
            ExecutorEvent::BashExecuted {
                command,
                exit_code,
                timed_out,
            } => println!("  bash `{command}` -> exit={exit_code:?} timed_out={timed_out}"),
            ExecutorEvent::ProbeFinished {
                probe_name,
                passed,
                cache_hits,
            } => println!("  probe `{probe_name}` passed={passed} cache_hits={cache_hits}"),
            ExecutorEvent::CircuitTripped {
                probe_name,
                request_id,
                streak,
            } => println!("  CIRCUIT TRIPPED `{probe_name}/{request_id}` streak={streak}"),
            ExecutorEvent::AppealResolved { summary } => println!("  appeal: {summary}"),
            ExecutorEvent::SelfPruned {
                turn,
                before_tokens,
                after_tokens,
                edit_number,
            } => println!(
                "  self-pruned #{edit_number} (turn {turn}): {before_tokens} -> {after_tokens} tok"
            ),
            ExecutorEvent::Compacted { count } => println!("  emergency compacted (#{count})"),
            ExecutorEvent::ParseError { turn, error } => {
                println!("  parse retry on turn {turn}: {error}")
            }
        })
        .await?;

    match outcome {
        ExecutorOutcome::Done {
            summary,
            turns,
            compactions,
            self_prunes,
            tokens_self_pruned,
        } => println!(
            "DONE in {turns} turns (self_prunes={self_prunes}, saved={tokens_self_pruned} tok, emergency_compactions={compactions}): {summary}"
        ),
        ExecutorOutcome::EscalatedToUser {
            question,
            contradiction,
            turns,
        } => println!("ESCALATED at turn {turns}: {question}\nContradiction: {contradiction}"),
        ExecutorOutcome::MaxTurnsReached { turns } => {
            println!("Stopped at max_turns={turns}")
        }
    }
    Ok(())
}

async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let Some(api_key) = settings.resolve_api_key() else {
        println!(
            "No OpenRouter API key configured; skipping live smoke call.\n\
             Run `mochi setup` (recommended) or export OPENROUTER_API_KEY, then run `mochi smoke`:\n\
             - Orchestrator/Specifier: {}\n\
             - Executor:               {}",
            cfg.orchestrator_model, cfg.executor_model
        );
        return Ok(());
    };

    let client = OpenRouterClient::with_endpoint(api_key, &cfg.openrouter_url);
    for (role, model) in [
        ("Orchestrator/Specifier", cfg.orchestrator_model.as_str()),
        ("Executor", cfg.executor_model.as_str()),
    ] {
        let resp = client
            .chat(model, &[ChatMessage::user("Reply with OK")], Some(128))
            .await?;
        println!(
            "[{role}] model={} prompt_tok={} completion_tok={} reply={}",
            resp.model,
            resp.prompt_tokens,
            resp.completion_tokens,
            resp.content.trim()
        );
    }
    Ok(())
}
