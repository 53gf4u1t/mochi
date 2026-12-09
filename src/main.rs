use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mochi::cache::SpecCache;
use mochi::clone::{CloneJudge, OptiqCloneClient};
use mochi::config::{
    DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, load_persona,
};
use mochi::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use mochi::ledger::LivingLedger;
use mochi::llm::{ChatMessage, LlmClient, OpenRouterClient};
use mochi::orchestrator::Specifier;
use mochi::probe::{CheckKind, ProbeRunner, ProbeSpec, SubjectiveEvaluator};
use mochi::rag::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, RagStore, default_model_cache_dir};
use mochi::tui::run_tui;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "mochi", version, about = "Minimal spec-driven AI agent harness")]
struct Cli {
    #[arg(long, default_value = ".")]
    workspace: PathBuf,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the minimal 3-pane ratatui interface
    Tui,
    /// Run a Probe JSON spec against its stdio Adapter
    Probe {
        #[arg(long)]
        spec: PathBuf,
    },
    /// Manage the local fastembed + sqlite-vec RAG confidence store
    Rag {
        #[command(subcommand)]
        action: RagCommands,
    },
    /// Run headless Specifier/Executor loop on a task (requires OPENROUTER_API_KEY)
    Run {
        #[arg(long)]
        task: String,
        #[arg(long)]
        spec: Option<PathBuf>,
    },
    /// Send 1 tiny `:free` ping each to Orchestrator and Executor on OpenRouter
    Smoke,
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
    let cfg = MochiConfig::for_workspace(&cli.workspace);
    cfg.validate()?;

    match cli.command {
        Commands::Tui => run_tui(cfg),
        Commands::Probe { spec } => run_probe_cmd(&cfg, &spec).await,
        Commands::Rag { action } => run_rag_cmd(&cfg, action),
        Commands::Run { task, spec } => run_headless_cmd(&cfg, &task, spec.as_deref()).await,
        Commands::Smoke => run_smoke_cmd(&cfg).await,
    }
}

async fn run_probe_cmd(cfg: &MochiConfig, spec_path: &PathBuf) -> Result<()> {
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
        let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
        let store = RagStore::open(cfg.rag_db_path(), embedder.dim())?;
        let persona = load_persona(&cfg.persona_path);
        let client = OptiqCloneClient::new(
            cfg.clone_url.clone(),
            "mlx-community/Qwen2.5-3B-Instruct-4bit",
            None,
        );
        let judge = CloneJudge::new(store, embedder, client, persona, cfg.confidence_threshold);
        runner.run(&spec, Some(&judge as &dyn SubjectiveEvaluator)).await?
    } else {
        runner.run(&spec, None).await?
    };

    print!("{}", report.format_summary());
    if !report.all_passed() {
        std::process::exit(1);
    }
    Ok(())
}

fn run_rag_cmd(cfg: &MochiConfig, action: RagCommands) -> Result<()> {
    let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
    let mut store = RagStore::open(cfg.rag_db_path(), DEFAULT_EMBED_DIM)?;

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
    task: &str,
    spec_path: Option<&std::path::Path>,
) -> Result<()> {
    let api_key = std::env::var("OPENROUTER_API_KEY")
        .context("OPENROUTER_API_KEY is not set; export it to run live :free models")?;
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
            ExecutorEvent::Compacted { count } => println!("  context compacted (#{count})"),
        })
        .await?;

    match outcome {
        ExecutorOutcome::Done {
            summary,
            turns,
            compactions,
        } => println!("DONE in {turns} turns (compactions={compactions}): {summary}"),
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

async fn run_smoke_cmd(cfg: &MochiConfig) -> Result<()> {
    let Ok(api_key) = std::env::var("OPENROUTER_API_KEY") else {
        println!(
            "OPENROUTER_API_KEY is not set; skipping live smoke call.\n\
             Export OPENROUTER_API_KEY and re-run `mochi smoke` to ping:\n\
             - Orchestrator/Specifier: {DEFAULT_ORCHESTRATOR_MODEL}\n\
             - Executor:               {DEFAULT_EXECUTOR_MODEL}"
        );
        return Ok(());
    };
    if api_key.trim().is_empty() {
        println!("OPENROUTER_API_KEY is empty; skipping live smoke call.");
        return Ok(());
    }

    let client = OpenRouterClient::with_endpoint(api_key, &cfg.openrouter_url);
    for (role, model) in [
        ("Orchestrator/Specifier", cfg.orchestrator_model.as_str()),
        ("Executor", cfg.executor_model.as_str()),
    ] {
        let resp = client
            .chat(model, &[ChatMessage::user("Reply with OK")], Some(16))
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
