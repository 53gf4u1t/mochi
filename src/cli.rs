use crate::cache::SpecCache;
use crate::clone::{CloneJudge, OptiqCloneClient};
use crate::config::{
    DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, PERSONA_WRITING_GUIDE,
    UserSettings, load_persona, mask_api_key, save_persona,
};
use crate::embedder::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, default_model_cache_dir};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::LivingLedger;
use crate::llm::{ChatMessage, LlmClient, OpenRouterClient};
use crate::probe::{CheckKind, ProbeSpec, SubjectiveEvaluator};
use crate::probe_runner::ProbeRunner;
use crate::rag::RagStore;
use crate::specifier::Specifier;
use anyhow::{Context, Result};
use clap::Subcommand;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

#[derive(Subcommand)]
pub enum ConfigCommands {
    Show,
    Path,
    Reset,
    Set {
        #[arg(long)] orchestrator_model: Option<String>,
        #[arg(long)] specifier_model: Option<String>,
        #[arg(long)] executor_model: Option<String>,
        #[arg(long)] confidence_threshold: Option<f32>,
    },
}

#[derive(Subcommand)]
pub enum PersonaCommands {
    Show,
    Path,
    Guide,
    Set { #[arg(long, allow_hyphen_values = true)] text: String },
}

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
    Query {
        #[arg(long, allow_hyphen_values = true)] text: String,
        #[arg(long, default_value_t = 5)] top_k: usize,
        #[arg(long)] project: Option<String>,
    },
    Compact,
    Stats,
}

pub fn run_persona_cmd(persona_path: &Path, action: Option<PersonaCommands>) -> Result<()> {
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => println!("{PERSONA_WRITING_GUIDE}"),
        PersonaCommands::Show => {
            let content = load_persona(persona_path);
            println!("Persona path: {}", persona_path.display());
            if content.trim().is_empty() {
                println!("(empty — write with `mochi persona set --text ...` or F3 in TUI)\n\n{PERSONA_WRITING_GUIDE}");
            } else { println!("{content}"); }
        }
        PersonaCommands::Set { text } => { save_persona(persona_path, &text)?; println!("Saved persona to {}", persona_path.display()); }
    }
    Ok(())
}

pub fn run_setup_wizard(cfg_path: &Path) -> Result<()> {
    println!("Mochi Setup Wizard\n------------------");
    println!("Provider: OpenRouter (any model ID supported; configure via `mochi config set`)");
    println!("  Default Orchestrator/Specifier: {DEFAULT_ORCHESTRATOR_MODEL}");
    println!("  Default Executor:               {DEFAULT_EXECUTOR_MODEL}");
    print!("Enter OpenRouter API key (input hidden, Enter to confirm): ");
    io::stdout().flush()?;
    let key = read_secret_line()?;
    println!();
    if key.trim().is_empty() { anyhow::bail!("Aborted: empty API key."); }
    let mut settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    settings.openrouter_api_key = Some(key.trim().to_string());
    settings.save_to(cfg_path)?;
    println!("Saved {} ({}) with 0600 permissions.", cfg_path.display(), mask_api_key(key.trim()));
    Ok(())
}

fn read_secret_line() -> Result<String> {
    if enable_raw_mode().is_err() {
        let mut buf = String::new();
        io::stdin().read_line(&mut buf)?;
        return Ok(buf);
    }
    struct RawGuard;
    impl Drop for RawGuard { fn drop(&mut self) { let _ = disable_raw_mode(); } }
    let _guard = RawGuard;
    let mut out = String::new();
    while let Event::Key(k) = event::read()? {
        if k.kind != KeyEventKind::Press { continue; }
        match k.code {
            KeyCode::Enter => break, KeyCode::Backspace => { out.pop(); }
            KeyCode::Esc => { out.clear(); break; } KeyCode::Char(c) => out.push(c), _ => {}
        }
    }
    Ok(out)
}

pub fn run_config_cmd(cfg_path: &Path, settings: &UserSettings, action: Option<ConfigCommands>) -> Result<()> {
    match action.unwrap_or(ConfigCommands::Show) {
        ConfigCommands::Path => println!("{}", cfg_path.display()),
        ConfigCommands::Reset => {
            if cfg_path.exists() { fs::remove_file(cfg_path)?; println!("Removed {}", cfg_path.display()); }
            else { println!("No config file at {}", cfg_path.display()); }
        }
        ConfigCommands::Set { orchestrator_model, specifier_model, executor_model, confidence_threshold } => {
            let mut next = settings.clone();
            if let Some(m) = orchestrator_model { next.orchestrator_model = m; }
            if let Some(m) = specifier_model { next.specifier_model = m; }
            if let Some(m) = executor_model { next.executor_model = m; }
            if let Some(t) = confidence_threshold { next.confidence_threshold = t; }
            next.save_to(cfg_path)?;
            println!("Updated {} (Orch={}, Spec={}, Exec={})", cfg_path.display(), next.orchestrator_model, next.specifier_model, next.executor_model);
        }
        ConfigCommands::Show => {
            let masked = settings.resolve_api_key().map(|k| mask_api_key(&k)).unwrap_or_else(|| "(unset)".into());
            println!("Config path:  {}\nData dir:     {}\nProvider:     {}\nAPI key:      {masked}\nOrchestrator: {}\nSpecifier:    {}\nExecutor:     {}\nEmbed dim:    {}\nConf thresh:  {:.2}",
                cfg_path.display(), UserSettings::data_dir().display(), settings.provider, settings.orchestrator_model, settings.specifier_model, settings.executor_model, settings.embed_dim, settings.confidence_threshold);
        }
    }
    Ok(())
}

pub fn run_update_cmd(_check_only: bool) -> Result<()> {
    println!("Current version: mochi v{}\nRepository: https://github.com/53gf4u1t/mochi\nUpdate: cargo install --git https://github.com/53gf4u1t/mochi --force", env!("CARGO_PKG_VERSION"));
    Ok(())
}

pub async fn run_probe_cmd(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<()> {
    let spec: ProbeSpec = serde_json::from_str(&fs::read_to_string(spec_path).with_context(|| format!("read probe spec {}", spec_path.display()))?).context("parse ProbeSpec JSON")?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?);
    let needs_judge = spec.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. }));
    let report = if needs_judge {
        let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), settings.embed_dim)?;
        let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), embedder.dim())?;
        let judge = CloneJudge::new(store, embedder, OptiqCloneClient::new(cfg.clone_url.clone(), "mlx-community/Qwen2.5-3B-Instruct-4bit", None), load_persona(&cfg.persona_path), cfg.confidence_threshold);
        runner.run(&spec, Some(&judge as &dyn SubjectiveEvaluator)).await?
    } else { runner.run(&spec, None).await? };
    print!("{}", report.format_summary());
    if !report.all_passed() { std::process::exit(1); }
    Ok(())
}

pub fn run_rag_cmd(cfg: &MochiConfig, settings: &UserSettings, action: RagCommands) -> Result<()> {
    let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
    let mut store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), dim)?;
    match action {
        RagCommands::Stats => {
            let s = store.stats()?;
            println!("RAG Store (USearch LSM-HNSW I8 + SQLite WAL):\n  DB:          {} ({} B)\n  USearch idx: {} ({} B)\n  Messages:    {} (base_mmap={}, delta_ram={})\n  Dim / SIMD:  {} / {}\n  Index RAM:   {} B",
                cfg.rag_db_path().display(), s.db_bytes, cfg.rag_index_path().display(), s.base_index_bytes, s.total_messages, s.base_vectors, s.delta_vectors, s.dim, s.hardware_accel, s.memory_usage_bytes);
        }
        RagCommands::Compact => {
            let merged = store.compact_index()?;
            let s = store.stats()?;
            println!("Compacted {merged} delta vectors into {} (base_mmap={}, delta_ram={}, index={} B)", cfg.rag_index_path().display(), s.base_vectors, s.delta_vectors, s.base_index_bytes);
        }
        RagCommands::Add { prompt, verdict, reasoning, source, project, chat } => {
            let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), dim)?;
            let rowid = store.add_message(&embedder, &project, &chat, &prompt, &verdict, &reasoning, &source)?;
            println!("Added RAG message #{rowid} [project={project}, chat={chat}] (total={}) -> {}", store.count()?, cfg.rag_db_path().display());
        }
        RagCommands::Query { text, top_k, project } => {
            let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), dim)?;
            let (confidence, hits) = store.confidence_score_scoped(&embedder, &text, top_k, project.as_deref())?;
            println!("Query: \"{text}\" (scope={})\nConfidence: {confidence:.4} (threshold={:.2}, total_messages={})", project.as_deref().unwrap_or("global"), cfg.confidence_threshold, store.count()?);
            for (idx, h) in hits.iter().enumerate() {
                let lex = if h.lexical_match { "+fts" } else { "" };
                println!("  {}. [sim={:.4} hyb={:.4}{lex} dist={:.4}] [{} / {}] {} -> {} ({})", idx + 1, h.similarity, h.hybrid_score, h.cosine_distance, h.example.project, h.example.chat_id, h.example.verdict, h.example.prompt, h.example.reasoning);
            }
        }
    }
    Ok(())
}

pub async fn run_headless_cmd(cfg: &MochiConfig, settings: &UserSettings, task: &str, spec_path: Option<&Path>) -> Result<()> {
    let api_key = settings.resolve_api_key().context("No OpenRouter API key found. Run `mochi setup` or export OPENROUTER_API_KEY.")?;
    let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));
    let specifier = Specifier::new(&cfg.specifier_model, Arc::clone(&llm))?;
    let (probes, ro) = if let Some(path) = spec_path { (vec![serde_json::from_str(&fs::read_to_string(path)?)?], vec![path.to_path_buf()]) }
    else { (specifier.generate_probes(&LivingLedger::new(task)).await?, Vec::new()) };
    specifier.set_probes(probes.clone()).await;
    let mut executor = ExecutorLoop::new(cfg, llm.as_ref(), probes, None, &specifier).with_readonly_probe_paths(ro);
    let outcome = executor.run(task, &mut |ev| match ev {
        ExecutorEvent::TurnStarted { turn, meter } => println!("Turn {turn}: {meter}"),
        ExecutorEvent::BashExecuted { command, exit_code, timed_out } => println!("  bash `{command}` -> exit={exit_code:?} timed_out={timed_out}"),
        ExecutorEvent::ProbeFinished { probe_name, passed, cache_hits } => println!("  probe `{probe_name}` passed={passed} cache_hits={cache_hits}"),
        ExecutorEvent::CircuitTripped { probe_name, request_id, streak } => println!("  CIRCUIT TRIPPED `{probe_name}/{request_id}` streak={streak}"),
        ExecutorEvent::AppealResolved { summary } => println!("  appeal: {summary}"),
        ExecutorEvent::SelfPruned { turn, before_tokens, after_tokens, edit_number } => println!("  self-pruned #{edit_number} (turn {turn}): {before_tokens} -> {after_tokens} tok"),
        ExecutorEvent::Compacted { count } => println!("  emergency compacted (#{count})"),
        ExecutorEvent::ParseError { turn, error } => println!("  parse retry on turn {turn}: {error}"),
    }).await?;
    match outcome {
        ExecutorOutcome::Done { summary, turns, compactions, self_prunes, tokens_self_pruned } => println!("DONE in {turns} turns (self_prunes={self_prunes}, saved={tokens_self_pruned} tok, emergency_compactions={compactions}): {summary}"),
        ExecutorOutcome::EscalatedToUser { question, contradiction, turns } => println!("ESCALATED at turn {turns}: {question}\nContradiction: {contradiction}"),
        ExecutorOutcome::MaxTurnsReached { turns } => println!("Stopped at max_turns={turns}"),
    }
    Ok(())
}

pub async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let Some(api_key) = settings.resolve_api_key() else {
        println!("No OpenRouter API key configured; skipping live smoke call.\nRun `mochi setup` or export OPENROUTER_API_KEY, then run `mochi smoke`:\n- Orchestrator/Specifier: {}\n- Executor:               {}", cfg.orchestrator_model, cfg.executor_model);
        return Ok(());
    };
    let client = OpenRouterClient::with_endpoint(api_key, &cfg.openrouter_url);
    for (role, model) in [("Orchestrator/Specifier", cfg.orchestrator_model.as_str()), ("Executor", cfg.executor_model.as_str())] {
        let resp = client.chat(model, &[ChatMessage::user("Reply with OK")], Some(128)).await?;
        println!("[{role}] model={} prompt_tok={} completion_tok={} cost=${:.5} reply={}", resp.model, resp.prompt_tokens, resp.completion_tokens, resp.cost_usd, resp.content.trim());
    }
    Ok(())
}
