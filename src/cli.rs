use crate::cache::SpecCache;
use crate::clone::{CloneJudge, OptiqCloneClient};
use crate::clone_data::{dataset_breakdown, record_contradiction_resolution};
use crate::config::{DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, PERSONA_WRITING_GUIDE, UserSettings, load_persona, mask_api_key, save_persona};
use crate::embedder::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, default_model_cache_dir};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::llm::{ChatMessage, LlmClient, OpenRouterClient};
use crate::probe::{CheckKind, SubjectiveEvaluator};
use crate::probe_runner::ProbeRunner;
use crate::rag::RagStore;
use crate::rust_probe::load_probe_spec;
use crate::sandbox::{DenyAllApprover, PermissionApprover, TerminalApprover};
use crate::session::SessionStore;
use crate::specifier::{Specifier, SpecifierSession};
use crate::worktree::{is_git_workspace, run_probes_in_parallel_worktrees_with_approver};
use anyhow::{Context, Result};
use clap::Subcommand;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

#[derive(Subcommand)]
pub enum ConfigCommands {
    Show, Path, Reset,
    Set {
        #[arg(long)] orchestrator_model: Option<String>,
        #[arg(long)] specifier_model: Option<String>,
        #[arg(long)] executor_model: Option<String>,
        #[arg(long)] clone_model: Option<String>,
        #[arg(long)] confidence_threshold: Option<f32>,
    },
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
    Status, Dataset,
    Serve { #[arg(long)] dry_run: bool },
    Train { #[arg(long)] dry_run: bool, #[arg(long, default_value_t = 40)] max_steps: usize },
}

pub fn run_persona_cmd(persona_path: &Path, action: Option<PersonaCommands>) -> Result<()> {
    match action.unwrap_or(PersonaCommands::Show) {
        PersonaCommands::Path => println!("{}", persona_path.display()),
        PersonaCommands::Guide => println!("{PERSONA_WRITING_GUIDE}"),
        PersonaCommands::Show => {
            let content = load_persona(persona_path);
            println!("Persona path: {}", persona_path.display());
            if content.trim().is_empty() { println!("(empty — write with `mochi persona set --text ...` or F3 in TUI)\n\n{PERSONA_WRITING_GUIDE}"); } else { println!("{content}"); }
        }
        PersonaCommands::Set { text } => { save_persona(persona_path, &text)?; println!("Saved persona to {}", persona_path.display()); }
    }
    Ok(())
}

pub fn run_setup_wizard(cfg_path: &Path) -> Result<()> {
    println!("Mochi Setup Wizard\n------------------\nProvider: OpenRouter (any model ID supported; customize via `mochi config set`)");
    println!("  Default Orchestrator/Specifier: {DEFAULT_ORCHESTRATOR_MODEL}\n  Default Executor:               {DEFAULT_EXECUTOR_MODEL}");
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
    if enable_raw_mode().is_err() { let mut b = String::new(); io::stdin().read_line(&mut b)?; return Ok(b); }
    struct RawGuard;
    impl Drop for RawGuard { fn drop(&mut self) { let _ = disable_raw_mode(); } }
    let _g = RawGuard;
    let mut out = String::new();
    while let Event::Key(k) = event::read()? {
        if k.kind != KeyEventKind::Press { continue; }
        match k.code { KeyCode::Enter => break, KeyCode::Backspace => { out.pop(); } KeyCode::Esc => { out.clear(); break; } KeyCode::Char(c) => out.push(c), _ => {} }
    }
    Ok(out)
}

pub fn run_config_cmd(cfg_path: &Path, settings: &UserSettings, action: Option<ConfigCommands>) -> Result<()> {
    match action.unwrap_or(ConfigCommands::Show) {
        ConfigCommands::Path => println!("{}", cfg_path.display()),
        ConfigCommands::Reset => if cfg_path.exists() { fs::remove_file(cfg_path)?; println!("Removed {}", cfg_path.display()); } else { println!("No config file at {}", cfg_path.display()); },
        ConfigCommands::Set { orchestrator_model, specifier_model, executor_model, clone_model, confidence_threshold } => {
            let mut next = settings.clone();
            for (dst, src) in [
                (&mut next.orchestrator_model, orchestrator_model), (&mut next.specifier_model, specifier_model),
                (&mut next.executor_model, executor_model), (&mut next.clone_model, clone_model),
            ] { if let Some(m) = src { *dst = m; } }
            if let Some(t) = confidence_threshold { next.confidence_threshold = t; }
            next.save_to(cfg_path)?;
            println!("Updated {} (Orch={}, Spec={}, Exec={}, Clone={})", cfg_path.display(), next.orchestrator_model, next.specifier_model, next.executor_model, next.clone_model);
        }
        ConfigCommands::Show => {
            let masked = settings.resolve_api_key().map(|k| mask_api_key(&k)).unwrap_or_else(|| "(unset)".into());
            println!("Config path:  {}\nData dir:     {}\nProvider:     {}\nAPI key:      {masked}\nOrchestrator: {}\nSpecifier:    {}\nExecutor:     {}\nClone model:  {} ({})\nEmbed dim:    {}\nConf thresh:  {:.2}",
                cfg_path.display(), UserSettings::data_dir().display(), settings.provider, settings.orchestrator_model, settings.specifier_model, settings.executor_model, settings.clone_model, settings.clone_url, settings.embed_dim, settings.confidence_threshold);
        }
    }
    Ok(())
}

pub fn run_update_cmd(_check_only: bool) -> Result<()> {
    println!("Current version: mochi v{}\nRepository: https://github.com/53gf4u1t/mochi\nUpdate: cargo install --git https://github.com/53gf4u1t/mochi --force", env!("CARGO_PKG_VERSION"));
    Ok(())
}

pub fn run_clone_cmd(cfg: &MochiConfig, action: CloneCommands) -> Result<()> {
    let jsonl = cfg.training_jsonl_path();
    let py_dir = if cfg.workspace_dir.join("clone").exists() { cfg.workspace_dir.join("clone") } else { PathBuf::from("clone") };
    match action {
        CloneCommands::Status => {
            let bd = dataset_breakdown(&jsonl)?;
            println!("Clone Endpoint: {} | Model: {}\nDataset: {} ({} records: qa={}, escalation={}, contradiction={}, causal_think={})",
                cfg.clone_url, cfg.clone_model, jsonl.display(), bd.total, bd.orchestrator_qa, bd.escalation_verdict, bd.contradiction_resolution, bd.with_causal_think);
        }
        CloneCommands::Dataset => {
            let bd = dataset_breakdown(&jsonl)?;
            println!("Training JSONL: {}\n  Total records:           {}\n  Causal <think> chains:   {}\n  Orchestrator Q&A turns:  {}\n  Escalated Judge verdicts:{}\n  Contradiction resolves:  {}",
                jsonl.display(), bd.total, bd.with_causal_think, bd.orchestrator_qa, bd.escalation_verdict, bd.contradiction_resolution);
        }
        CloneCommands::Serve { dry_run } => {
            let mut cmd = Command::new("uv");
            cmd.args(["run", "--project"]).arg(&py_dir).args(["python"]).arg(py_dir.join("serve_clone.py")).args(["--model", &cfg.clone_model]);
            if dry_run { cmd.arg("--dry-run"); }
            if !cmd.status()?.success() { anyhow::bail!("serve_clone.py exited non-zero"); }
        }
        CloneCommands::Train { dry_run, max_steps } => {
            let mut cmd = Command::new("uv");
            cmd.args(["run", "--project"]).arg(&py_dir).args(["python"]).arg(py_dir.join("train_clone.py")).arg("--dataset").arg(&jsonl).args(["--model", &cfg.clone_model, "--max-steps", &max_steps.to_string()]);
            if dry_run { cmd.arg("--dry-run"); }
            if !cmd.status()?.success() { anyhow::bail!("train_clone.py exited non-zero"); }
        }
    }
    Ok(())
}

pub async fn run_probe_cmd(cfg: &MochiConfig, settings: &UserSettings, spec_path: &Path) -> Result<()> {
    let spec = load_probe_spec(spec_path, &cfg.workspace_dir, &cfg.cache_dir.join("probe_bins"))?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?);
    let report = if spec.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. })) {
        let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), settings.embed_dim)?;
        let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), embedder.dim())?;
        let judge = CloneJudge::new(store, embedder, OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone()), load_persona(&cfg.persona_path), cfg.confidence_threshold);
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
        RagCommands::Stats => { let s = store.stats()?; println!("RAG Store (USearch LSM-HNSW I8 + FTS5 + SQLite WAL):\n  DB:          {} ({} B)\n  USearch idx: {} ({} B)\n  Messages:    {} (base_mmap={}, delta_ram={})\n  Dim / SIMD:  {} / {}\n  Index RAM:   {} B", cfg.rag_db_path().display(), s.db_bytes, cfg.rag_index_path().display(), s.base_index_bytes, s.total_messages, s.base_vectors, s.delta_vectors, s.dim, s.hardware_accel, s.memory_usage_bytes); }
        RagCommands::Compact => { let merged = store.compact_index()?; let s = store.stats()?; println!("Compacted {merged} delta vectors into {} (base_mmap={}, delta_ram={}, index={} B)", cfg.rag_index_path().display(), s.base_vectors, s.delta_vectors, s.base_index_bytes); }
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

pub async fn run_headless_cmd(cfg: &MochiConfig, settings: &UserSettings, task: &str, specs_in: &[PathBuf], parallel: bool) -> Result<()> {
    let api_key = settings.resolve_api_key().context("No OpenRouter API key found. Run `mochi setup` or export OPENROUTER_API_KEY.")?;
    let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));
    let specifier = Arc::new(Specifier::new(&cfg.specifier_model, Arc::clone(&llm))?);
    let approver: Arc<dyn PermissionApprover> = if io::stdin().is_terminal() {
        Arc::new(TerminalApprover { store: SessionStore::from_project_data_dir(&cfg.project_data_dir), project_id: cfg.project_id.clone(), conversation_id: cfg.conversation_id.clone() })
    } else { Arc::new(DenyAllApprover) };
    let loaded: Vec<(Option<PathBuf>, _)> = if specs_in.is_empty() {
        SpecifierSession::new(cfg.clone(), Arc::clone(&llm))?.with_approver(Arc::clone(&approver))
            .ingest_orchestrator_turn(task, 8, &mut |_| {}).await?.1.into_iter().map(|(p, s)| (Some(p), s)).collect()
    } else {
        specs_in.iter().map(|p| load_probe_spec(p, &cfg.workspace_dir, &cfg.cache_dir.join("probe_bins")).map(|s| (Some(p.clone()), s))).collect::<Result<Vec<_>>>()?
    };
    let probes_only: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
    specifier.set_probes(probes_only.clone()).await;

    if (parallel || loaded.len() > 1) && is_git_workspace(&cfg.workspace_dir) {
        for r in run_probes_in_parallel_worktrees_with_approver(cfg, Arc::clone(&llm), loaded, None, specifier, task, 4, Some(Arc::clone(&approver))).await? {
            println!("[worktree {}] branch={} merged={} outcome={:?} conflict={:?}", r.probe_name, r.branch, r.merged, r.outcome, r.merge_conflict);
        }
        return Ok(());
    }
    let ro: Vec<_> = loaded.iter().filter_map(|(p, _)| p.clone()).collect();
    let mut executor = ExecutorLoop::new(cfg, llm.as_ref(), probes_only, None, specifier.as_ref()).with_approver(approver).with_readonly_probe_paths(ro);
    let conv_id = cfg.conversation_id.as_deref().unwrap_or("default");
    match executor.run(task, &mut |ev| if let ExecutorEvent::TurnStarted { turn, meter } = ev { println!("Turn {turn}: {meter}"); }).await? {
        ExecutorOutcome::Done { summary, turns, self_prunes, .. } => println!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"),
        ExecutorOutcome::EscalatedToUser { question, contradiction, turns } => {
            println!("ESCALATED at turn {turns}: {question}\nContradiction: {contradiction}");
            if io::stdin().is_terminal() {
                print!("Resolution + reasoning (Enter to skip): "); io::stdout().flush()?;
                let mut line = String::new(); io::stdin().read_line(&mut line)?;
                if !line.trim().is_empty() { record_contradiction_resolution(None, &cfg.training_jsonl_path(), &cfg.project_name, conv_id, &question, &contradiction, line.trim(), line.trim())?; }
            }
        }
        ExecutorOutcome::MaxTurnsReached { turns } => println!("Stopped at max_turns={turns}"),
    }
    Ok(())
}

pub async fn run_smoke_cmd(cfg: &MochiConfig, settings: &UserSettings) -> Result<()> {
    let Some(api_key) = settings.resolve_api_key() else { println!("No OpenRouter API key configured; skipping live smoke call."); return Ok(()); };
    let client = OpenRouterClient::with_endpoint(api_key, &cfg.openrouter_url);
    for (role, model) in [("Orchestrator/Specifier", cfg.orchestrator_model.as_str()), ("Executor", cfg.executor_model.as_str())] {
        let resp = client.chat(model, &[ChatMessage::user("Reply with OK")], Some(128)).await?;
        println!("[{role}] model={} tok={}/{} cost=${:.5} reply={}", resp.model, resp.prompt_tokens, resp.completion_tokens, resp.cost_usd, resp.content.trim());
    }
    Ok(())
}
