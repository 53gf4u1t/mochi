use crate::{
    banner::CliFmt,
    clone::{CloneBackend, JudgeEscalation, OptiqCloneClient, RagRecord, index_rag_realtime, resolve_judge_escalation},
    clone_data::dataset_breakdown,
    config::{MochiConfig, UserSettings},
    executor_pool::{ExecutorPool, FinalizeOutcome},
    ledger::{LivingLedger, RequirementStatus},
    llm::LlmClient,
    provider_chain::ProviderChainClient,
    rust_probe::load_rust_probe_async_caged,
    sandbox::terminal_or_deny_approver,
    specifier::{ClarifyingQuestion, Specifier, SpecifierTurnOutcome, UserAnswer},
    system_log::SystemLogLlmClient,
    theme::ThemePalette,
};
use anyhow::{Context, Result};
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use std::{fs, io::{self, Write}, path::PathBuf, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}};

type LiveClients = (Arc<dyn LlmClient>, Option<Arc<dyn CloneBackend>>);

#[derive(Subcommand)]
pub enum ThemeCommands { Show, Path, Reset }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PendingCliState { pub pending_question: Option<ClarifyingQuestion>, pub pending_escalation: Option<JudgeEscalation> }
impl PendingCliState {
    pub fn path(cfg: &MochiConfig) -> PathBuf { cfg.conversation_dir.join("pending_state.json") }
    pub fn load(cfg: &MochiConfig) -> Self { crate::fs_util::load_json_or_default(&Self::path(cfg)) }
    pub fn save(&self, cfg: &MochiConfig) -> Result<()> { crate::fs_util::save_json_atomic(&Self::path(cfg), self) }
}

#[derive(Debug, Clone, Serialize)]
pub struct StatefulTurnReport {
    #[serde(default, skip_serializing_if = "Option::is_none")] pub reply: Option<String>,
    pub question: Option<ClarifyingQuestion>, pub spec_summary: Option<String>, pub escalation: Option<JudgeEscalation>,
}

pub fn run_theme_cmd(action: Option<ThemeCommands>) -> Result<()> {
    let path = ThemePalette::file_path();
    match action.unwrap_or(ThemeCommands::Show) {
        ThemeCommands::Path => println!("{}", path.display()),
        ThemeCommands::Reset => { ThemePalette::catppuccin_mocha().save_to(&path)?; CliFmt::auto().ok(format!("Reset theme to Catppuccin Mocha ({})", path.display())); }
        ThemeCommands::Show => {
            let (f, p) = (CliFmt::auto(), ThemePalette::load_or_default(&path));
            f.heading(&format!("Theme · {}", p.name)); f.kv("File", path.display());
            f.kv("Surfaces", format!("base {} · mantle {} · surface0 {} · text {}", p.base, p.mantle, p.surface0, p.text));
            f.kv("Accents", format!("{}● accent{} {}  {}● green{} {}  {}● blue{} {}  {}● peach{} {}  {}● red{} {}", f.accent, f.reset, p.accent, f.green, f.reset, p.green, f.blue, f.reset, p.blue, f.peach, f.reset, p.peach, f.red, f.reset, p.red));
            println!();
        }
    }
    Ok(())
}

fn make_specifier(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, wait: bool) -> Result<Specifier> {
    let mut spec = Specifier::new(cfg.clone(), settings.clone(), llm)?.with_headless(wait).with_approver(terminal_or_deny_approver(cfg, true));
    if let Some(c) = clone { spec = spec.with_clone(c); }
    Ok(spec)
}

fn finish_turn(cfg: &MochiConfig, mut state: PendingCliState, outcome: SpecifierTurnOutcome) -> Result<StatefulTurnReport> {
    state.pending_question = outcome.question.clone();
    state.pending_escalation = outcome.escalations.into_iter().next();
    state.save(cfg)?;
    let spec_summary = outcome.walkthrough.as_ref().map(|r| format!("{} ({}/{} probes) · {}", r.verdict.label(), r.probes_passed(), r.probes.len(), r.html_path.display()));
    Ok(StatefulTurnReport {
        reply: (!outcome.assistant_text.is_empty()).then_some(outcome.assistant_text),
        question: state.pending_question, spec_summary, escalation: state.pending_escalation,
    })
}

pub async fn stateful_ask(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, message: &str, wait: bool) -> Result<StatefulTurnReport> {
    stateful_ask_streaming(cfg, settings, llm, clone, message, wait, None).await
}

pub async fn stateful_ask_streaming(
    cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>,
    message: &str, wait: bool, on_delta: Option<crate::llm::TextDeltaCallback>,
) -> Result<StatefulTurnReport> {
    let mut spec = make_specifier(cfg, settings, llm, clone, wait)?;
    let outcome = spec.run_user_message_streaming(message, &[], on_delta).await?;
    finish_turn(cfg, PendingCliState::load(cfg), outcome)
}

pub async fn stateful_answer(
    cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>,
    choice_or_text: &str, note: Option<String>, wait: bool,
) -> Result<StatefulTurnReport> {
    let mut state = PendingCliState::load(cfg);
    let pending = state.pending_question.take().context("No pending Specifier question. Start with `mochi ask \"...\"`.")?;
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let mut spec = make_specifier(cfg, settings, llm, clone, wait)?;
    let ts = spec.ingest_user_answer(&pending, &parse_user_answer(&pending, choice_or_text, note), None, Some(&cfg.training_jsonl_path()), &cfg.project_name, &conv_id).await?;
    let _ = index_rag_realtime(&Arc::new(Mutex::new(None)), cfg, settings, &RagRecord {
        project: cfg.project_name.clone(), chat_id: conv_id, prompt: ts.question.clone(),
        verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(), source: "specifier_qa".into(), media_paths: ts.media_paths.clone(),
    });
    let outcome = spec.continue_after_answer(None).await?;
    finish_turn(cfg, state, outcome)
}

pub async fn stateful_resolve(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, resolution: &str, note: Option<String>, wait: bool) -> Result<String> {
    let mut state = PendingCliState::load(cfg);
    let esc = state.pending_escalation.take().context("No pending escalation to resolve.")?;
    let why = note.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(resolution).to_string();
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let (_passed, resume_note, mut out) = resolve_judge_escalation(cfg, settings, llm.as_ref(), &Arc::new(Mutex::new(None)), &conv_id, &esc, resolution, &why).await;
    if wait {
        let ppath = cfg.probes_dir().join(&esc.probe_name);
        if ppath.join("probe.rs").is_file() {
            let loaded = load_rust_probe_async_caged(ppath.clone(), cfg.cache_dir.join("probe_bins"), Some(cfg.tool_outputs_dir()), cfg.sandbox_enabled).await?;
            let mut pool = ExecutorPool::new(cfg.clone(), settings.clone(), llm, Some(terminal_or_deny_approver(cfg, true)), 1);
            pool.spawn_or_update(&esc.probe_name, loaded, ppath, resume_note)?;
            while let Some(ev) = pool.recv_event().await {
                if let crate::executor_pool::PoolEvent::ExecutorEscalated { escalation, .. } = ev { state.pending_escalation = Some(escalation); }
            }
            if state.pending_escalation.is_none() && pool.all_passed() {
                match pool.finalize_all(&format!("Resume probe {}", esc.probe_name)).await? {
                    FinalizeOutcome::Verified(rep) => out.push_str(&format!("\n{} ({}/{} probes) · {}", rep.verdict.label(), rep.probes_passed(), rep.probes.len(), rep.html_path.display())),
                    FinalizeOutcome::Escalated(next_e) => state.pending_escalation = Some(next_e),
                    FinalizeOutcome::Unresolved(d) => out.push_str(&format!("\nUnresolved: {d}")),
                }
            }
        } else { out.push_str("\nProbe folder not found to resume."); }
    }
    state.save(cfg)?;
    Ok(out)
}

fn print_ledger_reqs(f: &CliFmt, ledger: &LivingLedger) {
    if ledger.requirements.is_empty() { return; }
    println!();
    for r in &ledger.requirements {
        println!("  {} {}{:<18}{} {}@{:<14}{} {}{}/10{}  {}", f.badge(r.status.badge()), f.bold, r.probe_name.as_deref().unwrap_or("-"), f.reset, f.blue, r.id, f.reset, f.dim, r.stake, f.reset, r.summary);
    }
}

pub fn run_status_cmd(cfg: &MochiConfig, json_out: bool) -> Result<()> {
    let (ledger, pending, bd) = (LivingLedger::load(cfg.ledger_path()).unwrap_or_default(), PendingCliState::load(cfg), dataset_breakdown(&cfg.training_jsonl_path()).unwrap_or_default());
    if json_out {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "project": cfg.project_name, "conversation_id": cfg.conversation_id, "conversation_title": cfg.conversation_title,
            "ledger": ledger.requirements, "pending_question": pending.pending_question, "pending_escalation": pending.pending_escalation,
            "clone_dataset": { "total": bd.total, "causal_think": bd.with_causal_think, "qa": bd.specifier_qa, "escalation": bd.escalation_verdict },
        }))?);
        return Ok(());
    }
    let (f, pass) = (CliFmt::auto(), ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count());
    f.heading(&format!("{} · {}", cfg.project_name, cfg.conversation_title));
    f.kv("Conversation", cfg.conversation_id.as_deref().unwrap_or("local"));
    f.kv("Probes", format!("{pass}/{} passed", ledger.requirements.len()));
    f.kv("Clone Data", format!("{} examples ({} <think>)", bd.total, bd.with_causal_think));
    print_ledger_reqs(&f, &ledger);
    if let Some(q) = &pending.pending_question { print_question(q); }
    if let Some(e) = &pending.pending_escalation {
        f.warn(format!("Pending Judge escalation ({}/{}): {}", e.probe_name, e.request_id, e.question));
        f.kv("Resolve", "mochi resolve \"<verdict>\" --note \"<why>\"");
    }
    println!();
    Ok(())
}

pub fn run_probes_cmd(cfg: &MochiConfig, json_out: bool) -> Result<()> {
    let ledger = LivingLedger::load(cfg.ledger_path()).unwrap_or_default();
    let mut files: Vec<String> = fs::read_dir(cfg.probes_dir()).ok().into_iter().flatten().flatten()
        .map(|e| e.path()).filter(|p| p.is_dir() && p.join("probe.rs").is_file())
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).collect();
    files.sort();
    if json_out { println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "probes_dir": cfg.probes_dir(), "files": files, "requirements": ledger.requirements }))?); return Ok(()); }
    let f = CliFmt::auto();
    f.heading(&format!("Probes ({} compiled)", files.len()));
    f.kv("Directory", cfg.probes_dir().display());
    print_ledger_reqs(&f, &ledger);
    println!();
    Ok(())
}

pub async fn run_ask_cmd(cfg: &MochiConfig, settings: &UserSettings, message: &str, wait: bool, json_out: bool) -> Result<()> {
    let (llm, clone) = build_live_clients(cfg, settings)?;
    if json_out { return print_turn_report(&stateful_ask(cfg, settings, llm, clone, message, wait).await?, true); }
    let (f, streamed) = (CliFmt::auto(), Arc::new(AtomicBool::new(false)));
    let streamed_cb = Arc::clone(&streamed);
    let on_delta: crate::llm::TextDeltaCallback = Arc::new(move |delta: &str| {
        if !streamed_cb.swap(true, Ordering::SeqCst) { print!("\n  {}{}Mochi{}  {}", f.accent, f.bold, f.reset, f.text); }
        print!("{delta}"); let _ = io::stdout().flush();
    });
    let mut rep = stateful_ask_streaming(cfg, settings, llm, clone, message, wait, Some(on_delta)).await?;
    if streamed.load(Ordering::SeqCst) { println!("{}", f.reset); rep.reply = None; }
    print_turn_report(&rep, false)
}

pub async fn run_answer_cmd(cfg: &MochiConfig, settings: &UserSettings, choice: &str, note: Option<String>, wait: bool, json_out: bool) -> Result<()> {
    let (llm, clone) = build_live_clients(cfg, settings)?;
    print_turn_report(&stateful_answer(cfg, settings, llm, clone, choice, note, wait).await?, json_out)
}

pub async fn run_resolve_cmd(cfg: &MochiConfig, settings: &UserSettings, resolution: &str, note: Option<String>, wait: bool, json_out: bool) -> Result<()> {
    let (llm, _) = build_live_clients(cfg, settings)?;
    let msg = stateful_resolve(cfg, settings, llm, resolution, note, wait).await?;
    if json_out { println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "status": msg }))?); } else { println!("{msg}"); }
    Ok(())
}

fn build_live_clients(cfg: &MochiConfig, settings: &UserSettings) -> Result<LiveClients> {
    let chain = ProviderChainClient::from_settings(settings, Some(&cfg.responses_url))
        .context("No enabled provider credentials found. Run `mochi auth login` or `mochi setup`.")?;
    let logged = SystemLogLlmClient::new(Arc::new(chain)).with_run_context(
        std::time::Instant::now(), cfg.specifier_model.clone(), cfg.conversation_dir.clone(), cfg.project_id.clone(), cfg.conversation_id.clone(),
    );
    Ok((Arc::new(logged), Some(Arc::new(OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone())))))
}

fn parse_user_answer(pending: &ClarifyingQuestion, raw: &str, note: Option<String>) -> UserAnswer {
    let t = raw.trim();
    let nums: Vec<String> = t.split(',').filter_map(|p| p.trim().parse::<usize>().ok().and_then(|n| n.checked_sub(1)).and_then(|i| pending.options.get(i).cloned())).collect();
    UserAnswer { selected: if nums.is_empty() { vec![t.to_string()] } else { nums }, custom: None, note }
}

fn print_turn_report(rep: &StatefulTurnReport, json_out: bool) -> Result<()> {
    if json_out { println!("{}", serde_json::to_string_pretty(rep)?); return Ok(()); }
    let f = CliFmt::auto();
    if let Some(a) = &rep.reply { println!("\n  {}{}Mochi{}  {}{a}{}", f.accent, f.bold, f.reset, f.text, f.reset); }
    if let Some(s) = &rep.spec_summary { f.info(s); }
    if let Some(e) = &rep.escalation {
        f.warn(format!("Judge escalation ({}/{})  {}", e.probe_name, e.request_id, e.question));
        f.kv("Resolve", format!("{}mochi resolve \"<verdict>\" --note \"<why>\"{}", f.blue, f.reset));
    }
    if let Some(q) = &rep.question { print_question(q); }
    Ok(())
}

fn print_question(q: &ClarifyingQuestion) {
    let f = CliFmt::auto();
    println!("\n  {}{}Question{}  {}{}{}", f.accent, f.bold, f.reset, f.text, q.question, f.reset);
    if let Some(pred) = &q.clone_prediction { println!("  {}Clone leans toward: {}{}", f.dim, pred.lines().next().unwrap_or(""), f.reset); }
    for (i, o) in q.options.iter().enumerate() { println!("    {}{}.{} {}{o}{}", f.blue, i + 1, f.reset, f.text, f.reset); }
    println!("\n  {}Note prompt:{} {}", f.dim, f.reset, q.note_prompt);
    println!("  {}Reply:{} {}mochi answer \"<number_or_custom>\" --note \"<why>\" [--wait]{}\n", f.dim, f.reset, f.green, f.reset);
}
