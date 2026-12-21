use crate::{
    banner::CliFmt,
    bg_worker::{
        RagRecord, build_executor, escalation_from_outcome, index_rag_realtime, prepare_probe_exec,
        resolve_user_escalation, terminal_or_deny_approver,
    },
    clone::{CloneBackend, OptiqCloneClient},
    clone_data::dataset_breakdown,
    companion::{ClarifyingQuestion, Companion, UserAnswer},
    config::{MochiConfig, UserSettings},
    executor::{ExecutorEvent, ExecutorOutcome},
    ledger::{LivingLedger, RequirementStatus},
    llm::LlmClient,
    probe::ProbeSpec,
    probe_hub::ProbeHub,
    provider_chain::ProviderChainClient,
    rust_probe::load_rust_probe_async_caged,
    system_log::SystemLogLlmClient,
    theme::ThemePalette,
    tui_state::PendingEscalation,
    worktree::{WorktreeEventCb, run_parallel_worktrees, should_use_worktrees},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use std::{fs, io::{self, Write}, path::PathBuf, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}};

type LiveClients = (Arc<dyn LlmClient>, Option<Arc<dyn CloneBackend>>);

#[derive(Subcommand)]
pub enum ThemeCommands { Show, Path, Reset }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedEscalation {
    pub kind: String, pub probe_name: String, pub request_id: String,
    pub question: String, pub contradiction: String, pub cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_paths: Vec<String>,
}

impl SavedEscalation {
    pub(crate) fn from_pending(e: PendingEscalation) -> Self {
        Self { kind: e.kind, probe_name: e.probe_name, request_id: e.request_id, question: e.question, contradiction: e.contradiction, cache_key: e.cache_key, media_paths: e.media_paths }
    }
    fn to_pending(&self) -> PendingEscalation {
        PendingEscalation { kind: self.kind.clone(), probe_name: self.probe_name.clone(), request_id: self.request_id.clone(), question: self.question.clone(), contradiction: self.contradiction.clone(), cache_key: self.cache_key.clone(), media_paths: self.media_paths.clone() }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PendingCliState {
    pub pending_question: Option<ClarifyingQuestion>,
    pub pending_escalation: Option<SavedEscalation>,
}

impl PendingCliState {
    pub fn path(cfg: &MochiConfig) -> PathBuf { cfg.conversation_dir.join("pending_state.json") }
    pub fn load(cfg: &MochiConfig) -> Self { crate::fs_util::load_json_or_default(&Self::path(cfg)) }
    pub fn save(&self, cfg: &MochiConfig) -> Result<()> { crate::fs_util::save_json_atomic(&Self::path(cfg), self) }
}

#[derive(Debug, Clone, Serialize)]
pub struct StatefulTurnReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acknowledgement: Option<String>,
    pub question: Option<ClarifyingQuestion>,
    pub spec_summary: Option<String>,
    pub escalation: Option<SavedEscalation>,
}

pub fn run_theme_cmd(action: Option<ThemeCommands>) -> Result<()> {
    let path = ThemePalette::file_path();
    match action.unwrap_or(ThemeCommands::Show) {
        ThemeCommands::Path => println!("{}", path.display()),
        ThemeCommands::Reset => { ThemePalette::catppuccin_mocha().save_to(&path)?; CliFmt::auto().ok(format!("Reset theme to Catppuccin Mocha ({})", path.display())); }
        ThemeCommands::Show => {
            let (f, p) = (CliFmt::auto(), ThemePalette::load_or_default(&path));
            f.heading(&format!("Theme · {}", p.name));
            f.kv("File", path.display());
            f.kv("Surfaces", format!("base {} · mantle {} · surface0 {} · text {}", p.base, p.mantle, p.surface0, p.text));
            f.kv("Accents", format!("{}● accent{} {}  {}● green{} {}  {}● blue{} {}  {}● peach{} {}  {}● red{} {}", f.accent, f.reset, p.accent, f.green, f.reset, p.green, f.blue, f.reset, p.blue, f.peach, f.reset, p.peach, f.red, f.reset, p.red));
            println!();
        }
    }
    Ok(())
}

pub async fn stateful_ask(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, message: &str, wait: bool) -> Result<StatefulTurnReport> {
    stateful_ask_streaming(cfg, settings, llm, clone, message, wait, None).await
}

pub async fn stateful_ask_streaming(
    cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>,
    message: &str, wait: bool, on_delta: Option<crate::llm::TextDeltaCallback>,
) -> Result<StatefulTurnReport> {
    let mut orch = Companion::new(cfg.clone(), Arc::clone(&llm), clone).with_approver(terminal_or_deny_approver(cfg, true));
    let outcome = orch.handle_user_message(message, on_delta, None).await?;
    let mut state = PendingCliState::load(cfg);
    let question = if let Some(q) = outcome.question { Some(q) } else if outcome.plan_committed.is_some() { Some(orch.draft_next_question().await?) } else { None };
    if let Some(q) = &question { state.pending_question = Some(q.clone()); }
    let spec_summary = if let Some(msg) = outcome.fast_path_summary {
        Some(msg)
    } else if wait && let Some(plan) = outcome.plan_committed {
        if plan.probes.is_empty() { Some(plan.summary) } else {
            let hub = orch.take_probe_hub();
            let (sum, esc) = run_loaded_probes(cfg, settings, Arc::clone(&llm), plan.probes, message, hub, true).await?;
            state.pending_escalation = esc;
            Some(sum)
        }
    } else { None };
    state.save(cfg)?;
    Ok(StatefulTurnReport { acknowledgement: outcome.reply, question, spec_summary, escalation: state.pending_escalation })
}

pub async fn stateful_answer(
    cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>,
    choice_or_text: &str, note: Option<String>, wait: bool,
) -> Result<StatefulTurnReport> {
    let mut state = PendingCliState::load(cfg);
    let pending = state.pending_question.take().context("No pending Companion question. Start with `mochi ask \"...\"`.")?;
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let mut orch = Companion::new(cfg.clone(), Arc::clone(&llm), clone).with_approver(terminal_or_deny_approver(cfg, true));
    let ts = orch.ingest_user_answer(&pending, &parse_user_answer(&pending, choice_or_text, note), None, Some(&cfg.training_jsonl_path()), &cfg.project_name, &conv_id).await?;
    let _ = index_rag_realtime(&Arc::new(Mutex::new(None)), cfg, settings, &RagRecord {
        project: cfg.project_name.clone(), chat_id: conv_id, prompt: ts.question.clone(),
        verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(), source: "companion_qa".into(), media_paths: ts.media_paths.clone(),
    });
    let spec_summary = if wait && orch.has_active_requirement() {
        let ctx = format!("User answered \"{}\": {} (note: {}). Update Probes if needed via `commit_probe_plan`.", ts.question, ts.response, ts.note.as_deref().unwrap_or("(none)"));
        let (sum, esc) = run_headless_plan_and_executors(cfg, settings, Arc::clone(&llm), &ctx).await?;
        state.pending_escalation = esc;
        Some(sum)
    } else { None };
    let next_q = orch.draft_next_question().await?;
    state.pending_question = Some(next_q.clone());
    state.save(cfg)?;
    Ok(StatefulTurnReport { acknowledgement: None, question: Some(next_q), spec_summary, escalation: state.pending_escalation })
}

pub async fn stateful_resolve(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, resolution: &str, note: Option<String>, wait: bool) -> Result<String> {
    let mut state = PendingCliState::load(cfg);
    let esc = state.pending_escalation.take().context("No pending escalation to resolve.")?;
    let why = note.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(resolution).to_string();
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let mut out = resolve_user_escalation(cfg, settings, llm.as_ref(), &Arc::new(Mutex::new(None)), &conv_id, &esc.to_pending(), resolution, &why, None).await;
    if wait {
        let (sum, next_esc) = if esc.kind == "judge" {
            let ppath = cfg.probes_dir().join(&esc.probe_name);
            if ppath.join("probe.rs").is_file() {
                let loaded = load_rust_probe_async_caged(ppath.clone(), cfg.cache_dir.join("probe_bins"), Some(cfg.tool_outputs_dir()), cfg.sandbox_enabled).await?;
                let msg = format!("User Judge reply: {resolution} ({why}). The verdict is already cached — run `mochi probe run` in `bash` first before editing files; if all probes pass, call `done` immediately.");
                run_loaded_probes(cfg, settings, llm, vec![(ppath, loaded)], &msg, None, false).await?
            } else { ("Probe file not found to resume.".into(), None) }
        } else {
            let msg = format!("Contradiction Resolution ({}/{}):\nQuestion: {}\nResolution: {resolution}\n<think>\n{why}\n</think>", esc.probe_name, esc.request_id, esc.question);
            run_headless_plan_and_executors(cfg, settings, llm, &msg).await?
        };
        state.pending_escalation = next_esc;
        out.push_str(&format!("\n{sum}"));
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
            "clone_dataset": { "total": bd.total, "causal_think": bd.with_causal_think, "qa": bd.companion_qa, "escalation": bd.escalation_verdict, "contradiction": bd.contradiction_resolution },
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
        f.warn(format!("Pending {} escalation ({}/{}): {}", e.kind, e.probe_name, e.request_id, e.question));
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
    if streamed.load(Ordering::SeqCst) { println!("{}", f.reset); rep.acknowledgement = None; }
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
    let logged = SystemLogLlmClient::new(Arc::new(chain)).with_run_context(std::time::Instant::now(), cfg.companion_model.clone(), cfg.conversation_dir.clone(), cfg.project_id.clone(), cfg.conversation_id.clone());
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
    if let Some(a) = &rep.acknowledgement { println!("\n  {}{}Mochi{}  {}{a}{}", f.accent, f.bold, f.reset, f.text, f.reset); }
    if let Some(s) = &rep.spec_summary { f.info(s); }
    if let Some(e) = &rep.escalation {
        f.warn(format!("Escalation ({}/{})  {}", e.probe_name, e.request_id, e.question));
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

async fn run_headless_plan_and_executors(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>, turn_msg: &str) -> Result<(String, Option<SavedEscalation>)> {
    let started = std::time::Instant::now();
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&llm), None).with_headless(true).with_approver(terminal_or_deny_approver(cfg, true));
    let (_, specs) = comp.run_headless_plan(turn_msg, |_| {}).await?;
    if let Some(msg) = comp.take_fast_path_summary() {
        let tel = crate::report::RunTelemetrySnapshot { turns: 1, wall_ms: started.elapsed().as_millis() as u64, model: cfg.executor_model.clone(), ..Default::default() };
        let _ = crate::report::finalize_run_walkthrough(cfg, turn_msg.to_string(), msg.clone(), false, false, &[], None, tel).await;
        return Ok((msg, None));
    }
    let hub = comp.take_probe_hub();
    if specs.is_empty() { return Ok(("Companion processed turn (no compiled probes yet).".into(), None)); }
    run_loaded_probes(cfg, settings, llm, specs, turn_msg, hub, true).await
}

async fn run_loaded_probes(
    cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>,
    specs: Vec<(PathBuf, ProbeSpec)>, task: &str, active_hub: Option<Arc<ProbeHub>>, allow_spawn: bool,
) -> Result<(String, Option<SavedEscalation>)> {
    let started = std::time::Instant::now();
    let approver = terminal_or_deny_approver(cfg, true);
    let specs_for_report: Vec<ProbeSpec> = specs.iter().map(|(_, s)| s.clone()).collect();
    let wrapped: Vec<_> = specs.into_iter().map(|(p, s)| (Some(p), s)).collect();
    let (hub, specifier, judge) = prepare_probe_exec(cfg, settings, &llm, active_hub, &wrapped, allow_spawn);
    let judge_for_report = judge.clone();
    if should_use_worktrees(&cfg.workspace_dir, wrapped.len(), false) {
        let (mut lines, mut escalations, mut total_turns, mut total_prunes) = (Vec::new(), Vec::new(), 0usize, 0usize);
        let ledger_path = cfg.ledger_path();
        let wt_ev: WorktreeEventCb = Arc::new(move |_, ev| {
            if let ExecutorEvent::ProbeFinished { probe_name, passed, .. } = ev {
                let st = if passed { RequirementStatus::Pass } else { RequirementStatus::Fail };
                let _ = LivingLedger::update_locked(&ledger_path, |mut prev| { prev.set_probe_status(&probe_name, st); Ok(prev) });
            }
        });
        let results = run_parallel_worktrees(cfg, llm, wrapped, judge, specifier, task, 4, Some(approver), Some(hub), Some(wt_ev)).await?;
        let _ = LivingLedger::update_locked(&cfg.ledger_path(), |mut prev| {
            for r in &results {
                let st = match &r.outcome {
                    ExecutorOutcome::Done { .. } if r.merged => RequirementStatus::Pass,
                    ExecutorOutcome::EscalatedToUser { .. } => RequirementStatus::Escalated,
                    _ => RequirementStatus::Fail,
                };
                prev.set_probe_status(&r.probe_name, st);
            }
            Ok(prev)
        });
        for r in results {
            match &r.outcome {
                ExecutorOutcome::Done { turns, self_prunes, .. } => { total_turns += turns; total_prunes += self_prunes; }
                ExecutorOutcome::EscalatedToUser { turns, .. } | ExecutorOutcome::MaxTurnsReached { turns } => { total_turns += turns; }
            }
            lines.push(format!("[{}] merged={} outcome={:?}", r.probe_name, r.merged, r.outcome));
            if let Some((e, _)) = escalation_from_outcome(&r.outcome) { escalations.push(SavedEscalation::from_pending(e)); }
        }
        if escalations.len() > 1 {
            let names: Vec<&str> = escalations.iter().map(|e| e.probe_name.as_str()).collect();
            lines.push(format!("Multiple escalations ({}): {} — resolve primary first via `mochi resolve`.", escalations.len(), names.join(", ")));
        }
        let summary_out = lines.join("\n");
        let primary_esc = escalations.into_iter().next();
        let tel = crate::report::RunTelemetrySnapshot { turns: total_turns, wall_ms: started.elapsed().as_millis() as u64, self_prunes: total_prunes, model: cfg.executor_model.clone(), ..Default::default() };
        let _ = crate::report::finalize_run_walkthrough(cfg, task.to_string(), summary_out.clone(), primary_esc.is_some(), false, &specs_for_report, judge_for_report, tel).await;
        return Ok((summary_out, primary_esc));
    }
    let mut exec = build_executor(cfg, &llm, &specifier, judge, approver, &wrapped, hub);
    let mut ledger = LivingLedger::load(cfg.ledger_path()).unwrap_or_default();
    let res = exec.run(task, &mut |ev| {
        if let ExecutorEvent::ProbeFinished { probe_name, passed, .. } = ev {
            ledger.set_probe_status(&probe_name, if passed { RequirementStatus::Pass } else { RequirementStatus::Fail });
            let _ = ledger.save(cfg.ledger_path());
        }
    }).await?;
    let (out_text, out_esc, turns, prunes) = match res {
        ExecutorOutcome::Done { summary, turns, self_prunes, .. } => (format!("Executor DONE in {turns} turns (prunes={self_prunes}): {summary}"), None, turns, self_prunes),
        out @ ExecutorOutcome::EscalatedToUser { .. } => {
            let (e, turns) = escalation_from_outcome(&out).expect("escalated");
            ledger.set_probe_status(&e.probe_name, RequirementStatus::Escalated);
            let _ = ledger.save(cfg.ledger_path());
            (format!("Executor ESCALATED ({} {}/{}) at turn {turns}", e.kind, e.probe_name, e.request_id), Some(SavedEscalation::from_pending(e)), turns, 0)
        }
        ExecutorOutcome::MaxTurnsReached { turns } => (format!("Executor reached max_turns={turns}"), None, turns, 0),
    };
    let tel = crate::report::RunTelemetrySnapshot { turns, wall_ms: started.elapsed().as_millis() as u64, self_prunes: prunes, model: cfg.executor_model.clone(), ..Default::default() };
    let _ = crate::report::finalize_run_walkthrough(cfg, task.to_string(), out_text.clone(), out_esc.is_some(), false, &specs_for_report, judge_for_report, tel).await;
    Ok((out_text, out_esc))
}
