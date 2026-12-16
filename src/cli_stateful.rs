use crate::{
    banner::CliFmt,
    bg_worker::{RagRecord, build_subjective_judge, index_rag_realtime, resolve_user_escalation},
    clone::{CloneBackend, OptiqCloneClient},
    clone_data::dataset_breakdown,
    companion::{ClarifyingQuestion, Companion, UserAnswer},
    config::{MochiConfig, UserSettings},
    executor::{ExecutorLoop, ExecutorOutcome},
    ledger::{LivingLedger, RequirementStatus},
    llm::LlmClient,
    probe::ProbeSpec,
    probe_hub::ProbeHub,
    provider_chain::ProviderChainClient,
    rust_probe::load_rust_probe,
    sandbox::{DenyAllApprover, PermissionApprover, TerminalApprover},
    session::SessionStore,
    system_log::{SystemEventKind, SystemLogLlmClient},
    theme::ThemePalette,
    tui_state::PendingEscalation,
    worktree::{is_git_workspace, run_parallel_worktrees},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, IsTerminal},
    path::PathBuf,
    sync::{Arc, Mutex},
};

type LiveClients = (Arc<dyn LlmClient>, Option<Arc<dyn CloneBackend>>);

#[derive(Subcommand)]
pub enum ThemeCommands {
    Show,
    Path,
    Reset,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedEscalation {
    pub kind: String,
    pub probe_name: String,
    pub request_id: String,
    pub question: String,
    pub contradiction: String,
    pub cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_paths: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PendingCliState {
    pub pending_question: Option<ClarifyingQuestion>,
    pub pending_escalation: Option<SavedEscalation>,
}

impl PendingCliState {
    pub fn path(cfg: &MochiConfig) -> PathBuf {
        cfg.conversation_dir.join("pending_state.json")
    }
    pub fn load(cfg: &MochiConfig) -> Self {
        fs::read_to_string(Self::path(cfg))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
    pub fn save(&self, cfg: &MochiConfig) -> Result<()> {
        crate::fs_util::atomic_write(Self::path(cfg), serde_json::to_string_pretty(self)?)
    }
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
        ThemeCommands::Reset => {
            ThemePalette::catppuccin_mocha().save_to(&path)?;
            CliFmt::auto().ok(format!(
                "Reset theme to Catppuccin Mocha ({})",
                path.display()
            ));
        }
        ThemeCommands::Show => {
            let (f, p) = (CliFmt::auto(), ThemePalette::load_or_default(&path));
            f.heading(&format!("Theme · {}", p.name));
            f.kv("File", path.display());
            f.kv(
                "Surfaces",
                format!(
                    "base {} · mantle {} · surface0 {} · text {}",
                    p.base, p.mantle, p.surface0, p.text
                ),
            );
            f.kv(
                "Accents",
                format!(
                    "{}● accent{} {}  {}● green{} {}  {}● blue{} {}  {}● peach{} {}  {}● red{} {}",
                    f.accent,
                    f.reset,
                    p.accent,
                    f.green,
                    f.reset,
                    p.green,
                    f.blue,
                    f.reset,
                    p.blue,
                    f.peach,
                    f.reset,
                    p.peach,
                    f.red,
                    f.reset,
                    p.red
                ),
            );
            println!();
        }
    }
    Ok(())
}

pub async fn stateful_ask(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    message: &str,
    wait: bool,
) -> Result<StatefulTurnReport> {
    stateful_ask_streaming(cfg, settings, llm, clone, message, wait, None).await
}

pub async fn stateful_ask_streaming(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    message: &str,
    wait: bool,
    on_delta: Option<crate::llm::TextDeltaCallback>,
) -> Result<StatefulTurnReport> {
    let mut orch = Companion::new(cfg.clone(), Arc::clone(&llm), clone)
        .with_approver(default_approver(cfg));
    let outcome = orch
        .handle_user_message(message, on_delta, None)
        .await?;
    let mut state = PendingCliState::load(cfg);
    let question = if let Some(q) = outcome.question {
        Some(q)
    } else if outcome.plan_committed.is_some() {
        Some(orch.draft_next_question().await?)
    } else {
        None
    };
    if let Some(q) = &question {
        state.pending_question = Some(q.clone());
    }
    let spec_summary = if let Some(msg) = outcome.fast_path_summary {
        Some(msg)
    } else if wait && let Some(plan) = outcome.plan_committed {
        if plan.probes.is_empty() {
            Some(plan.summary)
        } else {
            let hub = orch.take_probe_hub();
            let (sum, esc) =
                run_loaded_probes(cfg, settings, Arc::clone(&llm), plan.probes, message, hub)
                    .await?;
            state.pending_escalation = esc;
            Some(sum)
        }
    } else {
        None
    };
    state.save(cfg)?;
    Ok(StatefulTurnReport {
        acknowledgement: outcome.reply,
        question,
        spec_summary,
        escalation: state.pending_escalation,
    })
}

pub async fn stateful_answer(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    choice_or_text: &str,
    note: Option<String>,
    wait: bool,
) -> Result<StatefulTurnReport> {
    let mut state = PendingCliState::load(cfg);
    let pending = state
        .pending_question
        .take()
        .context("No pending Companion question. Start with `mochi ask \"...\"`.")?;
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let mut orch = Companion::new(cfg.clone(), Arc::clone(&llm), clone)
        .with_approver(default_approver(cfg));
    let ts = orch
        .ingest_user_answer(
            &pending,
            &parse_user_answer(&pending, choice_or_text, note),
            None,
            Some(&cfg.training_jsonl_path()),
            &cfg.project_name,
            &conv_id,
        )
        .await?;
    let _ = index_rag_realtime(
        &Arc::new(Mutex::new(None)),
        cfg,
        settings,
        &RagRecord {
            project: cfg.project_name.clone(),
            chat_id: conv_id,
            prompt: ts.question.clone(),
            verdict: ts.response.clone(),
            reasoning: ts.note.clone().unwrap_or_default(),
            source: "companion_qa".into(),
            media_paths: ts.media_paths.clone(),
        },
    );
    let spec_summary = if wait && orch.has_active_requirement() {
        let answer_ctx = format!(
            "User answered \"{}\": {} (note: {}). Update Probes if needed via `commit_probe_plan`.",
            ts.question,
            ts.response,
            ts.note.as_deref().unwrap_or("(none)")
        );
        let (sum, esc) =
            run_headless_plan_and_executors(cfg, settings, Arc::clone(&llm), &answer_ctx).await?;
        state.pending_escalation = esc;
        Some(sum)
    } else {
        None
    };
    let next_q = orch.draft_next_question().await?;
    state.pending_question = Some(next_q.clone());
    state.save(cfg)?;
    Ok(StatefulTurnReport {
        acknowledgement: None,
        question: Some(next_q),
        spec_summary,
        escalation: state.pending_escalation,
    })
}

pub async fn stateful_resolve(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    resolution: &str,
    note: Option<String>,
    wait: bool,
) -> Result<String> {
    let mut state = PendingCliState::load(cfg);
    let esc = state
        .pending_escalation
        .take()
        .context("No pending escalation to resolve.")?;
    let why = note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(resolution)
        .to_string();
    let conv_id = cfg.conversation_id.clone().unwrap_or_else(|| "cli".into());
    let pe = PendingEscalation {
        kind: esc.kind.clone(),
        probe_name: esc.probe_name.clone(),
        request_id: esc.request_id.clone(),
        question: esc.question.clone(),
        contradiction: esc.contradiction.clone(),
        cache_key: esc.cache_key.clone(),
        media_paths: esc.media_paths.clone(),
    };
    let mut out = resolve_user_escalation(
        cfg,
        settings,
        llm.as_ref(),
        &Arc::new(Mutex::new(None)),
        &conv_id,
        &pe,
        resolution,
        &why,
        None,
    )
    .await;
    if wait {
        let (sum, next_esc) = if esc.kind == "judge" {
            let ppath = cfg.probes_dir().join(format!("{}.rs", esc.probe_name));
            if ppath.exists() {
                run_loaded_probes(cfg, settings, llm, vec![(ppath.clone(), load_rust_probe(&ppath, &cfg.workspace_dir, &cfg.cache_dir.join("probe_bins"))?)], &format!("User Judge reply: {resolution} ({why}). The verdict is already cached — run `mochi probe run` in `bash` first before editing files; if all probes pass, call `done` immediately."), None).await?
            } else {
                ("Probe file not found to resume.".into(), None)
            }
        } else {
            run_headless_plan_and_executors(cfg, settings, llm, &format!("Contradiction Resolution ({}/{}):\nQuestion: {}\nResolution: {resolution}\n<think>\n{why}\n</think>", esc.probe_name, esc.request_id, esc.question)).await?
        };
        state.pending_escalation = next_esc;
        out.push_str(&format!("\n{sum}"));
    }
    state.save(cfg)?;
    Ok(out)
}

pub fn run_status_cmd(cfg: &MochiConfig, json_out: bool) -> Result<()> {
    let ledger = LivingLedger::load(cfg.ledger_path()).unwrap_or_default();
    let pending = PendingCliState::load(cfg);
    let bd = dataset_breakdown(&cfg.training_jsonl_path()).unwrap_or_default();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "project": cfg.project_name, "conversation_id": cfg.conversation_id, "conversation_title": cfg.conversation_title,
                "ledger": ledger.requirements, "pending_question": pending.pending_question, "pending_escalation": pending.pending_escalation,
                "clone_dataset": { "total": bd.total, "causal_think": bd.with_causal_think, "qa": bd.companion_qa, "escalation": bd.escalation_verdict, "contradiction": bd.contradiction_resolution },
            }))?
        );
        return Ok(());
    }
    let f = CliFmt::auto();
    let pass = ledger
        .requirements
        .iter()
        .filter(|r| r.status == RequirementStatus::Pass)
        .count();
    f.heading(&format!(
        "{} · {}",
        cfg.project_name, cfg.conversation_title
    ));
    f.kv(
        "Conversation",
        cfg.conversation_id.as_deref().unwrap_or("local"),
    );
    f.kv(
        "Probes",
        format!("{pass}/{} passed", ledger.requirements.len()),
    );
    f.kv(
        "Clone Data",
        format!("{} examples ({} <think>)", bd.total, bd.with_causal_think),
    );
    if !ledger.requirements.is_empty() {
        println!();
        for r in &ledger.requirements {
            println!(
                "  {} {}{:<18}{} {}@{:<14}{} {}{}/10{}  {}",
                f.badge(r.status.badge()),
                f.bold,
                r.probe_name.as_deref().unwrap_or("-"),
                f.reset,
                f.blue,
                r.id,
                f.reset,
                f.dim,
                r.stake,
                f.reset,
                r.summary
            );
        }
    }
    if let Some(q) = &pending.pending_question {
        print_question(q);
    }
    if let Some(e) = &pending.pending_escalation {
        f.warn(format!(
            "Pending {} escalation ({}/{}): {}",
            e.kind, e.probe_name, e.request_id, e.question
        ));
        f.kv("Resolve", "mochi resolve \"<verdict>\" --note \"<why>\"");
    }
    println!();
    Ok(())
}

pub fn run_probes_cmd(cfg: &MochiConfig, json_out: bool) -> Result<()> {
    let ledger = LivingLedger::load(cfg.ledger_path()).unwrap_or_default();
    let mut files: Vec<String> = fs::read_dir(cfg.probes_dir())
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .collect();
    files.sort();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(
                &serde_json::json!({ "probes_dir": cfg.probes_dir(), "files": files, "requirements": ledger.requirements })
            )?
        );
        return Ok(());
    }
    let f = CliFmt::auto();
    f.heading(&format!("Probes ({} compiled)", files.len()));
    f.kv("Directory", cfg.probes_dir().display());
    if !ledger.requirements.is_empty() {
        println!();
    }
    for r in &ledger.requirements {
        println!(
            "  {} {}{:<18}{} {}@{:<14}{} {}{}/10{}  {}",
            f.badge(r.status.badge()),
            f.bold,
            r.probe_name.as_deref().unwrap_or("-"),
            f.reset,
            f.blue,
            r.id,
            f.reset,
            f.dim,
            r.stake,
            f.reset,
            r.summary
        );
    }
    println!();
    Ok(())
}

pub async fn run_ask_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    message: &str,
    wait: bool,
    json_out: bool,
) -> Result<()> {
    crate::system_log::emit(
        cfg.project_id.as_deref(),
        cfg.conversation_id.as_deref(),
        SystemEventKind::UserMessage {
            channel: "cli_ask".into(),
            chars: message.len(),
            attachments: 0,
        },
    );
    let (llm, clone) = build_live_clients(cfg, settings)?;
    if json_out {
        return print_turn_report(
            &stateful_ask(cfg, settings, llm, clone, message, wait).await?,
            true,
        );
    }
    use std::io::Write;
    let f = CliFmt::auto();
    let streamed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let streamed_cb = Arc::clone(&streamed);
    let on_delta: crate::llm::TextDeltaCallback = Arc::new(move |delta: &str| {
        if !streamed_cb.swap(true, std::sync::atomic::Ordering::SeqCst) {
            print!("\n  {}{}Mochi{}  {}", f.accent, f.bold, f.reset, f.text);
        }
        print!("{delta}");
        let _ = io::stdout().flush();
    });
    let mut rep =
        stateful_ask_streaming(cfg, settings, llm, clone, message, wait, Some(on_delta)).await?;
    if streamed.load(std::sync::atomic::Ordering::SeqCst) {
        println!("{}", f.reset);
        rep.acknowledgement = None;
    }
    print_turn_report(&rep, false)
}

pub async fn run_answer_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    choice: &str,
    note: Option<String>,
    wait: bool,
    json_out: bool,
) -> Result<()> {
    let (llm, clone) = build_live_clients(cfg, settings)?;
    print_turn_report(
        &stateful_answer(cfg, settings, llm, clone, choice, note, wait).await?,
        json_out,
    )
}

pub async fn run_resolve_cmd(
    cfg: &MochiConfig,
    settings: &UserSettings,
    resolution: &str,
    note: Option<String>,
    wait: bool,
    json_out: bool,
) -> Result<()> {
    let (llm, _) = build_live_clients(cfg, settings)?;
    let msg = stateful_resolve(cfg, settings, llm, resolution, note, wait).await?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "status": msg }))?
        );
    } else {
        println!("{msg}");
    }
    Ok(())
}

fn build_live_clients(cfg: &MochiConfig, settings: &UserSettings) -> Result<LiveClients> {
    let chain = ProviderChainClient::from_settings(settings, Some(&cfg.openrouter_url))
        .context("No enabled provider credentials found. Run `mochi auth login` or `mochi setup`.")?;
    let logged = SystemLogLlmClient::new(Arc::new(chain)).with_run_context(
        std::time::Instant::now(),
        cfg.companion_model.clone(),
        cfg.conversation_dir.clone(),
        cfg.project_id.clone(),
        cfg.conversation_id.clone(),
    );
    Ok((
        Arc::new(logged),
        Some(Arc::new(OptiqCloneClient::new(
            cfg.clone_url.clone(),
            cfg.clone_model.clone(),
            cfg.clone_adapter.clone(),
        ))),
    ))
}

fn parse_user_answer(pending: &ClarifyingQuestion, raw: &str, note: Option<String>) -> UserAnswer {
    let t = raw.trim();
    let nums: Vec<String> = t
        .split(',')
        .filter_map(|p| {
            p.trim()
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_sub(1))
                .and_then(|i| pending.options.get(i).cloned())
        })
        .collect();
    if nums.is_empty() {
        UserAnswer {
            selected: vec![t.to_string()],
            custom: None,
            note,
        }
    } else {
        UserAnswer {
            selected: nums,
            custom: None,
            note,
        }
    }
}

fn print_turn_report(rep: &StatefulTurnReport, json_out: bool) -> Result<()> {
    if json_out {
        println!("{}", serde_json::to_string_pretty(rep)?);
        return Ok(());
    }
    let f = CliFmt::auto();
    if let Some(a) = &rep.acknowledgement {
        println!(
            "\n  {}{}Mochi{}  {}{a}{}",
            f.accent, f.bold, f.reset, f.text, f.reset
        );
    }
    if let Some(s) = &rep.spec_summary {
        f.info(s);
    }
    if let Some(e) = &rep.escalation {
        f.warn(format!(
            "Escalation ({}/{})  {}",
            e.probe_name, e.request_id, e.question
        ));
        f.kv(
            "Resolve",
            format!(
                "{}mochi resolve \"<verdict>\" --note \"<why>\"{}",
                f.blue, f.reset
            ),
        );
    }
    if let Some(q) = &rep.question {
        print_question(q);
    }
    Ok(())
}

fn print_question(q: &ClarifyingQuestion) {
    let f = CliFmt::auto();
    println!(
        "\n  {}{}Question{}  {}{}{}",
        f.accent, f.bold, f.reset, f.text, q.question, f.reset
    );
    if let Some(pred) = &q.clone_prediction {
        println!(
            "  {}Clone leans toward: {}{}",
            f.dim,
            pred.lines().next().unwrap_or(""),
            f.reset
        );
    }
    for (i, o) in q.options.iter().enumerate() {
        println!(
            "    {}{}.{} {}{o}{}",
            f.blue,
            i + 1,
            f.reset,
            f.text,
            f.reset
        );
    }
    println!("\n  {}Note prompt:{} {}", f.dim, f.reset, q.note_prompt);
    println!(
        "  {}Reply:{} {}mochi answer \"<number_or_custom>\" --note \"<why>\" [--wait]{}\n",
        f.dim, f.reset, f.green, f.reset
    );
}

async fn run_headless_plan_and_executors(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    turn_msg: &str,
) -> Result<(String, Option<SavedEscalation>)> {
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&llm), None)
        .with_headless(true)
        .with_approver(default_approver(cfg));
    let (_, specs) = comp.run_headless_plan(turn_msg, |_| {}).await?;
    if let Some(msg) = comp.take_fast_path_summary() {
        return Ok((msg, None));
    }
    let hub = comp.take_probe_hub();
    if specs.is_empty() {
        return Ok(("Companion processed turn (no compiled probes yet).".into(), None));
    }
    run_loaded_probes(cfg, settings, llm, specs, turn_msg, hub).await
}

async fn run_loaded_probes(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
    specs: Vec<(PathBuf, ProbeSpec)>,
    task: &str,
    active_hub: Option<Arc<ProbeHub>>,
) -> Result<(String, Option<SavedEscalation>)> {
    let approver = default_approver(cfg);
    let adjudicator_hub = active_hub.clone().unwrap_or_else(ProbeHub::new);
    let specifier = Arc::new(adjudicator_hub.adjudicator(cfg.clone(), Arc::clone(&llm)));
    let judge = build_subjective_judge(cfg, settings, Arc::clone(&llm));
    if is_git_workspace(&cfg.workspace_dir) && specs.len() > 1 {
        let loaded: Vec<(Option<PathBuf>, ProbeSpec)> =
            specs.into_iter().map(|(p, s)| (Some(p), s)).collect();
        let (mut lines, mut esc) = (Vec::new(), None);
        for r in run_parallel_worktrees(
            cfg,
            llm,
            loaded,
            judge,
            specifier,
            task,
            4,
            Some(approver),
            active_hub,
        )
        .await?
        {
            lines.push(format!(
                "[{}] merged={} outcome={:?}",
                r.probe_name, r.merged, r.outcome
            ));
            if let ExecutorOutcome::EscalatedToUser {
                kind,
                probe_name,
                request_id,
                question,
                contradiction,
                cache_key,
                media_paths,
                ..
            } = r.outcome
            {
                esc = Some(SavedEscalation {
                    kind,
                    probe_name,
                    request_id,
                    question,
                    contradiction,
                    cache_key,
                    media_paths,
                });
            }
        }
        return Ok((lines.join("\n"), esc));
    }
    let (ro, probes): (Vec<_>, Vec<_>) = (
        specs.iter().map(|(p, _)| p.clone()).collect(),
        specs.iter().map(|(_, s)| s.clone()).collect(),
    );
    let mut exec = ExecutorLoop::new(cfg, llm.as_ref(), probes, judge, specifier.as_ref())
        .with_approver(approver)
        .with_web_research(Arc::clone(&llm))
        .with_readonly_probe_paths(ro);
    if let Some(hub) = active_hub.or_else(|| {
        (cfg.max_hardening_rounds > 0)
            .then(|| ProbeHub::spawn_all(cfg.clone(), Arc::clone(&llm), &specs))
    }) {
        exec = exec.with_probe_hub(hub);
    }
    let mut ledger = LivingLedger::load(cfg.ledger_path()).unwrap_or_default();
    let res = exec
        .run(task, &mut |ev| {
            if let crate::executor::ExecutorEvent::ProbeFinished {
                probe_name, passed, ..
            } = ev
            {
                ledger.set_probe_status(
                    &probe_name,
                    if passed {
                        RequirementStatus::Pass
                    } else {
                        RequirementStatus::Fail
                    },
                );
                let _ = ledger.save(cfg.ledger_path());
            }
        })
        .await?;
    match res {
        ExecutorOutcome::Done {
            summary,
            turns,
            self_prunes,
            ..
        } => Ok((
            format!("Executor DONE in {turns} turns (prunes={self_prunes}): {summary}"),
            None,
        )),
        ExecutorOutcome::EscalatedToUser {
            kind,
            probe_name,
            request_id,
            question,
            contradiction,
            cache_key,
            media_paths,
            turns,
        } => {
            ledger.set_probe_status(&probe_name, RequirementStatus::Escalated);
            let _ = ledger.save(cfg.ledger_path());
            Ok((
                format!("Executor ESCALATED ({kind} {probe_name}/{request_id}) at turn {turns}"),
                Some(SavedEscalation {
                    kind,
                    probe_name,
                    request_id,
                    question,
                    contradiction,
                    cache_key,
                    media_paths,
                }),
            ))
        }
        ExecutorOutcome::MaxTurnsReached { turns } => {
            Ok((format!("Executor reached max_turns={turns}"), None))
        }
    }
}

fn default_approver(cfg: &MochiConfig) -> Arc<dyn PermissionApprover> {
    if io::stdin().is_terminal() {
        Arc::new(TerminalApprover {
            store: SessionStore::from_project_data_dir(&cfg.project_data_dir),
            project_id: cfg.project_id.clone(),
            conversation_id: cfg.conversation_id.clone(),
        })
    } else {
        Arc::new(DenyAllApprover)
    }
}
