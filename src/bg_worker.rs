use crate::{
    cache::{CacheEntry, SpecCache, now_unix_secs},
    clone::{CloneJudge, OptiqCloneClient, decide_verdict, parse_clone_verdict},
    clone_data::{record_contradiction_resolution, record_escalation_verdict_with_media},
    companion::{Companion, DispatchedPlan},
    config::{MochiConfig, ModelRole, UserSettings, load_persona, parse_model_ref},
    embedder::{DEFAULT_EMBED_DIM, Embedder},
    executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome},
    ledger::{LivingLedger, RequirementStatus},
    llm::LlmClient,
    media::resolve_media_to_base64,
    probe::{ProbeSpec, SubjectiveEvaluator},
    probe_hub::{HubAdjudicator, PlanEvent, ProbeHub},
    provider_chain::ProviderChainClient,
    rag::RagStore,
    ragd::SharedEmbedder,
    rust_probe::discover_probes_in_dir_caged,
    sandbox::{DenyAllApprover, PermissionApprover, TerminalApprover},
    session::SessionStore,
    system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals},
    tui_state::{PendingEscalation, PendingProviderError, PipelinePhase, RetryableAction, UiUpdate},
    worktree::{WorktreeEventCb, run_parallel_worktrees, should_use_worktrees},
};
use std::{io::{self, IsTerminal}, path::PathBuf, sync::{Arc, Mutex}};
use tokio::sync::mpsc;

pub type SharedRag = Arc<Mutex<Option<(RagStore, SharedEmbedder)>>>;

pub enum BgMsg {
    ExecutePlan { config: MochiConfig, plan: DispatchedPlan },
    ResolveContradiction { config: MochiConfig, prompt: String },
    ResumeExecutor { config: MochiConfig, probe_name: String, note: String },
    ReloadSettings,
}

pub struct RagRecord {
    pub project: String, pub chat_id: String, pub prompt: String, pub verdict: String,
    pub reasoning: String, pub source: String, pub media_paths: Vec<String>,
}

pub(crate) fn effective_embed_dim(settings: &UserSettings) -> usize {
    DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32))
}

pub(crate) fn open_rag_store(cfg: &MochiConfig, settings: &UserSettings) -> anyhow::Result<(RagStore, SharedEmbedder)> {
    let emb = SharedEmbedder::default_shared(effective_embed_dim(settings));
    let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim())?;
    Ok((store, emb))
}

pub(crate) fn build_clone_judge(cfg: &MochiConfig, settings: &UserSettings, decider_llm: Option<Arc<dyn LlmClient>>, tag: &str) -> anyhow::Result<CloneJudge<SharedEmbedder, OptiqCloneClient>> {
    let (store, emb) = open_rag_store(cfg, settings)?;
    let client = OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone());
    let mut judge = CloneJudge::new(store, emb, client, load_persona(&cfg.persona_path), cfg.confidence_threshold);
    if let Some(llm) = decider_llm {
        judge = judge.with_decider(llm, cfg.decider_model.clone(), cfg.decider_kind, cfg.executor_model.clone())
            .with_session_id(cfg.session_id("clone_verdict", tag));
    }
    Ok(judge)
}

pub(crate) fn escalation_from_outcome(outcome: &ExecutorOutcome) -> Option<(PendingEscalation, usize)> {
    let ExecutorOutcome::EscalatedToUser { kind, probe_name, request_id, question, contradiction, cache_key, media_paths, turns } = outcome else { return None };
    Some((PendingEscalation {
        kind: kind.clone(), probe_name: probe_name.clone(), request_id: request_id.clone(),
        question: question.clone(), contradiction: contradiction.clone(),
        cache_key: cache_key.clone(), media_paths: media_paths.clone(),
    }, *turns))
}

/// Resolves or constructs the single shared `Arc<ProbeHub>` for an execution run once,
/// and derives `HubAdjudicator` from that same hub so `HubAdjudicator`, `ExecutorLoop`,
/// `run_parallel_worktrees`, `reconcile_merged_worktrees`, and `FreehandDriver`'s
/// `ProbeWriteGuard` never split across separate hubs.
pub(crate) fn prepare_probe_exec(
    cfg: &MochiConfig, settings: &UserSettings, llm: &Arc<dyn LlmClient>,
    active_hub: Option<Arc<ProbeHub>>, loaded: &[(Option<PathBuf>, ProbeSpec)], allow_spawn: bool,
) -> (Arc<ProbeHub>, Arc<HubAdjudicator>, Option<Arc<dyn SubjectiveEvaluator>>) {
    let hub = active_hub.unwrap_or_else(|| {
        let pairs: Vec<_> = loaded.iter().filter_map(|(p, s)| p.as_ref().map(|pp| (pp.clone(), s.clone()))).collect();
        if allow_spawn && !pairs.is_empty() && cfg.max_hardening_rounds > 0 {
            ProbeHub::spawn_all(cfg.clone(), Arc::clone(llm), &pairs)
        } else {
            ProbeHub::new()
        }
    });
    let adjudicator = Arc::new(hub.adjudicator(cfg.clone(), Arc::clone(llm)));
    (hub, adjudicator, build_subjective_judge(cfg, settings, Arc::clone(llm)))
}

pub(crate) fn build_executor<'a>(
    cfg: &'a MochiConfig, llm: &'a Arc<dyn LlmClient>, spec: &'a HubAdjudicator,
    judge: Option<Arc<dyn SubjectiveEvaluator>>, approver: Arc<dyn PermissionApprover>,
    loaded: &[(Option<PathBuf>, ProbeSpec)], hub: Arc<ProbeHub>,
) -> ExecutorLoop<'a> {
    let ro = loaded.iter().filter_map(|(p, _)| p.clone()).collect();
    let probes = loaded.iter().map(|(_, s)| s.clone()).collect();
    ExecutorLoop::new(cfg, llm.as_ref(), probes, judge, spec)
        .with_approver(approver)
        .with_web_research(Arc::clone(llm))
        .with_readonly_probe_paths(ro)
        .with_probe_hub(hub)
}

pub(crate) fn terminal_or_deny_approver(cfg: &MochiConfig, interactive: bool) -> Arc<dyn PermissionApprover> {
    if interactive && io::stdin().is_terminal() {
        Arc::new(TerminalApprover { store: SessionStore::from_project_data_dir(&cfg.project_data_dir), project_id: cfg.project_id.clone(), conversation_id: cfg.conversation_id.clone() })
    } else {
        Arc::new(DenyAllApprover)
    }
}

/// Real-time RAG indexing helper (runs inside spawn_blocking so TUI never stutters).
pub fn index_rag_realtime(rag: &SharedRag, cfg: &MochiConfig, settings: &UserSettings, rec: &RagRecord) -> bool {
    let Ok(mut guard) = rag.lock() else { return false };
    if guard.is_none() && let Ok(pair) = open_rag_store(cfg, settings) { *guard = Some(pair); }
    let Some((store, emb)) = guard.as_mut() else { return false };
    let data_dir = UserSettings::data_dir();
    let b64s: Vec<String> = rec.media_paths.iter().filter_map(|m| resolve_media_to_base64(&data_dir, m)).collect();
    store.add_message_multimodal(emb, &rec.project, &rec.chat_id, &rec.prompt, &rec.verdict, &rec.reasoning, &rec.source, &rec.media_paths, &b64s).is_ok()
}

/// Resolves a pending Judge or Contradiction escalation.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_user_escalation(
    config: &MochiConfig, settings: &UserSettings, llm: &dyn LlmClient, shared_rag: &SharedRag,
    conv_id: &str, esc: &PendingEscalation, resolution: &str, reasoning: &str,
    bg_tx: Option<&mpsc::UnboundedSender<BgMsg>>,
) -> String {
    let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(shared_rag));
    let (prompt, verdict, why, source, next_msg, reply) = if esc.kind == "judge" {
        let combined = if reasoning == resolution { resolution.to_string() } else { format!("{resolution}\nReasoning: {reasoning}") };
        let esc_sid = config.session_id("clone_verdict", &format!("esc-{}", esc.request_id));
        let (passed, why) = decide_verdict(llm, &config.decider_model, config.decider_kind, &config.executor_model, &esc.contradiction, &combined, "user", Some(&esc_sid))
            .await.unwrap_or_else(|_| parse_clone_verdict(&combined));
        let v = if passed { "PASS" } else { "FAIL" }.to_string();
        let _ = record_escalation_verdict_with_media(None, &config.training_jsonl_path(), &config.project_name, conv_id, &esc.contradiction, passed, &why, &esc.media_paths);
        if let Some(key_hash) = &esc.cache_key && let Ok(cache) = SpecCache::open(&config.cache_dir) {
            let _ = cache.put(&CacheEntry { key_hash: key_hash.clone(), passed, summary: format!("User verdict ({v}): {why}"), judge_confidence: Some(1.0), cached_at_unix: now_unix_secs() });
        }
        let note = format!("User judged '{}/{}' as {v}: {why} (cached in SpecCache). Run `mochi probe run` in `bash` FIRST before editing files; if all probes pass, call `done` immediately.", esc.probe_name, esc.request_id);
        let msg = BgMsg::ResumeExecutor { config: config.clone(), probe_name: esc.probe_name.clone(), note };
        let rep = format!("Judge verdict parsed as {v} via {}, indexed into RAG, cached, and resumed Executor.", config.decider_model);
        (esc.contradiction.clone(), v, why, "judge_verdict", msg, rep)
    } else {
        let _ = record_contradiction_resolution(None, &config.training_jsonl_path(), &config.project_name, conv_id, &esc.question, &esc.contradiction, resolution, reasoning);
        let prompt = format!("User Escalation Resolution for Probe '{}/{}':\nQuestion: {}\nContradiction: {}\nResolution: {resolution}\n<think>\n{reasoning}\n</think>", esc.probe_name, esc.request_id, esc.question, esc.contradiction);
        let msg = BgMsg::ResolveContradiction { config: config.clone(), prompt };
        (format!("{}\n{}", esc.question, esc.contradiction), resolution.into(), reasoning.into(), "contradiction_resolution", msg, "Recorded contradiction resolution, indexed into RAG, and queued Probe update.".into())
    };
    let rec = RagRecord { project: config.project_name.clone(), chat_id: conv_id.into(), prompt, verdict, reasoning: why, source: source.into(), media_paths: esc.media_paths.clone() };
    let _ = tokio::task::spawn_blocking(move || { index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec); }).await;
    if let Some(btx) = bg_tx { let _ = btx.send(next_msg); }
    reply
}

struct LazySubjectiveJudge {
    cfg: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>,
    inner: tokio::sync::OnceCell<Option<Arc<dyn SubjectiveEvaluator>>>,
}

#[async_trait::async_trait]
impl SubjectiveEvaluator for LazySubjectiveJudge {
    async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &serde_json::Value, high_stake: bool) -> anyhow::Result<crate::probe::JudgeOutcome> {
        let judge = self.inner.get_or_init(|| async {
            build_clone_judge(&self.cfg, &self.settings, Some(Arc::clone(&self.llm)), "judge")
                .ok().map(|j| Arc::new(j) as Arc<dyn SubjectiveEvaluator>)
        }).await;
        match judge {
            Some(j) => j.evaluate(rubric, context, adapter_output, high_stake).await,
            None => anyhow::bail!("Subjective judge unavailable (multimodal embedding model or RAG store not ready)"),
        }
    }
}

/// Lazily initializes `SharedEmbedder` + `RagStore` only if a Probe actually invokes a subjective Judge check.
pub fn build_subjective_judge(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>) -> Option<Arc<dyn SubjectiveEvaluator>> {
    Some(Arc::new(LazySubjectiveJudge { cfg: cfg.clone(), settings: settings.clone(), llm, inner: tokio::sync::OnceCell::new() }))
}

fn emit_scoped(ui_tx: &mpsc::UnboundedSender<UiUpdate>, conv_id: Option<&str>, upd: UiUpdate) {
    let wrapped = match conv_id {
        Some(id) => UiUpdate::Scoped { conv_id: id.to_string(), inner: Box::new(upd) },
        None => upd,
    };
    let _ = ui_tx.send(wrapped);
}

fn build_run_telemetry(
    session_usage: &Arc<Mutex<TokenUsageTotals>>,
    before: &TokenUsageTotals,
    turns: usize,
    self_prunes: usize,
    started: std::time::Instant,
    model: &str,
) -> crate::report::RunTelemetrySnapshot {
    let now = session_usage.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let input_tokens = now.input_tokens.saturating_sub(before.input_tokens);
    let cached_tokens = now.cached_tokens.saturating_sub(before.cached_tokens);
    let cache_hit_pct = if input_tokens == 0 { 0.0 } else { (cached_tokens as f64 / input_tokens as f64) * 100.0 };
    crate::report::RunTelemetrySnapshot {
        turns,
        wall_ms: started.elapsed().as_millis() as u64,
        input_tokens,
        cached_tokens,
        cache_hit_pct,
        output_tokens: now.output_tokens.saturating_sub(before.output_tokens),
        reasoning_tokens: now.reasoning_tokens.saturating_sub(before.reasoning_tokens),
        cost_usd: (now.cost_usd - before.cost_usd).max(0.0),
        self_prunes: self_prunes.max(now.self_prunes.saturating_sub(before.self_prunes)),
        model: model.to_string(),
    }
}

fn role_error(settings: &UserSettings, role: ModelRole, error: String, retry_action: Option<RetryableAction>) -> PendingProviderError {
    let (prov, bare) = parse_model_ref(settings.model_for_role(role), settings.active_provider());
    PendingProviderError { role, provider: prov.to_string(), model: bare.to_string(), error, retry_action }
}

/// Persistent background pipeline worker for TUI: awaits Probe compilation, contradiction resolutions, and worktree waves.
#[allow(clippy::too_many_arguments)]
pub fn spawn_background_pipeline_worker(
    mut rx: mpsc::UnboundedReceiver<BgMsg>, mut llm: Arc<dyn LlmClient>, mut settings: UserSettings,
    config_path: PathBuf, session_usage: Arc<Mutex<TokenUsageTotals>>, approver: Arc<dyn PermissionApprover>,
    ui_tx: mpsc::UnboundedSender<UiUpdate>, cancel: Arc<tokio::sync::Notify>,
) {
    let ui_tx_sched = ui_tx.clone();
    tokio::spawn(async move {
        let store = crate::scheduler::ScheduleStore::new(UserSettings::data_dir());
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            if ui_tx_sched.is_closed() { break; }
            if !store.path().is_file() { continue; }
            let (st, now_ms) = (store.clone(), crate::llm::now_unix_ms() as i64);
            let Ok(Ok(fired)) = tokio::task::spawn_blocking(move || st.pop_due_daemons(now_ms)).await else { continue };
            for e in fired {
                let preview: String = e.prompt.chars().take(120).collect();
                crate::system_log::emit(None, e.conversation_id.as_deref(), SystemEventKind::ScheduleEvent {
                    action: "fired".into(), schedule_id: e.id.clone(), kind: format!("{:?}", e.trigger), detail: preview.clone(),
                });
                emit_scoped(&ui_tx_sched, e.conversation_id.as_deref(), UiUpdate::PhaseMilestone(format!("Schedule {} fired: {preview}", e.id)));
            }
        }
    });
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            if matches!(msg, BgMsg::ReloadSettings) {
                if let Ok(fresh) = UserSettings::load_from(&config_path) && let Some(chain) = ProviderChainClient::from_settings(&fresh, None) {
                    llm = Arc::new(SystemLogLlmClient::with_shared(Arc::new(chain), Arc::clone(&session_usage)));
                    crate::system_log::emit(None, None, SystemEventKind::SettingsChanged {
                        field: "bg_worker_reload".into(), old_summary: settings.active_provider().into(),
                        new_summary: fresh.active_provider().into(), source: "bg_worker".into(),
                    });
                    settings = fresh;
                }
                continue;
            }
            let (mut config, maybe_plan, maybe_contra, resume_probe, kickoff_note) = match msg {
                BgMsg::ExecutePlan { config, plan } => (config, Some(plan), None, None, String::new()),
                BgMsg::ResolveContradiction { config, prompt } => (config, None, Some(prompt), None, String::new()),
                BgMsg::ResumeExecutor { config, probe_name, note } => (config, None, None, Some(probe_name), note),
                BgMsg::ReloadSettings => unreachable!(),
            };
            config = config.with_settings(&settings);
            let run_started = std::time::Instant::now();
            let usage_before = session_usage.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let goal_for_report = maybe_plan.as_ref().map(|p| p.summary.clone())
                .or_else(|| maybe_contra.clone())
                .unwrap_or_else(|| if kickoff_note.is_empty() { resume_probe.clone().unwrap_or_else(|| "Resume execution".into()) } else { kickoff_note.clone() });
            let scoped_conv = config.conversation_id.clone();
            let emit = |upd: UiUpdate| emit_scoped(&ui_tx, scoped_conv.as_deref(), upd);
            let emit_hardening = |names: &[String]| {
                for name in names { emit(UiUpdate::ProbeStageUpdated { probe_name: name.clone(), stage: "HARDENING".into() }); }
                emit(UiUpdate::PipelinePhase(PipelinePhase::HardeningProbes { total: names.len(), hardened: 0 }));
            };

            let work_fut = async {
                let (mut active_hub, mut fast_done): (Option<Arc<ProbeHub>>, Option<String>) = (None, None);
                let loaded = if let Some(plan) = maybe_plan {
                    emit_hardening(&plan.probe_names);
                    active_hub = Some(plan.hub);
                    match ProbeHub::wait_ready(plan.waiters).await {
                        Ok(authored) => {
                            let pdir = config.probes_dir();
                            let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0));
                            let (p2, c2, sandbox) = (config.probes_dir(), config.cache_dir.join("probe_bins"), config.sandbox_enabled);
                            tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&p2, &c2, sandbox)).await.ok().and_then(Result::ok).unwrap_or(authored)
                        }
                        Err(e) => { emit(UiUpdate::ProviderError(role_error(&settings, ModelRole::Specifier, format!("Specifier error: {e}"), None))); return; }
                    }
                } else if let Some(prompt) = maybe_contra {
                    emit(UiUpdate::PipelinePhase(PipelinePhase::PlanningProbes));
                    let mut comp = Companion::new(config.clone(), Arc::clone(&llm), None).with_headless(true).with_approver(Arc::clone(&approver));
                    let res = comp.run_headless_plan(&prompt, |ev| match ev {
                        PlanEvent::HardeningStarted { probes } => emit_hardening(&probes),
                        PlanEvent::ValidationFailed { errors } => emit(UiUpdate::ExecEvent(ExecutorEvent::AppealResolved {
                            summary: format!("Specifier fixing {} Probe error(s): {}", errors.len(), errors.first().map_or("", String::as_str)),
                        })),
                        _ => {}
                    }).await;
                    active_hub = comp.take_probe_hub();
                    fast_done = comp.take_fast_path_summary();
                    match res {
                        Ok((_, probes)) => probes,
                        Err(e) => { emit(UiUpdate::ProviderError(role_error(&settings, ModelRole::Specifier, format!("Contradiction update error: {e}"), None))); return; }
                    }
                } else {
                    let (p2, c2, sandbox) = (config.probes_dir(), config.cache_dir.join("probe_bins"), config.sandbox_enabled);
                    let all = match tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&p2, &c2, sandbox)).await {
                        Ok(Ok(p)) => p,
                        Ok(Err(e)) => { emit(UiUpdate::WorkerError(format!("Reload probes: {e}"))); return; }
                        Err(e) => { emit(UiUpdate::WorkerError(format!("Reload probes panicked: {e}"))); return; }
                    };
                    match &resume_probe { Some(target) => all.into_iter().filter(|(_, s)| &s.name == target).collect(), None => all }
                };

                let mut ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
                emit(UiUpdate::LedgerUpdated(ledger.clone()));
                if let Some(msg) = fast_done {
                    let tel = build_run_telemetry(&session_usage, &usage_before, 1, 0, run_started, &config.executor_model);
                    if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, goal_for_report.clone(), msg.clone(), false, false, &[], None, tel).await {
                        emit(UiUpdate::ReportReady(Box::new(rep)));
                    }
                    emit(UiUpdate::ExecFinished(msg));
                    return;
                }
                if loaded.is_empty() { emit(UiUpdate::PipelinePhase(PipelinePhase::Idle)); return; }

                let probes: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
                let names: Vec<&str> = probes.iter().map(|p| p.name.as_str()).collect();
                emit(UiUpdate::PhaseMilestone(format!("✓ {} probe(s) compiled ({})", probes.len(), names.join(", "))));
                emit(UiUpdate::ProbesGenerated(probes.clone()));
                for p in &probes { emit(UiUpdate::ProbeStageUpdated { probe_name: p.name.clone(), stage: "EXECUTING".into() }); }
                emit(UiUpdate::PipelinePhase(PipelinePhase::ExecutingWorktrees { total: probes.len(), completed: 0, active_detail: String::new() }));

                let wrapped: Vec<_> = loaded.into_iter().map(|(p, s)| (Some(p), s)).collect();
                let (hub, spec, judge) = prepare_probe_exec(&config, &settings, &llm, active_hub, &wrapped, resume_probe.is_none());
                let judge_for_report = judge.clone();
                if should_use_worktrees(&config.workspace_dir, wrapped.len(), resume_probe.is_some()) {
                    let (ui_ev, conv_ev, lpath_ev, appeals) = (ui_tx.clone(), scoped_conv.clone(), config.ledger_path(), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
                    let appeals_ev = Arc::clone(&appeals);
                    let wt_ev: WorktreeEventCb = Arc::new(move |_, ev| {
                        let status = match &ev {
                            ExecutorEvent::ProbeFinished { probe_name, passed, .. } => Some((probe_name.clone(), if *passed { RequirementStatus::Pass } else { RequirementStatus::Fail })),
                            ExecutorEvent::CircuitTripped { probe_name, .. } => {
                                appeals_ev.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                Some((probe_name.clone(), RequirementStatus::Appeal))
                            }
                            _ => None,
                        };
                        if let Some((pname, st)) = status
                            && let Ok(updated) = LivingLedger::update_locked(&lpath_ev, |mut prev| { prev.set_probe_status(&pname, st); Ok(prev) })
                        {
                            emit_scoped(&ui_ev, conv_ev.as_deref(), UiUpdate::LedgerUpdated(updated));
                        }
                        emit_scoped(&ui_ev, conv_ev.as_deref(), UiUpdate::ExecEvent(ev));
                    });
                    match run_parallel_worktrees(&config, Arc::clone(&llm), wrapped, judge, spec, &kickoff_note, 4, Some(Arc::clone(&approver)), Some(hub), Some(wt_ev)).await {
                        Ok(rs) => {
                            let (mut total_turns, mut total_prunes, mut any_escalated, mut wt_notes) = (0usize, 0usize, false, Vec::new());
                            for r in &rs {
                                match &r.outcome {
                                    ExecutorOutcome::Done { summary, turns, self_prunes, .. } => {
                                        total_turns += turns; total_prunes += self_prunes;
                                        wt_notes.push(format!("{}: {summary}", r.probe_name));
                                    }
                                    ExecutorOutcome::EscalatedToUser { turns, .. } => {
                                        total_turns += turns; any_escalated = true;
                                        wt_notes.push(format!("{}: escalated", r.probe_name));
                                    }
                                    ExecutorOutcome::MaxTurnsReached { turns } => {
                                        total_turns += turns;
                                        wt_notes.push(format!("{}: max_turns={turns}", r.probe_name));
                                    }
                                }
                                if let Some((esc, _)) = escalation_from_outcome(&r.outcome) {
                                    ledger.set_probe_status(&r.probe_name, RequirementStatus::Escalated);
                                    emit(UiUpdate::EscalationNeeded(esc));
                                } else {
                                    ledger.set_probe_status(&r.probe_name, if r.merged && r.merge_conflict.is_none() { RequirementStatus::Pass } else { RequirementStatus::Fail });
                                }
                            }
                            let _ = ledger.save(config.ledger_path());
                            emit(UiUpdate::LedgerUpdated(ledger));
                            let summary_txt = if wt_notes.is_empty() { format!("Parallel worktrees completed ({} probe(s))", rs.len()) } else { wt_notes.join("\n") };
                            let tel = build_run_telemetry(&session_usage, &usage_before, total_turns, total_prunes, run_started, &config.executor_model);
                            if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, goal_for_report.clone(), summary_txt, any_escalated, false, &probes, judge_for_report, tel).await {
                                emit(UiUpdate::ReportReady(Box::new(rep)));
                            }
                            emit(UiUpdate::ExecFinished(format!("Background worktrees done: {} probe(s)", rs.len())));
                            let all_passed = !rs.is_empty() && rs.iter().all(|r| r.merged && r.merge_conflict.is_none());
                            spawn_post_task_evolution_if_needed(config.clone(), Arc::clone(&llm), ui_tx.clone(), scoped_conv.clone(), all_passed, format!("Parallel worktrees completed ({} probe(s))", rs.len()), appeals.load(std::sync::atomic::Ordering::Relaxed));
                        }
                        Err(e) => emit(UiUpdate::ProviderError(role_error(&settings, ModelRole::Executor, format!("Worktree exec error: {e}"), None))),
                    }
                } else {
                    let mut exec = build_executor(&config, &llm, &spec, judge, Arc::clone(&approver), &wrapped, hub);
                    let (ledger_path, mut appeal_count) = (config.ledger_path(), 0usize);
                    let mut forward = |ev: ExecutorEvent| {
                        let status = match &ev {
                            ExecutorEvent::ProbeFinished { probe_name, passed, .. } => Some((probe_name.as_str(), if *passed { RequirementStatus::Pass } else { RequirementStatus::Fail })),
                            ExecutorEvent::CircuitTripped { probe_name, .. } => { appeal_count += 1; Some((probe_name.as_str(), RequirementStatus::Appeal)) }
                            _ => None,
                        };
                        if let Some((pname, st)) = status {
                            ledger.set_probe_status(pname, st);
                            let _ = ledger.save(&ledger_path);
                            emit(UiUpdate::LedgerUpdated(ledger.clone()));
                        }
                        emit(UiUpdate::ExecEvent(ev));
                    };
                    match exec.run(&kickoff_note, &mut forward).await {
                        Ok(ExecutorOutcome::Done { summary, turns, self_prunes, .. }) => {
                            let tel = build_run_telemetry(&session_usage, &usage_before, turns, self_prunes, run_started, &config.executor_model);
                            if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, goal_for_report.clone(), summary.clone(), false, false, &probes, judge_for_report, tel).await {
                                emit(UiUpdate::ReportReady(Box::new(rep)));
                            }
                            emit(UiUpdate::ExecFinished(format!("Completed in {turns} turns: {summary}")));
                            spawn_post_task_evolution_if_needed(config.clone(), Arc::clone(&llm), ui_tx.clone(), scoped_conv.clone(), true, summary, appeal_count);
                        }
                        Ok(out @ ExecutorOutcome::EscalatedToUser { .. }) => {
                            let (esc, turns) = escalation_from_outcome(&out).expect("escalated");
                            ledger.set_probe_status(&esc.probe_name, RequirementStatus::Escalated);
                            let _ = ledger.save(&ledger_path);
                            emit(UiUpdate::LedgerUpdated(ledger));
                            let tel = build_run_telemetry(&session_usage, &usage_before, turns, 0, run_started, &config.executor_model);
                            if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, goal_for_report.clone(), format!("Escalated on {}/{}: {}", esc.probe_name, esc.request_id, esc.question), true, false, &probes, None, tel).await {
                                emit(UiUpdate::ReportReady(Box::new(rep)));
                            }
                            emit(UiUpdate::EscalationNeeded(esc));
                        }
                        Ok(ExecutorOutcome::MaxTurnsReached { turns }) => {
                            let tel = build_run_telemetry(&session_usage, &usage_before, turns, 0, run_started, &config.executor_model);
                            if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, goal_for_report.clone(), format!("Paused at max_turns={turns}"), false, false, &probes, judge_for_report, tel).await {
                                emit(UiUpdate::ReportReady(Box::new(rep)));
                            }
                            emit(UiUpdate::ExecFinished(format!("Background executor paused at max_turns={turns}")));
                        }
                        Err(e) => emit(UiUpdate::ProviderError(role_error(&settings, ModelRole::Executor, format!("Executor error: {e}"), None))),
                    }
                }
            };
            tokio::select! {
                biased;
                _ = cancel.notified() => {
                    emit(UiUpdate::PipelinePhase(PipelinePhase::Idle));
                    emit(UiUpdate::ExecFinished("Stopped by user".into()));
                }
                _ = work_fut => {}
            }
        }
    });
}

fn spawn_post_task_evolution_if_needed(
    config: MochiConfig, llm: Arc<dyn LlmClient>, ui_tx: mpsc::UnboundedSender<UiUpdate>,
    scoped_conv: Option<String>, probes_passed: bool, summary: String, appeal_count: usize,
) {
    tokio::spawn(async move {
        let (cfg_scan, summary_scan) = (config.clone(), summary.clone());
        let Ok(trigger) = tokio::task::spawn_blocking(move || crate::ext_maintainer::PostTaskEvolutionTrigger::from_conversation(&cfg_scan, probes_passed, summary_scan, appeal_count)).await else { return };
        if !crate::ext_maintainer::should_run_post_task_evolution(&config, &trigger) { return; }
        if let Ok(Some(milestone)) = crate::ext_maintainer::run_post_task_evolution(&config, llm, trigger).await {
            emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::PhaseMilestone(milestone));
        }
    });
}
