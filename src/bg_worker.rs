use crate::system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals};
use crate::cache::{CacheEntry, SpecCache, now_unix_secs};
use crate::clone::{CloneJudge, OptiqCloneClient, decide_verdict, parse_clone_verdict};
use crate::clone_data::{record_contradiction_resolution, record_escalation_verdict_with_media};
use crate::companion::{Companion, DispatchedPlan};
use crate::config::{MochiConfig, ModelRole, UserSettings, load_persona, parse_model_ref};
use crate::embedder::{DEFAULT_EMBED_DIM, Embedder};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::{LivingLedger, RequirementStatus};
use crate::llm::LlmClient;
use crate::media::resolve_media_to_base64;
use crate::probe::SubjectiveEvaluator;
use crate::probe_hub::{PlanEvent, ProbeHub};
use crate::provider_chain::ProviderChainClient;
use crate::rag::RagStore;
use crate::ragd::SharedEmbedder;
use crate::rust_probe::discover_probes_in_dir;
use crate::sandbox::PermissionApprover;
use crate::tui_state::{
    PendingEscalation, PendingProviderError, PipelinePhase, RetryableAction, UiUpdate,
};
use crate::worktree::{is_git_workspace, run_parallel_worktrees};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

pub type SharedRag = Arc<Mutex<Option<(RagStore, SharedEmbedder)>>>;

pub enum BgMsg {
    ExecutePlan {
        config: MochiConfig,
        plan: DispatchedPlan,
    },
    ResolveContradiction {
        config: MochiConfig,
        prompt: String,
    },
    ResumeExecutor {
        config: MochiConfig,
        probe_name: String,
        note: String,
    },
    ReloadSettings,
}

pub struct RagRecord {
    pub project: String,
    pub chat_id: String,
    pub prompt: String,
    pub verdict: String,
    pub reasoning: String,
    pub source: String,
    pub media_paths: Vec<String>,
}

/// Real-time RAG indexing helper (runs inside spawn_blocking so TUI never stutters).
pub fn index_rag_realtime(
    rag: &SharedRag,
    cfg: &MochiConfig,
    settings: &UserSettings,
    rec: &RagRecord,
) -> bool {
    let Ok(mut guard) = rag.lock() else {
        return false;
    };
    if guard.is_none() {
        let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
        let emb = SharedEmbedder::default_shared(dim);
        if let Ok(store) =
            RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim())
        {
            *guard = Some((store, emb));
        }
    }
    if let Some((store, emb)) = guard.as_mut() {
        let data_dir = UserSettings::data_dir();
        let b64s: Vec<String> = rec
            .media_paths
            .iter()
            .filter_map(|m| resolve_media_to_base64(&data_dir, m))
            .collect();
        return store
            .add_message_multimodal(
                emb,
                &rec.project,
                &rec.chat_id,
                &rec.prompt,
                &rec.verdict,
                &rec.reasoning,
                &rec.source,
                &rec.media_paths,
                &b64s,
            )
            .is_ok();
    }
    false
}

/// Resolves a pending Judge or Contradiction escalation:
/// - Judge: parses natural user reply via `decider_model` into PASS/FAIL, logs to RAG + training data,
///   writes authoritative PASS/FAIL into `SpecCache`, and resumes Executor directly (no Specifier hop).
/// - Contradiction: logs to RAG + training data and sends Resolution back to SpecifierSession.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_user_escalation(
    config: &MochiConfig,
    settings: &UserSettings,
    llm: &dyn LlmClient,
    shared_rag: &SharedRag,
    conv_id: &str,
    esc: &PendingEscalation,
    resolution: &str,
    reasoning: &str,
    bg_tx: Option<&mpsc::UnboundedSender<BgMsg>>,
) -> String {
    let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(shared_rag));
    if esc.kind == "judge" {
        let combined = if reasoning == resolution {
            resolution.to_string()
        } else {
            format!("{resolution}\nReasoning: {reasoning}")
        };
        let esc_sid = config.session_id("clone_verdict", &format!("esc-{}", esc.request_id));
        let (passed, why) = decide_verdict(
            llm,
            &config.decider_model,
            config.decider_kind,
            &config.executor_model,
            &esc.contradiction,
            &combined,
            "user",
            Some(&esc_sid),
        )
        .await
        .unwrap_or_else(|_| parse_clone_verdict(&combined));
        let v = if passed { "PASS" } else { "FAIL" }.to_string();
        let _ = record_escalation_verdict_with_media(
            None,
            &config.training_jsonl_path(),
            &config.project_name,
            conv_id,
            &esc.contradiction,
            passed,
            &why,
            &esc.media_paths,
        );
        if let Some(key_hash) = &esc.cache_key
            && let Ok(cache) = SpecCache::open(&config.cache_dir)
        {
            let _ = cache.put(&CacheEntry {
                key_hash: key_hash.clone(),
                passed,
                summary: format!("User verdict ({v}): {why}"),
                judge_confidence: Some(1.0),
                cached_at_unix: now_unix_secs(),
            });
        }
        let rec = RagRecord {
            project: config.project_name.clone(),
            chat_id: conv_id.into(),
            prompt: esc.contradiction.clone(),
            verdict: v.clone(),
            reasoning: why.clone(),
            source: "judge_verdict".into(),
            media_paths: esc.media_paths.clone(),
        };
        let _ = tokio::task::spawn_blocking(move || {
            index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec);
        })
        .await;
        if let Some(btx) = bg_tx {
            let note = format!(
                "User judged '{}/{}' as {v}: {why} (cached in SpecCache). Run `mochi probe run` in `bash` FIRST before editing files; if all probes pass, call `done` immediately.",
                esc.probe_name, esc.request_id
            );
            let _ = btx.send(BgMsg::ResumeExecutor {
                config: config.clone(),
                probe_name: esc.probe_name.clone(),
                note,
            });
        }
        format!(
            "Judge verdict parsed as {v} via {}, indexed into RAG, cached, and resumed Executor.",
            config.decider_model
        )
    } else {
        let _ = record_contradiction_resolution(
            None,
            &config.training_jsonl_path(),
            &config.project_name,
            conv_id,
            &esc.question,
            &esc.contradiction,
            resolution,
            reasoning,
        );
        let rec = RagRecord {
            project: config.project_name.clone(),
            chat_id: conv_id.into(),
            prompt: format!("{}\n{}", esc.question, esc.contradiction),
            verdict: resolution.into(),
            reasoning: reasoning.into(),
            source: "contradiction_resolution".into(),
            media_paths: esc.media_paths.clone(),
        };
        let _ = tokio::task::spawn_blocking(move || {
            index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec);
        })
        .await;
        if let Some(btx) = bg_tx {
            let prompt = format!(
                "User Escalation Resolution for Probe '{}/{}':\nQuestion: {}\nContradiction: {}\nResolution: {resolution}\n<think>\n{reasoning}\n</think>",
                esc.probe_name, esc.request_id, esc.question, esc.contradiction
            );
            let _ = btx.send(BgMsg::ResolveContradiction {
                config: config.clone(),
                prompt,
            });
        }
        "Recorded contradiction resolution, indexed into RAG, and queued Probe update.".into()
    }
}

struct LazySubjectiveJudge {
    cfg: MochiConfig,
    settings: UserSettings,
    llm: Arc<dyn LlmClient>,
    inner: tokio::sync::OnceCell<Option<Arc<dyn SubjectiveEvaluator>>>,
}

#[async_trait::async_trait]
impl SubjectiveEvaluator for LazySubjectiveJudge {
    async fn evaluate(
        &self,
        rubric: &str,
        context: &str,
        adapter_output: &serde_json::Value,
        high_stake: bool,
    ) -> anyhow::Result<crate::probe::JudgeOutcome> {
        let judge = self
            .inner
            .get_or_init(|| async {
                let dim = DEFAULT_EMBED_DIM.min(self.settings.embed_dim.max(32));
                let emb = SharedEmbedder::default_shared(dim);
                let store = RagStore::open_with_index_path(
                    self.cfg.rag_db_path(),
                    self.cfg.rag_index_path(),
                    emb.dim(),
                )
                .ok()?;
                let client = OptiqCloneClient::new(
                    self.cfg.clone_url.clone(),
                    self.cfg.clone_model.clone(),
                    self.cfg.clone_adapter.clone(),
                );
                Some(Arc::new(
                    CloneJudge::new(
                        store,
                        emb,
                        client,
                        load_persona(&self.cfg.persona_path),
                        self.cfg.confidence_threshold,
                    )
                    .with_decider(
                        Arc::clone(&self.llm),
                        self.cfg.decider_model.clone(),
                        self.cfg.decider_kind,
                        self.cfg.executor_model.clone(),
                    )
                    .with_session_id(self.cfg.session_id("clone_verdict", "judge")),
                ) as Arc<dyn SubjectiveEvaluator>)
            })
            .await;
        match judge {
            Some(j) => {
                j.evaluate(rubric, context, adapter_output, high_stake)
                    .await
            }
            None => anyhow::bail!(
                "Subjective judge unavailable (multimodal embedding model or RAG store not ready)"
            ),
        }
    }
}

/// Lazily initializes `SharedEmbedder` + `RagStore` only if a Probe actually invokes a subjective Judge check
/// (avoids ~850 MB RAM & ~25s ONNX startup overhead on deterministic-only runs).
pub fn build_subjective_judge(
    cfg: &MochiConfig,
    settings: &UserSettings,
    llm: Arc<dyn LlmClient>,
) -> Option<Arc<dyn SubjectiveEvaluator>> {
    Some(Arc::new(LazySubjectiveJudge {
        cfg: cfg.clone(),
        settings: settings.clone(),
        llm,
        inner: tokio::sync::OnceCell::new(),
    }))
}

fn emit_scoped(ui_tx: &mpsc::UnboundedSender<UiUpdate>, conv_id: Option<&str>, upd: UiUpdate) {
    let wrapped = match conv_id {
        Some(id) => UiUpdate::Scoped {
            conv_id: id.to_string(),
            inner: Box::new(upd),
        },
        None => upd,
    };
    let _ = ui_tx.send(wrapped);
}

fn role_error(
    settings: &UserSettings,
    role: ModelRole,
    error: String,
    retry_action: Option<RetryableAction>,
) -> PendingProviderError {
    let (prov, bare) = parse_model_ref(settings.model_for_role(role), settings.active_provider());
    PendingProviderError {
        role,
        provider: prov.to_string(),
        model: bare.to_string(),
        error,
        retry_action,
    }
}

/// Persistent background pipeline worker for TUI: awaits Probe compilation from Companion's
/// `commit_probe_plan`, handles contradiction resolutions, and executes parallel worktree waves.
#[allow(clippy::too_many_arguments)]
pub fn spawn_background_pipeline_worker(
    mut rx: mpsc::UnboundedReceiver<BgMsg>,
    mut llm: Arc<dyn LlmClient>,
    mut settings: UserSettings,
    config_path: PathBuf,
    session_usage: Arc<Mutex<TokenUsageTotals>>,
    approver: Arc<dyn PermissionApprover>,
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
    cancel: Arc<tokio::sync::Notify>,
) {
    tokio::spawn({
        let ui_tx_sched = ui_tx.clone();
        async move {
            let store = crate::scheduler::ScheduleStore::new(UserSettings::data_dir());
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                if ui_tx_sched.is_closed() {
                    break;
                }
                if !store.path().is_file() {
                    continue;
                }
                let st = store.clone();
                let now_ms = crate::llm::now_unix_ms() as i64;
                let Ok(Ok(fired)) =
                    tokio::task::spawn_blocking(move || st.pop_due_daemons(now_ms)).await
                else {
                    continue;
                };
                for e in fired {
                    crate::system_log::emit(
                        None,
                        e.conversation_id.as_deref(),
                        SystemEventKind::ScheduleEvent {
                            action: "fired".into(),
                            schedule_id: e.id.clone(),
                            kind: format!("{:?}", e.trigger),
                            detail: e.prompt.chars().take(120).collect(),
                        },
                    );
                    let preview: String = e.prompt.chars().take(120).collect();
                    emit_scoped(
                        &ui_tx_sched,
                        e.conversation_id.as_deref(),
                        UiUpdate::PhaseMilestone(format!("Schedule {} fired: {preview}", e.id)),
                    );
                }
            }
        }
    });
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            if matches!(msg, BgMsg::ReloadSettings) {
                if let Ok(fresh) = UserSettings::load_from(&config_path)
                    && let Some(chain) = ProviderChainClient::from_settings(&fresh, None)
                {
                    llm = Arc::new(SystemLogLlmClient::with_shared(
                        Arc::new(chain),
                        Arc::clone(&session_usage),
                    ));
                    crate::system_log::emit(
                        None,
                        None,
                        SystemEventKind::SettingsChanged {
                            field: "bg_worker_reload".into(),
                            old_summary: settings.active_provider().into(),
                            new_summary: fresh.active_provider().into(),
                            source: "bg_worker".into(),
                        },
                    );
                    settings = fresh;
                }
                continue;
            }
            let (mut config, maybe_plan, maybe_contra, resume_probe, kickoff_note) = match msg {
                BgMsg::ExecutePlan { config, plan } => {
                    (config, Some(plan), None, None, String::new())
                }
                BgMsg::ResolveContradiction { config, prompt } => {
                    (config, None, Some(prompt), None, String::new())
                }
                BgMsg::ResumeExecutor {
                    config,
                    probe_name,
                    note,
                } => (config, None, None, Some(probe_name), note),
                BgMsg::ReloadSettings => unreachable!(),
            };
            config = config.with_settings(&settings);
            let scoped_conv = config.conversation_id.clone();

            let work_fut = async {
                let mut active_hub: Option<Arc<ProbeHub>> = None;
                let mut fast_done: Option<String> = None;
                let loaded = if let Some(plan) = maybe_plan {
                    let total = plan.probe_names.len();
                    for name in &plan.probe_names {
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ProbeStageUpdated {
                                probe_name: name.clone(),
                                stage: "HARDENING".into(),
                            },
                        );
                    }
                    emit_scoped(
                        &ui_tx,
                        scoped_conv.as_deref(),
                        UiUpdate::PipelinePhase(PipelinePhase::HardeningProbes {
                            total,
                            hardened: 0,
                        }),
                    );
                    active_hub = Some(plan.hub);
                    match ProbeHub::wait_ready(plan.waiters).await {
                        Ok(authored) => {
                            let pdir = config.probes_dir();
                            let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| {
                                Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                            });
                            let (p2, w2, c2) = (
                                config.probes_dir(),
                                config.workspace_dir.clone(),
                                config.cache_dir.join("probe_bins"),
                            );
                            tokio::task::spawn_blocking(move || discover_probes_in_dir(&p2, &w2, &c2))
                                .await
                                .ok()
                                .and_then(|r| r.ok())
                                .unwrap_or(authored)
                        }
                        Err(e) => {
                            emit_scoped(
                                &ui_tx,
                                scoped_conv.as_deref(),
                                UiUpdate::ProviderError(role_error(
                                    &settings,
                                    ModelRole::Specifier,
                                    format!("Specifier error: {e}"),
                                    None,
                                )),
                            );
                            return;
                        }
                    }
                } else if let Some(prompt) = maybe_contra {
                    emit_scoped(
                        &ui_tx,
                        scoped_conv.as_deref(),
                        UiUpdate::PipelinePhase(PipelinePhase::PlanningProbes),
                    );
                    let mut comp = Companion::new(config.clone(), Arc::clone(&llm), None)
                        .with_headless(true)
                        .with_approver(Arc::clone(&approver));
                    let res = comp
                        .run_headless_plan(&prompt, |ev| match ev {
                            PlanEvent::HardeningStarted { probes } => {
                                let total = probes.len();
                                for name in probes {
                                    emit_scoped(
                                        &ui_tx,
                                        scoped_conv.as_deref(),
                                        UiUpdate::ProbeStageUpdated {
                                            probe_name: name,
                                            stage: "HARDENING".into(),
                                        },
                                    );
                                }
                                emit_scoped(
                                    &ui_tx,
                                    scoped_conv.as_deref(),
                                    UiUpdate::PipelinePhase(PipelinePhase::HardeningProbes {
                                        total,
                                        hardened: 0,
                                    }),
                                );
                            }
                            PlanEvent::ValidationFailed { errors } => {
                                emit_scoped(
                                    &ui_tx,
                                    scoped_conv.as_deref(),
                                    UiUpdate::ExecEvent(ExecutorEvent::AppealResolved {
                                        summary: format!(
                                            "Specifier fixing {} Probe error(s): {}",
                                            errors.len(),
                                            errors.first().map(String::as_str).unwrap_or("")
                                        ),
                                    }),
                                );
                            }
                            _ => {}
                        })
                        .await;
                    active_hub = comp.take_probe_hub();
                    fast_done = comp.take_fast_path_summary();
                    match res {
                        Ok((_, probes)) => probes,
                        Err(e) => {
                            emit_scoped(
                                &ui_tx,
                                scoped_conv.as_deref(),
                                UiUpdate::ProviderError(role_error(
                                    &settings,
                                    ModelRole::Specifier,
                                    format!("Contradiction update error: {e}"),
                                    None,
                                )),
                            );
                            return;
                        }
                    }
                } else {
                    let all = match discover_probes_in_dir(
                        &config.probes_dir(),
                        &config.workspace_dir,
                        &config.cache_dir.join("probe_bins"),
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            emit_scoped(
                                &ui_tx,
                                scoped_conv.as_deref(),
                                UiUpdate::WorkerError(format!("Reload probes: {e}")),
                            );
                            return;
                        }
                    };
                    match &resume_probe {
                        Some(target) => all.into_iter().filter(|(_, s)| &s.name == target).collect(),
                        None => all,
                    }
                };

                let mut ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
                emit_scoped(
                    &ui_tx,
                    scoped_conv.as_deref(),
                    UiUpdate::LedgerUpdated(ledger.clone()),
                );
                if let Some(msg) = fast_done {
                    emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::ExecFinished(msg));
                    return;
                }
                if loaded.is_empty() {
                    emit_scoped(
                        &ui_tx,
                        scoped_conv.as_deref(),
                        UiUpdate::PipelinePhase(PipelinePhase::Idle),
                    );
                    return;
                }
                let probes: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
                let names: Vec<&str> = probes.iter().map(|p| p.name.as_str()).collect();
                emit_scoped(
                    &ui_tx,
                    scoped_conv.as_deref(),
                    UiUpdate::PhaseMilestone(format!(
                        "✓ {} probe(s) compiled ({})",
                        probes.len(),
                        names.join(", ")
                    )),
                );
                emit_scoped(
                    &ui_tx,
                    scoped_conv.as_deref(),
                    UiUpdate::ProbesGenerated(probes.clone()),
                );
                for p in &probes {
                    emit_scoped(
                        &ui_tx,
                        scoped_conv.as_deref(),
                        UiUpdate::ProbeStageUpdated {
                            probe_name: p.name.clone(),
                            stage: "EXECUTING".into(),
                        },
                    );
                }
                emit_scoped(
                    &ui_tx,
                    scoped_conv.as_deref(),
                    UiUpdate::PipelinePhase(PipelinePhase::ExecutingWorktrees {
                        total: probes.len(),
                        completed: 0,
                        active_detail: String::new(),
                    }),
                );
                let hub_for_adj = active_hub
                    .clone()
                    .unwrap_or_else(ProbeHub::new);
                let spec = Arc::new(hub_for_adj.adjudicator(config.clone(), Arc::clone(&llm)));
                let judge = build_subjective_judge(&config, &settings, Arc::clone(&llm));
            if (loaded.len() > 1 || resume_probe.is_some())
                && is_git_workspace(&config.workspace_dir)
            {
                let wrapped = loaded.into_iter().map(|(p, s)| (Some(p), s)).collect();
                match run_parallel_worktrees(
                    &config,
                    Arc::clone(&llm),
                    wrapped,
                    judge,
                    spec,
                    &kickoff_note,
                    4,
                    Some(Arc::clone(&approver)),
                    active_hub,
                )
                .await
                {
                    Ok(rs) => {
                        for r in &rs {
                            if let ExecutorOutcome::EscalatedToUser {
                                kind,
                                probe_name,
                                request_id,
                                question,
                                contradiction,
                                cache_key,
                                media_paths,
                                ..
                            } = &r.outcome
                            {
                                ledger
                                    .set_probe_status(&r.probe_name, RequirementStatus::Escalated);
                                emit_scoped(
                                    &ui_tx,
                                    scoped_conv.as_deref(),
                                    UiUpdate::EscalationNeeded(PendingEscalation {
                                        kind: kind.clone(),
                                        probe_name: probe_name.clone(),
                                        request_id: request_id.clone(),
                                        question: question.clone(),
                                        contradiction: contradiction.clone(),
                                        cache_key: cache_key.clone(),
                                        media_paths: media_paths.clone(),
                                    }),
                                );
                            } else {
                                let st = if r.merged && r.merge_conflict.is_none() {
                                    RequirementStatus::Pass
                                } else {
                                    RequirementStatus::Fail
                                };
                                ledger.set_probe_status(&r.probe_name, st);
                            }
                        }
                        let _ = ledger.save(config.ledger_path());
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::LedgerUpdated(ledger),
                        );
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ExecFinished(format!(
                                "Background worktrees done: {} probe(s)",
                                rs.len()
                            )),
                        );
                        let all_passed = !rs.is_empty()
                            && rs.iter().all(|r| r.merged && r.merge_conflict.is_none());
                        spawn_post_task_evolution_if_needed(
                            config.clone(),
                            Arc::clone(&llm),
                            ui_tx.clone(),
                            scoped_conv.clone(),
                            all_passed,
                            format!("Parallel worktrees completed ({} probe(s))", rs.len()),
                            0,
                        );
                    }
                    Err(e) => {
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ProviderError(role_error(
                                &settings,
                                ModelRole::Executor,
                                format!("Worktree exec error: {e}"),
                                None,
                            )),
                        );
                    }
                }
            } else {
                let ro: Vec<_> = loaded.iter().map(|(p, _)| p.clone()).collect();
                let mut exec =
                    ExecutorLoop::new(&config, llm.as_ref(), probes, judge, spec.as_ref())
                        .with_approver(Arc::clone(&approver))
                        .with_web_research(Arc::clone(&llm))
                        .with_readonly_probe_paths(ro);
                if let Some(hub) = active_hub.or_else(|| {
                    (resume_probe.is_none() && config.max_hardening_rounds > 0)
                        .then(|| ProbeHub::spawn_all(config.clone(), Arc::clone(&llm), &loaded))
                }) {
                    exec = exec.with_probe_hub(hub);
                }
                let ledger_path = config.ledger_path();
                let mut appeal_count = 0usize;
                let mut forward = |ev: ExecutorEvent| {
                    match &ev {
                        ExecutorEvent::ProbeFinished {
                            probe_name, passed, ..
                        } => {
                            ledger.set_probe_status(
                                probe_name,
                                if *passed {
                                    RequirementStatus::Pass
                                } else {
                                    RequirementStatus::Fail
                                },
                            );
                            let _ = ledger.save(&ledger_path);
                            emit_scoped(
                                &ui_tx,
                                scoped_conv.as_deref(),
                                UiUpdate::LedgerUpdated(ledger.clone()),
                            );
                        }
                        ExecutorEvent::CircuitTripped { probe_name, .. } => {
                            appeal_count += 1;
                            ledger.set_probe_status(probe_name, RequirementStatus::Appeal);
                            let _ = ledger.save(&ledger_path);
                            emit_scoped(
                                &ui_tx,
                                scoped_conv.as_deref(),
                                UiUpdate::LedgerUpdated(ledger.clone()),
                            );
                        }
                        _ => {}
                    }
                    emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::ExecEvent(ev));
                };
                match exec.run(&kickoff_note, &mut forward).await {
                    Ok(ExecutorOutcome::Done { summary, turns, .. }) => {
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ExecFinished(format!(
                                "Completed in {turns} turns: {summary}"
                            )),
                        );
                        spawn_post_task_evolution_if_needed(
                            config.clone(),
                            Arc::clone(&llm),
                            ui_tx.clone(),
                            scoped_conv.clone(),
                            true,
                            summary,
                            appeal_count,
                        );
                    }
                    Ok(ExecutorOutcome::EscalatedToUser {
                        kind,
                        probe_name,
                        request_id,
                        question,
                        contradiction,
                        cache_key,
                        media_paths,
                        ..
                    }) => {
                        ledger.set_probe_status(&probe_name, RequirementStatus::Escalated);
                        let _ = ledger.save(&ledger_path);
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::LedgerUpdated(ledger),
                        );
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::EscalationNeeded(PendingEscalation {
                                kind,
                                probe_name,
                                request_id,
                                question,
                                contradiction,
                                cache_key,
                                media_paths,
                            }),
                        );
                    }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => {
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ExecFinished(format!(
                                "Background executor paused at max_turns={turns}"
                            )),
                        );
                    }
                    Err(e) => {
                        emit_scoped(
                            &ui_tx,
                            scoped_conv.as_deref(),
                            UiUpdate::ProviderError(role_error(
                                &settings,
                                ModelRole::Executor,
                                format!("Executor error: {e}"),
                                None,
                            )),
                        );
                    }
                }
            }
            };
            tokio::select! {
                biased;
                _ = cancel.notified() => {
                    emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::PipelinePhase(PipelinePhase::Idle));
                    emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::ExecFinished("Stopped by user".into()));
                }
                _ = work_fut => {}
            }
        }
    });
}

fn spawn_post_task_evolution_if_needed(
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
    scoped_conv: Option<String>,
    probes_passed: bool,
    summary: String,
    appeal_count: usize,
) {
    tokio::spawn(async move {
        let cfg_scan = config.clone();
        let summary_scan = summary.clone();
        let Ok(trigger) = tokio::task::spawn_blocking(move || {
            crate::ext_maintainer::PostTaskEvolutionTrigger::from_conversation(
                &cfg_scan,
                probes_passed,
                summary_scan,
                appeal_count,
            )
        })
        .await
        else {
            return;
        };
        if !crate::ext_maintainer::should_run_post_task_evolution(&config, &trigger) {
            return;
        }
        if let Ok(Some(milestone)) =
            crate::ext_maintainer::run_post_task_evolution(&config, llm, trigger).await
        {
            emit_scoped(&ui_tx, scoped_conv.as_deref(), UiUpdate::PhaseMilestone(milestone));
        }
    });
}
