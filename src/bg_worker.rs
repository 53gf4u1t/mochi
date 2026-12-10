use crate::clone::{CloneJudge, OptiqCloneClient};
use crate::config::{MochiConfig, UserSettings, load_persona};
use crate::embedder::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, default_model_cache_dir};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::{LivingLedger, RequirementStatus};
use crate::llm::LlmClient;
use crate::probe::SubjectiveEvaluator;
use crate::rag::RagStore;
use crate::sandbox::PermissionApprover;
use crate::specifier::{Specifier, SpecifierEvent, SpecifierSession};
use crate::tui_state::{PendingEscalation, UiUpdate};
use crate::worktree::{is_git_workspace, run_probes_in_parallel_worktrees};
use std::sync::{Arc, Mutex};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

pub type SharedRag = Arc<Mutex<Option<(RagStore, Qwen3Embedder)>>>;

pub struct BgTurnMsg {
    pub config: MochiConfig,
    pub turn_summary: String,
}

pub struct RagRecord {
    pub project: String,
    pub chat_id: String,
    pub prompt: String,
    pub verdict: String,
    pub reasoning: String,
    pub source: String,
}

/// Real-time RAG indexing helper (runs inside spawn_blocking so TUI never stutters).
pub fn index_rag_realtime(rag: &SharedRag, cfg: &MochiConfig, settings: &UserSettings, rec: &RagRecord) -> bool {
    let Ok(mut guard) = rag.lock() else { return false; };
    if guard.is_none() {
        let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
        if let Ok(emb) = Qwen3Embedder::try_new(default_model_cache_dir(), dim)
            && let Ok(store) = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim())
        {
            *guard = Some((store, emb));
        }
    }
    if let Some((store, emb)) = guard.as_mut() {
        return store.add_message(emb, &rec.project, &rec.chat_id, &rec.prompt, &rec.verdict, &rec.reasoning, &rec.source).is_ok();
    }
    false
}

fn build_subjective_judge(cfg: &MochiConfig, settings: &UserSettings) -> Option<Arc<dyn SubjectiveEvaluator>> {
    let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
    let emb = Qwen3Embedder::try_new(default_model_cache_dir(), dim).ok()?;
    let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim()).ok()?;
    let client = OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone());
    Some(Arc::new(CloneJudge::new(store, emb, client, load_persona(&cfg.persona_path), cfg.confidence_threshold)))
}

/// Persistent continuous background System->Specifier->Executor worker for TUI.
/// Receives summarized Orchestrator-User turns and User Escalation Resolutions without blocking chat.
pub fn spawn_continuous_specifier_worker(
    mut rx: mpsc::UnboundedReceiver<BgTurnMsg>,
    llm: Arc<dyn LlmClient>,
    settings: UserSettings,
    approver: Arc<dyn PermissionApprover>,
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
) {
    tokio::spawn(async move {
        let mut active_conv: Option<String> = None;
        let mut session: Option<Arc<AsyncMutex<SpecifierSession>>> = None;
        while let Some(msg) = rx.recv().await {
            let conv_key = msg.config.conversation_id.clone().unwrap_or_else(|| msg.config.conversation_dir.display().to_string());
            if active_conv.as_deref() != Some(conv_key.as_str()) || session.is_none() {
                match SpecifierSession::new(msg.config.clone(), Arc::clone(&llm)) {
                    Ok(s) => { session = Some(Arc::new(AsyncMutex::new(s.with_approver(Arc::clone(&approver))))); active_conv = Some(conv_key); }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Specifier init: {e}"))); continue; }
                }
            }
            let Some(sess_arc) = session.as_ref() else { continue; };
            let loaded = {
                let mut sess = sess_arc.lock().await;
                match sess.ingest_orchestrator_turn(&msg.turn_summary, &mut |ev| match ev {
                    SpecifierEvent::ValidationFailed { errors } => {
                        let _ = ui_tx.send(UiUpdate::ExecEvent(ExecutorEvent::AppealResolved {
                            summary: format!("Specifier fixing {} Probe metadata error(s): {}", errors.len(), errors.first().map(String::as_str).unwrap_or("")),
                        }));
                    }
                    SpecifierEvent::Finished { summary, probes_found } => {
                        let _ = ui_tx.send(UiUpdate::ExecEvent(ExecutorEvent::AppealResolved {
                            summary: format!("Specifier updated ({probes_found} probes): {summary}"),
                        }));
                    }
                    _ => {}
                }).await {
                    Ok((_, probes)) => probes,
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Specifier error: {e}"))); continue; }
                }
            };
            let mut ledger = LivingLedger::load(msg.config.ledger_path()).unwrap_or_default();
            let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger.clone()));
            if loaded.is_empty() { continue; }
            let probes: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
            let _ = ui_tx.send(UiUpdate::ProbesGenerated(probes.clone()));
            let spec = Arc::new(Specifier::from_session(Arc::clone(sess_arc)));
            let judge = build_subjective_judge(&msg.config, &settings);

            if loaded.len() > 1 && is_git_workspace(&msg.config.workspace_dir) {
                let wrapped = loaded.into_iter().map(|(p, s)| (Some(p), s)).collect();
                match run_probes_in_parallel_worktrees(&msg.config, Arc::clone(&llm), wrapped, judge, spec, "", 4, Some(Arc::clone(&approver))).await {
                    Ok(rs) => {
                        for r in &rs {
                            if let ExecutorOutcome::EscalatedToUser { kind, probe_name, request_id, question, contradiction, .. } = &r.outcome {
                                ledger.set_probe_status(&r.probe_name, RequirementStatus::Escalated);
                                let _ = ui_tx.send(UiUpdate::EscalationNeeded(PendingEscalation {
                                    kind: kind.clone(), probe_name: probe_name.clone(), request_id: request_id.clone(),
                                    question: question.clone(), contradiction: contradiction.clone(),
                                }));
                            } else {
                                let st = if r.merged && r.merge_conflict.is_none() { RequirementStatus::Pass } else { RequirementStatus::Fail };
                                ledger.set_probe_status(&r.probe_name, st);
                            }
                        }
                        let _ = ledger.save(msg.config.ledger_path());
                        let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger));
                        let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Background worktrees done: {} probe(s)", rs.len())));
                    }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Worktree exec error: {e}"))); }
                }
            } else {
                let ro: Vec<_> = loaded.into_iter().map(|(p, _)| p).collect();
                let mut exec = ExecutorLoop::new(&msg.config, llm.as_ref(), probes, judge, spec.as_ref()).with_approver(Arc::clone(&approver)).with_readonly_probe_paths(ro);
                let ledger_path = msg.config.ledger_path();
                let mut forward = |ev: ExecutorEvent| {
                    match &ev {
                        ExecutorEvent::ProbeFinished { probe_name, passed, .. } => {
                            ledger.set_probe_status(probe_name, if *passed { RequirementStatus::Pass } else { RequirementStatus::Fail });
                            let _ = ledger.save(&ledger_path);
                            let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger.clone()));
                        }
                        ExecutorEvent::CircuitTripped { probe_name, .. } => {
                            ledger.set_probe_status(probe_name, RequirementStatus::Appeal);
                            let _ = ledger.save(&ledger_path);
                            let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger.clone()));
                        }
                        _ => {}
                    }
                    let _ = ui_tx.send(UiUpdate::ExecEvent(ev));
                };
                match exec.run("", &mut forward).await {
                    Ok(ExecutorOutcome::Done { summary, turns, .. }) => { let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Completed in {turns} turns: {summary}"))); }
                    Ok(ExecutorOutcome::EscalatedToUser { kind, probe_name, request_id, question, contradiction, .. }) => {
                        ledger.set_probe_status(&probe_name, RequirementStatus::Escalated);
                        let _ = ledger.save(&ledger_path);
                        let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger));
                        let _ = ui_tx.send(UiUpdate::EscalationNeeded(PendingEscalation { kind, probe_name, request_id, question, contradiction }));
                    }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => { let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Background executor paused at max_turns={turns}"))); }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Executor error: {e}"))); }
                }
            }
        }
    });
}
