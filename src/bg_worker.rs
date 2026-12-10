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
use crate::worktree::{is_git_workspace, run_probes_in_parallel_worktrees_with_approver};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

pub type SharedRag = Arc<Mutex<Option<(RagStore, Qwen3Embedder)>>>;

pub struct BgTurnMsg {
    pub config: MochiConfig,
    pub goal: String,
    pub turn_summary: String,
}

/// Opens or reuses the global USearch+FTS5 RAG store & Qwen3 embedder for real-time TUI updates.
pub fn init_shared_rag(cfg: &MochiConfig, settings: &UserSettings) -> SharedRag {
    let dim = DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32));
    let pair = Qwen3Embedder::try_new(default_model_cache_dir(), dim)
        .ok()
        .and_then(|emb| RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim()).ok().map(|s| (s, emb)));
    Arc::new(Mutex::new(pair))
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
/// Receives summarized Orchestrator-User turns sequentially without blocking Orchestrator chat.
pub fn spawn_continuous_specifier_worker(
    mut rx: mpsc::UnboundedReceiver<BgTurnMsg>,
    llm: Arc<dyn LlmClient>,
    settings: UserSettings,
    approver: Arc<dyn PermissionApprover>,
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
) {
    tokio::spawn(async move {
        let mut active_conv: Option<String> = None;
        let mut session: Option<SpecifierSession> = None;
        while let Some(msg) = rx.recv().await {
            let conv_key = msg.config.conversation_id.clone().unwrap_or_else(|| msg.config.conversation_dir.display().to_string());
            if active_conv.as_deref() != Some(conv_key.as_str()) || session.is_none() {
                match SpecifierSession::new(msg.config.clone(), Arc::clone(&llm)) {
                    Ok(s) => { session = Some(s.with_approver(Arc::clone(&approver))); active_conv = Some(conv_key); }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Specifier init: {e}"))); continue; }
                }
            }
            let Some(sess) = session.as_mut() else { continue; };
            let loaded = match sess.ingest_orchestrator_turn(&msg.turn_summary, 6, &mut |ev| {
                if let SpecifierEvent::Finished { summary, probes_found } = ev {
                    let _ = ui_tx.send(UiUpdate::ExecEvent(ExecutorEvent::AppealResolved {
                        summary: format!("Specifier updated ({probes_found} probes): {summary}"),
                    }));
                }
            }).await {
                Ok((_, probes)) => probes,
                Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Specifier error: {e}"))); continue; }
            };
            let mut ledger = LivingLedger::load(msg.config.ledger_path()).unwrap_or_default();
            if ledger.project_goal.is_empty() && !msg.goal.is_empty() {
                ledger.project_goal = msg.goal.clone();
                let _ = ledger.save(msg.config.ledger_path());
            }
            let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger.clone()));
            if loaded.is_empty() { continue; }
            let probes: Vec<_> = loaded.iter().map(|(_, s)| s.clone()).collect();
            let _ = ui_tx.send(UiUpdate::ProbesGenerated(probes.clone()));
            let Ok(spec) = Specifier::new(&msg.config.specifier_model, Arc::clone(&llm)) else { continue; };
            spec.set_probes(probes.clone()).await;
            let judge = build_subjective_judge(&msg.config, &settings);

            if loaded.len() > 1 && is_git_workspace(&msg.config.workspace_dir) {
                let wrapped = loaded.into_iter().map(|(p, s)| (Some(p), s)).collect();
                match run_probes_in_parallel_worktrees_with_approver(&msg.config, Arc::clone(&llm), wrapped, judge, Arc::new(spec), &msg.goal, 4, Some(Arc::clone(&approver))).await {
                    Ok(rs) => {
                        for r in &rs {
                            let st = if r.merged && r.merge_conflict.is_none() { RequirementStatus::Pass } else { RequirementStatus::Fail };
                            ledger.set_probe_status(&r.probe_name, st);
                        }
                        let _ = ledger.save(msg.config.ledger_path());
                        let _ = ui_tx.send(UiUpdate::LedgerUpdated(ledger));
                        let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Background worktrees done: {} probe(s)", rs.len())));
                    }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Worktree exec error: {e}"))); }
                }
            } else {
                let ro: Vec<_> = loaded.into_iter().map(|(p, _)| p).collect();
                let mut exec = ExecutorLoop::new(&msg.config, llm.as_ref(), probes, judge, &spec).with_approver(Arc::clone(&approver)).with_readonly_probe_paths(ro);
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
                match exec.run(&msg.goal, &mut forward).await {
                    Ok(ExecutorOutcome::Done { summary, turns, .. }) => { let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Completed in {turns} turns: {summary}"))); }
                    Ok(ExecutorOutcome::EscalatedToUser { question, contradiction, .. }) => { let _ = ui_tx.send(UiUpdate::EscalationNeeded(PendingEscalation { kind: "contradiction".into(), question, contradiction })); }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => { let _ = ui_tx.send(UiUpdate::ExecFinished(format!("Background executor paused at max_turns={turns}"))); }
                    Err(e) => { let _ = ui_tx.send(UiUpdate::WorkerError(format!("Executor error: {e}"))); }
                }
            }
        }
    });
}
