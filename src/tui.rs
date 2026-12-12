use crate::archive::spawn_periodic_archive_sweeper;
use crate::banner::{ExitReceipt, print_exit_receipt};
use crate::bench_metrics::{CountingLlmClient, TokenUsageTotals};
use crate::bg_worker::{BgMsg, RagRecord, SharedRag, index_rag_realtime, resolve_user_escalation, spawn_continuous_specifier_worker};
use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, UserSettings};
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::orchestrator::Orchestrator;
use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest};
use crate::session::SessionStore;
use crate::session_cli::handle_tui_chat_action;
use crate::setup::bootstrap_resources;
use crate::setup_wizard::fetch_provider_catalog;
use crate::tui_modals::PendingPermissionView;
use crate::tui_state::{AppState, UiCommand, UiUpdate};
pub use crate::tui_views::render_ui;
use anyhow::Result;
use async_trait::async_trait;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

struct TuiPermissionApprover {
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
    prompt_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>,
    store: Option<SessionStore>, project_id: Option<String>, conversation_id: Option<String>,
}
#[async_trait]
impl PermissionApprover for TuiPermissionApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        let (tx, rx) = oneshot::channel();
        let _ = self.ui_tx.send(UiUpdate::PermissionNeeded(PendingPermissionView {
            paths: req.outside_paths.clone(), command: req.command.clone(), reason: req.reason.clone(),
        }));
        if self.prompt_tx.send(tx).is_err() { return PermissionDecision::Deny; }
        let dec = rx.await.unwrap_or(PermissionDecision::Deny);
        if let Some(store) = &self.store && let Some(pid) = &self.project_id {
            match dec {
                PermissionDecision::AllowForProject => { for p in &req.outside_paths { let _ = store.add_project_allowed_path(pid, p.clone()); } }
                PermissionDecision::AllowForConversation => if let Some(cid) = &self.conversation_id { for p in &req.outside_paths { let _ = store.add_conversation_allowed_path(pid, cid, p.clone()); } },
                _ => {}
            }
        }
        dec
    }
}

pub async fn run_tui(mut config: MochiConfig, settings: UserSettings, config_path: PathBuf) -> Result<()> {
    let session_started = std::time::Instant::now();
    let session_usage = Arc::new(Mutex::new(TokenUsageTotals::default()));
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut state = AppState::from_config(&config, &settings, config_path.clone());
    struct Guard(Terminal<CrosstermBackend<Stdout>>);
    impl Drop for Guard { fn drop(&mut self) { let _ = disable_raw_mode(); let _ = execute!(self.0.backend_mut(), LeaveAlternateScreen); let _ = self.0.show_cursor(); } }
    let mut guard = Guard(Terminal::new(CrosstermBackend::new(stdout))?);

    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    let (perm_tx, mut perm_rx) = mpsc::unbounded_channel::<oneshot::Sender<PermissionDecision>>();
    let mut pending_reply: Option<oneshot::Sender<PermissionDecision>> = None;
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let mut bg_spec_tx: Option<mpsc::UnboundedSender<BgMsg>> = None;
    spawn_periodic_archive_sweeper(UserSettings::data_dir(), config.project_id.clone(), config.conversation_id.clone());
    let (cat_tx, init_prov) = (ui_tx.clone(), settings.provider.clone());
    tokio::spawn(async move { if let Ok(models) = fetch_provider_catalog(&init_prov).await { let _ = cat_tx.send(UiUpdate::SetupCatalogLoaded(models)); } });

    let (tune_tx, mut tune_rx) = mpsc::unbounded_channel();
    let _clone_trainer = spawn_continuous_clone_trainer(UserSettings::data_dir(), config.training_jsonl_path(), config.clone_model.clone(), settings.clone_tune.clone(), tune_tx);

    while !state.should_quit {
        while let Ok(ev) = tune_rx.try_recv() { state.apply_update(UiUpdate::CloneTuneUpdate(ev)); }
        state.clone_metrics.tick_smooth();
        state.wizard.spinner_tick = state.wizard.spinner_tick.wrapping_add(1);
        while let Ok(upd) = ui_rx.try_recv() {
            if let UiUpdate::ConversationLoaded { config: ref new_cfg, .. } = upd { config = (**new_cfg).clone(); }
            state.apply_update(upd);
        }
        if pending_reply.is_none() && let Ok(tx) = perm_rx.try_recv() { pending_reply = Some(tx); }
        guard.0.draw(|f| render_ui(f, &state))?;
        if event::poll(Duration::from_millis(60))? && let Event::Key(key) = event::read()? && key.kind == KeyEventKind::Press
            && let Some(cmd) = state.handle_key(key.code, key.modifiers)
        {
            match cmd {
                UiCommand::ReplyPermission(dec) => { if let Some(tx) = pending_reply.take() { let _ = tx.send(dec); } }
                other => {
                    if bg_spec_tx.is_none()
                        && let Ok(s) = UserSettings::load_from(&config_path)
                        && let Some(chain) = ProviderChainClient::from_settings(&s, None)
                    {
                        let (btx, brx) = mpsc::unbounded_channel();
                        let llm: Arc<dyn LlmClient> = Arc::new(CountingLlmClient::with_shared(Arc::new(chain), Arc::clone(&session_usage)));
                        let app: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
                            ui_tx: ui_tx.clone(), prompt_tx: perm_tx.clone(),
                            store: SessionStore::from_project_data_dir(&config.project_data_dir),
                            project_id: config.project_id.clone(), conversation_id: config.conversation_id.clone(),
                        });
                        spawn_continuous_specifier_worker(brx, llm, s, app, ui_tx.clone());
                        bg_spec_tx = Some(btx);
                    }
                    spawn_ui_command(other, config.clone(), config_path.clone(), ui_tx.clone(), Arc::clone(&shared_rag), bg_spec_tx.clone(), Arc::clone(&session_usage));
                }
            }
        }
    }
    drop(guard);
    let usage = session_usage.lock().map(|u| u.clone()).unwrap_or_default();
    let turns = state.chat_history.iter().filter(|l| l.starts_with("User:")).count();
    print_exit_receipt(&ExitReceipt {
        project_name: &config.project_name, conv_title: &config.conversation_title,
        conv_id: config.conversation_id.as_deref(), elapsed: session_started.elapsed(),
        turns, usage: &usage,
    });
    Ok(())
}

fn spawn_ui_command(
    cmd: UiCommand, config: MochiConfig, config_path: PathBuf,
    tx: mpsc::UnboundedSender<UiUpdate>, shared_rag: SharedRag, bg_spec_tx: Option<mpsc::UnboundedSender<BgMsg>>,
    session_usage: Arc<Mutex<TokenUsageTotals>>,
) {
    tokio::spawn(async move {
        let settings = UserSettings::load_from(&config_path).unwrap_or_default();
        if let UiCommand::RunSetupBootstrap = cmd {
            let (data_dir, tx_c) = (UserSettings::data_dir(), tx.clone());
            match tokio::task::spawn_blocking(move || bootstrap_resources(&config_path, &data_dir, &settings, false, &mut |m| { let _ = tx_c.send(UiUpdate::SetupProgress(m.into())); })).await {
                Ok(Ok(r)) => { let _ = tx.send(UiUpdate::SetupFinished(r)); }
                Ok(Err(e)) => { let _ = tx.send(UiUpdate::SetupProgress(format!("Bootstrap failed: {e}"))); }
                Err(e) => { let _ = tx.send(UiUpdate::SetupProgress(format!("Bootstrap panicked: {e}"))); }
            }
            return;
        }
        if let UiCommand::ManageChat(act) = cmd {
            match handle_tui_chat_action(act, &config, &settings) {
                Ok(upd) => { let _ = tx.send(upd); }
                Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
            }
            return;
        }
        let Some(chain) = ProviderChainClient::from_settings(&settings, None) else {
            let _ = tx.send(UiUpdate::WorkerError("No enabled provider API key set. Press / and pick Setup Wizard.".into())); return;
        };
        let config = config.with_settings(&settings);
        let llm: Arc<dyn LlmClient> = Arc::new(CountingLlmClient::with_shared(Arc::new(chain), session_usage));
        let clone_opt: Option<Arc<dyn CloneBackend>> = Some(Arc::new(OptiqCloneClient::new(config.clone_url.clone(), config.clone_model.clone(), config.clone_adapter.clone())));
        let conv_id = config.conversation_id.clone().unwrap_or_else(|| "tui".into());
        match cmd {
            UiCommand::SendUserMessage { text } => {
                // Form 2 (new user request / addition, including Turn #0): send directly to SpecifierOrchestrator,
                // tell Orchestrator to only acknowledge, then let Orchestrator proactively ask follow-up questions.
                let mut orch = Orchestrator::new(config.clone(), llm, clone_opt);
                let is_first = orch.history().is_empty();
                if let Some(btx) = bg_spec_tx {
                    let msg = if is_first { format!("User Request (Turn #0):\n{text}") } else { format!("User Request Addition:\n{text}") };
                    let _ = tx.send(UiUpdate::TurnForwarded(msg.clone()));
                    let _ = btx.send(BgMsg::SpecifierTurn { config: config.clone(), turn_summary: msg });
                }
                match orch.acknowledge_user_request(&text).await {
                    Ok(ack) => { let _ = tx.send(UiUpdate::ChatLine(format!("Orchestrator: {ack}"))); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); return; }
                }
                match orch.draft_next_question().await {
                    Ok(q) => { let _ = tx.send(UiUpdate::QuestionReady(q)); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::AnswerPendingQuestion { question, answer } => {
                let mut orch = Orchestrator::new(config.clone(), llm, clone_opt);
                match orch.ingest_user_answer(&question, &answer, None, Some(&config.training_jsonl_path()), &config.project_name, &conv_id).await {
                    Ok(ts) => {
                        let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(&shared_rag));
                        let rec = RagRecord { project: config.project_name.clone(), chat_id: conv_id.clone(), prompt: ts.question.clone(), verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(), source: "orchestrator_qa".into(), media_paths: ts.media_paths.clone() };
                        tokio::task::spawn_blocking(move || { index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec); });
                        let _ = tx.send(UiUpdate::TurnForwarded(ts.message_for_specifier.clone()));
                        if let Some(btx) = bg_spec_tx { let _ = btx.send(BgMsg::SpecifierTurn { config: config.clone(), turn_summary: ts.message_for_specifier }); }
                        match orch.draft_next_question().await {
                            Ok(next_q) => { let _ = tx.send(UiUpdate::QuestionReady(next_q)); }
                            Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                        }
                    }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::ResolveEscalation { escalation, resolution, reasoning } => {
                let msg = resolve_user_escalation(&config, &settings, llm.as_ref(), &shared_rag, &conv_id, &escalation, &resolution, &reasoning, bg_spec_tx.as_ref()).await;
                let _ = tx.send(UiUpdate::ChatLine(msg));
            }
            UiCommand::ManageChat(_) | UiCommand::ReplyPermission(_) | UiCommand::RunSetupBootstrap => {}
        }
    });
}
