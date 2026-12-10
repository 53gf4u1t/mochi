use crate::bg_worker::{BgTurnMsg, RagRecord, SharedRag, index_rag_realtime, spawn_continuous_specifier_worker};
use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::clone_data::{record_contradiction_resolution, record_escalation_verdict};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, UserSettings};
use crate::ledger::RequirementStatus;
use crate::llm::{LlmClient, OpenRouterClient};
use crate::orchestrator::Orchestrator;
use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest};
use crate::session::SessionStore;
use crate::session_cli::handle_tui_chat_action;
use crate::setup::bootstrap_resources;
use crate::tui_modals::{render_permission_modal, render_persona_editor, render_setup_wizard, render_tune_modal};
use crate::tui_state::{AppState, PaneFocus, PendingPermissionView, UiCommand, UiUpdate};
use anyhow::Result;
use async_trait::async_trait;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

pub fn render_ui(frame: &mut Frame<'_>, state: &AppState) {
    let root = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Min(6), Constraint::Length(1), Constraint::Length(1)]).split(frame.area());
    let top = Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)]).split(root[0]);
    render_chat_pane(frame, top[0], state);
    render_ledger_pane(frame, top[1], state);
    render_executor_pane(frame, root[1], state);

    let tune_color = match state.clone_metrics.state.as_str() {
        "training" => Color::Green, "saved" | "idle" => Color::Cyan, "paused" => Color::Yellow, "error" => Color::Red, _ => Color::DarkGray,
    };
    frame.render_widget(Paragraph::new(Line::from(Span::styled(format!(" {}", state.clone_metrics.format_strip()), Style::default().fg(tune_color)))), root[2]);

    let busy_tag = if state.busy { " [WORKING]" } else { "" };
    frame.render_widget(Paragraph::new(Line::from(vec![
        Span::styled(format!(" {}{} ", state.meter_line, busy_tag), Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" | Tab: focus | Ctrl+N: note | F2: setup | F3: persona | F4: tune | Esc: quit"),
    ])), root[3]);
    if let Some(perm) = &state.pending_permission { render_permission_modal(frame, perm); }
    else if state.wizard.active { render_setup_wizard(frame, &state.wizard); }
    else if state.persona_editor.active { render_persona_editor(frame, &state.persona_editor); }
    else if state.tune_modal.active { render_tune_modal(frame, &state.tune_modal); }
}

fn pane_border(focused: bool) -> Style { if focused { Style::default().fg(Color::Yellow) } else { Style::default().fg(Color::DarkGray) } }

fn render_chat_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let chunks = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(3), Constraint::Length(3), Constraint::Length(3)]).split(area);
    let items: Vec<ListItem<'_>> = state.chat_history.iter().map(|m| ListItem::new(Line::from(m.as_str()))).collect();
    let title = format!(" 1. Orchestrator [{} | {}] ", state.project_label, state.conv_label);
    frame.render_widget(List::new(items).block(Block::default().title(title).borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat))), chunks[0]);
    frame.render_widget(Paragraph::new(state.input.as_str()).wrap(Wrap { trim: false }).block(Block::default().title(" Answer / Chat (/chats /new /switch /attach /allow) ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat && !state.editing_note))), chunks[1]);
    frame.render_widget(Paragraph::new(state.note_input.as_str()).wrap(Wrap { trim: false }).block(Block::default().title(" Reasoning Note (Ctrl+N: WHY this choice? feeds <think>) ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat && state.editing_note))), chunks[2]);
}

fn render_ledger_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let mut items = Vec::new();
    for req in &state.ledger.requirements {
        let c = match req.status { RequirementStatus::Pass => Color::Green, RequirementStatus::Fail => Color::Red, RequirementStatus::Appeal => Color::Yellow, RequirementStatus::Escalated => Color::Magenta, RequirementStatus::Pending => Color::Gray };
        items.push(ListItem::new(Line::from(vec![Span::styled(format!("[{}] ({}/10) ", req.status.badge(), req.stake), Style::default().fg(c).add_modifier(Modifier::BOLD)), Span::raw(format!("{}: {}", req.id, req.summary))])));
    }
    for (probe, badge) in &state.probe_badges {
        let c = match badge.as_str() { "PASS" => Color::Green, "FAIL" => Color::Red, "APPEAL" => Color::Yellow, _ => Color::Gray };
        items.push(ListItem::new(Line::from(vec![Span::styled(format!("[{badge}] "), Style::default().fg(c).add_modifier(Modifier::BOLD)), Span::raw(format!("Probe: {probe}"))])));
    }
    if items.is_empty() { items.push(ListItem::new(Line::from("No requirements recorded yet."))); }
    frame.render_widget(List::new(items).block(Block::default().title(" 2. Living Spec Ledger & Probe Status ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Ledger))), area);
}

fn render_executor_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let items: Vec<ListItem<'_>> = state.executor_feed.iter().map(|l| ListItem::new(Line::from(l.as_str()))).collect();
    frame.render_widget(List::new(items).block(Block::default().title(" 3. Background Specifier & Executor Feed ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Executor))), area);
}

struct TerminalGuard { terminal: Terminal<CrosstermBackend<Stdout>> }
impl TerminalGuard {
    fn init() -> Result<Self> { enable_raw_mode()?; let mut stdout = io::stdout(); execute!(stdout, EnterAlternateScreen)?; Ok(Self { terminal: Terminal::new(CrosstermBackend::new(stdout))? }) }
}
impl Drop for TerminalGuard { fn drop(&mut self) { let _ = disable_raw_mode(); let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen); let _ = self.terminal.show_cursor(); } }

struct TuiPermissionApprover {
    ui_tx: mpsc::UnboundedSender<UiUpdate>,
    prompt_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>,
    store: Option<SessionStore>,
    project_id: Option<String>,
    conversation_id: Option<String>,
}

#[async_trait]
impl PermissionApprover for TuiPermissionApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        let (tx, rx) = oneshot::channel();
        if self.prompt_tx.send(tx).is_err() { return PermissionDecision::Deny; }
        let _ = self.ui_tx.send(UiUpdate::PermissionNeeded(PendingPermissionView { paths: req.outside_paths.clone(), command: req.command.clone(), reason: req.reason.clone() }));
        let dec = rx.await.unwrap_or(PermissionDecision::Deny);
        if let Some(store) = &self.store && let Some(pid) = &self.project_id {
            match dec {
                PermissionDecision::AllowForProject => for p in &req.outside_paths { let _ = store.add_project_allowed_path(pid, p.clone()); },
                PermissionDecision::AllowForConversation => if let Some(cid) = &self.conversation_id { for p in &req.outside_paths { let _ = store.add_conversation_allowed_path(pid, cid, p.clone()); } },
                _ => {}
            }
        }
        dec
    }
}

pub async fn run_tui(mut config: MochiConfig, _settings: UserSettings, config_path: PathBuf) -> Result<()> {
    let latest = UserSettings::load_from(&config_path).unwrap_or_default();
    let mut guard = TerminalGuard::init()?;
    let mut state = AppState::from_config(&config, &latest, config_path.clone());
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    let (perm_tx, mut perm_rx) = mpsc::unbounded_channel::<oneshot::Sender<PermissionDecision>>();
    let mut pending_reply: Option<oneshot::Sender<PermissionDecision>> = None;
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let mut bg_spec_tx: Option<mpsc::UnboundedSender<BgTurnMsg>> = None;
    let (tune_tx, mut tune_rx) = mpsc::unbounded_channel();
    let _tune_stop = spawn_continuous_clone_trainer(
        UserSettings::data_dir(), config.training_jsonl_path(), config.clone_model.clone(), latest.clone_tune.clone(), tune_tx,
    );

    while !state.should_quit {
        while let Ok(ev) = tune_rx.try_recv() { state.apply_update(UiUpdate::CloneTuneUpdate(ev)); }
        state.clone_metrics.tick_smooth();
        while let Ok(upd) = ui_rx.try_recv() {
            if let UiUpdate::ConversationLoaded { config: ref new_cfg, .. } = upd { config = (**new_cfg).clone(); }
            state.apply_update(upd);
        }
        if pending_reply.is_none() && let Ok(tx) = perm_rx.try_recv() { pending_reply = Some(tx); }
        guard.terminal.draw(|f| render_ui(f, &state))?;
        if event::poll(Duration::from_millis(60))? && let Event::Key(key) = event::read()? && key.kind == KeyEventKind::Press
            && let Some(cmd) = state.handle_key(key.code, key.modifiers)
        {
            match cmd {
                UiCommand::ReplyPermission(dec) => { if let Some(tx) = pending_reply.take() { let _ = tx.send(dec); } }
                other => {
                    if bg_spec_tx.is_none()
                        && let Ok(s) = UserSettings::load_from(&config_path)
                        && let Some(key) = s.resolve_api_key()
                    {
                        let (btx, brx) = mpsc::unbounded_channel();
                        let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(key));
                        let app: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
                            ui_tx: ui_tx.clone(), prompt_tx: perm_tx.clone(),
                            store: SessionStore::from_project_data_dir(&config.project_data_dir),
                            project_id: config.project_id.clone(), conversation_id: config.conversation_id.clone(),
                        });
                        spawn_continuous_specifier_worker(brx, llm, s, app, ui_tx.clone());
                        bg_spec_tx = Some(btx);
                    }
                    spawn_ui_command(other, config.clone(), config_path.clone(), ui_tx.clone(), Arc::clone(&shared_rag), bg_spec_tx.clone());
                }
            }
        }
    }
    Ok(())
}

fn spawn_ui_command(
    cmd: UiCommand, config: MochiConfig, config_path: PathBuf,
    tx: mpsc::UnboundedSender<UiUpdate>, shared_rag: SharedRag, bg_spec_tx: Option<mpsc::UnboundedSender<BgTurnMsg>>,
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
        let Some(api_key) = settings.resolve_api_key() else {
            let _ = tx.send(UiUpdate::WorkerError("No OpenRouter API key set. Press F2 or type /setup.".into())); return;
        };
        let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));
        let clone_opt: Option<Arc<dyn CloneBackend>> = Some(Arc::new(OptiqCloneClient::new(config.clone_url.clone(), config.clone_model.clone(), config.clone_adapter.clone())));
        let conv_id = config.conversation_id.clone().unwrap_or_else(|| "tui".into());
        match cmd {
            UiCommand::SendUserMessage { text } => {
                if let Some(btx) = bg_spec_tx {
                    let turn0 = format!("User Request (Turn #0):\n{text}");
                    let _ = tx.send(UiUpdate::TurnForwarded(turn0.clone()));
                    let _ = btx.send(BgTurnMsg { config: config.clone(), turn_summary: turn0 });
                }
                let mut orch = Orchestrator::new(config, llm, clone_opt);
                match orch.draft_personalized_question(&text).await {
                    Ok(q) => { let _ = tx.send(UiUpdate::QuestionReady(q)); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::AnswerPendingQuestion { question, answer } => {
                let mut orch = Orchestrator::new(config.clone(), llm, clone_opt);
                match orch.ingest_user_answer(&question, &answer, None, Some(&config.training_jsonl_path()), &config.project_name, &conv_id).await {
                    Ok(ts) => {
                        let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(&shared_rag));
                        let rec = RagRecord { project: config.project_name.clone(), chat_id: conv_id.clone(), prompt: ts.question.clone(), verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(), source: "orchestrator_qa".into() };
                        tokio::task::spawn_blocking(move || { index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec); });
                        let _ = tx.send(UiUpdate::TurnForwarded(ts.message_for_specifier.clone()));
                        if let Some(btx) = bg_spec_tx { let _ = btx.send(BgTurnMsg { config: config.clone(), turn_summary: ts.message_for_specifier }); }
                        match orch.draft_next_question().await {
                            Ok(next_q) => { let _ = tx.send(UiUpdate::QuestionReady(next_q)); }
                            Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                        }
                    }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::ResolveEscalation { escalation, resolution, reasoning } => {
                let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(&shared_rag));
                let (source, verdict, spec_msg) = if escalation.kind == "judge" {
                    let up = resolution.trim().to_uppercase();
                    let passed = !up.contains("FAIL") && !up.contains("NO") && !up.contains("REJECT") && (up.contains("PASS") || up.contains("YES") || up.contains("APPROVE") || up.contains("OK"));
                    let v = if passed { "PASS" } else { "FAIL" }.to_string();
                    let _ = record_escalation_verdict(None, &config.training_jsonl_path(), &config.project_name, &conv_id, &escalation.contradiction, passed, &reasoning);
                    ("judge_verdict", v.clone(), format!("User Judge Verdict for Probe '{}/{}': {v}\nRubric: {}\n<think>\n{reasoning}\n</think>", escalation.probe_name, escalation.request_id, escalation.contradiction))
                } else {
                    let _ = record_contradiction_resolution(None, &config.training_jsonl_path(), &config.project_name, &conv_id, &escalation.question, &escalation.contradiction, &resolution, &reasoning);
                    ("contradiction_resolution", resolution.clone(), format!("User Escalation Resolution for Probe '{}/{}':\nQuestion: {}\nContradiction: {}\nResolution: {resolution}\n<think>\n{reasoning}\n</think>", escalation.probe_name, escalation.request_id, escalation.question, escalation.contradiction))
                };
                let rec = RagRecord { project: config.project_name.clone(), chat_id: conv_id.clone(), prompt: format!("{}\n{}", escalation.question, escalation.contradiction), verdict, reasoning, source: source.into() };
                let _ = tokio::task::spawn_blocking(move || { index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec); }).await;
                if let Some(btx) = bg_spec_tx { let _ = btx.send(BgTurnMsg { config: config.clone(), turn_summary: spec_msg }); }
                let _ = tx.send(UiUpdate::ChatLine(format!("Recorded {source}, indexed into RAG, and forwarded resolution to Specifier.")));
            }
            UiCommand::ManageChat(_) | UiCommand::ReplyPermission(_) | UiCommand::RunSetupBootstrap => {}
        }
    });
}
