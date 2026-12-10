use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::clone_data::record_contradiction_resolution;
use crate::config::{MochiConfig, UserSettings};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::{LivingLedger, RequirementStatus};
use crate::llm::{LlmClient, OpenRouterClient};
use crate::orchestrator::Orchestrator;
use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest};
use crate::session::SessionStore;
use crate::session_cli::handle_tui_chat_action;
use crate::setup::bootstrap_resources;
use crate::specifier::Specifier;
use crate::tui_modals::{render_permission_modal, render_persona_editor, render_setup_wizard};
use crate::tui_state::{AppState, PaneFocus, PendingEscalation, PendingPermissionView, UiCommand, UiUpdate};
use crate::worktree::{is_git_workspace, run_probes_in_parallel_worktrees_with_approver};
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
use std::fs;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

pub fn render_ui(frame: &mut Frame<'_>, state: &AppState) {
    let root = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Min(7), Constraint::Length(1)]).split(frame.area());
    let top = Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)]).split(root[0]);
    render_chat_pane(frame, top[0], state);
    render_ledger_pane(frame, top[1], state);
    render_executor_pane(frame, root[1], state);

    let busy_tag = if state.busy { " [WORKING]" } else { "" };
    frame.render_widget(Paragraph::new(Line::from(vec![
        Span::styled(format!(" {}{} ", state.meter_line, busy_tag), Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" | Tab: focus | Ctrl+N: note | F2: setup | F3: persona | Esc: quit"),
    ])), root[2]);
    if let Some(perm) = &state.pending_permission { render_permission_modal(frame, perm); }
    else if state.wizard.active { render_setup_wizard(frame, &state.wizard); }
    else if state.persona_editor.active { render_persona_editor(frame, &state.persona_editor); }
}

fn pane_border(focused: bool) -> Style { if focused { Style::default().fg(Color::Yellow) } else { Style::default().fg(Color::DarkGray) } }

fn render_chat_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let chunks = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(3), Constraint::Length(3), Constraint::Length(3)]).split(area);
    let items: Vec<ListItem<'_>> = state.chat_history.iter().map(|m| ListItem::new(Line::from(m.as_str()))).collect();
    let title = format!(" 1. Orchestrator [{} | {}] ", state.project_label, state.conv_label);
    frame.render_widget(List::new(items).block(Block::default().title(title).borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat))), chunks[0]);
    frame.render_widget(Paragraph::new(state.input.as_str()).wrap(Wrap { trim: false }).block(Block::default().title(" Answer / Command (/chats /new /switch /spec /run) ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat && !state.editing_note))), chunks[1]);
    frame.render_widget(Paragraph::new(state.note_input.as_str()).wrap(Wrap { trim: false }).block(Block::default().title(" Optional Note Box (Ctrl+N: thinking/context for Clone) ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat && state.editing_note))), chunks[2]);
}

fn render_ledger_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let mut items = Vec::new();
    if !state.ledger.project_goal.is_empty() { items.push(ListItem::new(Line::from(Span::styled(format!("Goal: {}", state.ledger.project_goal), Style::default().add_modifier(Modifier::BOLD))))); }
    for req in &state.ledger.requirements {
        let c = match req.status { RequirementStatus::Pass => Color::Green, RequirementStatus::Fail => Color::Red, RequirementStatus::Appeal => Color::Yellow, RequirementStatus::Escalated => Color::Magenta, RequirementStatus::Pending => Color::Gray };
        items.push(ListItem::new(Line::from(vec![Span::styled(format!("[{}] ", req.status.badge()), Style::default().fg(c).add_modifier(Modifier::BOLD)), Span::raw(format!("{}: {}", req.id, req.summary))])));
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
    frame.render_widget(List::new(items).block(Block::default().title(" 3. Specifier & Executor Feed ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Executor))), area);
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

    while !state.should_quit {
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
                other => spawn_ui_command(other, config.clone(), config_path.clone(), state.ledger.clone(), ui_tx.clone(), perm_tx.clone()),
            }
        }
    }
    Ok(())
}

fn spawn_ui_command(
    cmd: UiCommand, config: MochiConfig, config_path: PathBuf, ledger: LivingLedger,
    tx: mpsc::UnboundedSender<UiUpdate>, perm_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>,
) {
    tokio::spawn(async move {
        let settings = UserSettings::load_from(&config_path).unwrap_or_default();
        if let UiCommand::RunSetupBootstrap = cmd {
            let data_dir = UserSettings::data_dir();
            let tx_c = tx.clone();
            let res = tokio::task::spawn_blocking(move || {
                bootstrap_resources(&config_path, &data_dir, &settings, false, &mut |msg| {
                    let _ = tx_c.send(UiUpdate::SetupProgress(msg.to_string()));
                })
            }).await;
            match res {
                Ok(Ok(r)) => { let _ = tx.send(UiUpdate::SetupFinished(r)); }
                Ok(Err(e)) => { let _ = tx.send(UiUpdate::SetupProgress(format!("Bootstrap failed: {e}"))); }
                Err(e) => { let _ = tx.send(UiUpdate::SetupProgress(format!("Bootstrap task panicked: {e}"))); }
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
        let approver: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
            ui_tx: tx.clone(), prompt_tx: perm_tx,
            store: SessionStore::from_project_data_dir(&config.project_data_dir),
            project_id: config.project_id.clone(), conversation_id: config.conversation_id.clone(),
        });
        match cmd {
            UiCommand::SendUserMessage { text, goal } => {
                let mut orch = Orchestrator::new(config, llm, clone_opt, goal);
                if orch.ledger.requirements.is_empty() && !ledger.requirements.is_empty() { orch.ledger = ledger; }
                match orch.draft_personalized_question(&text).await {
                    Ok(q) => { let _ = tx.send(UiUpdate::QuestionReady { question: q, ledger: orch.ledger_snapshot() }); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::AnswerPendingQuestion { req_id, question, answer } => {
                let mut orch = Orchestrator::new(config.clone(), llm, clone_opt, ledger.project_goal.clone());
                orch.ledger = ledger;
                match orch.ingest_user_answer(&req_id, &question, &answer, "Confirmed in TUI", true, None, Some(&config.training_jsonl_path()), &config.project_name, &conv_id).await {
                    Ok(ts) => {
                        let _ = tx.send(UiUpdate::LedgerAndTurnSummary { ledger: orch.ledger_snapshot(), specifier_summary: ts.message_for_specifier });
                        match orch.draft_personalized_question(&ts.response).await {
                            Ok(next_q) => { let _ = tx.send(UiUpdate::QuestionReady { question: next_q, ledger: orch.ledger_snapshot() }); }
                            Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                        }
                    }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::ResolveEscalation { escalation, resolution, reasoning } => {
                let _ = record_contradiction_resolution(None, &config.training_jsonl_path(), &config.project_name, &conv_id, &escalation.question, &escalation.contradiction, &resolution, &reasoning);
                let _ = tx.send(UiUpdate::ChatLine(format!("Recorded escalation resolution & causal note into {}", config.training_jsonl_path().display())));
            }
            UiCommand::GenerateProbes(snap) => match Specifier::new(&config.specifier_model, llm) {
                Ok(spec) => match spec.generate_probes(&snap).await {
                    Ok(probes) => {
                        let _ = fs::create_dir_all(config.probes_dir());
                        for p in &probes { let _ = fs::write(config.probes_dir().join(format!("{}.json", p.name)), serde_json::to_string_pretty(p).unwrap_or_default()); }
                        let _ = tx.send(UiUpdate::ProbesGenerated(probes));
                    }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                },
                Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
            },
            UiCommand::RunExecutor { goal, probes } => {
                let Ok(spec) = Specifier::new(&config.specifier_model, Arc::clone(&llm)) else { return; };
                spec.set_probes(probes.clone()).await;
                if probes.len() > 1 && is_git_workspace(&config.workspace_dir) {
                    let wrapped = probes.into_iter().map(|p| (None, p)).collect();
                    match run_probes_in_parallel_worktrees_with_approver(&config, Arc::clone(&llm), wrapped, None, Arc::new(spec), &goal, 4, Some(approver)).await {
                        Ok(rs) => { let _ = tx.send(UiUpdate::ExecFinished(format!("Parallel worktrees finished: {} probe(s)", rs.len()))); }
                        Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                    }
                    return;
                }
                let mut exec = ExecutorLoop::new(&config, llm.as_ref(), probes, None, &spec).with_approver(approver);
                let mut forward = |ev: ExecutorEvent| { let _ = tx.send(UiUpdate::ExecEvent(ev)); };
                match exec.run(&goal, &mut forward).await {
                    Ok(ExecutorOutcome::Done { summary, turns, self_prunes, .. }) => { let _ = tx.send(UiUpdate::ExecFinished(format!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"))); }
                    Ok(ExecutorOutcome::EscalatedToUser { question, contradiction, .. }) => { let _ = tx.send(UiUpdate::EscalationNeeded(PendingEscalation { kind: "contradiction".into(), question, contradiction })); }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => { let _ = tx.send(UiUpdate::ExecFinished(format!("Stopped at max_turns={turns}"))); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::ManageChat(_) | UiCommand::ReplyPermission(_) | UiCommand::RunSetupBootstrap => {}
        }
    });
}
