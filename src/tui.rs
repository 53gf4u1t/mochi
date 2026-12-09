use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::config::{MochiConfig, PERSONA_WRITING_GUIDE, UserSettings};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::{LivingLedger, RequirementStatus};
use crate::llm::{LlmClient, OpenRouterClient};
use crate::orchestrator::Orchestrator;
use crate::specifier::Specifier;
use crate::tui_state::{AppState, PaneFocus, PersonaEditorState, SetupWizardState, UiCommand, UiUpdate};
use anyhow::Result;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::fs;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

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
        Span::raw(" | Tab: focus | F2: setup | F3: persona | Esc: quit"),
    ])), root[2]);
    if state.wizard.active { render_setup_wizard(frame, &state.wizard); } else if state.persona_editor.active { render_persona_editor(frame, &state.persona_editor); }
}

fn render_setup_wizard(frame: &mut Frame<'_>, wizard: &SetupWizardState) {
    let area = centered_rect(72, 48, frame.area());
    frame.render_widget(Clear, area);
    let masked = "*".repeat(wizard.api_key_input.len());
    let text = vec![
        Line::from(Span::styled("Provider: OpenRouter (any model ID supported; configure via `mochi config set`)", Style::default().add_modifier(Modifier::BOLD))),
        Line::from(format!("Orch/Spec: {}", wizard.orchestrator_model)),
        Line::from(format!("Executor:  {}", wizard.executor_model)),
        Line::from(""),
        Line::from(format!("API Key: {masked}_")),
        Line::from(format!("Config:  {}", wizard.config_path.display())),
        Line::from(""),
        Line::from(Span::styled(wizard.status_msg.as_str(), Style::default().fg(Color::Yellow))),
        Line::from("Enter: save (0600) | Esc: skip (offline mode)"),
    ];
    frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: false }).block(
        Block::default().title(" Mochi Setup Wizard ").borders(Borders::ALL).border_style(Style::default().fg(Color::Cyan)),
    ), area);
}

fn render_persona_editor(frame: &mut Frame<'_>, editor: &PersonaEditorState) {
    let area = centered_rect(78, 72, frame.area());
    frame.render_widget(Clear, area);
    let mut lines: Vec<Line<'_>> = PERSONA_WRITING_GUIDE.lines().map(|l| Line::from(Span::styled(l, Style::default().fg(Color::DarkGray)))).collect();
    lines.push(Line::from(format!("File: {}", editor.persona_path.display())));
    lines.push(Line::from("----------------------------------------"));
    lines.extend(editor.text.lines().map(|l| Line::from(l.to_string())));
    if editor.text.ends_with('\n') || editor.text.is_empty() { lines.push(Line::from("_")); }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(editor.status_msg.as_str(), Style::default().fg(Color::Yellow))));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default().title(" Mochi Guided Persona Editor (F3) ").borders(Borders::ALL).border_style(Style::default().fg(Color::Green)),
    ), area);
}

fn centered_rect(px: u16, py: u16, r: Rect) -> Rect {
    let v = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage((100 - py) / 2), Constraint::Percentage(py), Constraint::Percentage((100 - py) / 2)]).split(r);
    Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage((100 - px) / 2), Constraint::Percentage(px), Constraint::Percentage((100 - px) / 2)]).split(v[1])[1]
}

fn pane_border(focused: bool) -> Style {
    if focused { Style::default().fg(Color::Yellow) } else { Style::default().fg(Color::DarkGray) }
}

fn render_chat_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let chunks = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(3), Constraint::Length(3)]).split(area);
    let items: Vec<ListItem<'_>> = state.chat_history.iter().map(|m| ListItem::new(Line::from(m.as_str()))).collect();
    frame.render_widget(List::new(items).block(Block::default().title(" 1. Orchestrator Chat ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat))), chunks[0]);
    frame.render_widget(Paragraph::new(state.input.as_str()).wrap(Wrap { trim: false }).block(
        Block::default().title(" Message (/spec, /run, /persona, /setup) ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Chat)),
    ), chunks[1]);
}

fn render_ledger_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let mut items = Vec::new();
    if !state.ledger.project_goal.is_empty() {
        items.push(ListItem::new(Line::from(Span::styled(format!("Goal: {}", state.ledger.project_goal), Style::default().add_modifier(Modifier::BOLD)))));
    }
    for req in &state.ledger.requirements {
        let color = match req.status {
            RequirementStatus::Pass => Color::Green, RequirementStatus::Fail => Color::Red,
            RequirementStatus::Appeal => Color::Yellow, RequirementStatus::Escalated => Color::Magenta, RequirementStatus::Pending => Color::Gray,
        };
        items.push(ListItem::new(Line::from(vec![
            Span::styled(format!("[{}] ", req.status.badge()), Style::default().fg(color).add_modifier(Modifier::BOLD)),
            Span::raw(format!("{}: {}", req.id, req.summary)),
        ])));
    }
    for (probe, badge) in &state.probe_badges {
        let color = match badge.as_str() { "PASS" => Color::Green, "FAIL" => Color::Red, "APPEAL" => Color::Yellow, _ => Color::Gray };
        items.push(ListItem::new(Line::from(vec![
            Span::styled(format!("[{badge}] "), Style::default().fg(color).add_modifier(Modifier::BOLD)),
            Span::raw(format!("Probe: {probe}")),
        ])));
    }
    if items.is_empty() { items.push(ListItem::new(Line::from("No requirements recorded yet."))); }
    frame.render_widget(List::new(items).block(Block::default().title(" 2. Living Spec Ledger & Probe Status ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Ledger))), area);
}

fn render_executor_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let items: Vec<ListItem<'_>> = state.executor_feed.iter().map(|l| ListItem::new(Line::from(l.as_str()))).collect();
    frame.render_widget(List::new(items).block(Block::default().title(" 3. Executor Feed ").borders(Borders::ALL).border_style(pane_border(state.focus == PaneFocus::Executor))), area);
}

struct TerminalGuard { terminal: Terminal<CrosstermBackend<Stdout>> }
impl TerminalGuard {
    fn init() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        Ok(Self { terminal: Terminal::new(CrosstermBackend::new(stdout))? })
    }
}
impl Drop for TerminalGuard {
    fn drop(&mut self) { let _ = disable_raw_mode(); let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen); let _ = self.terminal.show_cursor(); }
}

pub async fn run_tui(config: MochiConfig, _settings: UserSettings, config_path: PathBuf) -> Result<()> {
    let latest_settings = UserSettings::load_from(&config_path).unwrap_or_default();
    let mut guard = TerminalGuard::init()?;
    let mut state = AppState::from_config(&config, &latest_settings, config_path.clone());
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    while !state.should_quit {
        while let Ok(upd) = ui_rx.try_recv() { state.apply_update(upd); }
        guard.terminal.draw(|f| render_ui(f, &state))?;
        if event::poll(Duration::from_millis(60))? && let Event::Key(key) = event::read()? && key.kind == KeyEventKind::Press
            && let Some(cmd) = state.handle_key(key.code, key.modifiers)
        {
            spawn_ui_command(cmd, config.clone(), config_path.clone(), state.ledger.clone(), ui_tx.clone());
        }
    }
    Ok(())
}

fn spawn_ui_command(cmd: UiCommand, config: MochiConfig, config_path: PathBuf, ledger: LivingLedger, tx: mpsc::UnboundedSender<UiUpdate>) {
    tokio::spawn(async move {
        let settings = UserSettings::load_from(&config_path).unwrap_or_default();
        let Some(api_key) = settings.resolve_api_key() else {
            let _ = tx.send(UiUpdate::WorkerError("No OpenRouter API key set. Press F2 or type /setup.".into()));
            return;
        };
        let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));
        match cmd {
            UiCommand::SendUserMessage { text, goal } => {
                let clone: Arc<dyn CloneBackend> = Arc::new(OptiqCloneClient::new(config.clone_url.clone(), "mlx-community/Qwen2.5-3B-Instruct-4bit", None));
                let mut orch = Orchestrator::new(config, llm, Some(clone), goal);
                orch.ledger = ledger;
                match orch.draft_personalized_question(&text).await {
                    Ok(q) => { let _ = tx.send(UiUpdate::QuestionReady { question: q, ledger: orch.ledger_snapshot() }); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::AnswerPendingQuestion { req_id, question, answer } => {
                let mut orch = Orchestrator::new(config, llm, None, ledger.project_goal.clone());
                orch.ledger = ledger;
                match orch.ingest_user_answer(&req_id, &question, &answer, "Confirmed in TUI", true, None).await {
                    Ok(()) => { let _ = tx.send(UiUpdate::LedgerUpdated(orch.ledger_snapshot())); }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                }
            }
            UiCommand::GenerateProbes(snap) => match Specifier::new(&config.specifier_model, llm) {
                Ok(spec) => match spec.generate_probes(&snap).await {
                    Ok(probes) => {
                        let _ = fs::create_dir_all(config.probes_dir());
                        for p in &probes {
                            let _ = fs::write(config.probes_dir().join(format!("{}.json", p.name)), serde_json::to_string_pretty(p).unwrap_or_default());
                        }
                        let _ = tx.send(UiUpdate::ProbesGenerated(probes));
                    }
                    Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
                },
                Err(e) => { let _ = tx.send(UiUpdate::WorkerError(e.to_string())); }
            },
            UiCommand::RunExecutor { goal, probes } => {
                let Ok(spec) = Specifier::new(&config.specifier_model, Arc::clone(&llm)) else {
                    let _ = tx.send(UiUpdate::WorkerError("Invalid specifier model".into())); return;
                };
                spec.set_probes(probes.clone()).await;
                let mut exec = ExecutorLoop::new(&config, llm.as_ref(), probes, None, &spec);
                let mut forward = |ev: ExecutorEvent| { let _ = tx.send(UiUpdate::ExecEvent(ev)); };
                let msg = match exec.run(&goal, &mut forward).await {
                    Ok(ExecutorOutcome::Done { summary, turns, self_prunes, .. }) => format!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"),
                    Ok(ExecutorOutcome::EscalatedToUser { question, turns, .. }) => format!("ESCALATED at turn {turns}: {question}"),
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => format!("Stopped at max_turns={turns}"),
                    Err(e) => format!("Executor failed: {e}"),
                };
                let _ = tx.send(UiUpdate::ExecFinished(msg));
            }
        }
    });
}
