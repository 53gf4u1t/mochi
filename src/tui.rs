use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::config::{
    DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, PERSONA_WRITING_GUIDE,
    UserSettings, load_persona, mask_api_key, save_persona,
};
use crate::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use crate::ledger::{LivingLedger, RequirementStatus};
use crate::llm::{LlmClient, OpenRouterClient, ResourceMeter};
use crate::orchestrator::{ClarifyingQuestion, Orchestrator, Specifier};
use crate::probe::ProbeSpec;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneFocus {
    Chat,
    Ledger,
    Executor,
}

impl PaneFocus {
    pub fn next(self) -> Self {
        match self {
            Self::Chat => Self::Ledger,
            Self::Ledger => Self::Executor,
            Self::Executor => Self::Chat,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SetupWizardState {
    pub active: bool,
    pub api_key_input: String,
    pub status_msg: String,
    pub config_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct PersonaEditorState {
    pub active: bool,
    pub text: String,
    pub status_msg: String,
    pub persona_path: PathBuf,
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    ChatLine(String),
    QuestionReady {
        question: ClarifyingQuestion,
        ledger: LivingLedger,
    },
    LedgerUpdated(LivingLedger),
    ProbesGenerated(Vec<ProbeSpec>),
    ExecEvent(ExecutorEvent),
    ExecFinished(String),
    WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage { text: String, goal: String },
    AnswerPendingQuestion { req_id: String, question: String, answer: String },
    GenerateProbes(LivingLedger),
    RunExecutor { goal: String, probes: Vec<ProbeSpec> },
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub focus: PaneFocus,
    pub chat_history: Vec<String>,
    pub input: String,
    pub ledger: LivingLedger,
    pub probe_badges: BTreeMap<String, String>,
    pub probes: Vec<ProbeSpec>,
    pub pending_question: Option<ClarifyingQuestion>,
    pub executor_feed: Vec<String>,
    pub meter_line: String,
    pub busy: bool,
    pub wizard: SetupWizardState,
    pub persona_editor: PersonaEditorState,
    pub should_quit: bool,
}

impl AppState {
    pub fn from_config(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf) -> Self {
        let ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
        let meter = ResourceMeter::new(config.max_executor_turns, 1_000_000);
        let persona_text = load_persona(&config.persona_path);
        let key_status = settings
            .resolve_api_key()
            .map(|k| format!("OpenRouter ready ({})", mask_api_key(&k)))
            .unwrap_or_else(|| "No API key set — press F2 or type /setup".to_string());
        let mut chat_history = vec![
            "Mochi v1 | Enter: chat | /spec: probes | /run: execute | F2: setup | F3: persona".into(),
            format!(
                "Models (:free): Orch={} | Exec={}",
                config.orchestrator_model, config.executor_model
            ),
            key_status,
        ];
        if !ledger.project_goal.is_empty() {
            chat_history.push(format!("Loaded goal: {}", ledger.project_goal));
        }
        Self {
            focus: PaneFocus::Chat,
            chat_history,
            input: String::new(),
            ledger,
            probe_badges: BTreeMap::new(),
            probes: Vec::new(),
            pending_question: None,
            executor_feed: vec!["Idle. Use /spec then /run (or `mochi run --task ...`).".into()],
            meter_line: meter.format(),
            busy: false,
            wizard: SetupWizardState {
                active: settings.resolve_api_key().is_none(),
                api_key_input: String::new(),
                status_msg: "Enter OpenRouter API key (or Esc for offline mode)".into(),
                config_path,
            },
            persona_editor: PersonaEditorState {
                active: false,
                text: persona_text,
                status_msg: "Edit persona above. Ctrl+S: save | Esc: close".into(),
                persona_path: config.persona_path.clone(),
            },
            should_quit: false,
        }
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::ChatLine(line) => self.chat_history.push(line),
            UiUpdate::QuestionReady { question, ledger } => {
                self.busy = false;
                self.ledger = ledger;
                self.chat_history.push(format!("Orch: {}", question.question));
                if let Some(pred) = &question.clone_prediction {
                    self.chat_history
                        .push(format!("  (Clone guess, unconfirmed: {pred})"));
                }
                for (idx, opt) in question.options.iter().enumerate() {
                    self.chat_history.push(format!("  [{}] {opt}", idx + 1));
                }
                self.pending_question = Some(question);
            }
            UiUpdate::LedgerUpdated(ledger) => {
                self.busy = false;
                self.ledger = ledger;
            }
            UiUpdate::ProbesGenerated(probes) => {
                self.busy = false;
                for p in &probes {
                    self.probe_badges
                        .entry(p.name.clone())
                        .or_insert_with(|| "PENDING".into());
                }
                self.chat_history
                    .push(format!("Specifier: generated {} Probe(s). Type /run to execute.", probes.len()));
                self.probes = probes;
            }
            UiUpdate::ExecEvent(ev) => self.push_executor_event(&ev),
            UiUpdate::ExecFinished(msg) => {
                self.busy = false;
                self.executor_feed.push(msg.clone());
                self.chat_history.push(msg);
            }
            UiUpdate::WorkerError(err) => {
                self.busy = false;
                self.chat_history.push(format!("Error: {err}"));
            }
        }
    }

    pub fn push_executor_event(&mut self, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => {
                self.meter_line = meter.clone();
                format!("Turn {turn} started")
            }
            ExecutorEvent::BashExecuted {
                command,
                exit_code,
                timed_out,
            } => format!("bash `{command}` -> exit={exit_code:?} timed_out={timed_out}"),
            ExecutorEvent::ProbeFinished {
                probe_name,
                passed,
                cache_hits,
            } => {
                let badge = if *passed { "PASS" } else { "FAIL" };
                self.probe_badges
                    .insert(probe_name.clone(), badge.to_string());
                format!("probe `{probe_name}` -> [{badge}] (cache_hits={cache_hits})")
            }
            ExecutorEvent::CircuitTripped {
                probe_name,
                request_id,
                streak,
            } => {
                self.probe_badges
                    .insert(probe_name.clone(), "APPEAL".to_string());
                format!("circuit tripped on `{probe_name}/{request_id}` (streak={streak})")
            }
            ExecutorEvent::AppealResolved { summary } => format!("appeal: {summary}"),
            ExecutorEvent::SelfPruned {
                turn,
                before_tokens,
                after_tokens,
                edit_number,
            } => format!(
                "self-pruned #{edit_number} on turn {turn}: {before_tokens} -> {after_tokens} tok"
            ),
            ExecutorEvent::Compacted { count } => format!("emergency compacted (#{count})"),
            ExecutorEvent::ParseError { turn, error } => {
                format!("turn {turn} parse retry: {error}")
            }
        };
        self.executor_feed.push(line);
        if self.executor_feed.len() > 200 {
            let drain = self.executor_feed.len() - 200;
            self.executor_feed.drain(..drain);
        }
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> Option<UiCommand> {
        if code == KeyCode::Char('c') && modifiers.contains(KeyModifiers::CONTROL) {
            self.should_quit = true;
            return None;
        }
        if self.wizard.active {
            self.handle_wizard_key(code);
            return None;
        }
        if self.persona_editor.active {
            self.handle_persona_key(code, modifiers);
            return None;
        }
        if code == KeyCode::Esc || (code == KeyCode::Char('q') && self.focus != PaneFocus::Chat) {
            self.should_quit = true;
            return None;
        }
        match code {
            KeyCode::F(2) => self.wizard.active = true,
            KeyCode::F(3) => self.persona_editor.active = true,
            KeyCode::Tab => self.focus = self.focus.next(),
            KeyCode::Enter if self.focus == PaneFocus::Chat => {
                return self.submit_chat_input();
            }
            KeyCode::Backspace if self.focus == PaneFocus::Chat => {
                self.input.pop();
            }
            KeyCode::Char(c) if self.focus == PaneFocus::Chat => {
                self.input.push(c);
            }
            _ => {}
        }
        None
    }

    fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let msg = self.input.trim().to_string();
        self.input.clear();
        if msg.is_empty() {
            return None;
        }
        match msg.as_str() {
            "/setup" => {
                self.wizard.active = true;
                return None;
            }
            "/persona" => {
                self.persona_editor.active = true;
                return None;
            }
            "/spec" => {
                if self.ledger.project_goal.is_empty() && self.ledger.requirements.is_empty() {
                    self.chat_history
                        .push("Describe your goal first before /spec.".into());
                    return None;
                }
                self.busy = true;
                self.chat_history.push("Specifier: generating Probes...".into());
                return Some(UiCommand::GenerateProbes(self.ledger.clone()));
            }
            "/run" => {
                if self.probes.is_empty() {
                    self.chat_history
                        .push("No Probes loaded. Run /spec first.".into());
                    return None;
                }
                self.busy = true;
                self.executor_feed.push("Starting ExecutorLoop...".into());
                return Some(UiCommand::RunExecutor {
                    goal: self.ledger.project_goal.clone(),
                    probes: self.probes.clone(),
                });
            }
            _ => {}
        }

        self.chat_history.push(format!("User: {msg}"));
        if self.ledger.project_goal.is_empty() {
            self.ledger.project_goal = msg.clone();
        }
        if let Some(pending) = self.pending_question.take() {
            let chosen = msg
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_sub(1))
                .and_then(|idx| pending.options.get(idx).cloned())
                .unwrap_or_else(|| msg.clone());
            self.busy = true;
            return Some(UiCommand::AnswerPendingQuestion {
                req_id: format!("req-{}", self.ledger.requirements.len() + 1),
                question: pending.question,
                answer: chosen,
            });
        }
        self.busy = true;
        Some(UiCommand::SendUserMessage {
            text: msg,
            goal: self.ledger.project_goal.clone(),
        })
    }

    fn handle_wizard_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc => self.wizard.active = false,
            KeyCode::Backspace => {
                self.wizard.api_key_input.pop();
            }
            KeyCode::Char(c) => self.wizard.api_key_input.push(c),
            KeyCode::Enter => {
                let key = self.wizard.api_key_input.trim().to_string();
                if key.is_empty() {
                    self.wizard.status_msg =
                        "Key cannot be empty (press Esc for offline mode)".into();
                    return;
                }
                let mut settings =
                    UserSettings::load_from(&self.wizard.config_path).unwrap_or_default();
                settings.openrouter_api_key = Some(key.clone());
                match settings.save_to(&self.wizard.config_path) {
                    Ok(()) => {
                        self.chat_history.push(format!(
                            "Saved OpenRouter config ({}) with 0600 permissions.",
                            mask_api_key(&key)
                        ));
                        self.wizard.api_key_input.clear();
                        self.wizard.active = false;
                    }
                    Err(e) => self.wizard.status_msg = format!("Save failed: {e}"),
                }
            }
            _ => {}
        }
    }

    fn handle_persona_key(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        if code == KeyCode::Char('s') && modifiers.contains(KeyModifiers::CONTROL) {
            match save_persona(&self.persona_editor.persona_path, &self.persona_editor.text) {
                Ok(()) => {
                    self.persona_editor.status_msg = format!(
                        "Saved {} cleanly.",
                        self.persona_editor.persona_path.display()
                    );
                    self.chat_history.push("Updated persona.md.".into());
                    self.persona_editor.active = false;
                }
                Err(e) => self.persona_editor.status_msg = format!("Save failed: {e}"),
            }
            return;
        }
        match code {
            KeyCode::Esc => self.persona_editor.active = false,
            KeyCode::Enter => self.persona_editor.text.push('\n'),
            KeyCode::Backspace => {
                self.persona_editor.text.pop();
            }
            KeyCode::Char(c) => self.persona_editor.text.push(c),
            _ => {}
        }
    }
}

pub fn render_ui(frame: &mut Frame<'_>, state: &AppState) {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(55),
            Constraint::Min(7),
            Constraint::Length(1),
        ])
        .split(frame.area());

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(root[0]);

    render_chat_pane(frame, top[0], state);
    render_ledger_pane(frame, top[1], state);
    render_executor_pane(frame, root[1], state);

    let busy_tag = if state.busy { " [WORKING]" } else { "" };
    let footer = Paragraph::new(Line::from(vec![
        Span::styled(
            format!(" {}{} ", state.meter_line, busy_tag),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" | Tab: focus | F2: setup | F3: persona | Esc: quit"),
    ]));
    frame.render_widget(footer, root[2]);

    if state.wizard.active {
        render_setup_wizard(frame, &state.wizard);
    } else if state.persona_editor.active {
        render_persona_editor(frame, &state.persona_editor);
    }
}

fn render_setup_wizard(frame: &mut Frame<'_>, wizard: &SetupWizardState) {
    let area = centered_rect(72, 48, frame.area());
    frame.render_widget(Clear, area);
    let masked: String = "*".repeat(wizard.api_key_input.len());
    let text = vec![
        Line::from(Span::styled(
            "Provider: OpenRouter ($0.00 :free models enforced)",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(format!("Orch/Spec: {DEFAULT_ORCHESTRATOR_MODEL}")),
        Line::from(format!("Executor:  {DEFAULT_EXECUTOR_MODEL}")),
        Line::from(""),
        Line::from(format!("API Key: {masked}_")),
        Line::from(format!("Config:  {}", wizard.config_path.display())),
        Line::from(""),
        Line::from(Span::styled(
            wizard.status_msg.as_str(),
            Style::default().fg(Color::Yellow),
        )),
        Line::from("Enter: save (0600) | Esc: skip (offline mode)"),
    ];
    let modal = Paragraph::new(text).wrap(Wrap { trim: false }).block(
        Block::default()
            .title(" Mochi Setup Wizard ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan)),
    );
    frame.render_widget(modal, area);
}

fn render_persona_editor(frame: &mut Frame<'_>, editor: &PersonaEditorState) {
    let area = centered_rect(78, 72, frame.area());
    frame.render_widget(Clear, area);
    let mut lines: Vec<Line<'_>> = PERSONA_WRITING_GUIDE
        .lines()
        .map(|l| Line::from(Span::styled(l, Style::default().fg(Color::DarkGray))))
        .collect();
    lines.push(Line::from(format!("File: {}", editor.persona_path.display())));
    lines.push(Line::from("----------------------------------------"));
    for l in editor.text.lines() {
        lines.push(Line::from(l.to_string()));
    }
    if editor.text.ends_with('\n') || editor.text.is_empty() {
        lines.push(Line::from("_"));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        editor.status_msg.as_str(),
        Style::default().fg(Color::Yellow),
    )));
    let modal = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .title(" Mochi Guided Persona Editor (F3) ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Green)),
    );
    frame.render_widget(modal, area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

fn pane_border(focused: bool) -> Style {
    if focused {
        Style::default().fg(Color::Yellow)
    } else {
        Style::default().fg(Color::DarkGray)
    }
}

fn render_chat_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(3)])
        .split(area);

    let items: Vec<ListItem<'_>> = state
        .chat_history
        .iter()
        .map(|m| ListItem::new(Line::from(m.as_str())))
        .collect();
    let history = List::new(items).block(
        Block::default()
            .title(" 1. Orchestrator Chat ")
            .borders(Borders::ALL)
            .border_style(pane_border(state.focus == PaneFocus::Chat)),
    );
    frame.render_widget(history, chunks[0]);

    let input = Paragraph::new(state.input.as_str())
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(" Message (/spec, /run, /persona, /setup) ")
                .borders(Borders::ALL)
                .border_style(pane_border(state.focus == PaneFocus::Chat)),
        );
    frame.render_widget(input, chunks[1]);
}

fn status_color(status: RequirementStatus) -> Color {
    match status {
        RequirementStatus::Pass => Color::Green,
        RequirementStatus::Fail => Color::Red,
        RequirementStatus::Appeal => Color::Yellow,
        RequirementStatus::Escalated => Color::Magenta,
        RequirementStatus::Pending => Color::Gray,
    }
}

fn render_ledger_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let mut items = Vec::new();
    if !state.ledger.project_goal.is_empty() {
        items.push(ListItem::new(Line::from(Span::styled(
            format!("Goal: {}", state.ledger.project_goal),
            Style::default().add_modifier(Modifier::BOLD),
        ))));
    }
    for req in &state.ledger.requirements {
        items.push(ListItem::new(Line::from(vec![
            Span::styled(
                format!("[{}] ", req.status.badge()),
                Style::default()
                    .fg(status_color(req.status))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!("{}: {}", req.id, req.summary)),
        ])));
    }
    for (probe, badge) in &state.probe_badges {
        let color = match badge.as_str() {
            "PASS" => Color::Green,
            "FAIL" => Color::Red,
            "APPEAL" => Color::Yellow,
            _ => Color::Gray,
        };
        items.push(ListItem::new(Line::from(vec![
            Span::styled(
                format!("[{badge}] "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!("Probe: {probe}")),
        ])));
    }
    if items.is_empty() {
        items.push(ListItem::new(Line::from("No requirements recorded yet.")));
    }

    let ledger = List::new(items).block(
        Block::default()
            .title(" 2. Living Spec Ledger & Probe Status ")
            .borders(Borders::ALL)
            .border_style(pane_border(state.focus == PaneFocus::Ledger)),
    );
    frame.render_widget(ledger, area);
}

fn render_executor_pane(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let items: Vec<ListItem<'_>> = state
        .executor_feed
        .iter()
        .map(|l| ListItem::new(Line::from(l.as_str())))
        .collect();
    let feed = List::new(items).block(
        Block::default()
            .title(" 3. Executor Feed ")
            .borders(Borders::ALL)
            .border_style(pane_border(state.focus == PaneFocus::Executor)),
    );
    frame.render_widget(feed, area);
}

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn init() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

pub async fn run_tui(
    config: MochiConfig,
    _settings: UserSettings,
    config_path: PathBuf,
) -> Result<()> {
    let latest_settings = UserSettings::load_from(&config_path).unwrap_or_default();
    let mut guard = TerminalGuard::init()?;
    let mut state = AppState::from_config(&config, &latest_settings, config_path.clone());
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();

    while !state.should_quit {
        while let Ok(upd) = ui_rx.try_recv() {
            state.apply_update(upd);
        }
        guard.terminal.draw(|f| render_ui(f, &state))?;
        if event::poll(Duration::from_millis(60))?
            && let Event::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
            && let Some(cmd) = state.handle_key(key.code, key.modifiers)
        {
            spawn_ui_command(
                cmd,
                config.clone(),
                config_path.clone(),
                state.ledger.clone(),
                ui_tx.clone(),
            );
        }
    }
    Ok(())
}

fn spawn_ui_command(
    cmd: UiCommand,
    config: MochiConfig,
    config_path: PathBuf,
    ledger: LivingLedger,
    tx: mpsc::UnboundedSender<UiUpdate>,
) {
    tokio::spawn(async move {
        let settings = UserSettings::load_from(&config_path).unwrap_or_default();
        let Some(api_key) = settings.resolve_api_key() else {
            let _ = tx.send(UiUpdate::WorkerError(
                "No OpenRouter API key set. Press F2 or type /setup.".into(),
            ));
            return;
        };
        let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));

        match cmd {
            UiCommand::SendUserMessage { text, goal } => {
                let clone: Arc<dyn CloneBackend> = Arc::new(OptiqCloneClient::new(
                    config.clone_url.clone(),
                    "mlx-community/Qwen2.5-3B-Instruct-4bit",
                    None,
                ));
                let mut orch = Orchestrator::new(config, llm, Some(clone), goal);
                orch.ledger = ledger;
                match orch.draft_personalized_question(&text).await {
                    Ok(q) => {
                        let _ = tx.send(UiUpdate::QuestionReady {
                            question: q,
                            ledger: orch.ledger_snapshot(),
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(UiUpdate::WorkerError(e.to_string()));
                    }
                }
            }
            UiCommand::AnswerPendingQuestion {
                req_id,
                question,
                answer,
            } => {
                let mut orch = Orchestrator::new(config.clone(), llm, None, ledger.project_goal.clone());
                orch.ledger = ledger;
                if let Err(e) = orch
                    .ingest_user_answer(&req_id, &question, &answer, "Confirmed in TUI", true, None)
                    .await
                {
                    let _ = tx.send(UiUpdate::WorkerError(e.to_string()));
                    return;
                }
                let snap = orch.ledger_snapshot();
                let _ = tx.send(UiUpdate::LedgerUpdated(snap));
            }
            UiCommand::GenerateProbes(snap) => {
                match Specifier::new(&config.specifier_model, llm) {
                    Ok(spec) => match spec.generate_probes(&snap).await {
                        Ok(probes) => {
                            let _ = fs::create_dir_all(config.probes_dir());
                            for p in &probes {
                                let _ = fs::write(
                                    config.probes_dir().join(format!("{}.json", p.name)),
                                    serde_json::to_string_pretty(p).unwrap_or_default(),
                                );
                            }
                            let _ = tx.send(UiUpdate::ProbesGenerated(probes));
                        }
                        Err(e) => {
                            let _ = tx.send(UiUpdate::WorkerError(e.to_string()));
                        }
                    },
                    Err(e) => {
                        let _ = tx.send(UiUpdate::WorkerError(e.to_string()));
                    }
                }
            }
            UiCommand::RunExecutor { goal, probes } => {
                let Ok(spec) = Specifier::new(&config.specifier_model, Arc::clone(&llm)) else {
                    let _ = tx.send(UiUpdate::WorkerError("Invalid specifier model".into()));
                    return;
                };
                spec.set_probes(probes.clone()).await;
                let mut exec = ExecutorLoop::new(&config, llm.as_ref(), probes, None, &spec);
                let mut forward = |ev: ExecutorEvent| {
                    let _ = tx.send(UiUpdate::ExecEvent(ev));
                };
                let msg = match exec.run(&goal, &mut forward).await {
                    Ok(ExecutorOutcome::Done {
                        summary,
                        turns,
                        self_prunes,
                        ..
                    }) => format!("DONE in {turns} turns (self_prunes={self_prunes}): {summary}"),
                    Ok(ExecutorOutcome::EscalatedToUser { question, turns, .. }) => {
                        format!("ESCALATED at turn {turns}: {question}")
                    }
                    Ok(ExecutorOutcome::MaxTurnsReached { turns }) => {
                        format!("Stopped at max_turns={turns}")
                    }
                    Err(e) => format!("Executor failed: {e}"),
                };
                let _ = tx.send(UiUpdate::ExecFinished(msg));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Requirement;
    use ratatui::backend::TestBackend;
    use tempfile::tempdir;

    #[test]
    fn tui_renders_panes_setup_wizard_and_guided_persona_editor() -> Result<()> {
        let dir = tempdir()?;
        let cfg_path = dir.path().join("config.json");
        let mut cfg = MochiConfig::for_workspace(dir.path());
        cfg.persona_path = dir.path().join("persona.md");
        let settings = UserSettings {
            openrouter_api_key: Some("sk-or-v1-test123456".into()),
            ..UserSettings::default()
        };
        let mut state = AppState::from_config(&cfg, &settings, cfg_path);
        assert!(!state.wizard.active);

        state.ledger.project_goal = "Minimal Habit Tracker".into();
        state.ledger.upsert(Requirement {
            id: "req-1".into(),
            summary: "Daily check-off".into(),
            rationale: "Core loop".into(),
            context: "CLI".into(),
            high_stake: true,
            status: RequirementStatus::Pass,
            probe_name: Some("habit_core".into()),
        });
        state.apply_update(UiUpdate::ExecEvent(ExecutorEvent::SelfPruned {
            turn: 2,
            before_tokens: 1800,
            after_tokens: 650,
            edit_number: 1,
        }));
        state.apply_update(UiUpdate::ExecEvent(ExecutorEvent::ProbeFinished {
            probe_name: "habit_core".into(),
            passed: false,
            cache_hits: 1,
        }));

        let backend = TestBackend::new(110, 28);
        let mut terminal = Terminal::new(backend)?;
        terminal.draw(|f| render_ui(f, &state))?;
        let rendered: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect();

        assert!(rendered.contains("1. Orchestrator Chat"));
        assert!(rendered.contains("2. Living Spec Ledger & Probe Status"));
        assert!(rendered.contains("3. Executor Feed"));
        assert!(rendered.contains("self-pruned #1"));

        // F3 opens Guided Persona Editor, typing + Ctrl+S saves persona.md to disk.
        state.handle_key(KeyCode::F(3), KeyModifiers::NONE);
        assert!(state.persona_editor.active);
        terminal.draw(|f| render_ui(f, &state))?;
        let ped_rendered: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(ped_rendered.contains("Mochi Guided Persona Editor"));
        assert!(ped_rendered.contains("Communication style"));

        for ch in "Concise".chars() {
            state.handle_key(KeyCode::Char(ch), KeyModifiers::NONE);
        }
        state.handle_key(KeyCode::Char('s'), KeyModifiers::CONTROL);
        assert!(!state.persona_editor.active);
        assert!(fs::read_to_string(&cfg.persona_path)?.contains("Concise"));

        // /spec emits UiCommand::GenerateProbes.
        for ch in "/spec".chars() {
            state.handle_key(KeyCode::Char(ch), KeyModifiers::NONE);
        }
        let cmd = state.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(cmd, Some(UiCommand::GenerateProbes(_))));
        Ok(())
    }
}
