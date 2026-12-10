use crate::config::{MochiConfig, UserSettings, load_persona, mask_api_key, save_persona};
use crate::executor::ExecutorEvent;
use crate::ledger::LivingLedger;
use crate::llm::ResourceMeter;
use crate::orchestrator::{ClarifyingQuestion, UserAnswer};
use crate::probe::ProbeSpec;
use crossterm::event::{KeyCode, KeyModifiers};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneFocus { Chat, Ledger, Executor }
impl PaneFocus {
    pub fn next(self) -> Self { match self { Self::Chat => Self::Ledger, Self::Ledger => Self::Executor, Self::Executor => Self::Chat } }
}

#[derive(Debug, Clone)]
pub struct SetupWizardState {
    pub active: bool, pub api_key_input: String, pub status_msg: String,
    pub config_path: PathBuf, pub orchestrator_model: String, pub executor_model: String,
}
#[derive(Debug, Clone)]
pub struct PersonaEditorState { pub active: bool, pub text: String, pub status_msg: String, pub persona_path: PathBuf }

#[derive(Debug, Clone)]
pub struct PendingEscalation { pub kind: String, pub question: String, pub contradiction: String }

#[derive(Debug, Clone)]
pub enum UiUpdate {
    ChatLine(String),
    QuestionReady { question: ClarifyingQuestion, ledger: LivingLedger },
    LedgerAndTurnSummary { ledger: LivingLedger, specifier_summary: String },
    ProbesGenerated(Vec<ProbeSpec>),
    ExecEvent(ExecutorEvent),
    EscalationNeeded(PendingEscalation),
    ExecFinished(String),
    WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage { text: String, goal: String },
    AnswerPendingQuestion { req_id: String, question: ClarifyingQuestion, answer: UserAnswer },
    ResolveEscalation { escalation: PendingEscalation, resolution: String, reasoning: String },
    GenerateProbes(LivingLedger),
    RunExecutor { goal: String, probes: Vec<ProbeSpec> },
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub focus: PaneFocus, pub chat_history: Vec<String>, pub input: String,
    pub note_input: String, pub editing_note: bool,
    pub ledger: LivingLedger, pub probe_badges: BTreeMap<String, String>, pub probes: Vec<ProbeSpec>,
    pub pending_question: Option<ClarifyingQuestion>, pub pending_escalation: Option<PendingEscalation>,
    pub executor_feed: Vec<String>, pub meter_line: String, pub busy: bool,
    pub wizard: SetupWizardState, pub persona_editor: PersonaEditorState, pub should_quit: bool,
}

impl AppState {
    pub fn from_config(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf) -> Self {
        let ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
        let key_status = settings.resolve_api_key().map(|k| format!("OpenRouter ready ({})", mask_api_key(&k)))
            .unwrap_or_else(|| "No API key set — press F2 or type /setup".into());
        let mut chat_history = vec![
            "Mochi | Enter: chat | Ctrl+N: toggle Note Box | /spec: probes | /run: execute | F2: setup | F3: persona".into(),
            format!("Models: Orch={} | Exec={} | Clone={}", config.orchestrator_model, config.executor_model, config.clone_model),
            key_status,
        ];
        if !ledger.project_goal.is_empty() { chat_history.push(format!("Loaded goal: {}", ledger.project_goal)); }
        Self {
            focus: PaneFocus::Chat, chat_history, input: String::new(), note_input: String::new(), editing_note: false,
            ledger, probe_badges: BTreeMap::new(), probes: Vec::new(), pending_question: None, pending_escalation: None,
            executor_feed: vec!["Idle. Use /spec then /run (or `mochi run --task ...`).".into()],
            meter_line: ResourceMeter::new(config.max_executor_turns, 1_000_000).format(), busy: false, should_quit: false,
            wizard: SetupWizardState {
                active: settings.resolve_api_key().is_none(), api_key_input: String::new(),
                status_msg: "Enter OpenRouter API key (or Esc for offline mode)".into(), config_path,
                orchestrator_model: config.orchestrator_model.clone(), executor_model: config.executor_model.clone(),
            },
            persona_editor: PersonaEditorState {
                active: false, text: load_persona(&config.persona_path),
                status_msg: "Edit persona above. Ctrl+S: save | Esc: close".into(), persona_path: config.persona_path.clone(),
            },
        }
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::ChatLine(line) => self.chat_history.push(line),
            UiUpdate::QuestionReady { question, ledger } => {
                self.busy = false; self.ledger = ledger;
                self.chat_history.push(format!("Orch: {}", question.question));
                if let Some(pred) = &question.clone_prediction { self.chat_history.push(format!("  (Clone guess, unconfirmed: {pred})")); }
                if !question.options.is_empty() {
                    let mode = if question.multi_select { "checkboxes" } else { "single-choice" };
                    self.chat_history.push(format!("  Options ({mode}, or type custom):"));
                }
                for (i, opt) in question.options.iter().enumerate() { self.chat_history.push(format!("  [{}] {opt}", i + 1)); }
                self.chat_history.push(format!("  Note Box (Ctrl+N): {}", question.note_prompt));
                self.pending_question = Some(question);
            }
            UiUpdate::LedgerAndTurnSummary { ledger, specifier_summary } => {
                self.ledger = ledger;
                self.executor_feed.push(format!("Specifier<-Orch: {}", specifier_summary.lines().next().unwrap_or("turn updated")));
            }
            UiUpdate::ProbesGenerated(probes) => {
                self.busy = false;
                for p in &probes { self.probe_badges.entry(p.name.clone()).or_insert_with(|| "PENDING".into()); }
                self.chat_history.push(format!("Specifier: generated {} Probe(s). Type /run to execute.", probes.len()));
                self.probes = probes;
            }
            UiUpdate::ExecEvent(ev) => self.push_executor_event(&ev),
            UiUpdate::EscalationNeeded(esc) => {
                self.busy = false;
                self.chat_history.push(format!("ESCALATION ({}): {} ({}) — reply with verdict/reasoning + Ctrl+N note.", esc.kind, esc.question, esc.contradiction));
                self.pending_escalation = Some(esc);
            }
            UiUpdate::ExecFinished(msg) => { self.busy = false; self.executor_feed.push(msg.clone()); self.chat_history.push(msg); }
            UiUpdate::WorkerError(err) => { self.busy = false; self.chat_history.push(format!("Error: {err}")); }
        }
    }

    pub fn push_executor_event(&mut self, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => { self.meter_line = meter.clone(); format!("Turn {turn} started") }
            ExecutorEvent::BashExecuted { command, exit_code, timed_out } => format!("bash `{command}` -> exit={exit_code:?} timed_out={timed_out}"),
            ExecutorEvent::ProbeFinished { probe_name, passed, cache_hits } => {
                let badge = if *passed { "PASS" } else { "FAIL" };
                self.probe_badges.insert(probe_name.clone(), badge.into());
                format!("probe `{probe_name}` -> [{badge}] (cache_hits={cache_hits})")
            }
            ExecutorEvent::CircuitTripped { probe_name, request_id, streak } => {
                self.probe_badges.insert(probe_name.clone(), "APPEAL".into());
                format!("circuit tripped on `{probe_name}/{request_id}` (streak={streak})")
            }
            ExecutorEvent::AppealResolved { summary } => format!("appeal: {summary}"),
            ExecutorEvent::SelfPruned { turn, before_tokens, after_tokens, edit_number } => format!("self-pruned #{edit_number} turn {turn}: {before_tokens}->{after_tokens} tok"),
            ExecutorEvent::Compacted { count } => format!("emergency compacted (#{count})"),
            ExecutorEvent::ParseError { turn, error } => format!("turn {turn} parse retry: {error}"),
        };
        self.executor_feed.push(line);
        if self.executor_feed.len() > 200 { self.executor_feed.drain(..self.executor_feed.len() - 200); }
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> Option<UiCommand> {
        if code == KeyCode::Char('c') && modifiers.contains(KeyModifiers::CONTROL) { self.should_quit = true; return None; }
        if self.wizard.active { self.handle_wizard_key(code); return None; }
        if self.persona_editor.active { self.handle_persona_key(code, modifiers); return None; }
        if code == KeyCode::Char('n') && modifiers.contains(KeyModifiers::CONTROL) && self.focus == PaneFocus::Chat {
            self.editing_note = !self.editing_note; return None;
        }
        if code == KeyCode::Esc || (code == KeyCode::Char('q') && self.focus != PaneFocus::Chat) { self.should_quit = true; return None; }
        match code {
            KeyCode::F(2) => self.wizard.active = true,
            KeyCode::F(3) => self.persona_editor.active = true,
            KeyCode::Tab => self.focus = self.focus.next(),
            KeyCode::Enter if self.focus == PaneFocus::Chat => return self.submit_chat_input(),
            KeyCode::Backspace if self.focus == PaneFocus::Chat => {
                if self.editing_note { self.note_input.pop(); } else { self.input.pop(); }
            }
            KeyCode::Char(c) if self.focus == PaneFocus::Chat => {
                if self.editing_note { self.note_input.push(c); } else { self.input.push(c); }
            }
            _ => {}
        }
        None
    }

    fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let msg = self.input.trim().to_string();
        let note = (!self.note_input.trim().is_empty()).then(|| self.note_input.trim().to_string());
        self.input.clear(); self.note_input.clear(); self.editing_note = false;
        if msg.is_empty() { return None; }
        match msg.as_str() {
            "/setup" => { self.wizard.active = true; return None; }
            "/persona" => { self.persona_editor.active = true; return None; }
            "/spec" => {
                if self.ledger.project_goal.is_empty() && self.ledger.requirements.is_empty() {
                    self.chat_history.push("Describe your goal first before /spec.".into()); return None;
                }
                self.busy = true; self.chat_history.push("Specifier: generating Probes...".into());
                return Some(UiCommand::GenerateProbes(self.ledger.clone()));
            }
            "/run" => {
                if self.probes.is_empty() { self.chat_history.push("No Probes loaded. Run /spec first.".into()); return None; }
                self.busy = true; self.executor_feed.push("Starting Executor(s)...".into());
                return Some(UiCommand::RunExecutor { goal: self.ledger.project_goal.clone(), probes: self.probes.clone() });
            }
            _ => {}
        }
        self.chat_history.push(if let Some(n) = &note { format!("User: {msg} [Note: {n}]") } else { format!("User: {msg}") });
        if self.ledger.project_goal.is_empty() { self.ledger.project_goal = msg.clone(); }
        if let Some(esc) = self.pending_escalation.take() {
            self.busy = true;
            return Some(UiCommand::ResolveEscalation { escalation: esc, resolution: msg.clone(), reasoning: note.unwrap_or(msg) });
        }
        if let Some(pending) = self.pending_question.take() {
            let selected: Vec<String> = msg.split(',').filter_map(|p| p.trim().parse::<usize>().ok().and_then(|n| n.checked_sub(1)).and_then(|i| pending.options.get(i).cloned())).collect();
            let ans = if selected.is_empty() { UserAnswer { selected: vec![msg], custom: None, note } } else { UserAnswer { selected, custom: None, note } };
            self.busy = true;
            return Some(UiCommand::AnswerPendingQuestion { req_id: format!("req-{}", self.ledger.requirements.len() + 1), question: pending, answer: ans });
        }
        self.busy = true;
        Some(UiCommand::SendUserMessage { text: msg, goal: self.ledger.project_goal.clone() })
    }

    fn handle_wizard_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc => self.wizard.active = false,
            KeyCode::Backspace => { self.wizard.api_key_input.pop(); }
            KeyCode::Char(c) => self.wizard.api_key_input.push(c),
            KeyCode::Enter => {
                let key = self.wizard.api_key_input.trim().to_string();
                if key.is_empty() { self.wizard.status_msg = "Key cannot be empty (Esc for offline)".into(); return; }
                let mut settings = UserSettings::load_from(&self.wizard.config_path).unwrap_or_default();
                settings.openrouter_api_key = Some(key.clone());
                match settings.save_to(&self.wizard.config_path) {
                    Ok(()) => { self.chat_history.push(format!("Saved OpenRouter config ({}) 0600.", mask_api_key(&key))); self.wizard.api_key_input.clear(); self.wizard.active = false; }
                    Err(e) => self.wizard.status_msg = format!("Save failed: {e}"),
                }
            }
            _ => {}
        }
    }

    fn handle_persona_key(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        if code == KeyCode::Char('s') && modifiers.contains(KeyModifiers::CONTROL) {
            match save_persona(&self.persona_editor.persona_path, &self.persona_editor.text) {
                Ok(()) => { self.chat_history.push("Updated persona.md.".into()); self.persona_editor.active = false; }
                Err(e) => self.persona_editor.status_msg = format!("Save failed: {e}"),
            }
            return;
        }
        match code {
            KeyCode::Esc => self.persona_editor.active = false,
            KeyCode::Enter => self.persona_editor.text.push('\n'),
            KeyCode::Backspace => { self.persona_editor.text.pop(); }
            KeyCode::Char(c) => self.persona_editor.text.push(c),
            _ => {}
        }
    }
}
