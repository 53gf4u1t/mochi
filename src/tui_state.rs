use crate::clone_trainer::{CloneTuneConfig, CloneTuneMetrics, TrainerTelemetry};
use crate::config::{MochiConfig, UserSettings, load_persona};
use crate::executor::ExecutorEvent;
use crate::ledger::LivingLedger;
use crate::llm::ResourceMeter;
use crate::orchestrator::{ClarifyingQuestion, UserAnswer};
use crate::probe::ProbeSpec;
use crate::sandbox::PermissionDecision;
use crate::setup::{SetupReadiness, check_readiness};
pub use crate::tui_modals::{
    PendingPermissionView, PersonaEditorState, SetupWizardState, TuneModalState,
    handle_persona_key, handle_tune_key, handle_wizard_key, hydrate_chat_lines,
};
use crossterm::event::{KeyCode, KeyModifiers};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneFocus { Chat, Ledger, Executor }
impl PaneFocus {
    pub fn next(self) -> Self { match self { Self::Chat => Self::Ledger, Self::Ledger => Self::Executor, Self::Executor => Self::Chat } }
}

#[derive(Debug, Clone)]
pub struct PendingEscalation { pub kind: String, pub probe_name: String, pub request_id: String, pub question: String, pub contradiction: String, pub cache_key: Option<String> }

#[derive(Debug, Clone)]
pub enum ChatUiAction {
    List, New(Option<String>), Switch(String), Rename(String), Delete(String), Attach(PathBuf), Allow(PathBuf),
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    ChatLine(String),
    QuestionReady(ClarifyingQuestion),
    TurnForwarded(String),
    LedgerUpdated(LivingLedger),
    ProbesGenerated(Vec<ProbeSpec>),
    ExecEvent(ExecutorEvent),
    EscalationNeeded(PendingEscalation),
    PermissionNeeded(PendingPermissionView),
    ConversationLoaded { config: Box<MochiConfig>, chat_lines: Vec<String>, ledger: LivingLedger },
    SetupProgress(String),
    SetupFinished(SetupReadiness),
    CloneTuneUpdate(TrainerTelemetry),
    ExecFinished(String),
    WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage { text: String },
    AnswerPendingQuestion { question: ClarifyingQuestion, answer: UserAnswer },
    ResolveEscalation { escalation: PendingEscalation, resolution: String, reasoning: String },
    ManageChat(ChatUiAction),
    ReplyPermission(PermissionDecision),
    RunSetupBootstrap,
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub focus: PaneFocus, pub chat_history: Vec<String>, pub input: String,
    pub note_input: String, pub editing_note: bool,
    pub project_label: String, pub conv_label: String,
    pub ledger: LivingLedger, pub probe_badges: BTreeMap<String, String>, pub probes: Vec<ProbeSpec>,
    pub pending_question: Option<ClarifyingQuestion>, pub pending_escalation: Option<PendingEscalation>,
    pub pending_permission: Option<PendingPermissionView>,
    pub executor_feed: Vec<String>, pub meter_line: String, pub busy: bool,
    pub wizard: SetupWizardState, pub persona_editor: PersonaEditorState,
    pub tune_modal: TuneModalState, pub clone_metrics: CloneTuneMetrics, pub should_quit: bool,
}

impl AppState {
    pub fn from_config(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf) -> Self {
        Self::from_config_with_data_dir(config, settings, config_path, UserSettings::data_dir())
    }

    pub fn from_config_with_data_dir(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf, data_dir: PathBuf) -> Self {
        let ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
        let chat_history = hydrate_chat_lines(config, settings);
        let short_id = config.conversation_id.as_deref().map(|s| &s[..s.len().min(12)]).unwrap_or("local");
        let readiness = check_readiness(&config_path, &data_dir, settings);
        let status_msg = if readiness.is_complete() { "All mandatory components ready.".into() } else { format!("Incomplete setup: {}", readiness.missing_items().join(", ")) };
        Self {
            focus: PaneFocus::Chat, chat_history, input: String::new(), note_input: String::new(), editing_note: false,
            project_label: config.project_name.clone(), conv_label: format!("{} ({short_id})", config.conversation_title),
            ledger, probe_badges: BTreeMap::new(), probes: Vec::new(),
            pending_question: None, pending_escalation: None, pending_permission: None,
            executor_feed: vec!["Idle (Specifier & Executors run automatically in background as you chat).".into()],
            meter_line: ResourceMeter::new(config.max_executor_turns, 1_000_000).format(), busy: false, should_quit: false,
            wizard: SetupWizardState { active: !readiness.is_complete(), api_key_input: String::new(), status_msg, config_path: config_path.clone(), data_dir: data_dir.clone(), orchestrator_model: config.orchestrator_model.clone(), executor_model: config.executor_model.clone(), readiness, bootstrapping: false },
            persona_editor: PersonaEditorState { active: false, text: load_persona(&config.persona_path), status_msg: "Edit persona above. Ctrl+S: save | Esc: close".into(), persona_path: config.persona_path.clone() },
            tune_modal: TuneModalState::new(settings.clone_tune.clone(), config_path, data_dir),
            clone_metrics: CloneTuneMetrics::new(&settings.clone_tune),
        }
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::ChatLine(line) => self.chat_history.push(line),
            UiUpdate::QuestionReady(question) => {
                self.busy = false;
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
            UiUpdate::TurnForwarded(specifier_summary) => {
                self.executor_feed.push(format!("Specifier<-Orch: {}", specifier_summary.lines().next().unwrap_or("turn forwarded")));
            }
            UiUpdate::LedgerUpdated(ledger) => {
                self.ledger = ledger;
            }
            UiUpdate::ProbesGenerated(probes) => {
                for p in &probes { self.probe_badges.entry(p.name.clone()).or_insert_with(|| "PENDING".into()); }
                self.executor_feed.push(format!("Specifier: {} Probe(s) ready — dispatching Executor(s).", probes.len()));
                self.probes = probes;
            }
            UiUpdate::ExecEvent(ev) => self.push_executor_event(&ev),
            UiUpdate::EscalationNeeded(esc) => {
                self.busy = false;
                let hint = if esc.kind == "judge" { "reply PASS/FAIL + Ctrl+N reasoning" } else { "reply with resolution + Ctrl+N reasoning" };
                self.chat_history.push(format!("ESCALATION ({} {}/{}): {} ({}) — {hint}.", esc.kind, esc.probe_name, esc.request_id, esc.question, esc.contradiction));
                self.pending_escalation = Some(esc);
            }
            UiUpdate::PermissionNeeded(view) => { self.pending_permission = Some(view); }
            UiUpdate::ConversationLoaded { config, chat_lines, ledger } => {
                self.busy = false; self.project_label = config.project_name;
                let sid = config.conversation_id.as_deref().map(|s| &s[..s.len().min(12)]).unwrap_or("local");
                self.conv_label = format!("{} ({sid})", config.conversation_title);
                self.chat_history = chat_lines; self.ledger = ledger;
                self.probes.clear(); self.probe_badges.clear(); self.pending_question = None; self.pending_escalation = None;
            }
            UiUpdate::SetupProgress(msg) => { self.wizard.status_msg = msg; }
            UiUpdate::SetupFinished(r) => {
                self.wizard.bootstrapping = false; self.wizard.readiness = r;
                if self.wizard.readiness.is_complete() { self.wizard.active = false; self.chat_history.push("Setup complete — all mandatory components ready.".into()); }
                else { self.wizard.status_msg = format!("Remaining: {}", self.wizard.readiness.missing_items().join(", ")); }
            }
            UiUpdate::CloneTuneUpdate(ev) => self.clone_metrics.ingest(&ev),
            UiUpdate::ExecFinished(msg) => { self.busy = false; self.executor_feed.push(msg.clone()); self.chat_history.push(msg); }
            UiUpdate::WorkerError(err) => { self.busy = false; self.chat_history.push(format!("Error: {err}")); }
        }
    }

    pub fn push_executor_event(&mut self, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => { self.meter_line = meter.clone(); format!("Turn {turn} started") }
            ExecutorEvent::BashExecuted { command, exit_code, timed_out } => format!("bash `{command}` -> exit={exit_code:?} timed_out={timed_out}"),
            ExecutorEvent::ProbeFinished { probe_name, passed, cache_hits } => { let b = if *passed { "PASS" } else { "FAIL" }; self.probe_badges.insert(probe_name.clone(), b.into()); format!("probe `{probe_name}` -> [{b}] (cache_hits={cache_hits})") }
            ExecutorEvent::CircuitTripped { probe_name, request_id, streak } => { self.probe_badges.insert(probe_name.clone(), "APPEAL".into()); format!("circuit tripped on `{probe_name}/{request_id}` (streak={streak})") }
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
        if self.pending_permission.is_some() {
            let dec = match code {
                KeyCode::Char('y') | KeyCode::Char('Y') => Some(PermissionDecision::AllowOnce),
                KeyCode::Char('c') | KeyCode::Char('C') => Some(PermissionDecision::AllowForConversation),
                KeyCode::Char('p') | KeyCode::Char('P') => Some(PermissionDecision::AllowForProject),
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => Some(PermissionDecision::Deny),
                _ => None,
            };
            if let Some(d) = dec { self.pending_permission = None; return Some(UiCommand::ReplyPermission(d)); }
            return None;
        }
        if self.wizard.active {
            return handle_wizard_key(&mut self.wizard, &mut self.chat_history, code).then_some(UiCommand::RunSetupBootstrap);
        }
        if self.persona_editor.active { handle_persona_key(&mut self.persona_editor, &mut self.chat_history, code, modifiers); return None; }
        if self.tune_modal.active {
            if let Some(updated) = handle_tune_key(&mut self.tune_modal, &mut self.chat_history, code) { self.apply_tune_config(&updated); }
            return None;
        }
        if code == KeyCode::Char('n') && modifiers.contains(KeyModifiers::CONTROL) && self.focus == PaneFocus::Chat {
            self.editing_note = !self.editing_note; return None;
        }
        if code == KeyCode::Esc || (code == KeyCode::Char('q') && self.focus != PaneFocus::Chat) { self.should_quit = true; return None; }
        match code {
            KeyCode::F(2) => self.wizard.active = true,
            KeyCode::F(3) => self.persona_editor.active = true,
            KeyCode::F(4) => self.tune_modal.active = true,
            KeyCode::Tab => self.focus = self.focus.next(),
            KeyCode::Enter if self.focus == PaneFocus::Chat => return self.submit_chat_input(),
            KeyCode::Backspace if self.focus == PaneFocus::Chat => { if self.editing_note { self.note_input.pop(); } else { self.input.pop(); } }
            KeyCode::Char(c) if self.focus == PaneFocus::Chat => { if self.editing_note { self.note_input.push(c); } else { self.input.push(c); } }
            _ => {}
        }
        None
    }

    fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let msg = self.input.trim().to_string();
        let note = (!self.note_input.trim().is_empty()).then(|| self.note_input.trim().to_string());
        self.input.clear(); self.note_input.clear(); self.editing_note = false;
        if msg.is_empty() { return None; }
        if let Some(cmd) = self.parse_slash_cmd(&msg) { return cmd; }
        self.chat_history.push(if let Some(n) = &note { format!("User: {msg} [Note: {n}]") } else { format!("User: {msg}") });
        if let Some(esc) = self.pending_escalation.take() {
            self.busy = true; return Some(UiCommand::ResolveEscalation { escalation: esc, resolution: msg.clone(), reasoning: note.unwrap_or(msg) });
        }
        if let Some(pending) = self.pending_question.take() {
            let sel: Vec<String> = msg.split(',').filter_map(|p| p.trim().parse::<usize>().ok().and_then(|n| n.checked_sub(1)).and_then(|i| pending.options.get(i).cloned())).collect();
            self.busy = true; return Some(UiCommand::AnswerPendingQuestion { question: pending, answer: UserAnswer { selected: if sel.is_empty() { vec![msg] } else { sel }, custom: None, note } });
        }
        self.busy = true;
        Some(UiCommand::SendUserMessage { text: msg })
    }

    fn parse_slash_cmd(&mut self, msg: &str) -> Option<Option<UiCommand>> {
        if !msg.starts_with('/') { return None; }
        let (cmd, rest) = msg.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((msg, ""));
        match cmd {
            "/setup" => { self.wizard.active = true; Some(None) }
            "/persona" => { self.persona_editor.active = true; Some(None) }
            "/tune" | "/clone" => { self.tune_modal.active = true; Some(None) }
            "/chats" => Some(Some(UiCommand::ManageChat(ChatUiAction::List))),
            "/new" => Some(Some(UiCommand::ManageChat(ChatUiAction::New((!rest.is_empty()).then(|| rest.into()))))),
            "/switch" if !rest.is_empty() => Some(Some(UiCommand::ManageChat(ChatUiAction::Switch(rest.into())))),
            "/rename" if !rest.is_empty() => Some(Some(UiCommand::ManageChat(ChatUiAction::Rename(rest.into())))),
            "/delete" if !rest.is_empty() => Some(Some(UiCommand::ManageChat(ChatUiAction::Delete(rest.into())))),
            "/attach" if !rest.is_empty() => Some(Some(UiCommand::ManageChat(ChatUiAction::Attach(PathBuf::from(rest))))),
            "/allow" if !rest.is_empty() => Some(Some(UiCommand::ManageChat(ChatUiAction::Allow(PathBuf::from(rest))))),
            _ => None,
        }
    }

    fn apply_tune_config(&mut self, cfg: &CloneTuneConfig) {
        self.clone_metrics.preset = cfg.preset.label().into();
        if cfg.paused { self.clone_metrics.state = "paused".into(); }
        else if self.clone_metrics.state == "paused" { self.clone_metrics.state = "idle".into(); }
    }
}
