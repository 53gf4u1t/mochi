use crate::clone_trainer::{CloneTuneMetrics, TrainerTelemetry};
use crate::config::{MochiConfig, UserSettings, load_persona};
use crate::auth::OauthTokens;
use crate::executor::ExecutorEvent;
use crate::ledger::LivingLedger;
use crate::llm::ResourceMeter;
use crate::companion::{ClarifyingQuestion, UserAnswer};
use crate::probe::ProbeSpec;
use crate::sandbox::PermissionDecision;
use crate::setup::{SetupReadiness, check_readiness};
use crate::setup_wizard::{ModelOption, WizardStep};
use crate::theme::Theme;
use crate::tui_toast::ToastItem;
pub use crate::tui_modals::{
    PaletteEntry, PendingPermissionView, SetupWizardState, handle_wizard_key, hydrate_chat_lines,
    palette_entries,
};
pub use crate::tui_sessions::SessionsModalState;
use std::collections::BTreeMap;
use std::sync::{Arc, atomic::AtomicBool};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveView { Chat = 0, Probes = 1, Clone = 2, Settings = 3 }
impl ActiveView {
    pub const ALL: [ActiveView; 4] = [Self::Chat, Self::Probes, Self::Clone, Self::Settings];
    pub fn label(self) -> &'static str {
        match self { Self::Chat => "1 Chat", Self::Probes => "2 Probes", Self::Clone => "3 Clone", Self::Settings => "4 Settings" }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFocus { Answer, Note, Nav }

#[derive(Debug, Clone)]
pub struct PendingEscalation {
    pub kind: String, pub probe_name: String, pub request_id: String,
    pub question: String, pub contradiction: String, pub cache_key: Option<String>, pub media_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum ChatUiAction {
    List, New(Option<String>), Switch(String), Rename(String), Delete(String), Attach(PathBuf), Allow(PathBuf),
    SwitchProjectConv { project_id: String, conv_id: String },
    NewInProject { project_id: String },
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    ChatLine(String), QuestionReady(ClarifyingQuestion), TurnForwarded(String),
    LedgerUpdated(LivingLedger), ProbesGenerated(Vec<ProbeSpec>), ExecEvent(ExecutorEvent),
    EscalationNeeded(PendingEscalation), PermissionNeeded(PendingPermissionView),
    ConversationLoaded { config: Box<MochiConfig>, chat_lines: Vec<String>, ledger: LivingLedger },
    SetupProgress(String), SetupFinished(SetupReadiness), SetupCatalogLoaded(Vec<ModelOption>), OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>),
    CloneTuneUpdate(TrainerTelemetry), ExecFinished(String), WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage { text: String },
    AnswerPendingQuestion { question: ClarifyingQuestion, answer: UserAnswer },
    ResolveEscalation { escalation: PendingEscalation, resolution: String, reasoning: String },
    ManageChat(ChatUiAction), ReplyPermission(PermissionDecision), RunSetupBootstrap, RunOAuthLogin { cancel: Arc<AtomicBool> }, FetchCatalog(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub view: ActiveView, pub chat_focus: ChatFocus, pub theme: Theme,
    pub chat_history: Vec<String>, pub input: String, pub note_input: String, pub option_cursor: usize,
    pub project_label: String, pub conv_label: String, pub project_id: Option<String>, pub conv_id: Option<String>, pub settings: UserSettings,
    pub config_path: PathBuf, pub data_dir: PathBuf, pub workspace_dir: PathBuf, pub persona_path: PathBuf, pub persona_text: String,
    pub ledger: LivingLedger, pub probe_badges: BTreeMap<String, String>, pub probes: Vec<ProbeSpec>,
    pub probe_cursor: usize, pub probes_focus_feed: bool,
    pub pending_question: Option<ClarifyingQuestion>, pub pending_escalation: Option<PendingEscalation>,
    pub esc_verdict: String, pub esc_note: String, pub esc_focus_note: bool, pub esc_deferred: bool,
    pub pending_permission: Option<PendingPermissionView>,
    pub executor_feed: Vec<String>, pub meter_line: String, pub busy: bool, pub status_whisper: String,
    pub active_error: Option<crate::http_retry::UiError>, pub pending_toasts: Vec<ToastItem>,
    pub wizard: SetupWizardState, pub clone_metrics: CloneTuneMetrics, pub loss_history: Vec<f32>,
    pub palette_open: bool, pub palette_query: String, pub palette_cursor: usize, pub sessions: SessionsModalState,
    pub settings_section: usize, pub settings_focus_ext: bool, pub ext_cursor: usize, pub editing_persona: bool, pub help_open: bool,
    pub quit_armed: bool, pub should_quit: bool,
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
        Self {
            view: ActiveView::Chat, chat_focus: ChatFocus::Answer, theme: Theme::load_global(),
            chat_history, input: String::new(), note_input: String::new(), option_cursor: 0,
            project_label: config.project_name.clone(), conv_label: format!("{} ({short_id})", config.conversation_title),
            project_id: config.project_id.clone(), conv_id: config.conversation_id.clone(),
            settings: settings.clone(), config_path: config_path.clone(), data_dir: data_dir.clone(),
            workspace_dir: config.workspace_dir.clone(),
            persona_path: config.persona_path.clone(), persona_text: load_persona(&config.persona_path),
            ledger, probe_badges: BTreeMap::new(), probes: Vec::new(), probe_cursor: 0, probes_focus_feed: false,
            pending_question: None, pending_escalation: None,
            esc_verdict: String::new(), esc_note: String::new(), esc_focus_note: false, esc_deferred: false,
            pending_permission: None,
            executor_feed: vec!["Idle — Specifier & parallel worktrees run automatically as you steer.".into()],
            meter_line: ResourceMeter::new(config.max_executor_turns, 200_000).format(),
            busy: false, status_whisper: "Ready — tell Mochi what you want to build or research.".into(),
            active_error: None, pending_toasts: Vec::new(),
            wizard: SetupWizardState::from_settings(settings, config_path, data_dir, !readiness.is_complete()),
            clone_metrics: CloneTuneMetrics::new(&settings.clone_tune), loss_history: Vec::new(),
            palette_open: false, palette_query: String::new(), palette_cursor: 0, sessions: SessionsModalState::default(),
            settings_section: 0, settings_focus_ext: false, ext_cursor: 0, editing_persona: false, help_open: false, quit_armed: false, should_quit: false,
        }
    }

    pub fn push_toast(&mut self, item: ToastItem) { self.pending_toasts.push(item); }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> {
        let mut out = std::mem::take(&mut self.pending_toasts);
        out.extend(self.wizard.drain_toasts());
        out
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::ChatLine(line) => self.chat_history.push(line),
            UiUpdate::QuestionReady(q) => {
                self.busy = false; self.active_error = None; self.option_cursor = 0; self.chat_focus = ChatFocus::Answer;
                self.chat_history.push(format!("Comp: {}", q.question));
                self.pending_question = Some(q);
            }
            UiUpdate::TurnForwarded(s) => {
                let first = s.lines().next().unwrap_or("turn forwarded");
                self.status_whisper = format!("Specifier synced: {first}");
                self.executor_feed.push(format!("Specifier<-Comp: {first}"));
            }
            UiUpdate::LedgerUpdated(l) => self.ledger = l,
            UiUpdate::ProbesGenerated(ps) => {
                for p in &ps { self.probe_badges.entry(p.name.clone()).or_insert_with(|| "PENDING".into()); }
                self.status_whisper = format!("{} Probe(s) compiled · parallel worktrees active", ps.len());
                self.probes = ps;
            }
            UiUpdate::ExecEvent(ev) => self.push_executor_event(&ev),
            UiUpdate::EscalationNeeded(esc) => {
                self.busy = false; self.esc_verdict.clear(); self.esc_note.clear(); self.esc_focus_note = false; self.esc_deferred = false;
                self.status_whisper = format!("Escalation pending ({}/{})", esc.probe_name, esc.request_id);
                self.pending_escalation = Some(esc);
            }
            UiUpdate::PermissionNeeded(v) => self.pending_permission = Some(v),
            UiUpdate::ConversationLoaded { config, chat_lines, ledger } => {
                self.busy = false; self.project_label = config.project_name;
                let sid = config.conversation_id.as_deref().map(|s| &s[..s.len().min(12)]).unwrap_or("local");
                self.conv_label = format!("{} ({sid})", config.conversation_title);
                self.project_id = config.project_id; self.conv_id = config.conversation_id; self.workspace_dir = config.workspace_dir;
                self.chat_history = chat_lines; self.ledger = ledger; self.view = ActiveView::Chat;
                self.probes.clear(); self.probe_badges.clear(); self.pending_question = None; self.pending_escalation = None;
            }
            UiUpdate::SetupProgress(msg) => self.wizard.push_log(msg),
            UiUpdate::SetupFinished(r) => {
                self.wizard.bootstrapping = false; self.wizard.readiness = r; self.wizard.step = WizardStep::Summary;
                self.push_toast(ToastItem::success("Runtime setup complete"));
                if self.wizard.readiness.is_complete() { self.status_whisper = "Setup complete — ready.".into(); }
            }
            UiUpdate::SetupCatalogLoaded(models) => self.wizard.apply_live_catalog(models),
            UiUpdate::OAuthCode(url, code) => self.wizard.apply_oauth_code(&url, &code),
            UiUpdate::OAuthDone(r) => { if let Ok(s) = self.wizard.apply_oauth_done(r) { self.settings = s; } }
            UiUpdate::CloneTuneUpdate(ev) => {
                self.clone_metrics.ingest(&ev);
                if let Some(loss) = self.clone_metrics.ema_loss.or(ev.loss) {
                    self.loss_history.push(loss);
                    if self.loss_history.len() > 160 { self.loss_history.remove(0); }
                }
            }
            UiUpdate::ExecFinished(msg) => { self.busy = false; self.status_whisper = msg.clone(); self.executor_feed.push(msg); }
            UiUpdate::WorkerError(err) => {
                self.busy = false;
                let ui_err = crate::http_retry::UiError::from_raw(&err);
                self.status_whisper = format!("{} — press Esc to dismiss", ui_err.title);
                self.active_error = Some(ui_err);
            }
        }
    }

    pub fn push_executor_event(&mut self, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => { self.meter_line = meter.clone(); format!("Turn {turn} · {meter}") }
            ExecutorEvent::BashExecuted { command, exit_code, timed_out } => format!("bash `{command}` -> exit={exit_code:?} timeout={timed_out}"),
            ExecutorEvent::ProbeFinished { probe_name, passed, cache_hits } => {
                let b = if *passed { "PASS" } else { "FAIL" }; self.probe_badges.insert(probe_name.clone(), b.into());
                format!("probe `{probe_name}` -> [{b}] (cache={cache_hits})")
            }
            ExecutorEvent::CircuitTripped { probe_name, request_id, streak } => {
                self.probe_badges.insert(probe_name.clone(), "APPEAL".into()); format!("circuit tripped `{probe_name}/{request_id}` ({streak})")
            }
            ExecutorEvent::AppealResolved { summary } => format!("appeal: {summary}"),
            ExecutorEvent::SelfPruned { turn, before_tokens, after_tokens, edit_number } => format!("kv-gc #{edit_number} turn {turn}: {before_tokens}->{after_tokens} tok"),
            ExecutorEvent::Compacted { count } => format!("emergency compacted (#{count})"),
            ExecutorEvent::ParseError { turn, error } => format!("turn {turn} retry: {error}"),
        };
        self.status_whisper = line.clone(); self.executor_feed.push(line);
        if self.executor_feed.len() > 200 { self.executor_feed.drain(..self.executor_feed.len() - 200); }
    }
}
