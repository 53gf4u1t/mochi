use crate::auth::OauthTokens;
use crate::clone_trainer::{CloneTuneMetrics, TrainerTelemetry};
use crate::companion::{ClarifyingQuestion, UserAnswer};
use crate::config::{MochiConfig, ModelRole, UserSettings, load_persona};
use crate::config_panes::ConfigPaneKind;
use crate::executor::ExecutorEvent;
use crate::ledger::LivingLedger;
use crate::llm::ResourceMeter;
use crate::model_picker::ModelPickerState;
use crate::probe::ProbeSpec;
use crate::sandbox::PermissionDecision;
use crate::setup::{SetupReadiness, check_readiness};
use crate::setup_wizard::{ModelOption, ProfileSubView, ProviderSubView, WizardStep};
use crate::theme::{Theme, ThemePalette};
pub use crate::tui_modals::{
    PaletteEntry, PendingPermissionView, SetupWizardState, handle_wizard_key, hydrate_chat_lines,
    hydrate_companion_session, hydrate_companion_session_with_meta,
    palette_entries,
};
pub use crate::tui_sessions::SessionsModalState;
use crate::tui_toast::ToastItem;
pub use crate::tui_workspace_tree::{
    ThreadDisplayEntry, ThreadTarget, TreeActivate, WorkspaceTreeState, load_thread_preview,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, atomic::AtomicBool};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveView {
    Chat = 0,
    Probes = 1,
    Clone = 2,
    Settings = 3,
}
impl ActiveView {
    pub const ALL: [ActiveView; 4] = [Self::Chat, Self::Probes, Self::Clone, Self::Settings];
    pub fn label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Probes => "Probes",
            Self::Clone => "Clone",
            Self::Settings => "Settings",
        }
    }
}

/// Modeless focus state inside the Chat view (zero mode traps — Composer is always live by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFocus {
    Composer,
    WorkspaceTree,
    ProgressRail,
    QuestionOptions,
    QuestionCustom,
    QuestionNote,
    Permission,
    ProviderError,
    EscalationVerdict,
    EscalationNote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsFocus {
    Sidebar,
    Detail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompanionPhase {
    #[default]
    Idle,
    Acknowledging,
    DraftingQuestion,
}

impl CompanionPhase {
    pub fn label(self) -> Option<&'static str> {
        match self {
            Self::Idle => None,
            Self::Acknowledging => Some("Companion thinking"),
            Self::DraftingQuestion => Some("Companion drafting question"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PipelinePhase {
    #[default]
    Idle,
    PlanningProbes,
    FastPathExecuting {
        summary: String,
    },
    FastPathReviewing {
        failing_count: usize,
    },
    HardeningProbes {
        total: usize,
        hardened: usize,
    },
    ExecutingWorktrees {
        total: usize,
        completed: usize,
        active_detail: String,
    },
    WaitingPermission {
        command: String,
    },
    WaitingEscalation {
        probe_name: String,
    },
}

impl PipelinePhase {
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::Idle => "Idle".into(),
            Self::PlanningProbes => "Planning".into(),
            Self::FastPathExecuting { .. } => "Fast Path".into(),
            Self::FastPathReviewing { failing_count } => format!("Reviewing ({failing_count})"),
            Self::HardeningProbes { total, hardened } => format!("Hardening {hardened}/{total}"),
            Self::ExecutingWorktrees {
                total, completed, ..
            } => format!("Worktrees {completed}/{total}"),
            Self::WaitingPermission { .. } => "Permission".into(),
            Self::WaitingEscalation { .. } => "Escalation".into(),
        }
    }

    pub fn activity_summary(&self) -> Option<String> {
        match self {
            Self::Idle => None,
            Self::PlanningProbes => Some("Specifier planning probes".into()),
            Self::FastPathExecuting { summary } => Some(if summary.is_empty() {
                "Fast path: running direct executor".into()
            } else {
                format!("Fast path: {summary}")
            }),
            Self::FastPathReviewing { failing_count } => Some(format!(
                "Fast path: reviewing {failing_count} failing probe(s)"
            )),
            Self::HardeningProbes { total, hardened } => Some(format!(
                "Hardening {total} probe(s) ({hardened}/{total} ready)"
            )),
            Self::ExecutingWorktrees {
                total,
                completed,
                active_detail,
            } => {
                let scope = if *total > 1 {
                    format!("Building ({completed}/{total} worktrees)")
                } else {
                    "Building".into()
                };
                if active_detail.is_empty() {
                    Some(scope)
                } else {
                    Some(format!("{scope} · {active_detail}"))
                }
            }
            Self::WaitingPermission { command } => {
                Some(format!("Waiting for permission: {command}"))
            }
            Self::WaitingEscalation { probe_name } => {
                Some(format!("Waiting for verdict on {probe_name}"))
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SlashEntry {
    pub cmd: &'static str,
    pub desc: &'static str,
    pub takes_arg: bool,
}

pub const SLASH_COMMANDS: &[SlashEntry] = &[
    SlashEntry {
        cmd: "/models",
        desc: "Assign per-role (provider, model) across connected providers",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/profile",
        desc: "Switch all 5 role models at once with a Model Profile",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/settings",
        desc: "Open Settings (Providers, Models, Clone, PERSONA, Extensions)",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/probes",
        desc: "Open Probes (LivingLedger, Hardening & Worktrees)",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/clone",
        desc: "Open Clone (Local QLoRA EMA Loss & Telemetry)",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/chat",
        desc: "Return to Chat stream",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/setup",
        desc: "Open 6-step Setup Wizard",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/sessions",
        desc: "Browse & switch projects or conversations",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/new",
        desc: "Start a new conversation (optional title)",
        takes_arg: true,
    },
    SlashEntry {
        cmd: "/rename",
        desc: "Rename current conversation",
        takes_arg: true,
    },
    SlashEntry {
        cmd: "/attach",
        desc: "Attach a file or image to this conversation",
        takes_arg: true,
    },
    SlashEntry {
        cmd: "/allow",
        desc: "Allow an external directory for this conversation",
        takes_arg: true,
    },
    SlashEntry {
        cmd: "/help",
        desc: "Show Keyboard Guide",
        takes_arg: false,
    },
    SlashEntry {
        cmd: "/quit",
        desc: "Exit Mochi cleanly",
        takes_arg: false,
    },
];

pub fn slash_entries(input: &str) -> Vec<SlashEntry> {
    let q = input.trim().to_ascii_lowercase();
    if q.is_empty() || q == "/" {
        return SLASH_COMMANDS.to_vec();
    }
    SLASH_COMMANDS
        .iter()
        .copied()
        .filter(|e| {
            e.cmd.starts_with(&q)
                || e.desc
                    .to_ascii_lowercase()
                    .contains(q.trim_start_matches('/'))
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct PendingEscalation {
    pub kind: String,
    pub probe_name: String,
    pub request_id: String,
    pub question: String,
    pub contradiction: String,
    pub cache_key: Option<String>,
    pub media_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum ChatUiAction {
    List,
    New(Option<String>),
    Switch(String),
    Rename(String),
    Delete(String),
    Attach(PathBuf),
    Allow(PathBuf),
    SwitchProjectConv { project_id: String, conv_id: String },
    NewInProject { project_id: String },
}

#[derive(Debug, Clone)]
pub enum RetryableAction {
    SendUserMessage(String),
    AnswerPendingQuestion {
        question: ClarifyingQuestion,
        answer: UserAnswer,
    },
    SpecifierTurn {
        turn_summary: String,
    },
}

#[derive(Debug, Clone)]
pub struct PendingProviderError {
    pub role: ModelRole,
    pub provider: String,
    pub model: String,
    pub error: String,
    pub retry_action: Option<RetryableAction>,
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    /// Conversation-scoped wrapper: discarded automatically if the user switched conversations.
    Scoped {
        conv_id: String,
        inner: Box<UiUpdate>,
    },
    ChatLine(String),
    ChatStreamDelta(String),
    PhaseMilestone(String),
    CompanionPhase(CompanionPhase),
    PipelinePhase(PipelinePhase),
    ProbeStageUpdated {
        probe_name: String,
        stage: String,
    },
    QuestionReady(ClarifyingQuestion),
    TurnForwarded(String),
    LedgerUpdated(LivingLedger),
    ProbesGenerated(Vec<ProbeSpec>),
    ExecEvent(ExecutorEvent),
    EscalationNeeded(PendingEscalation),
    PermissionNeeded(PendingPermissionView),
    ProviderError(PendingProviderError),
    ConversationLoaded {
        config: Box<MochiConfig>,
        chat_lines: Vec<String>,
        chat_timestamps: Vec<Option<String>>,
        pending_question: Option<ClarifyingQuestion>,
        ledger: LivingLedger,
    },
    SetupProgress(String),
    SetupFinished(SetupReadiness),
    SetupCatalogLoaded(Vec<ModelOption>),
    OAuthCode(String, String),
    OAuthDone(std::result::Result<OauthTokens, String>),
    CloneTuneUpdate(TrainerTelemetry),
    ExecFinished(String),
    ThreadMessageDone {
        target: ThreadTarget,
        reply: String,
    },
    WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage {
        text: String,
        sent_ms: u64,
    },
    SendThreadMessage {
        target: ThreadTarget,
        text: String,
        sent_ms: u64,
    },
    AnswerPendingQuestion {
        question: ClarifyingQuestion,
        answer: UserAnswer,
    },
    ResolveEscalation {
        escalation: PendingEscalation,
        resolution: String,
        reasoning: String,
    },
    RetrySpecifierTurn {
        turn_summary: String,
    },
    CancelActiveWork,
    ProviderSwitched,
    ManageChat(ChatUiAction),
    ReplyPermission(PermissionDecision),
    RunSetupBootstrap,
    RunOAuthLogin {
        cancel: Arc<AtomicBool>,
    },
    FetchCatalog(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub view: ActiveView,
    pub chat_focus: ChatFocus,
    pub pre_perm_focus: ChatFocus,
    pub theme: Theme,
    pub theme_palette: ThemePalette,
    pub theme_path: PathBuf,
    pub theme_cursor: usize,
    pub chat_history: Vec<String>,
    pub chat_timestamps: Vec<Option<String>>,
    pub chat_epoch: u64,
    pub streaming_reply: String,
    pub input: String,
    pub note_input: String,
    pub question_custom: String,
    pub option_cursor: usize,
    pub question_selected: BTreeSet<usize>,
    pub question_minimized: bool,
    pub perm_cursor: usize,
    pub slash_cursor: usize,
    pub slash_dismissed: bool,
    pub project_label: String,
    pub conv_label: String,
    pub project_id: Option<String>,
    pub conv_id: Option<String>,
    pub settings: UserSettings,
    pub config_path: PathBuf,
    pub data_dir: PathBuf,
    pub workspace_dir: PathBuf,
    pub persona_path: PathBuf,
    pub persona_text: String,
    pub ledger: LivingLedger,
    pub probe_badges: BTreeMap<String, String>,
    pub probe_stages: BTreeMap<String, String>,
    pub probes: Vec<ProbeSpec>,
    pub probe_cursor: usize,
    pub probes_focus_feed: bool,
    pub pending_question: Option<ClarifyingQuestion>,
    pub pending_escalation: Option<PendingEscalation>,
    pub esc_verdict: String,
    pub esc_note: String,
    pub esc_focus_note: bool,
    pub esc_deferred: bool,
    pub pending_permission: Option<PendingPermissionView>,
    pub pending_permissions: VecDeque<PendingPermissionView>,
    pub pending_provider_error: Option<PendingProviderError>,
    pub error_cursor: usize,
    pub executor_feed: Vec<String>,
    pub feed_seq: u64,
    pub meter_line: String,
    pub busy: bool,
    pub companion_phase: CompanionPhase,
    pub pipeline_phase: PipelinePhase,
    pub phase_started_at: Option<Instant>,
    pub spinner_tick: usize,
    pub status_whisper: String,
    pub active_error: Option<crate::http_retry::UiError>,
    pub pending_toasts: Vec<ToastItem>,
    pub wizard: SetupWizardState,
    pub quick_picker_open: bool,
    pub quick_picker: ModelPickerState,
    pub quick_picker_retry: Option<RetryableAction>,
    pub profile_modal_open: bool,
    pub profile_cursor: usize,
    pub profile_retry: Option<RetryableAction>,
    pub clone_metrics: CloneTuneMetrics,
    pub loss_history: Vec<f32>,
    pub palette_open: bool,
    pub palette_query: String,
    pub palette_cursor: usize,
    pub sessions: SessionsModalState,
    pub workspace_tree: WorkspaceTreeState,
    pub active_thread: ThreadTarget,
    pub zoomed_entries: Vec<ThreadDisplayEntry>,
    pub zoomed_epoch: u64,
    pub progress_cursor: usize,
    pub left_rail_open: bool,
    pub right_rail_open: bool,
    pub last_term_w: u16,
    pub settings_section: usize,
    pub settings_focus: SettingsFocus,
    pub general_cursor: usize,
    pub ext_cursor: usize,
    pub ext_subview: usize,
    pub ext_rev: u64,
    pub editing_persona: bool,
    pub help_open: bool,
    pub should_quit: bool,
}

impl AppState {
    pub fn from_config(
        config: &MochiConfig,
        settings: &UserSettings,
        config_path: PathBuf,
    ) -> Self {
        Self::from_config_with_data_dir(config, settings, config_path, UserSettings::data_dir())
    }

    pub fn from_config_with_data_dir(
        config: &MochiConfig,
        settings: &UserSettings,
        config_path: PathBuf,
        data_dir: PathBuf,
    ) -> Self {
        let ledger = LivingLedger::load(config.ledger_path()).unwrap_or_default();
        let (chat_history, chat_timestamps, pending_question) =
            hydrate_companion_session_with_meta(config, settings);
        let initial_chat_focus = if pending_question.is_some() {
            ChatFocus::QuestionOptions
        } else {
            ChatFocus::Composer
        };
        let short_id = config
            .conversation_id
            .as_deref()
            .map(|s| &s[..s.len().min(12)])
            .unwrap_or("local");
        let readiness = check_readiness(&config_path, &data_dir, settings);
        let quick_picker = ModelPickerState::from_settings(settings, None);
        let theme_path = config_path
            .parent()
            .map(|p| p.join("theme.json"))
            .unwrap_or_else(ThemePalette::file_path);
        let theme_palette = ThemePalette::load_or_default(&theme_path);
        let theme = theme_palette.to_theme();
        let theme_cursor = ThemePalette::presets()
            .iter()
            .position(|(p, _)| p.name.eq_ignore_ascii_case(&theme_palette.name))
            .unwrap_or(0);
        let mut workspace_tree = WorkspaceTreeState::default();
        workspace_tree.refresh(
            &data_dir,
            config.project_id.as_deref(),
            config.conversation_id.as_deref(),
        );
        Self {
            view: ActiveView::Chat,
            chat_focus: initial_chat_focus,
            pre_perm_focus: initial_chat_focus,
            theme,
            theme_palette,
            theme_path,
            theme_cursor,
            chat_history,
            chat_timestamps,
            chat_epoch: 0,
            streaming_reply: String::new(),
            input: String::new(),
            note_input: String::new(),
            question_custom: String::new(),
            option_cursor: 0,
            question_selected: BTreeSet::new(),
            question_minimized: false,
            perm_cursor: 0,
            slash_cursor: 0,
            slash_dismissed: false,
            project_label: config.project_name.clone(),
            conv_label: format!("{} ({short_id})", config.conversation_title),
            project_id: config.project_id.clone(),
            conv_id: config.conversation_id.clone(),
            settings: settings.clone(),
            config_path: config_path.clone(),
            data_dir: data_dir.clone(),
            workspace_dir: config.workspace_dir.clone(),
            persona_path: config.persona_path.clone(),
            persona_text: load_persona(&config.persona_path),
            ledger,
            probe_badges: BTreeMap::new(),
            probe_stages: BTreeMap::new(),
            probes: Vec::new(),
            probe_cursor: 0,
            probes_focus_feed: false,
            pending_question,
            pending_escalation: None,
            esc_verdict: String::new(),
            esc_note: String::new(),
            esc_focus_note: false,
            esc_deferred: false,
            pending_permission: None,
            pending_permissions: VecDeque::new(),
            pending_provider_error: None,
            error_cursor: 0,
            executor_feed: vec![
                "Idle — Specifier & parallel worktrees run automatically as you steer.".into(),
            ],
            feed_seq: 1,
            meter_line: ResourceMeter::new(config.max_executor_turns, 200_000).format(),
            busy: false,
            companion_phase: CompanionPhase::Idle,
            pipeline_phase: PipelinePhase::Idle,
            phase_started_at: None,
            spinner_tick: 0,
            status_whisper: "Ready — tell Mochi what you want to build or research.".into(),
            active_error: None,
            pending_toasts: Vec::new(),
            wizard: {
                let mut w = SetupWizardState::from_settings(
                    settings,
                    config_path,
                    data_dir,
                    !readiness.is_complete(),
                );
                w.workspace_dir = config.workspace_dir.clone();
                w
            },
            quick_picker_open: false,
            quick_picker,
            quick_picker_retry: None,
            profile_modal_open: false,
            profile_cursor: 0,
            profile_retry: None,
            clone_metrics: CloneTuneMetrics::new(&settings.clone_tune),
            loss_history: Vec::new(),
            palette_open: false,
            palette_query: String::new(),
            palette_cursor: 0,
            sessions: SessionsModalState::default(),
            workspace_tree,
            active_thread: ThreadTarget::Companion,
            zoomed_entries: Vec::new(),
            zoomed_epoch: 0,
            progress_cursor: 0,
            left_rail_open: settings.chat_left_rail,
            right_rail_open: settings.chat_right_rail,
            last_term_w: 132,
            settings_section: 0,
            settings_focus: SettingsFocus::Sidebar,
            general_cursor: 0,
            ext_cursor: 0,
            ext_subview: 0,
            ext_rev: 0,
            editing_persona: false,
            help_open: false,
            should_quit: false,
        }
    }

    pub fn settings_inline_pane_kind(&self) -> Option<ConfigPaneKind> {
        use crate::tui_views_extra::{
            SEC_CLONE, SEC_EXTENSIONS, SEC_PROFILES, SEC_PROVIDERS, SEC_RUNTIME, SEC_SEARCH,
        };
        match self.settings_section {
            SEC_PROVIDERS => Some(ConfigPaneKind::Providers),
            SEC_PROFILES => Some(ConfigPaneKind::Profiles),
            SEC_SEARCH => Some(ConfigPaneKind::Search),
            SEC_EXTENSIONS if self.ext_subview == 1 => Some(ConfigPaneKind::Extensions),
            SEC_CLONE => Some(ConfigPaneKind::Clone),
            SEC_RUNTIME => Some(ConfigPaneKind::Runtime),
            _ => None,
        }
    }

    pub fn settings_is_editing_text(&self) -> bool {
        use crate::tui_views_extra::{SEC_PERSONA, SEC_PROFILES, SEC_PROVIDERS, SEC_SEARCH};
        if self.view != ActiveView::Settings || self.settings_focus != SettingsFocus::Detail {
            return false;
        }
        match self.settings_section {
            SEC_PROVIDERS => self.wizard.provider_view == ProviderSubView::EditKey,
            SEC_PROFILES => matches!(self.wizard.profile_view, ProfileSubView::Create | ProfileSubView::Rename),
            SEC_SEARCH => self.wizard.search_view == ProviderSubView::EditKey,
            SEC_PERSONA => self.editing_persona,
            _ => false,
        }
    }

    pub fn settings_is_filtering_models(&self) -> bool {
        self.view == ActiveView::Settings
            && self.settings_focus == SettingsFocus::Detail
            && self.settings_section == crate::tui_views_extra::SEC_PROFILES
            && self.wizard.profile_view == ProfileSubView::EditModels
    }

    pub fn apply_theme_preset(&mut self, idx: usize) {
        let presets = ThemePalette::presets();
        let Some((pal, _)) = presets.get(idx) else { return; };
        self.theme_cursor = idx;
        self.theme_palette = pal.clone();
        self.theme = pal.to_theme();
        match pal.save_to(&self.theme_path) {
            Ok(()) => self.push_toast(ToastItem::success(format!("Theme: {}", pal.name))),
            Err(e) => self.push_toast(ToastItem::error("Failed to save theme", e.to_string())),
        }
    }

    pub fn turn_budget_label(&self) -> String {
        let ft = |n: usize| if n == 0 { "Unlimited".into() } else { format!("{n} turns") };
        if self.settings.max_specifier_turns == self.settings.max_executor_turns {
            ft(self.settings.max_executor_turns)
        } else {
            format!("Spec {} / Exec {}", self.settings.max_specifier_turns, self.settings.max_executor_turns)
        }
    }

    pub fn push_toast(&mut self, item: ToastItem) {
        self.pending_toasts.push(item);
    }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> {
        let mut out = std::mem::take(&mut self.pending_toasts);
        out.extend(self.wizard.drain_toasts());
        out
    }

    pub fn is_busy(&self) -> bool {
        self.companion_phase != CompanionPhase::Idle || self.pipeline_phase.is_active() || self.busy
    }

    pub fn slash_popover_open(&self) -> bool {
        self.view == ActiveView::Chat
            && self.chat_focus == ChatFocus::Composer
            && !self.slash_dismissed
            && self.input.starts_with('/')
            && !self.input.contains(' ')
            && !self.input.contains('\n')
            && !self.has_blocking_modal()
            && !self.has_inline_urgent_dock()
    }

    pub fn slash_matches(&self) -> Vec<SlashEntry> {
        slash_entries(&self.input)
    }

    pub fn has_inline_urgent_dock(&self) -> bool {
        self.pending_permission.is_some()
            || self.pending_provider_error.is_some()
            || (self.pending_escalation.is_some() && !self.esc_deferred)
    }

    pub fn active_question_expanded(&self) -> bool {
        self.pending_question.is_some()
            && !self.question_minimized
            && !self.has_inline_urgent_dock()
    }

    pub fn is_zoomed_thread(&self) -> bool {
        self.active_thread != ThreadTarget::Companion
    }

    pub fn should_show_left_rail(&self, tw: u16) -> bool {
        self.left_rail_open && tw >= 140
    }

    pub fn should_show_right_rail(&self, tw: u16) -> bool {
        self.right_rail_open
            && tw >= 104
            && (!self.is_home_screen() || !self.ledger.requirements.is_empty())
    }

    pub fn refresh_workspace_tree(&mut self) {
        self.workspace_tree.refresh(
            &self.data_dir,
            self.project_id.as_deref(),
            self.conv_id.as_deref(),
        );
    }

    pub fn zoom_thread(&mut self, target: ThreadTarget) {
        self.active_thread = target.clone();
        self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
        if target == ThreadTarget::Companion {
            self.zoomed_entries.clear();
            self.chat_focus = ChatFocus::Composer;
            return;
        }
        let store = crate::session::SessionStore::new(self.data_dir.clone());
        self.zoomed_entries = if let (Some(pid), Some(cid)) = (&self.project_id, &self.conv_id) {
            let path = target.transcript_path(&store, pid, cid);
            load_thread_preview(&path, &target.label())
        } else {
            Vec::new()
        };
        self.chat_focus = ChatFocus::Composer;
    }

    pub fn exit_thread_zoom(&mut self) {
        if self.is_zoomed_thread() {
            self.active_thread = ThreadTarget::Companion;
            self.zoomed_entries.clear();
            self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
            self.chat_focus = ChatFocus::Composer;
        }
    }

    pub fn cycle_chat_pane_focus(&mut self, backward: bool) {
        let mut order = vec![ChatFocus::Composer];
        if self.should_show_left_rail(self.last_term_w) {
            order.push(ChatFocus::WorkspaceTree);
        }
        if self.should_show_right_rail(self.last_term_w) {
            order.push(ChatFocus::ProgressRail);
        }
        if order.len() <= 1 {
            self.chat_focus = ChatFocus::Composer;
            return;
        }
        let cur = order.iter().position(|f| *f == self.chat_focus).unwrap_or(0);
        let next = if backward {
            (cur + order.len() - 1) % order.len()
        } else {
            (cur + 1) % order.len()
        };
        self.chat_focus = order[next];
    }

    pub fn is_home_screen(&self) -> bool {
        !self.is_zoomed_thread()
            && self.chat_history.is_empty()
            && self.streaming_reply.is_empty()
            && self.pending_question.is_none()
            && !self.has_inline_urgent_dock()
            && !self.is_busy()
    }

    pub fn activity_line(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(c) = self.companion_phase.label() {
            parts.push(c.to_string());
        }
        if let Some(p) = self.pipeline_phase.activity_summary() {
            parts.push(p);
        }
        if parts.is_empty() {
            return None;
        }
        let secs = self
            .phase_started_at
            .map(|t| t.elapsed().as_secs())
            .unwrap_or(0);
        Some(format!("{} · {secs}s", parts.join(" · ")))
    }

    fn sync_phase_clock(&mut self) {
        let active =
            self.companion_phase != CompanionPhase::Idle || self.pipeline_phase.is_active();
        if active && self.phase_started_at.is_none() {
            self.phase_started_at = Some(Instant::now());
        } else if !active {
            self.phase_started_at = None;
        }
        self.busy = active;
    }

    pub fn push_chat_line(&mut self, line: String, timestamp: Option<String>) {
        while self.chat_timestamps.len() < self.chat_history.len() {
            self.chat_timestamps.push(None);
        }
        self.chat_history.push(line);
        self.chat_timestamps.push(timestamp);
    }

    pub fn push_feed_line(&mut self, line: String) {
        if !line.starts_with("Idle ") && !line.starts_with("Idle —") {
            self.executor_feed
                .retain(|e| !e.starts_with("Idle ") && !e.starts_with("Idle —"));
        }
        self.executor_feed.push(line);
        if self.executor_feed.len() > 200 {
            self.executor_feed.drain(..self.executor_feed.len() - 200);
        }
        self.feed_seq = self.feed_seq.wrapping_add(1);
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::Scoped { conv_id, inner } => {
                if let Some(cur) = self.conv_id.as_deref()
                    && cur != conv_id
                {
                    return;
                }
                self.apply_update(*inner);
            }
            UiUpdate::ChatLine(line) => {
                self.streaming_reply.clear();
                self.push_chat_line(line, Some(crate::openai_types::format_utc_hm(crate::llm::now_unix_ms())));
            }
            UiUpdate::ChatStreamDelta(delta) => {
                self.streaming_reply.push_str(&delta);
            }
            UiUpdate::PhaseMilestone(msg) => self.chat_history.push(format!("Milestone: {msg}")),
            UiUpdate::CompanionPhase(ph) => {
                self.companion_phase = ph;
                self.sync_phase_clock();
            }
            UiUpdate::PipelinePhase(ph) => {
                self.pipeline_phase = ph;
                self.sync_phase_clock();
            }
            UiUpdate::ProbeStageUpdated { probe_name, stage } => {
                self.probe_stages.insert(probe_name, stage);
            }
            UiUpdate::QuestionReady(q) => {
                self.streaming_reply.clear();
                self.companion_phase = CompanionPhase::Idle;
                self.active_error = None;
                self.option_cursor = 0;
                self.question_selected.clear();
                self.question_custom.clear();
                self.note_input.clear();
                self.question_minimized = false;
                self.pending_question = Some(q);
                // Never steal keystrokes if user is mid-sentence typing in the bottom Composer!
                let user_mid_typing =
                    self.chat_focus == ChatFocus::Composer && !self.input.is_empty();
                if !user_mid_typing && !self.has_inline_urgent_dock() {
                    self.chat_focus = ChatFocus::QuestionOptions;
                }
                self.sync_phase_clock();
            }
            UiUpdate::TurnForwarded(s) => {
                let first = s.lines().next().unwrap_or("turn forwarded");
                self.status_whisper = format!("Specifier synced: {first}");
                self.push_feed_line(format!("Specifier<-Comp: {first}"));
            }
            UiUpdate::LedgerUpdated(l) => self.ledger = l,
            UiUpdate::ProbesGenerated(ps) => {
                for p in &ps {
                    self.probe_badges
                        .entry(p.name.clone())
                        .or_insert_with(|| "PENDING".into());
                    self.probe_stages
                        .entry(p.name.clone())
                        .or_insert_with(|| "COMPILED".into());
                }
                self.status_whisper =
                    format!("{} Probe(s) compiled · parallel worktrees active", ps.len());
                self.probes = ps;
                self.refresh_workspace_tree();
            }
            UiUpdate::ExecEvent(ev) => self.push_executor_event(&ev),
            UiUpdate::EscalationNeeded(esc) => {
                self.esc_verdict.clear();
                self.esc_note.clear();
                self.esc_focus_note = false;
                self.esc_deferred = false;
                self.status_whisper =
                    format!("Escalation pending ({}/{})", esc.probe_name, esc.request_id);
                self.pipeline_phase = PipelinePhase::WaitingEscalation {
                    probe_name: esc.probe_name.clone(),
                };
                self.probe_stages
                    .insert(esc.probe_name.clone(), "ESCALATED".into());
                self.pending_escalation = Some(esc);
                if self.pending_permission.is_none() {
                    self.chat_focus = ChatFocus::EscalationVerdict;
                }
                self.sync_phase_clock();
            }
            UiUpdate::PermissionNeeded(v) => {
                if self.pending_permission.is_some() {
                    self.pending_permissions.push_back(v);
                } else {
                    self.pre_perm_focus = if self.chat_focus == ChatFocus::Permission {
                        ChatFocus::Composer
                    } else {
                        self.chat_focus
                    };
                    self.perm_cursor = 0;
                    self.pipeline_phase = PipelinePhase::WaitingPermission {
                        command: v.command.chars().take(48).collect(),
                    };
                    self.pending_permission = Some(v);
                    self.chat_focus = ChatFocus::Permission;
                    self.sync_phase_clock();
                }
            }
            UiUpdate::ProviderError(err) => {
                self.streaming_reply.clear();
                self.companion_phase = CompanionPhase::Idle;
                self.pipeline_phase = PipelinePhase::Idle;
                let prov_lbl = UserSettings::provider_label_for(&err.provider);
                self.chat_history.push(format!(
                    "Sys: {} error ({} on {prov_lbl}): {}",
                    err.role.label(),
                    err.model,
                    err.error
                ));
                self.status_whisper = format!(
                    "{} failed on {prov_lbl} — change model, switch profile, or stop",
                    err.role.label()
                );
                self.active_error = None;
                self.error_cursor = 0;
                self.pending_provider_error = Some(err);
                if self.pending_permission.is_none() {
                    self.chat_focus = ChatFocus::ProviderError;
                }
                self.sync_phase_clock();
            }
            UiUpdate::ConversationLoaded {
                config,
                chat_lines,
                chat_timestamps,
                pending_question,
                ledger,
            } => {
                self.streaming_reply.clear();
                self.companion_phase = CompanionPhase::Idle;
                self.pipeline_phase = PipelinePhase::Idle;
                self.project_label = config.project_name;
                let sid = config
                    .conversation_id
                    .as_deref()
                    .map(|s| &s[..s.len().min(12)])
                    .unwrap_or("local");
                self.conv_label = format!("{} ({sid})", config.conversation_title);
                self.project_id = config.project_id;
                self.conv_id = config.conversation_id;
                self.workspace_dir = config.workspace_dir;
                self.chat_history = chat_lines;
                self.chat_timestamps = chat_timestamps;
                self.chat_epoch = self.chat_epoch.wrapping_add(1);
                self.ledger = ledger;
                self.view = ActiveView::Chat;
                self.probes.clear();
                self.probe_badges.clear();
                self.probe_stages.clear();
                self.executor_feed = vec![
                    "Idle — Specifier & parallel worktrees run automatically as you steer.".into(),
                ];
                self.feed_seq = self.feed_seq.wrapping_add(1);
                self.option_cursor = 0;
                self.question_selected.clear();
                self.question_custom.clear();
                self.note_input.clear();
                self.chat_focus = if pending_question.is_some() {
                    ChatFocus::QuestionOptions
                } else {
                    ChatFocus::Composer
                };
                self.pending_question = pending_question;
                self.pending_escalation = None;
                self.question_minimized = false;
                self.pending_provider_error = None;
                self.active_error = None;
                self.active_thread = ThreadTarget::Companion;
                self.zoomed_entries.clear();
                self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
                self.refresh_workspace_tree();
                self.sync_phase_clock();
            }
            UiUpdate::SetupProgress(msg) => self.wizard.push_log(msg),
            UiUpdate::SetupFinished(r) => {
                self.wizard.bootstrapping = false;
                self.wizard.readiness = r;
                self.wizard.step = WizardStep::Summary;
                self.push_toast(ToastItem::success("Runtime setup complete"));
                if self.wizard.readiness.is_complete() {
                    self.status_whisper = "Setup complete — ready.".into();
                }
            }
            UiUpdate::SetupCatalogLoaded(models) => {
                self.wizard.apply_live_catalog(models.clone());
                self.quick_picker.apply_live_catalog(models);
            }
            UiUpdate::OAuthCode(url, code) => self.wizard.apply_oauth_code(&url, &code),
            UiUpdate::OAuthDone(r) => {
                if let Ok(s) = self.wizard.apply_oauth_done(r) {
                    self.quick_picker.sync_from_settings(&s);
                    self.settings = s;
                }
            }
            UiUpdate::CloneTuneUpdate(ev) => {
                self.clone_metrics.ingest(&ev);
                if let Some(loss) = self.clone_metrics.ema_loss.or(ev.loss) {
                    self.loss_history.push(loss);
                    if self.loss_history.len() > 160 {
                        self.loss_history.remove(0);
                    }
                }
            }
            UiUpdate::ExecFinished(msg) => {
                self.pipeline_phase = PipelinePhase::Idle;
                self.status_whisper = msg.clone();
                self.push_feed_line(msg.clone());
                self.chat_history.push(format!("Milestone: ✓ {msg}"));
                self.refresh_workspace_tree();
                if self.is_zoomed_thread() {
                    let tgt = self.active_thread.clone();
                    self.zoom_thread(tgt);
                }
                if self.view != ActiveView::Chat {
                    self.push_toast(ToastItem::success(msg));
                }
                self.sync_phase_clock();
            }
            UiUpdate::ThreadMessageDone { target, reply } => {
                self.busy = false;
                if self.active_thread == target {
                    if !reply.trim().is_empty() {
                        self.zoomed_entries.push(ThreadDisplayEntry::Assistant {
                            role_label: target.label(),
                            text: reply,
                            timestamp: Some(crate::openai_types::format_utc_hm(crate::llm::now_unix_ms())),
                        });
                        self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
                    } else {
                        self.zoom_thread(target);
                    }
                }
                self.refresh_workspace_tree();
                self.sync_phase_clock();
            }
            UiUpdate::WorkerError(err) => {
                self.streaming_reply.clear();
                self.companion_phase = CompanionPhase::Idle;
                self.pipeline_phase = PipelinePhase::Idle;
                let ui_err = crate::http_retry::UiError::from_raw(&err);
                self.status_whisper = format!("{} — press Esc to dismiss", ui_err.title);
                self.active_error = Some(ui_err);
                self.sync_phase_clock();
            }
        }
    }

    pub fn push_executor_event(&mut self, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => {
                self.meter_line = meter.clone();
                if let PipelinePhase::ExecutingWorktrees { active_detail, .. } =
                    &mut self.pipeline_phase
                {
                    *active_detail = format!("Turn {turn}");
                }
                format!("Turn {turn} · {meter}")
            }
            ExecutorEvent::BashExecuted {
                command,
                exit_code,
                timed_out,
            } => {
                if let PipelinePhase::ExecutingWorktrees { active_detail, .. } =
                    &mut self.pipeline_phase
                {
                    let short: String = command.chars().take(36).collect();
                    *active_detail = format!("bash `{short}`");
                }
                format!("bash `{command}` -> exit={exit_code:?} timeout={timed_out}")
            }
            ExecutorEvent::ProbeFinished {
                probe_name,
                passed,
                cache_hits,
            } => {
                let b = if *passed { "PASS" } else { "FAIL" };
                self.probe_badges.insert(probe_name.clone(), b.into());
                self.probe_stages.insert(probe_name.clone(), b.into());
                format!("probe `{probe_name}` -> [{b}] (cache={cache_hits})")
            }
            ExecutorEvent::CircuitTripped {
                probe_name,
                request_id,
                streak,
            } => {
                self.probe_badges
                    .insert(probe_name.clone(), "APPEAL".into());
                self.probe_stages
                    .insert(probe_name.clone(), "APPEAL".into());
                format!("circuit tripped `{probe_name}/{request_id}` ({streak})")
            }
            ExecutorEvent::AppealResolved { summary } => format!("appeal: {summary}"),
            ExecutorEvent::SelfPruned {
                turn,
                before_tokens,
                after_tokens,
                edit_number,
            } => format!("kv-gc #{edit_number} turn {turn}: {before_tokens}->{after_tokens} tok"),
            ExecutorEvent::Compacted { count } => format!("emergency compacted (#{count})"),
            ExecutorEvent::ParseError { turn, error } => format!("turn {turn} retry: {error}"),
        };
        self.status_whisper = line.clone();
        self.push_feed_line(line);
    }
}
