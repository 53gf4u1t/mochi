use crate::{
    agent_runtime::{StepItem, StepStatus}, auth::OauthTokens, clone::JudgeEscalation,
    clone_trainer::{CloneTuneMetrics, TrainerTelemetry}, config::{MochiConfig, ModelRole, UserSettings, load_persona},
    config_panes::ConfigPaneKind, executor::ExecutorEvent, ledger::LivingLedger, llm::ResourceMeter,
    model_picker::ModelPickerState, models_cache::ModelOption, sandbox::PermissionDecision,
    setup::{SetupReadiness, check_readiness}, setup_wizard::{ProfileSubView, ProviderSubView, SetupWizardState, WizardStep},
    specifier::{ClarifyingQuestion, UserAnswer}, theme::{Theme, ThemePalette},
    tui_modals::{PendingPermissionView, hydrate_specifier_session_with_meta}, tui_sessions::SessionsModalState,
    tui_toast::ToastItem, tui_workspace_tree::{ThreadDisplayEntry, ThreadTarget, WorkspaceTreeState, load_thread_preview},
};
use std::{collections::{BTreeMap, BTreeSet, VecDeque}, path::PathBuf, sync::{Arc, atomic::AtomicBool}, time::Instant};

const IDLE_FEED: &str = "Idle — Specifier & parallel worktrees run automatically as you steer.";
pub const MAX_CHAT_HISTORY: usize = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveView { Chat = 0, Probes = 1, Clone = 2, Settings = 3 }
impl ActiveView {
    pub const ALL: [ActiveView; 4] = [Self::Chat, Self::Probes, Self::Clone, Self::Settings];
    pub fn label(self) -> &'static str { match self { Self::Chat => "Chat", Self::Probes => "Probes", Self::Clone => "Clone", Self::Settings => "Settings" } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFocus { Composer, WorkspaceTree, ProgressRail, QuestionOptions, QuestionCustom, QuestionNote, Permission, ProviderError, EscalationVerdict, EscalationNote }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsFocus { Sidebar, Detail }

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SpecifierPhase { #[default] Idle, Thinking, Hardening, Publishing { probe_name: String } }
impl SpecifierPhase {
    pub fn is_active(&self) -> bool { !matches!(self, Self::Idle) }
    pub fn label(&self) -> Option<String> {
        match self {
            Self::Idle => None, Self::Thinking => Some("Specifier thinking".into()),
            Self::Hardening => Some("Hardener reviewing Probe".into()), Self::Publishing { probe_name } => Some(format!("Publishing Probe `{probe_name}`")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PipelinePhase {
    #[default] Idle,
    ExecutingWorktrees { total: usize, completed: usize, active_detail: String },
    WaitingPermission { command: String }, WaitingEscalation { probe_name: String },
}
impl PipelinePhase {
    pub fn is_active(&self) -> bool { !matches!(self, Self::Idle) }
    pub fn short_label(&self) -> String {
        match self { Self::Idle => "Idle".into(), Self::ExecutingWorktrees { total, completed, .. } => format!("Worktrees {completed}/{total}"), Self::WaitingPermission { .. } => "Permission".into(), Self::WaitingEscalation { .. } => "Escalation".into() }
    }
    pub fn activity_summary(&self) -> Option<String> {
        match self {
            Self::Idle => None,
            Self::ExecutingWorktrees { total, completed, active_detail } => {
                let scope = if *total > 1 { format!("Building ({completed}/{total} worktrees)") } else { "Building".into() };
                Some(if active_detail.is_empty() { scope } else { format!("{scope} · {active_detail}") })
            }
            Self::WaitingPermission { command } => Some(format!("Waiting for permission: {command}")),
            Self::WaitingEscalation { probe_name } => Some(format!("Waiting for verdict on {probe_name}")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SlashEntry { pub cmd: &'static str, pub desc: &'static str, pub takes_arg: bool }
const fn se(cmd: &'static str, desc: &'static str, takes_arg: bool) -> SlashEntry { SlashEntry { cmd, desc, takes_arg } }
pub const SLASH_COMMANDS: &[SlashEntry] = &[
    se("/models", "Assign per-role (provider, model) across connected providers", false),
    se("/profile", "Switch all 5 role models at once with a Model Profile", false),
    se("/settings", "Open Settings (Providers, Models, Clone, PERSONA, Extensions)", false),
    se("/probes", "Open Probes (LivingLedger, Hardening & Worktrees)", false),
    se("/clone", "Open Clone (Local QLoRA EMA Loss & Telemetry)", false),
    se("/chat", "Return to Chat stream", false),
    se("/setup", "Open 7-step Setup Wizard", false),
    se("/sessions", "Browse & switch projects or conversations", false),
    se("/new", "Start a new conversation (optional title)", true),
    se("/rename", "Rename current conversation", true),
    se("/attach", "Attach a file or image to this conversation", true),
    se("/allow", "Allow an external directory for this conversation", true),
    se("/allow-net", "Toggle localhost & outbound network access for this project", false),
    se("/stats", "Open Usage Statistics, 52-week Heatmap & Shareable Cards", false),
    se("/report", "View Verified Result Report / Walk-through & Live Verify", false),
    se("/learn", "Distill session corrections & setup lessons into persistent skills", true),
    se("/help", "Show Keyboard Guide", false),
    se("/quit", "Exit Mochi cleanly", false),
];
pub fn slash_entries(input: &str) -> Vec<SlashEntry> {
    let q = input.trim().to_ascii_lowercase();
    if q.is_empty() || q == "/" { return SLASH_COMMANDS.to_vec(); }
    let bare = q.trim_start_matches('/');
    SLASH_COMMANDS.iter().copied().filter(|e| e.cmd.starts_with(&q) || e.desc.to_ascii_lowercase().contains(bare)).collect()
}

#[derive(Debug, Clone)]
pub enum ChatUiAction {
    List, New(Option<String>), Switch(String), Rename(String), Delete(String), Attach(PathBuf), Allow(PathBuf),
    SwitchProjectConv { project_id: String, conv_id: String }, NewInProject { project_id: String },
}
#[derive(Debug, Clone)]
pub enum RetryableAction { SendUserMessage(String), AnswerPendingQuestion { question: ClarifyingQuestion, answer: UserAnswer } }
#[derive(Debug, Clone)]
pub struct PendingProviderError { pub role: ModelRole, pub provider: String, pub model: String, pub error: String, pub retry_action: Option<RetryableAction> }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEntry { pub line: String, pub timestamp: Option<String> }
impl ChatEntry { pub fn new(line: impl Into<String>, timestamp: Option<String>) -> Self { Self { line: line.into(), timestamp } } }
#[derive(Debug, Clone)]
pub struct ExtRowData {
    pub kind: &'static str, pub enabled: bool, pub untrusted: bool, pub name: String,
    pub agents: Vec<crate::ext_router::AgentRole>, pub plugin_counts: Option<(usize, usize)>, pub source: String, pub description: String,
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    Scoped { conv_id: String, inner: Box<UiUpdate> },
    ChatLine(String), ChatStreamDelta(String), PhaseMilestone(String),
    SpecifierPhase(SpecifierPhase), PipelinePhase(PipelinePhase),
    ProbeStageUpdated { probe_name: String, stage: String }, StepsUpdated { target: String, steps: Vec<StepItem> },
    ProbePublished { probe_name: String, is_update: bool }, QuestionReady(ClarifyingQuestion), LedgerUpdated(LivingLedger),
    ExecEvent { probe_name: String, event: ExecutorEvent },
    ExecutorFinished { probe_name: String, passed: bool, merged: bool, summary: String },
    EscalationNeeded(JudgeEscalation), PermissionNeeded(PendingPermissionView), ProviderError(PendingProviderError),
    ConversationLoaded { config: Box<MochiConfig>, chat_entries: Vec<ChatEntry>, pending_question: Option<ClarifyingQuestion>, ledger: LivingLedger },
    SetupProgress(String), SetupFinished(SetupReadiness), SetupCatalogLoaded(Vec<ModelOption>), ReadinessLoaded(SetupReadiness),
    ExtDataLoaded { rev: u64, rows: Vec<ExtRowData>, git_commits: usize },
    ExtSynced { rev: u64, summary: std::result::Result<String, String> },
    SessionsLoaded(Vec<crate::tui_sessions::SessionItem>),
    OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>),
    CloneTuneUpdate(TrainerTelemetry), ExecFinished(String),
    StatsLoaded(std::result::Result<Box<crate::usage_stats::UsageReport>, String>),
    StatsExported(std::result::Result<PathBuf, String>),
    ReportLoaded(std::result::Result<Option<Box<crate::report::WalkthroughReport>>, String>),
    ReportReady(Box<crate::report::WalkthroughReport>),
    ReportVerified(std::result::Result<crate::report::LiveVerifyReport, String>),
    ReportExported(std::result::Result<PathBuf, String>),
    NetworkAllowanceUpdated(std::result::Result<bool, String>),
    ThreadMessageDone { target: ThreadTarget, reply: String }, WorkerError(String),
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendUserMessage { text: String, sent_ms: u64 },
    SendThreadMessage { target: ThreadTarget, text: String, sent_ms: u64 },
    AnswerPendingQuestion { question: ClarifyingQuestion, answer: UserAnswer },
    ResolveEscalation { escalation: JudgeEscalation, resolution: String, reasoning: String },
    CancelActiveWork, ProviderSwitched, ManageChat(ChatUiAction), ReplyPermission(PermissionDecision),
    RunSetupBootstrap, RunOAuthLogin { cancel: Arc<AtomicBool> }, FetchCatalog(Vec<String>),
    RefreshReadiness, RefreshExtData { rev: u64 }, RefreshSessions,
    SyncExtensions { ok_prefix: Option<String>, rev: u64 }, RunLearn { focus: Option<String>, rev: u64 },
    LoadStats { range: crate::usage_stats::UsageRange, project_only: bool },
    ExportStatsCard { range: crate::usage_stats::UsageRange, project_only: bool, open_after: bool },
    LoadLatestReport, VerifyLatestReport, ExportLatestReport, OpenPath(PathBuf), ToggleProjectNetwork,
}

#[derive(Debug, Clone, Default)]
pub struct StatsModalState {
    pub open: bool, pub loading: bool, pub range: crate::usage_stats::UsageRange, pub project_only: bool,
    pub report: Option<crate::usage_stats::UsageReport>, pub cursor_week: usize, pub cursor_day: usize,
    pub last_exported_path: Option<PathBuf>, pub error: Option<String>,
}
#[derive(Debug, Clone, Default)]
pub struct ReportModalState {
    pub open: bool, pub loading: bool, pub verifying: bool,
    pub report: Option<crate::report::WalkthroughReport>, pub live_verify: Option<crate::report::LiveVerifyReport>,
    pub last_exported_path: Option<PathBuf>, pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub view: ActiveView, pub chat_focus: ChatFocus, pub pre_perm_focus: ChatFocus,
    pub theme: Theme, pub theme_palette: ThemePalette, pub theme_path: PathBuf, pub theme_cursor: usize,
    pub chat_history: Vec<ChatEntry>, pub chat_epoch: u64,
    pub streaming_reply: String, pub input: String, pub note_input: String, pub question_custom: String,
    pub option_cursor: usize, pub question_selected: BTreeSet<usize>, pub question_minimized: bool,
    pub perm_cursor: usize, pub slash_cursor: usize, pub slash_dismissed: bool,
    pub project_label: String, pub conv_label: String, pub project_id: Option<String>, pub conv_id: Option<String>,
    pub settings: UserSettings, pub config_path: PathBuf, pub data_dir: PathBuf, pub workspace_dir: PathBuf,
    pub persona_path: PathBuf, pub persona_text: String,
    pub ledger: LivingLedger, pub probe_stages: BTreeMap<String, String>,
    pub step_checklists: BTreeMap<String, Vec<StepItem>>, pub active_executors: usize,
    pub probe_count: usize, pub probe_cursor: usize, pub probes_focus_feed: bool,
    pub pending_question: Option<ClarifyingQuestion>, pub pending_escalation: Option<JudgeEscalation>,
    pub esc_verdict: String, pub esc_note: String, pub esc_focus_note: bool, pub esc_deferred: bool,
    pub pending_permission: Option<PendingPermissionView>, pub pending_permissions: VecDeque<PendingPermissionView>,
    pub pending_provider_error: Option<PendingProviderError>, pub error_cursor: usize,
    pub executor_feed: Vec<String>, pub feed_seq: u64, pub meter_line: String,
    pub busy: bool, pub specifier_phase: SpecifierPhase, pub pipeline_phase: PipelinePhase,
    pub phase_started_at: Option<Instant>, pub spinner_tick: usize,
    pub active_error: Option<crate::http_retry::UiError>, pub pending_toasts: Vec<ToastItem>,
    pub wizard: SetupWizardState, pub quick_picker_open: bool, pub quick_picker: ModelPickerState,
    pub quick_picker_retry: Option<RetryableAction>, pub profile_modal_open: bool, pub profile_cursor: usize,
    pub profile_retry: Option<RetryableAction>, pub clone_metrics: CloneTuneMetrics, pub loss_history: Vec<f32>,
    pub palette_open: bool, pub palette_query: String, pub palette_cursor: usize,
    pub sessions: SessionsModalState, pub workspace_tree: WorkspaceTreeState,
    pub active_thread: ThreadTarget, pub zoomed_entries: Vec<ThreadDisplayEntry>, pub zoomed_epoch: u64,
    pub progress_cursor: usize, pub left_rail_open: bool, pub right_rail_open: bool, pub last_term_w: u16,
    pub settings_section: usize, pub settings_focus: SettingsFocus, pub general_cursor: usize,
    pub ext_cursor: usize, pub ext_subview: usize, pub ext_rev: u64,
    pub ext_rows: Vec<ExtRowData>, pub ext_git_commits: usize, pub cached_readiness: SetupReadiness,
    pub editing_persona: bool, pub help_open: bool, pub should_quit: bool,
    pub stats_modal: StatsModalState, pub report_modal: ReportModalState, pub project_allow_network: bool,
}

fn conv_label_for(config: &MochiConfig) -> String {
    let sid = config.conversation_id.as_deref().map_or("local", |s| &s[..s.len().min(12)]);
    format!("{} ({sid})", config.conversation_title)
}

impl AppState {
    pub fn from_config(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf) -> Self {
        Self::from_config_with_data_dir(config, settings, config_path, UserSettings::data_dir())
    }
    pub fn from_config_with_data_dir(config: &MochiConfig, settings: &UserSettings, config_path: PathBuf, data_dir: PathBuf) -> Self {
        let (ledger, (chat_history, pending_question)) = (LivingLedger::load(config.ledger_path()).unwrap_or_default(), hydrate_specifier_session_with_meta(config, settings));
        let init_focus = if pending_question.is_some() { ChatFocus::QuestionOptions } else { ChatFocus::Composer };
        let (readiness, quick_picker) = (check_readiness(&config_path, &data_dir, settings), ModelPickerState::from_settings(settings, None));
        let theme_path = config_path.parent().map_or_else(ThemePalette::file_path, |p| p.join("theme.json"));
        let theme_palette = ThemePalette::load_or_default(&theme_path);
        let (theme, theme_cursor) = (theme_palette.to_theme(), ThemePalette::presets().iter().position(|(p, _)| p.name.eq_ignore_ascii_case(&theme_palette.name)).unwrap_or(0));
        let mut workspace_tree = WorkspaceTreeState::default();
        workspace_tree.refresh(&data_dir, config.project_id.as_deref(), config.conversation_id.as_deref());
        let mut wizard = SetupWizardState::from_settings(settings, config_path.clone(), data_dir.clone(), !readiness.is_complete());
        wizard.workspace_dir = config.workspace_dir.clone();
        Self {
            view: ActiveView::Chat, chat_focus: init_focus, pre_perm_focus: init_focus,
            theme, theme_palette, theme_path, theme_cursor, chat_history, chat_epoch: 0,
            streaming_reply: String::new(), input: String::new(), note_input: String::new(), question_custom: String::new(),
            option_cursor: 0, question_selected: BTreeSet::new(), question_minimized: false, perm_cursor: 0, slash_cursor: 0, slash_dismissed: false,
            project_label: config.project_name.clone(), conv_label: conv_label_for(config), project_id: config.project_id.clone(), conv_id: config.conversation_id.clone(),
            settings: settings.clone(), config_path, data_dir, workspace_dir: config.workspace_dir.clone(),
            persona_path: config.persona_path.clone(), persona_text: load_persona(&config.persona_path),
            ledger, probe_stages: BTreeMap::new(), step_checklists: BTreeMap::new(), active_executors: 0, probe_count: 0, probe_cursor: 0, probes_focus_feed: false,
            pending_question, pending_escalation: None, esc_verdict: String::new(), esc_note: String::new(), esc_focus_note: false, esc_deferred: false,
            pending_permission: None, pending_permissions: VecDeque::new(), pending_provider_error: None, error_cursor: 0,
            executor_feed: vec![IDLE_FEED.into()], feed_seq: 1, meter_line: ResourceMeter::new(config.max_executor_turns, 200_000).format(),
            busy: false, specifier_phase: SpecifierPhase::Idle, pipeline_phase: PipelinePhase::Idle, phase_started_at: None, spinner_tick: 0,
            active_error: None, pending_toasts: Vec::new(), wizard, quick_picker_open: false, quick_picker, quick_picker_retry: None,
            profile_modal_open: false, profile_cursor: 0, profile_retry: None, clone_metrics: CloneTuneMetrics::new(&settings.clone_tune), loss_history: Vec::new(),
            palette_open: false, palette_query: String::new(), palette_cursor: 0, sessions: SessionsModalState::default(), workspace_tree,
            active_thread: ThreadTarget::Specifier, zoomed_entries: Vec::new(), zoomed_epoch: 0, progress_cursor: 0,
            left_rail_open: true, right_rail_open: true, last_term_w: 132, settings_section: 0, settings_focus: SettingsFocus::Sidebar, general_cursor: 0,
            ext_cursor: 0, ext_subview: 0, ext_rev: 0, ext_rows: Vec::new(), ext_git_commits: 0, cached_readiness: readiness,
            editing_persona: false, help_open: false, should_quit: false,
            stats_modal: StatsModalState { cursor_week: crate::usage_stats::HEATMAP_WEEKS.saturating_sub(1), ..Default::default() },
            report_modal: ReportModalState::default(), project_allow_network: config.allow_network,
        }
    }

    pub fn settings_inline_pane_kind(&self) -> Option<ConfigPaneKind> {
        use crate::tui_views_extra::{SEC_CLONE, SEC_EXTENSIONS, SEC_PROFILES, SEC_PROVIDERS, SEC_RUNTIME, SEC_SEARCH};
        match self.settings_section {
            SEC_PROVIDERS => Some(ConfigPaneKind::Providers), SEC_PROFILES => Some(ConfigPaneKind::Profiles), SEC_SEARCH => Some(ConfigPaneKind::Search),
            SEC_EXTENSIONS if self.ext_subview == 1 => Some(ConfigPaneKind::Extensions), SEC_CLONE => Some(ConfigPaneKind::Clone), SEC_RUNTIME => Some(ConfigPaneKind::Runtime), _ => None,
        }
    }
    pub fn settings_is_editing_text(&self) -> bool {
        use crate::tui_views_extra::{SEC_PERSONA, SEC_PROFILES, SEC_PROVIDERS, SEC_SEARCH};
        if self.view != ActiveView::Settings || self.settings_focus != SettingsFocus::Detail { return false; }
        match self.settings_section {
            SEC_PROVIDERS => self.wizard.provider_view == ProviderSubView::EditKey,
            SEC_PROFILES => matches!(self.wizard.profile_view, ProfileSubView::Create | ProfileSubView::Rename),
            SEC_SEARCH => self.wizard.search_view == ProviderSubView::EditKey, SEC_PERSONA => self.editing_persona, _ => false,
        }
    }
    pub fn settings_is_filtering_models(&self) -> bool {
        self.view == ActiveView::Settings && self.settings_focus == SettingsFocus::Detail
            && self.settings_section == crate::tui_views_extra::SEC_PROFILES && self.wizard.profile_view == ProfileSubView::EditModels
    }
    pub fn apply_theme_preset(&mut self, idx: usize) {
        let presets = ThemePalette::presets();
        let Some((pal, _)) = presets.get(idx) else { return; };
        self.theme_cursor = idx; self.theme_palette = pal.clone(); self.theme = pal.to_theme();
        match pal.save_to(&self.theme_path) {
            Ok(()) => self.push_toast(ToastItem::success(format!("Theme: {}", pal.name))),
            Err(e) => self.push_toast(ToastItem::error("Failed to save theme", e.to_string())),
        }
    }
    pub fn turn_budget_label(&self) -> String {
        let ft = |n: usize| if n == 0 { "Unlimited".into() } else { format!("{n} turns") };
        if self.settings.max_specifier_turns == self.settings.max_executor_turns { ft(self.settings.max_executor_turns) }
        else { format!("Spec {} / Exec {}", self.settings.max_specifier_turns, self.settings.max_executor_turns) }
    }
    pub fn push_toast(&mut self, item: ToastItem) { self.pending_toasts.push(item); }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> { let mut out = std::mem::take(&mut self.pending_toasts); out.extend(self.wizard.drain_toasts()); out }
    pub fn is_busy(&self) -> bool { self.specifier_phase.is_active() || self.pipeline_phase.is_active() || self.busy }
    pub fn slash_matches(&self) -> Vec<SlashEntry> { slash_entries(&self.input) }
    pub fn is_zoomed_thread(&self) -> bool { self.active_thread != ThreadTarget::Specifier }
    pub fn should_show_left_rail(&self, tw: u16) -> bool { self.left_rail_open && tw >= 140 }
    pub fn should_show_right_rail(&self, tw: u16) -> bool { self.right_rail_open && tw >= 104 && (!self.is_home_screen() || !self.ledger.requirements.is_empty()) }
    pub fn slash_popover_open(&self) -> bool {
        self.view == ActiveView::Chat && self.chat_focus == ChatFocus::Composer && !self.slash_dismissed
            && self.input.starts_with('/') && !self.input.contains(' ') && !self.input.contains('\n') && !self.has_blocking_modal() && !self.has_inline_urgent_dock()
    }
    pub fn has_inline_urgent_dock(&self) -> bool { self.pending_permission.is_some() || self.pending_provider_error.is_some() || (self.pending_escalation.is_some() && !self.esc_deferred) }
    pub fn active_question_expanded(&self) -> bool { self.pending_question.is_some() && !self.question_minimized && !self.has_inline_urgent_dock() }
    pub fn refresh_workspace_tree(&mut self) { self.workspace_tree.refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref()); }
    pub fn exit_thread_zoom(&mut self) { if self.is_zoomed_thread() { self.zoom_thread(ThreadTarget::Specifier); } }
    pub fn zoom_thread(&mut self, target: ThreadTarget) {
        self.active_thread = target.clone(); self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1); self.chat_focus = ChatFocus::Composer;
        if target == ThreadTarget::Specifier { self.zoomed_entries.clear(); return; }
        let store = crate::session::SessionStore::new(self.data_dir.clone());
        self.zoomed_entries = match (&self.project_id, &self.conv_id) { (Some(pid), Some(cid)) => load_thread_preview(&target.transcript_path(&store, pid, cid), &target.label()), _ => Vec::new() };
    }
    pub fn cycle_chat_pane_focus(&mut self, backward: bool) {
        let mut order = vec![ChatFocus::Composer];
        if self.should_show_left_rail(self.last_term_w) { order.push(ChatFocus::WorkspaceTree); }
        if self.should_show_right_rail(self.last_term_w) { order.push(ChatFocus::ProgressRail); }
        if order.len() <= 1 { self.chat_focus = ChatFocus::Composer; return; }
        let cur = order.iter().position(|f| *f == self.chat_focus).unwrap_or(0);
        self.chat_focus = order[if backward { (cur + order.len() - 1) % order.len() } else { (cur + 1) % order.len() }];
    }
    pub fn is_home_screen(&self) -> bool {
        !self.is_zoomed_thread() && self.chat_history.is_empty() && self.streaming_reply.is_empty() && self.pending_question.is_none() && !self.has_inline_urgent_dock() && !self.is_busy()
    }
    pub fn activity_line(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(s) = self.specifier_phase.label() { parts.push(s); }
        if let Some(p) = self.pipeline_phase.activity_summary() { parts.push(p); }
        (!parts.is_empty()).then(|| format!("{} · {}s", parts.join(" · "), self.phase_started_at.map_or(0, |t| t.elapsed().as_secs())))
    }
    pub(crate) fn reset_question_inputs(&mut self) { self.option_cursor = 0; self.question_selected.clear(); self.question_custom.clear(); self.note_input.clear(); self.question_minimized = false; }
    pub(crate) fn clear_transient_work(&mut self) { self.streaming_reply.clear(); self.specifier_phase = SpecifierPhase::Idle; self.pipeline_phase = PipelinePhase::Idle; self.active_executors = 0; }
    fn sync_phase_clock(&mut self) {
        let active = self.specifier_phase.is_active() || self.pipeline_phase.is_active();
        if active && self.phase_started_at.is_none() { self.phase_started_at = Some(Instant::now()); } else if !active { self.phase_started_at = None; }
        self.busy = active;
    }
    pub fn push_chat_line(&mut self, line: String, timestamp: Option<String>) {
        self.chat_history.push(ChatEntry::new(line, timestamp));
        if self.chat_history.len() > MAX_CHAT_HISTORY { self.chat_history.drain(..(self.chat_history.len() - MAX_CHAT_HISTORY)); self.chat_epoch = self.chat_epoch.wrapping_add(1); }
    }
    pub fn push_feed_line(&mut self, line: String) {
        if !line.starts_with("Idle ") && !line.starts_with("Idle —") { self.executor_feed.retain(|e| !e.starts_with("Idle ") && !e.starts_with("Idle —")); }
        self.executor_feed.push(line);
        if self.executor_feed.len() > 200 { self.executor_feed.drain(..self.executor_feed.len() - 200); }
        self.feed_seq = self.feed_seq.wrapping_add(1);
    }

    pub fn apply_update(&mut self, upd: UiUpdate) {
        match upd {
            UiUpdate::Scoped { conv_id, inner } => if self.conv_id.as_deref().is_none_or(|cur| cur == conv_id.as_str()) { self.apply_update(*inner); },
            UiUpdate::ChatLine(line) => { self.streaming_reply.clear(); self.push_chat_line(line, Some(crate::openai_types::format_utc_hm(crate::llm::now_unix_ms()))); }
            UiUpdate::ChatStreamDelta(delta) => self.streaming_reply.push_str(&delta),
            UiUpdate::PhaseMilestone(msg) => self.push_chat_line(format!("Milestone: {msg}"), None),
            UiUpdate::SpecifierPhase(ph) => { self.specifier_phase = ph; self.sync_phase_clock(); }
            UiUpdate::PipelinePhase(ph) => { self.pipeline_phase = ph; self.sync_phase_clock(); }
            UiUpdate::ProbeStageUpdated { probe_name, stage } => { self.probe_stages.insert(probe_name, stage); }
            UiUpdate::StepsUpdated { target, steps } => { self.step_checklists.insert(target, steps); }
            UiUpdate::ProbePublished { probe_name, is_update } => {
                self.probe_stages.insert(probe_name.clone(), "RUNNING".into());
                if !is_update { self.active_executors = self.active_executors.saturating_add(1); }
                self.probe_count = self.probe_count.max(self.probe_stages.len());
                let completed = self.probe_stages.values().filter(|s| *s == "PASS").count();
                self.pipeline_phase = PipelinePhase::ExecutingWorktrees { total: self.probe_count.max(1), completed, active_detail: format!("`{probe_name}` {}", if is_update { "updated" } else { "started" }) };
                self.push_feed_line(format!("Specifier: {} Probe `{probe_name}` -> Executor running", if is_update { "updated" } else { "published" }));
                self.refresh_workspace_tree(); self.sync_phase_clock();
            }
            UiUpdate::QuestionReady(q) => {
                self.streaming_reply.clear(); self.specifier_phase = SpecifierPhase::Idle; self.active_error = None;
                self.reset_question_inputs(); self.pending_question = Some(q);
                if !(self.chat_focus == ChatFocus::Composer && !self.input.is_empty()) && !self.has_inline_urgent_dock() { self.chat_focus = ChatFocus::QuestionOptions; }
                self.sync_phase_clock();
            }
            UiUpdate::LedgerUpdated(l) => { self.probe_count = self.probe_count.max(l.requirements.len()); self.ledger = l; }
            UiUpdate::ExecEvent { probe_name, event } => self.push_executor_event(&probe_name, &event),
            UiUpdate::ExecutorFinished { probe_name, passed, merged, summary } => {
                self.active_executors = self.active_executors.saturating_sub(1);
                self.probe_stages.insert(probe_name.clone(), if passed { "PASS" } else { "BLOCKED" }.into());
                let completed = self.probe_stages.values().filter(|s| *s == "PASS").count();
                self.pipeline_phase = if self.active_executors == 0 { PipelinePhase::Idle } else {
                    PipelinePhase::ExecutingWorktrees { total: self.probe_count.max(1), completed, active_detail: format!("{probe_name} {}", if passed { "passed" } else { "blocked" }) }
                };
                self.push_feed_line(format!("{} [{probe_name}] {summary}", if passed { if merged { "✓" } else { "⚠" } } else { "✗" }));
                self.refresh_workspace_tree();
                if self.is_zoomed_thread() { self.zoom_thread(self.active_thread.clone()); }
                self.sync_phase_clock();
            }
            UiUpdate::EscalationNeeded(esc) => {
                self.esc_verdict.clear(); self.esc_note.clear(); self.esc_focus_note = false; self.esc_deferred = false;
                self.pipeline_phase = PipelinePhase::WaitingEscalation { probe_name: esc.probe_name.clone() };
                self.probe_stages.insert(esc.probe_name.clone(), "ESCALATED".into()); self.pending_escalation = Some(esc);
                if self.pending_permission.is_none() { self.chat_focus = ChatFocus::EscalationVerdict; }
                self.sync_phase_clock();
            }
            UiUpdate::PermissionNeeded(v) => if self.pending_permission.is_some() { self.pending_permissions.push_back(v); } else {
                self.pre_perm_focus = if self.chat_focus == ChatFocus::Permission { ChatFocus::Composer } else { self.chat_focus };
                self.perm_cursor = 0; self.pipeline_phase = PipelinePhase::WaitingPermission { command: v.command.chars().take(48).collect() };
                self.pending_permission = Some(v); self.chat_focus = ChatFocus::Permission; self.sync_phase_clock();
            },
            UiUpdate::ProviderError(err) => {
                self.clear_transient_work();
                self.push_chat_line(format!("Sys: {} error ({} on {}): {}", err.role.label(), err.model, UserSettings::provider_label_for(&err.provider), err.error), None);
                self.active_error = None; self.error_cursor = 0; self.pending_provider_error = Some(err);
                if self.pending_permission.is_none() { self.chat_focus = ChatFocus::ProviderError; }
                self.sync_phase_clock();
            }
            UiUpdate::ConversationLoaded { config, chat_entries, pending_question, ledger } => {
                self.clear_transient_work();
                self.conv_label = conv_label_for(&config); self.project_label = config.project_name;
                self.project_id = config.project_id; self.conv_id = config.conversation_id; self.workspace_dir = config.workspace_dir; self.project_allow_network = config.allow_network;
                self.report_modal.report = None; self.report_modal.live_verify = None; self.report_modal.error = None;
                self.chat_history = chat_entries; self.chat_epoch = self.chat_epoch.wrapping_add(1); self.ledger = ledger; self.view = ActiveView::Chat;
                self.probe_count = 0; self.probe_stages.clear(); self.step_checklists.clear(); self.active_executors = 0;
                self.executor_feed = vec![IDLE_FEED.into()]; self.feed_seq = self.feed_seq.wrapping_add(1); self.reset_question_inputs();
                self.chat_focus = if pending_question.is_some() { ChatFocus::QuestionOptions } else { ChatFocus::Composer };
                self.pending_question = pending_question; self.pending_escalation = None; self.pending_provider_error = None; self.active_error = None;
                self.active_thread = ThreadTarget::Specifier; self.zoomed_entries.clear(); self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
                self.refresh_workspace_tree(); self.sync_phase_clock();
            }
            UiUpdate::SetupProgress(msg) => self.wizard.push_log(msg),
            UiUpdate::SetupFinished(r) => { self.wizard.bootstrapping = false; self.cached_readiness = r.clone(); self.wizard.readiness = r; self.wizard.step = WizardStep::Summary; self.push_toast(ToastItem::success("Runtime setup complete")); }
            UiUpdate::SetupCatalogLoaded(models) => { self.wizard.apply_live_catalog(models.clone()); self.quick_picker.apply_live_catalog(models); }
            UiUpdate::ReadinessLoaded(r) => { self.cached_readiness = r.clone(); self.wizard.readiness = r; }
            UiUpdate::ExtDataLoaded { rev, rows, git_commits } => if rev >= self.ext_rev {
                self.ext_rows = rows; self.ext_git_commits = git_commits;
                self.ext_cursor = if self.ext_rows.is_empty() { 0 } else { self.ext_cursor.min(self.ext_rows.len() - 1) };
            },
            UiUpdate::ExtSynced { rev, summary } => {
                if rev >= self.ext_rev { self.ext_rev = rev.wrapping_add(1); }
                match summary { Ok(msg) => self.push_toast(ToastItem::success(msg)), Err(e) => self.push_toast(ToastItem::error("Sync failed", e)) }
            }
            UiUpdate::SessionsLoaded(items) => {
                self.sessions.items = items;
                let active = self.sessions.items.iter().position(|it| it.is_active).unwrap_or(0);
                self.sessions.cursor = if self.sessions.items.is_empty() { 0 } else { active.min(self.sessions.items.len() - 1) };
            }
            UiUpdate::OAuthCode(url, code) => self.wizard.apply_oauth_code(&url, &code),
            UiUpdate::OAuthDone(r) => if let Ok(s) = self.wizard.apply_oauth_done(r) { self.quick_picker.sync_from_settings(&s); self.settings = s; },
            UiUpdate::CloneTuneUpdate(ev) => {
                self.clone_metrics.ingest(&ev);
                if let Some(loss) = self.clone_metrics.ema_loss.or(ev.loss) { self.loss_history.push(loss); if self.loss_history.len() > 160 { self.loss_history.remove(0); } }
            }
            UiUpdate::ExecFinished(msg) => {
                self.pipeline_phase = PipelinePhase::Idle;
                self.push_feed_line(msg.clone()); self.push_chat_line(format!("Milestone: ✓ {msg}"), None); self.refresh_workspace_tree();
                if self.is_zoomed_thread() { self.zoom_thread(self.active_thread.clone()); }
                if self.view != ActiveView::Chat { self.push_toast(ToastItem::success(msg)); }
                self.sync_phase_clock();
            }
            UiUpdate::StatsLoaded(res) => {
                self.stats_modal.loading = false;
                match res {
                    Ok(rep) => {
                        self.stats_modal.error = None;
                        if self.stats_modal.report.is_none() && let Some(i) = rep.heatmap.cells.iter().rposition(|c| !c.in_future) { self.stats_modal.cursor_week = i / 7; self.stats_modal.cursor_day = i % 7; }
                        self.stats_modal.report = Some(*rep);
                    }
                    Err(e) => { self.stats_modal.error = Some(e.clone()); self.push_toast(ToastItem::error("Usage stats failed", e)); }
                }
            }
            UiUpdate::StatsExported(res) => match res {
                Ok(p) => { self.stats_modal.last_exported_path = Some(p.clone()); self.push_toast(ToastItem::success(format!("Saved SVG card: {}", p.display()))); }
                Err(e) => self.push_toast(ToastItem::error("Export failed", e)),
            },
            UiUpdate::ReportLoaded(res) => {
                self.report_modal.loading = false;
                match res {
                    Ok(opt) => { self.report_modal.error = None; self.report_modal.report = opt.map(|b| *b); }
                    Err(e) => { self.report_modal.error = Some(e.clone()); self.push_toast(ToastItem::error("Load report failed", e)); }
                }
            }
            UiUpdate::ReportReady(rep) => {
                let card = crate::report::format_chat_completion_card(&rep);
                self.report_modal.report = Some(*rep); self.report_modal.live_verify = None; self.report_modal.error = None;
                self.push_chat_line(format!("Milestone: {card}"), None);
            }
            UiUpdate::ReportVerified(res) => {
                self.report_modal.verifying = false;
                match res {
                    Ok(live) => {
                        let ok = live.matches_report && live.all_passed_now; self.report_modal.live_verify = Some(live);
                        if ok { self.push_toast(ToastItem::success("Live verify: MATCHES REPORT")); } else { self.push_toast(ToastItem::error("Live verify", "DRIFTED — inspect report details")); }
                    }
                    Err(e) => { self.report_modal.error = Some(e.clone()); self.push_toast(ToastItem::error("Live verify failed", e)); }
                }
            }
            UiUpdate::ReportExported(res) => match res {
                Ok(p) => { self.report_modal.last_exported_path = Some(p.clone()); self.push_toast(ToastItem::success(format!("Exported report: {}", p.display()))); }
                Err(e) => self.push_toast(ToastItem::error("Export report failed", e)),
            },
            UiUpdate::NetworkAllowanceUpdated(res) => match res {
                Ok(allow) => {
                    self.project_allow_network = allow || self.settings.allow_network;
                    self.push_toast(ToastItem::success(if allow { "Project sandbox network: ENABLED (localhost + outbound)" } else if self.settings.allow_network { "Project network override cleared (global allow_network is still enabled in config)" } else { "Project sandbox network: RESTRICTED" }));
                }
                Err(e) => self.push_toast(ToastItem::error("Network setting failed", e)),
            },
            UiUpdate::ThreadMessageDone { target, reply } => {
                self.busy = false;
                if self.active_thread == target {
                    if !reply.trim().is_empty() {
                        self.zoomed_entries.push(ThreadDisplayEntry::Assistant { role_label: target.label(), text: reply, timestamp: Some(crate::openai_types::format_utc_hm(crate::llm::now_unix_ms())) });
                        self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
                    } else { self.zoom_thread(target); }
                }
                self.refresh_workspace_tree(); self.sync_phase_clock();
            }
            UiUpdate::WorkerError(err) => { self.clear_transient_work(); self.active_error = Some(crate::http_retry::UiError::from_raw(&err)); self.sync_phase_clock(); }
        }
    }

    pub fn push_executor_event(&mut self, probe_name: &str, event: &ExecutorEvent) {
        let line = match event {
            ExecutorEvent::TurnStarted { turn, meter } => {
                self.meter_line = meter.clone();
                if let PipelinePhase::ExecutingWorktrees { active_detail, .. } = &mut self.pipeline_phase { *active_detail = format!("{probe_name} · Turn {turn}"); }
                format!("▸ [{probe_name}] Turn {turn} · {meter}")
            }
            ExecutorEvent::StepsUpdated { steps } => {
                self.step_checklists.insert(format!("executor:{probe_name}"), steps.clone());
                format!("▸ [{probe_name}] step: {}", steps.iter().find(|s| s.status == StepStatus::InProgress).map_or("updated", |s| s.title.as_str()))
            }
            ExecutorEvent::BashExecuted { command, exit_code, timed_out } => {
                if let PipelinePhase::ExecutingWorktrees { active_detail, .. } = &mut self.pipeline_phase { *active_detail = format!("{probe_name} · `{}`", command.chars().take(32).collect::<String>()); }
                format!("▸ [{probe_name}] bash `{command}` -> exit={exit_code:?} timeout={timed_out}")
            }
            ExecutorEvent::ProbeFinished { probe_name: pn, passed, cache_hits } => {
                let b = if *passed { "PASS" } else { "FAIL" };
                self.probe_stages.insert(pn.clone(), b.into()); format!("probe `{pn}` -> [{b}] (cache={cache_hits})")
            }
            ExecutorEvent::SteeringDelivered { seq } => format!("→ [{probe_name}] steering #{seq} delivered"),
            ExecutorEvent::SelfPruned { turn, before_tokens, after_tokens, edit_number } => format!("kv-gc #{edit_number} [{probe_name}] turn {turn}: {before_tokens}->{after_tokens} tok"),
            ExecutorEvent::Compacted { count } => format!("emergency compacted [{probe_name}] (#{count})"),
        };
        self.push_feed_line(line);
    }
}
