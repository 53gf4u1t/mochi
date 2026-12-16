use crate::{
    clone_trainer::{CloneTuneConfig, CloneTunePreset},
    companion::UserAnswer,
    config::{DeciderKind, ModelRole, UserSettings, save_persona},
    model_picker::ModelPickerAction,
    sandbox::PermissionDecision,
    setup_wizard::{
        ProfileSubView, ProviderSubView, WizardAction, handle_inline_pane_key,
    },
    tui_dock::MAX_Q_OPTS,
    tui_modals::{handle_wizard_key_mod, palette_entries},
    tui_sessions::handle_sessions_key,
    tui_state::{
        ActiveView, AppState, ChatFocus, ChatUiAction, CompanionPhase, PipelinePhase,
        RetryableAction, SettingsFocus, ThreadDisplayEntry, TreeActivate, UiCommand,
    },
    tui_toast::ToastItem,
};
use opentui::input::{KeyCode, Modifiers};
use std::path::PathBuf;

const PERM_DECISIONS: [PermissionDecision; 4] = [
    PermissionDecision::AllowOnce,
    PermissionDecision::AllowForConversation,
    PermissionDecision::AllowForProject,
    PermissionDecision::Deny,
];

impl AppState {
    pub fn handle_key(&mut self, code: KeyCode, modifiers: Modifiers) -> Option<UiCommand> {
        let ctrl = modifiers.contains(Modifiers::CTRL);

        // Universal cross-platform Quit (Ctrl+Q works cleanly on macOS, Linux, AND Windows!)
        if ctrl && code == KeyCode::Char('q') {
            self.should_quit = true;
            return None;
        }
        // Smart Windows-safe Ctrl+C (selection copy is handled at widget level before handle_key!):
        // clears draft / cancels active turn / shows quit hint instead of unexpectedly killing session.
        if ctrl && code == KeyCode::Char('c') {
            if self.wizard.active {
                self.wizard.active = false;
                return None;
            }
            if self.view == ActiveView::Chat && self.chat_focus == ChatFocus::Composer && !self.input.is_empty() {
                self.input.clear();
                self.slash_dismissed = false;
                self.slash_cursor = 0;
                return None;
            }
            if self.is_busy() {
                return Some(self.cancel_active_work());
            }
            self.push_toast(ToastItem::info("Press Ctrl+Q to quit"));
            return None;
        }
        // Ctrl+D on empty Chat composer also exits cleanly (Unix convention)
        if ctrl
            && code == KeyCode::Char('d')
            && !self.has_blocking_modal()
            && self.view == ActiveView::Chat
            && self.chat_focus == ChatFocus::Composer
            && self.input.is_empty()
        {
            self.should_quit = true;
            return None;
        }

        // Universal global shortcuts (work from ANY view or input, except Setup Wizard / Permission)
        if !self.wizard.active && self.pending_permission.is_none() {
            if ctrl && code == KeyCode::Char('p') {
                self.palette_open = !self.palette_open;
                self.palette_query.clear();
                self.palette_cursor = 0;
                return None;
            }
            if ctrl && code == KeyCode::Char('s') {
                if self.sessions.open {
                    self.sessions.open = false;
                } else {
                    self.sessions.open_and_refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref());
                }
                return None;
            }
            if (ctrl && matches!(code, KeyCode::Char('/' | '_'))) || code == KeyCode::F(1) {
                self.help_open = !self.help_open;
                return None;
            }
            if ctrl && code == KeyCode::Char('t') {
                self.close_non_wizard_modals();
                let next = match self.view {
                    ActiveView::Chat => ActiveView::Probes,
                    ActiveView::Probes => ActiveView::Clone,
                    ActiveView::Clone => ActiveView::Settings,
                    ActiveView::Settings => ActiveView::Chat,
                };
                self.switch_view(next);
                return None;
            }
            let alt = modifiers.contains(Modifiers::ALT);
            if (ctrl || alt) && matches!(code, KeyCode::Char('1' | '2' | '3' | '4')) {
                self.close_non_wizard_modals();
                self.switch_view(match code {
                    KeyCode::Char('1') => ActiveView::Chat,
                    KeyCode::Char('2') => ActiveView::Probes,
                    KeyCode::Char('3') => ActiveView::Clone,
                    _ => ActiveView::Settings,
                });
                return None;
            }
        }

        if self.wizard.active {
            let act = handle_wizard_key_mod(&mut self.wizard, &mut self.chat_history, code, modifiers);
            let mut reloaded = false;
            if matches!(act, WizardAction::Close | WizardAction::Launch) && let Ok(s) = UserSettings::load_from(&self.config_path) {
                reloaded = true;
                self.quick_picker.sync_from_settings(&s);
                self.settings = s;
                if self.settings.has_any_credential() {
                    self.chat_history.retain(|l| !l.starts_with("No active provider credentials") && !l.starts_with("No enabled provider credentials") && !l.starts_with("No provider credentials"));
                }
            }
            return match act {
                WizardAction::StartBootstrap => Some(UiCommand::RunSetupBootstrap),
                WizardAction::StartOAuthLogin => Some(UiCommand::RunOAuthLogin { cancel: self.wizard.oauth_cancel.clone().unwrap_or_else(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))) }),
                WizardAction::FetchCatalog => Some(UiCommand::FetchCatalog(self.wizard.catalog_providers())),
                _ if reloaded => Some(UiCommand::ProviderSwitched),
                _ => None,
            };
        }
        if self.quick_picker_open { return self.handle_quick_picker_key(code); }
        if self.profile_modal_open { return self.handle_profile_modal_key(code); }
        if self.help_open { if matches!(code, KeyCode::Escape | KeyCode::Char('?') | KeyCode::Enter) { self.help_open = false; } return None; }
        if self.palette_open { return self.handle_palette_key(code); }
        if self.sessions.open { return handle_sessions_key(&mut self.sessions, code, self.project_id.as_deref()); }
        // Inline Permission Card works from ANY view (Chat, Probes, Clone, Settings)
        if self.pending_permission.is_some() { return self.handle_permission_key(code); }
        if self.pending_provider_error.is_some() { return self.handle_provider_error_key(code); }
        if self.active_error.is_some() && code == KeyCode::Escape { self.active_error = None; return None; }
        if self.view == ActiveView::Chat && self.pending_escalation.is_some() && !self.esc_deferred {
            return self.handle_escalation_key(code);
        }
        match self.view {
            ActiveView::Chat => match self.chat_focus {
                ChatFocus::QuestionOptions => self.handle_question_options_key(code),
                ChatFocus::QuestionCustom => self.handle_question_custom_key(code),
                ChatFocus::QuestionNote => self.handle_question_note_key(code),
                ChatFocus::Composer => self.handle_composer_key(code),
                ChatFocus::WorkspaceTree => self.handle_workspace_tree_key(code),
                ChatFocus::ProgressRail => self.handle_progress_rail_key(code),
                ChatFocus::EscalationVerdict | ChatFocus::EscalationNote => self.handle_escalation_key(code),
                ChatFocus::Permission => self.handle_permission_key(code),
                ChatFocus::ProviderError => self.handle_provider_error_key(code),
            },
            ActiveView::Probes => self.handle_probes_key(code),
            ActiveView::Clone => self.handle_clone_key(code),
            ActiveView::Settings => self.handle_settings_key(code),
        }
    }

    pub fn close_non_wizard_modals(&mut self) {
        self.quick_picker_open = false;
        self.profile_modal_open = false;
        self.palette_open = false;
        self.sessions.open = false;
        self.help_open = false;
    }

    pub fn switch_view(&mut self, next: ActiveView) {
        if self.view != next {
            crate::system_log::emit(
                None,
                None,
                crate::system_log::SystemEventKind::TuiEvent {
                    action: "switch_view".into(),
                    tab: format!("{next:?}"),
                    detail: format!("{:?}->{next:?}", self.view),
                },
            );
        }
        if self.view == ActiveView::Settings && self.editing_persona && next != ActiveView::Settings {
            let _ = save_persona(&self.persona_path, &self.persona_text);
            self.editing_persona = false;
        }
        self.view = next;
        if next == ActiveView::Settings {
            self.settings_focus = SettingsFocus::Sidebar;
            self.wizard.provider_view = ProviderSubView::List;
            self.wizard.profile_view = ProfileSubView::List;
            self.wizard.search_view = ProviderSubView::List;
            self.wizard.reset_picker_to_active_profile();
        }
    }

    pub fn has_blocking_modal(&self) -> bool {
        self.wizard.active || self.quick_picker_open || self.profile_modal_open || self.help_open || self.palette_open || self.sessions.open
    }

    pub fn open_quick_picker(&mut self, locked_role: Option<ModelRole>, retry: Option<RetryableAction>) -> Option<UiCommand> {
        self.quick_picker.sync_from_settings(&self.settings);
        self.quick_picker.locked_role = locked_role;
        self.quick_picker.role = locked_role.unwrap_or(ModelRole::Companion);
        self.quick_picker.search.clear();
        self.quick_picker.cursor = 0;
        self.quick_picker_retry = retry;
        self.quick_picker_open = true;
        if !self.quick_picker.catalog_live {
            Some(UiCommand::FetchCatalog(self.quick_picker.providers.clone()))
        } else {
            None
        }
    }

    pub fn open_profile_modal(&mut self, retry: Option<RetryableAction>) {
        let profiles = self.settings.available_profiles();
        let alt_idx = self.settings.active_profile.as_deref()
            .and_then(|ap| profiles.iter().position(|(n, _)| !n.eq_ignore_ascii_case(ap)))
            .unwrap_or(0);
        self.profile_cursor = if retry.is_some() {
            alt_idx
        } else {
            self.settings.active_profile.as_deref()
                .and_then(|ap| profiles.iter().position(|(n, _)| n.eq_ignore_ascii_case(ap)))
                .unwrap_or(0)
        };
        self.profile_retry = retry;
        self.profile_modal_open = true;
    }

    pub fn handle_quick_picker_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let act = self.quick_picker.handle_key(code, false);
        self.finish_quick_picker_action(act)
    }

    pub fn finish_quick_picker_action(&mut self, act: ModelPickerAction) -> Option<UiCommand> {
        match act {
            ModelPickerAction::None | ModelPickerAction::StepPrev | ModelPickerAction::StepNext => None,
            ModelPickerAction::Close => {
                self.quick_picker_open = false;
                self.quick_picker_retry = None;
                None
            }
            ModelPickerAction::Assigned { role, label, .. } => {
                let mut next = UserSettings::load_from(&self.config_path).unwrap_or_else(|_| self.settings.clone());
                self.quick_picker.apply_to_settings(&mut next);
                if let Err(e) = next.save_to(&self.config_path) {
                    self.push_toast(ToastItem::error("Failed to save model", e.to_string()));
                    return None;
                }
                self.settings = next.clone();
                self.quick_picker.sync_from_settings(&next);
                self.wizard.picker.sync_from_settings(&next);
                let msg = format!("{} -> {label}", role.label());
                self.status_whisper = msg.clone();
                self.push_toast(ToastItem::success(msg));
                if self.quick_picker.locked_role.is_some() {
                    self.quick_picker_open = false;
                    let retry = self.quick_picker_retry.take();
                    self.dispatch_retry_action(retry).or(Some(UiCommand::ProviderSwitched))
                } else {
                    Some(UiCommand::ProviderSwitched)
                }
            }
            ModelPickerAction::ToggledDecider(k) => {
                let mut next = UserSettings::load_from(&self.config_path).unwrap_or_else(|_| self.settings.clone());
                self.quick_picker.apply_to_settings(&mut next);
                if let Err(e) = next.save_to(&self.config_path) {
                    self.push_toast(ToastItem::error("Failed to save decider", e.to_string()));
                    return None;
                }
                self.settings = next.clone();
                self.quick_picker.sync_from_settings(&next);
                self.wizard.picker.sync_from_settings(&next);
                let lbl = if k == DeciderKind::Decision { "Decision API" } else { "LLM" };
                self.push_toast(ToastItem::info(format!("Decider: {lbl}")));
                Some(UiCommand::ProviderSwitched)
            }
        }
    }

    pub fn handle_profile_modal_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let len = self.settings.available_profiles().len();
        match code {
            KeyCode::Escape => {
                self.profile_modal_open = false;
                self.profile_retry = None;
                None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.profile_cursor = self.profile_cursor.saturating_sub(1);
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if len > 0 { self.profile_cursor = (self.profile_cursor + 1).min(len - 1); }
                None
            }
            KeyCode::Enter => self.apply_profile_at(self.profile_cursor),
            _ => None,
        }
    }

    pub fn apply_profile_at(&mut self, idx: usize) -> Option<UiCommand> {
        let profiles = self.settings.available_profiles();
        let Some((name, _)) = profiles.get(idx).cloned() else {
            self.profile_modal_open = false;
            self.profile_retry = None;
            return None;
        };
        if !self.apply_profile_named(&name) {
            return None;
        }
        self.profile_modal_open = false;
        let retry = self.profile_retry.take();
        self.dispatch_retry_action(retry).or(Some(UiCommand::ProviderSwitched))
    }

    pub fn apply_profile_named(&mut self, name: &str) -> bool {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_else(|_| self.settings.clone());
        if let Err(e) = s.apply_profile(name) {
            self.push_toast(ToastItem::error("Unknown profile", e.to_string()));
            return false;
        }
        if let Err(e) = s.save_to(&self.config_path) {
            self.push_toast(ToastItem::error("Failed to save profile", e.to_string()));
            return false;
        }
        self.settings = s.clone();
        self.quick_picker.sync_from_settings(&s);
        self.wizard.picker.sync_from_settings(&s);
        self.status_whisper = format!("Switched to profile '{name}'.");
        self.push_toast(ToastItem::success(format!("Profile: {name}")));
        true
    }

    pub fn resolve_provider_error(&mut self, choice: usize) -> Option<UiCommand> {
        let err = self.pending_provider_error.take()?;
        self.error_cursor = 0;
        self.chat_focus = ChatFocus::Composer;
        match choice {
            0 => self.open_quick_picker(Some(err.role), err.retry_action),
            1 => {
                self.open_profile_modal(err.retry_action);
                None
            }
            2 => self.dispatch_retry_action(err.retry_action),
            _ => {
                self.status_whisper = "Stopped after model error.".into();
                None
            }
        }
    }

    fn dispatch_retry_action(&mut self, action: Option<RetryableAction>) -> Option<UiCommand> {
        match action? {
            RetryableAction::SendUserMessage(text) => {
                self.companion_phase = CompanionPhase::Acknowledging;
                Some(UiCommand::SendUserMessage {
                    text,
                    sent_ms: crate::llm::now_unix_ms(),
                })
            }
            RetryableAction::AnswerPendingQuestion { question, answer } => {
                self.companion_phase = CompanionPhase::DraftingQuestion;
                Some(UiCommand::AnswerPendingQuestion { question, answer })
            }
        }
    }

    fn handle_provider_error_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Up | KeyCode::Char('k') => { self.error_cursor = self.error_cursor.saturating_sub(1); None }
            KeyCode::Down | KeyCode::Char('j') => { self.error_cursor = (self.error_cursor + 1).min(3); None }
            KeyCode::Char('1') | KeyCode::Char('m') => self.resolve_provider_error(0),
            KeyCode::Char('2') | KeyCode::Char('p') => self.resolve_provider_error(1),
            KeyCode::Char('3') | KeyCode::Char('r') => self.resolve_provider_error(2),
            KeyCode::Char('4') | KeyCode::Escape => self.resolve_provider_error(3),
            KeyCode::Enter => self.resolve_provider_error(self.error_cursor),
            _ => None,
        }
    }

    pub fn decide_permission(&mut self, dec: PermissionDecision) -> UiCommand {
        self.perm_cursor = 0;
        if let Some(next) = self.pending_permissions.pop_front() {
            self.pipeline_phase = PipelinePhase::WaitingPermission { command: next.command.chars().take(48).collect() };
            self.pending_permission = Some(next);
            self.chat_focus = ChatFocus::Permission;
        } else {
            self.pending_permission = None;
            if matches!(self.pipeline_phase, PipelinePhase::WaitingPermission { .. }) {
                self.pipeline_phase = PipelinePhase::ExecutingWorktrees { total: self.probes.len().max(1), completed: 0, active_detail: "resumed".into() };
            }
            self.chat_focus = if self.pending_escalation.is_some() && !self.esc_deferred {
                ChatFocus::EscalationVerdict
            } else if self.active_question_expanded() && self.pre_perm_focus == ChatFocus::QuestionOptions {
                ChatFocus::QuestionOptions
            } else {
                self.pre_perm_focus
            };
        }
        UiCommand::ReplyPermission(dec)
    }

    pub fn submit_palette_selection(&mut self) -> Option<UiCommand> {
        let id = palette_entries(&self.palette_query).get(self.palette_cursor).map(|e| e.id);
        let query = self.palette_query.trim().to_string();
        self.palette_open = false; self.palette_query.clear();
        if let Some(cmd) = parse_palette_slash(&query) { return Some(cmd); }
        self.run_palette_action(id.unwrap_or(""))
    }

    pub fn execute_slash_entry(&mut self, index: usize) -> Option<UiCommand> {
        let matches = self.slash_matches();
        let entry = *matches.get(index)?;
        if entry.takes_arg {
            self.input = format!("{} ", entry.cmd);
            self.slash_dismissed = true;
            self.slash_cursor = 0;
            return None;
        }
        self.input.clear();
        self.slash_dismissed = false;
        self.slash_cursor = 0;
        self.run_slash_command(entry.cmd)
    }

    pub fn click_question_option(&mut self, idx: usize) -> Option<UiCommand> {
        let Some(q) = &self.pending_question else { return None; };
        let opt_count = q.options.len().min(MAX_Q_OPTS - 1);
        self.question_minimized = false;
        if idx >= opt_count {
            self.option_cursor = opt_count;
            self.chat_focus = ChatFocus::QuestionCustom;
            return None;
        }
        self.option_cursor = idx;
        if q.multi_select {
            if !self.question_selected.remove(&idx) { self.question_selected.insert(idx); }
            self.chat_focus = ChatFocus::QuestionOptions;
            None
        } else {
            self.submit_pending_question()
        }
    }

    pub fn submit_pending_question(&mut self) -> Option<UiCommand> {
        let pending = self.pending_question.take()?;
        let opt_count = pending.options.len().min(MAX_Q_OPTS - 1);
        let custom_trim = self.question_custom.trim().to_string();
        let note = (!self.note_input.trim().is_empty()).then(|| self.note_input.trim().to_string());

        let (selected, custom) = if pending.multi_select {
            let mut sel: Vec<String> = self.question_selected.iter().filter_map(|&i| pending.options.get(i).cloned()).collect();
            if !custom_trim.is_empty() { sel.push(custom_trim.clone()); }
            if sel.is_empty() {
                if let Some(o) = pending.options.get(self.option_cursor) { sel.push(o.clone()); }
                else {
                    self.pending_question = Some(pending);
                    self.chat_focus = ChatFocus::QuestionCustom;
                    return None;
                }
            }
            (sel, (!custom_trim.is_empty()).then_some(custom_trim))
        } else if self.option_cursor >= opt_count {
            if custom_trim.is_empty() {
                self.pending_question = Some(pending);
                self.chat_focus = ChatFocus::QuestionCustom;
                return None;
            }
            (vec![custom_trim.clone()], Some(custom_trim))
        } else if let Some(opt) = pending.options.get(self.option_cursor) {
            (vec![opt.clone()], None)
        } else {
            self.pending_question = Some(pending);
            return None;
        };

        self.question_selected.clear();
        self.question_custom.clear();
        self.note_input.clear();
        self.question_minimized = false;
        self.chat_focus = ChatFocus::Composer;
        self.companion_phase = CompanionPhase::DraftingQuestion;
        self.busy = true;
        self.chat_history.push(if let Some(n) = &note {
            format!("User: {} [Note: {n}]", selected.join("; "))
        } else {
            format!("User: {}", selected.join("; "))
        });
        Some(UiCommand::AnswerPendingQuestion { question: pending, answer: UserAnswer { selected, custom, note } })
    }

    pub fn submit_escalation(&mut self) -> Option<UiCommand> {
        let res = self.esc_verdict.trim().to_string();
        if res.is_empty() { return None; }
        let why = if self.esc_note.trim().is_empty() { res.clone() } else { self.esc_note.trim().to_string() };
        let esc = self.pending_escalation.take()?;
        self.esc_verdict.clear();
        self.esc_note.clear();
        self.esc_focus_note = false;
        self.esc_deferred = false;
        self.chat_focus = if self.active_question_expanded() { ChatFocus::QuestionOptions } else { ChatFocus::Composer };
        self.busy = true;
        Some(UiCommand::ResolveEscalation { escalation: esc, resolution: res, reasoning: why })
    }

    pub fn defer_escalation(&mut self) {
        self.esc_deferred = true;
        self.chat_focus = if self.active_question_expanded() { ChatFocus::QuestionOptions } else { ChatFocus::Composer };
    }

    pub fn minimize_question(&mut self) {
        if self.pending_question.is_some() {
            self.question_minimized = true;
            self.chat_focus = ChatFocus::Composer;
        }
    }

    pub fn expand_question(&mut self) {
        if self.pending_question.is_some() && !self.has_inline_urgent_dock() {
            self.question_minimized = false;
            self.chat_focus = ChatFocus::QuestionOptions;
        }
    }

    pub fn dismiss_question(&mut self) {
        self.pending_question = None;
        self.question_minimized = false;
        self.question_selected.clear();
        self.question_custom.clear();
        self.note_input.clear();
        self.chat_focus = ChatFocus::Composer;
    }

    fn handle_permission_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Up | KeyCode::Char('k') => { self.perm_cursor = self.perm_cursor.saturating_sub(1); None }
            KeyCode::Down | KeyCode::Char('j') => { self.perm_cursor = (self.perm_cursor + 1).min(3); None }
            KeyCode::Enter => Some(self.decide_permission(PERM_DECISIONS[self.perm_cursor.min(3)])),
            KeyCode::Char('y' | 'Y' | '1') => Some(self.decide_permission(PermissionDecision::AllowOnce)),
            KeyCode::Char('c' | 'C' | '2') => Some(self.decide_permission(PermissionDecision::AllowForConversation)),
            KeyCode::Char('p' | 'P' | '3') => Some(self.decide_permission(PermissionDecision::AllowForProject)),
            KeyCode::Char('n' | 'N' | '4') | KeyCode::Escape => Some(self.decide_permission(PermissionDecision::Deny)),
            _ => None,
        }
    }

    fn handle_escalation_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => { self.defer_escalation(); None }
            KeyCode::Tab | KeyCode::BackTab => {
                self.esc_focus_note = !self.esc_focus_note;
                self.chat_focus = if self.esc_focus_note { ChatFocus::EscalationNote } else { ChatFocus::EscalationVerdict };
                None
            }
            KeyCode::Backspace => { if self.esc_focus_note { self.esc_note.pop(); } else { self.esc_verdict.pop(); } None }
            KeyCode::Char(c) => { if self.esc_focus_note { self.esc_note.push(c); } else { self.esc_verdict.push(c); } None }
            KeyCode::Enter => self.submit_escalation(),
            _ => None,
        }
    }

    fn handle_question_options_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let Some(q) = &self.pending_question else { self.chat_focus = ChatFocus::Composer; return None; };
        let opt_count = q.options.len().min(MAX_Q_OPTS - 1);
        let multi = q.multi_select;
        match code {
            KeyCode::Escape => { self.minimize_question(); None }
            KeyCode::Up | KeyCode::Char('k') => { self.option_cursor = self.option_cursor.saturating_sub(1); None }
            KeyCode::Down | KeyCode::Char('j') => { self.option_cursor = (self.option_cursor + 1).min(opt_count); None }
            KeyCode::Tab => { self.chat_focus = ChatFocus::QuestionNote; None }
            KeyCode::BackTab => { self.minimize_question(); None }
            KeyCode::Char(' ') if multi && self.option_cursor < opt_count => {
                let i = self.option_cursor;
                if !self.question_selected.remove(&i) { self.question_selected.insert(i); }
                None
            }
            KeyCode::Char(d @ '1'..='9') => {
                let idx = (d as u8 - b'1') as usize;
                if idx <= opt_count {
                    self.option_cursor = idx;
                    if idx == opt_count { self.chat_focus = ChatFocus::QuestionCustom; }
                    else if multi && !self.question_selected.remove(&idx) { self.question_selected.insert(idx); }
                }
                None
            }
            KeyCode::Enter => self.submit_pending_question(),
            KeyCode::Char(c) if self.option_cursor >= opt_count => {
                self.question_custom.push(c);
                self.chat_focus = ChatFocus::QuestionCustom;
                None
            }
            _ => None,
        }
    }

    fn handle_question_custom_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => {
                if self.question_custom.is_empty() { self.minimize_question(); }
                else { self.chat_focus = ChatFocus::QuestionOptions; }
                None
            }
            KeyCode::Up => { self.chat_focus = ChatFocus::QuestionOptions; None }
            KeyCode::Tab => { self.chat_focus = ChatFocus::QuestionNote; None }
            KeyCode::BackTab => { self.chat_focus = ChatFocus::QuestionOptions; None }
            KeyCode::Backspace => { self.question_custom.pop(); None }
            KeyCode::Enter => self.submit_pending_question(),
            KeyCode::Char(c) => { self.question_custom.push(c); None }
            _ => None,
        }
    }

    fn handle_question_note_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up => {
                self.chat_focus = ChatFocus::QuestionOptions;
                None
            }
            KeyCode::Backspace => { self.note_input.pop(); None }
            KeyCode::Enter => self.submit_pending_question(),
            KeyCode::Char(c) => { self.note_input.push(c); None }
            _ => None,
        }
    }

    fn handle_composer_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if self.slash_popover_open() {
            let matches = self.slash_matches();
            match code {
                KeyCode::Escape => { self.slash_dismissed = true; return None; }
                KeyCode::Up => { self.slash_cursor = self.slash_cursor.saturating_sub(1); return None; }
                KeyCode::Down => {
                    if !matches.is_empty() { self.slash_cursor = (self.slash_cursor + 1).min(matches.len() - 1); }
                    return None;
                }
                KeyCode::Tab => {
                    if let Some(entry) = matches.get(self.slash_cursor.min(matches.len().saturating_sub(1))) {
                        self.input = if entry.takes_arg { format!("{} ", entry.cmd) } else { entry.cmd.into() };
                        self.slash_dismissed = entry.takes_arg;
                        self.slash_cursor = 0;
                    }
                    return None;
                }
                KeyCode::Enter if !matches.is_empty() => {
                    let idx = self.slash_cursor.min(matches.len() - 1);
                    return self.execute_slash_entry(idx);
                }
                _ => {}
            }
        }
        match code {
            KeyCode::Escape => {
                if !self.input.is_empty() {
                    self.input.clear();
                    self.slash_dismissed = false;
                    self.slash_cursor = 0;
                    None
                } else if self.is_zoomed_thread() {
                    self.exit_thread_zoom();
                    None
                } else if self.is_busy() {
                    Some(self.cancel_active_work())
                } else {
                    None
                }
            }
            KeyCode::Up if self.input.is_empty() && self.pending_question.is_some() => { self.expand_question(); None }
            KeyCode::Tab => {
                if self.pending_question.is_some() && self.question_minimized {
                    self.expand_question();
                } else {
                    self.cycle_chat_pane_focus(false);
                }
                None
            }
            KeyCode::BackTab => {
                self.cycle_chat_pane_focus(true);
                None
            }
            KeyCode::Enter => self.submit_chat_input(),
            KeyCode::Backspace => {
                self.input.pop();
                if self.input.is_empty() { self.slash_dismissed = false; }
                self.slash_cursor = 0;
                None
            }
            KeyCode::Char(c) => {
                if self.input.is_empty() && c == '/' { self.slash_dismissed = false; self.slash_cursor = 0; }
                self.input.push(c);
                if self.input.starts_with('/') { self.slash_cursor = 0; }
                None
            }
            _ => None,
        }
    }

    fn handle_palette_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let matches = palette_entries(&self.palette_query);
        match code {
            KeyCode::Escape => { self.palette_open = false; self.palette_query.clear(); None }
            KeyCode::Up => { self.palette_cursor = self.palette_cursor.saturating_sub(1); None }
            KeyCode::Down => { if !matches.is_empty() { self.palette_cursor = (self.palette_cursor + 1).min(matches.len() - 1); } None }
            KeyCode::Backspace => { self.palette_query.pop(); self.palette_cursor = 0; None }
            KeyCode::Char(c) => { self.palette_query.push(c); self.palette_cursor = 0; None }
            KeyCode::Enter => self.submit_palette_selection(),
            _ => None,
        }
    }

    fn run_palette_action(&mut self, id: &str) -> Option<UiCommand> {
        match id {
            "view_chat" => self.switch_view(ActiveView::Chat),
            "view_probes" => self.switch_view(ActiveView::Probes),
            "view_clone" => self.switch_view(ActiveView::Clone),
            "view_settings" => self.switch_view(ActiveView::Settings),
            "models" => return self.open_quick_picker(None, None),
            "profile" => self.open_profile_modal(None),
            "setup" => self.wizard.active = true,
            "persona" => {
                self.switch_view(ActiveView::Settings);
                self.settings_section = crate::tui_views_extra::SEC_PERSONA;
                self.settings_focus = SettingsFocus::Detail;
                self.editing_persona = true;
            }
            "web_search" => {
                self.switch_view(ActiveView::Settings);
                self.settings_section = crate::tui_views_extra::SEC_SEARCH;
                self.settings_focus = SettingsFocus::Detail;
            }
            "extensions" => {
                self.switch_view(ActiveView::Settings);
                self.settings_section = crate::tui_views_extra::SEC_EXTENSIONS;
                self.settings_focus = SettingsFocus::Detail;
            }
            "toggle_pause" => self.toggle_clone_pause(),
            "toggle_decider" => self.toggle_decider_kind(),
            "preset_feather" => self.set_clone_preset(CloneTunePreset::Feather),
            "preset_balanced" => self.set_clone_preset(CloneTunePreset::Balanced),
            "preset_fast" => self.set_clone_preset(CloneTunePreset::Fast),
            "chat_new" => return Some(UiCommand::ManageChat(ChatUiAction::New(None))),
            "sessions" => self.sessions.open_and_refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref()),
            "escalation" => { self.esc_deferred = false; self.view = ActiveView::Chat; self.chat_focus = ChatFocus::EscalationVerdict; }
            _ => {}
        }
        None
    }

    fn handle_persona_edit_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => {
                self.editing_persona = false;
                self.settings_focus = SettingsFocus::Sidebar;
                match save_persona(&self.persona_path, &self.persona_text) {
                    Ok(()) => {
                        self.status_whisper = "Saved PERSONA.md.".into();
                        self.push_toast(ToastItem::success("Saved PERSONA.md"));
                    }
                    Err(e) => {
                        self.status_whisper = format!("Failed to save PERSONA.md: {e}");
                        self.push_toast(ToastItem::error("Failed to save PERSONA.md", e.to_string()));
                    }
                }
            }
            KeyCode::Enter => self.persona_text.push('\n'),
            KeyCode::Backspace => { self.persona_text.pop(); }
            KeyCode::Char(c) => self.persona_text.push(c),
            _ => {}
        }
        None
    }

    fn cancel_active_work(&mut self) -> UiCommand {
        self.busy = false;
        self.companion_phase = CompanionPhase::Idle;
        self.pipeline_phase = PipelinePhase::Idle;
        self.streaming_reply.clear();
        self.status_whisper = "Stopped active work.".into();
        self.push_toast(ToastItem::info("Stopped active work"));
        UiCommand::CancelActiveWork
    }

    fn handle_probes_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape if self.is_busy() => return Some(self.cancel_active_work()),
            KeyCode::Char('?') => self.help_open = true,
            KeyCode::Char('/') => { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; }
            KeyCode::Tab | KeyCode::BackTab => self.probes_focus_feed = !self.probes_focus_feed,
            KeyCode::Up | KeyCode::Char('k') => self.probe_cursor = self.probe_cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.probe_cursor = (self.probe_cursor + 1).min(self.ledger.requirements.len().saturating_sub(1)),
            _ => {}
        }
        None
    }

    fn handle_clone_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Char('?') => self.help_open = true,
            KeyCode::Char('/') => { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; }
            KeyCode::Enter | KeyCode::Char('p') => self.toggle_clone_pause(),
            KeyCode::Char('c') => self.cycle_clone_preset(),
            _ => {}
        }
        None
    }

    fn handle_settings_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        use crate::tui_views_extra::{
            SEC_APPEARANCE, SEC_EXTENSIONS, SEC_GENERAL, SEC_PERSONA, SETTINGS_SECTIONS,
        };
        if self.settings_focus == SettingsFocus::Detail && self.settings_section == SEC_PERSONA && self.editing_persona {
            return self.handle_persona_edit_key(code);
        }
        if self.settings_focus == SettingsFocus::Sidebar {
            match code {
                KeyCode::Char('?') => self.help_open = true,
                KeyCode::Char('/') => { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.settings_section = self.settings_section.saturating_sub(1);
                    self.reset_inline_subview();
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.settings_section = (self.settings_section + 1).min(SETTINGS_SECTIONS.len() - 1);
                    self.reset_inline_subview();
                }
                KeyCode::Enter | KeyCode::Tab | KeyCode::Right => {
                    return self.enter_settings_detail();
                }
                _ => {}
            }
            return None;
        }
        // Focused inside Settings Detail pane
        if code == KeyCode::Tab && !self.settings_is_editing_text() && !self.settings_is_filtering_models() {
            self.settings_focus = SettingsFocus::Sidebar;
            return None;
        }
        if self.settings_section == SEC_EXTENSIONS && matches!(code, KeyCode::Left | KeyCode::Right) {
            self.ext_subview = if code == KeyCode::Right { 1 } else { 0 };
            return None;
        }
        if let Some(kind) = self.settings_inline_pane_kind() {
            let act = handle_inline_pane_key(
                &mut self.wizard,
                kind,
                &mut self.chat_history,
                code,
                false,
                kind == crate::config_panes::ConfigPaneKind::Clone,
            );
            return self.finish_inline_pane_action(act);
        }
        match self.settings_section {
            SEC_GENERAL => match code {
                KeyCode::Escape => self.settings_focus = SettingsFocus::Sidebar,
                KeyCode::Up | KeyCode::Char('k') => self.general_cursor = self.general_cursor.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => self.general_cursor = (self.general_cursor + 1).min(2),
                KeyCode::Enter => self.activate_general_setting(self.general_cursor),
                _ => {}
            },
            SEC_APPEARANCE => match code {
                KeyCode::Escape => self.settings_focus = SettingsFocus::Sidebar,
                KeyCode::Up | KeyCode::Char('k') => self.theme_cursor = self.theme_cursor.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => self.theme_cursor = (self.theme_cursor + 1).min(3),
                KeyCode::Enter => self.apply_theme_preset(self.theme_cursor),
                _ => {}
            },
            SEC_PERSONA => match code {
                KeyCode::Escape => self.settings_focus = SettingsFocus::Sidebar,
                KeyCode::Enter => self.editing_persona = true,
                _ => {}
            },
            SEC_EXTENSIONS => match code {
                KeyCode::Escape => self.settings_focus = SettingsFocus::Sidebar,
                KeyCode::Up | KeyCode::Char('k') => self.ext_cursor = self.ext_cursor.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => self.ext_cursor = self.ext_cursor.saturating_add(1),
                KeyCode::Char('s') => {
                    crate::setup_wizard::run_ext_sync_with_toast(&mut self.wizard);
                    self.pending_toasts.extend(self.wizard.drain_toasts());
                    self.ext_rev = self.ext_rev.wrapping_add(1);
                }
                KeyCode::Enter => self.toggle_selected_extension(),
                _ => {}
            },
            _ => {}
        }
        None
    }

    pub fn activate_general_setting(&mut self, idx: usize) {
        self.general_cursor = idx.min(2);
        match self.general_cursor {
            0 => self.cycle_turn_budget(),
            1 => self.toggle_decider_kind(),
            _ => self.cycle_circuit_breaker(),
        }
    }

    pub fn reset_inline_subview(&mut self) {
        self.editing_persona = false;
        self.wizard.provider_view = ProviderSubView::List;
        self.wizard.profile_view = ProfileSubView::List;
        self.wizard.search_view = ProviderSubView::List;
        self.wizard.reset_picker_to_active_profile();
    }

    pub fn enter_settings_detail(&mut self) -> Option<UiCommand> {
        self.settings_focus = SettingsFocus::Detail;
        if self.settings_section == crate::tui_views_extra::SEC_PERSONA {
            self.editing_persona = true;
            return None;
        }
        if self.settings_section == crate::tui_views_extra::SEC_PROFILES && !self.wizard.picker.catalog_live {
            return Some(UiCommand::FetchCatalog(self.wizard.catalog_providers()));
        }
        None
    }

    pub fn finish_inline_pane_action(&mut self, act: WizardAction) -> Option<UiCommand> {
        if let Ok(s) = UserSettings::load_from(&self.config_path) {
            self.settings = s.clone();
            self.quick_picker.sync_from_settings(&s);
            if self.settings.has_any_credential() {
                self.chat_history.retain(|l| {
                    !l.starts_with("No active provider credentials")
                        && !l.starts_with("No enabled provider credentials")
                        && !l.starts_with("No provider credentials")
                });
            }
        }
        match act {
            WizardAction::BackToSidebar => {
                self.settings_focus = SettingsFocus::Sidebar;
                None
            }
            WizardAction::CycleTurnBudget => {
                self.cycle_turn_budget();
                None
            }
            WizardAction::ToggleClonePause => {
                self.toggle_clone_pause();
                None
            }
            WizardAction::ExtensionsSynced => {
                self.pending_toasts.extend(self.wizard.drain_toasts());
                self.ext_rev = self.ext_rev.wrapping_add(1);
                Some(UiCommand::ProviderSwitched)
            }
            WizardAction::StartBootstrap => Some(UiCommand::RunSetupBootstrap),
            WizardAction::StartOAuthLogin => Some(UiCommand::RunOAuthLogin {
                cancel: self.wizard.oauth_cancel.clone().unwrap_or_else(|| {
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))
                }),
            }),
            WizardAction::FetchCatalog => Some(UiCommand::FetchCatalog(self.wizard.catalog_providers())),
            _ => Some(UiCommand::ProviderSwitched),
        }
    }

    pub fn handle_workspace_tree_activate(&mut self, idx: usize) -> Option<UiCommand> {
        let act = self
            .workspace_tree
            .activate_index(idx, self.conv_id.as_deref())?;
        match act {
            TreeActivate::Toggled => None,
            TreeActivate::SwitchConv {
                project_id,
                conv_id,
            } => Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv {
                project_id,
                conv_id,
            })),
            TreeActivate::ZoomThread {
                project_id,
                conv_id,
                target,
            } => {
                if self.conv_id.as_deref() != Some(conv_id.as_str()) {
                    Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv {
                        project_id,
                        conv_id,
                    }))
                } else {
                    self.zoom_thread(target);
                    None
                }
            }
        }
    }

    fn handle_workspace_tree_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => {
                self.chat_focus = ChatFocus::Composer;
                None
            }
            KeyCode::Tab => {
                self.cycle_chat_pane_focus(false);
                None
            }
            KeyCode::BackTab => {
                self.cycle_chat_pane_focus(true);
                None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.workspace_tree.move_cursor(-1);
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.workspace_tree.move_cursor(1);
                None
            }
            KeyCode::Left | KeyCode::Char('h') => {
                self.workspace_tree.set_expanded(false);
                None
            }
            KeyCode::Right | KeyCode::Char('l') => {
                self.workspace_tree.set_expanded(true);
                None
            }
            KeyCode::Enter => self.handle_workspace_tree_activate(self.workspace_tree.cursor),
            KeyCode::Char('n') => {
                let pid = self
                    .workspace_tree
                    .selected_project_id()
                    .or_else(|| self.project_id.clone());
                self.chat_focus = ChatFocus::Composer;
                Some(UiCommand::ManageChat(match pid {
                    Some(project_id) => ChatUiAction::NewInProject { project_id },
                    None => ChatUiAction::New(None),
                }))
            }
            _ => None,
        }
    }

    fn handle_progress_rail_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let len = self.ledger.requirements.len();
        match code {
            KeyCode::Escape => {
                self.chat_focus = ChatFocus::Composer;
                None
            }
            KeyCode::Tab => {
                self.cycle_chat_pane_focus(false);
                None
            }
            KeyCode::BackTab => {
                self.cycle_chat_pane_focus(true);
                None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.progress_cursor = self.progress_cursor.saturating_sub(1);
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if len > 0 {
                    self.progress_cursor = (self.progress_cursor + 1).min(len - 1);
                }
                None
            }
            KeyCode::Enter => {
                if len > 0 {
                    self.probe_cursor = self.progress_cursor.min(len - 1);
                }
                self.switch_view(ActiveView::Probes);
                None
            }
            _ => None,
        }
    }

    pub fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let raw = self.input.trim().to_string();
        self.input.clear();
        self.slash_dismissed = false;
        self.slash_cursor = 0;
        self.chat_focus = ChatFocus::Composer;
        if raw.is_empty() { return None; }
        if raw.starts_with('/') {
            return self.run_slash_command(&raw);
        }
        if self.is_zoomed_thread() {
            if !self.active_thread.is_direct_steerable() {
                self.push_toast(ToastItem::info(
                    "Read-only worker thread — press Esc to return to Companion",
                ));
                return None;
            }
            let target = self.active_thread.clone();
            let sent_ms = crate::llm::now_unix_ms();
            self.zoomed_entries.push(ThreadDisplayEntry::User {
                text: raw.clone(),
                timestamp: Some(crate::openai_types::format_utc_hm(sent_ms)),
            });
            self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1);
            self.busy = true;
            return Some(UiCommand::SendThreadMessage { target, text: raw, sent_ms });
        }
        let sent_ms = crate::llm::now_unix_ms();
        self.push_chat_line(
            format!("User: {raw}"),
            Some(crate::openai_types::format_utc_hm(sent_ms)),
        );
        self.companion_phase = CompanionPhase::Acknowledging;
        self.busy = true;
        Some(UiCommand::SendUserMessage { text: raw, sent_ms })
    }

    fn run_slash_command(&mut self, raw: &str) -> Option<UiCommand> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "/settings" | "/config" => { self.switch_view(ActiveView::Settings); None }
            "/probes" | "/ledger" => { self.switch_view(ActiveView::Probes); None }
            "/clone" => { self.switch_view(ActiveView::Clone); None }
            "/chat" => { self.switch_view(ActiveView::Chat); self.chat_focus = ChatFocus::Composer; None }
            "/setup" | "/providers" => { self.wizard.active = true; None }
            "/models" => self.open_quick_picker(None, None),
            "/profile" | "/profiles" => { self.open_profile_modal(None); None }
            "/sessions" => { self.sessions.open_and_refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref()); None }
            "/help" => { self.help_open = true; None }
            "/quit" | "/exit" => { self.should_quit = true; None }
            _ => {
                if let Some(name) = trimmed.strip_prefix("/profile ").map(str::trim).filter(|s| !s.is_empty()) {
                    if self.apply_profile_named(name) { Some(UiCommand::ProviderSwitched) } else { None }
                } else if let Some(cmd) = parse_palette_slash(trimmed) { Some(cmd) }
                else {
                    self.push_toast(ToastItem::info(format!("Unknown command: {trimmed}")));
                    None
                }
            }
        }
    }

    fn toggle_clone_pause(&mut self) { self.settings.clone_tune.paused = !self.settings.clone_tune.paused; self.persist_clone_tune(); }
    fn set_clone_preset(&mut self, p: CloneTunePreset) { self.settings.clone_tune.apply_preset(p); self.persist_clone_tune(); }
    fn cycle_clone_preset(&mut self) { let next = match self.settings.clone_tune.preset { CloneTunePreset::Feather => CloneTunePreset::Balanced, CloneTunePreset::Balanced => CloneTunePreset::Fast, _ => CloneTunePreset::Feather }; self.set_clone_preset(next); }
    fn persist_clone_tune(&mut self) {
        if let Err(e) = self.settings.save_to(&self.config_path) {
            self.push_toast(ToastItem::error("Failed to save clone settings", e.to_string()));
            return;
        }
        if let Err(e) = self.settings.clone_tune.save_live_config(&CloneTuneConfig::live_config_path(&self.data_dir)) {
            self.push_toast(ToastItem::error("Failed to update live trainer config", e.to_string()));
            return;
        }
        self.clone_metrics.preset = self.settings.clone_tune.preset.label().into();
        self.clone_metrics.state = if self.settings.clone_tune.paused { "paused".into() } else { "idle".into() };
        let msg = format!("Clone tune: {} ({})", self.clone_metrics.preset, self.clone_metrics.state);
        self.status_whisper = msg.clone();
        self.push_toast(ToastItem::info(msg));
    }
    fn toggle_decider_kind(&mut self) {
        let prev = self.settings.decider_kind;
        self.settings.decider_kind = if prev == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision };
        if let Err(e) = self.settings.save_to(&self.config_path) {
            self.settings.decider_kind = prev;
            self.push_toast(ToastItem::error("Failed to save decider setting", e.to_string()));
            return;
        }
        self.quick_picker.sync_from_settings(&self.settings);
        let msg = format!("Decider: {}", if self.settings.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" });
        self.status_whisper = msg.clone();
        self.push_toast(ToastItem::info(msg));
    }
    fn cycle_turn_budget(&mut self) {
        let (prev_s, prev_e) = (self.settings.max_specifier_turns, self.settings.max_executor_turns);
        let next = match prev_e { 512 => 0, 0 => 128, 128 => 256, _ => 512 };
        self.settings.max_specifier_turns = next; self.settings.max_executor_turns = next;
        if let Err(e) = self.settings.save_to(&self.config_path) {
            self.settings.max_specifier_turns = prev_s; self.settings.max_executor_turns = prev_e;
            self.push_toast(ToastItem::error("Failed to save turn budget", e.to_string()));
            return;
        }
        let msg = format!("Turn budget: {}", if next == 0 { "Unlimited".into() } else { next.to_string() });
        self.status_whisper = msg.clone();
        self.push_toast(ToastItem::info(msg));
    }
    fn cycle_circuit_breaker(&mut self) {
        let prev = self.settings.circuit_breaker_threshold;
        let next = match prev { 3 => 5, 5 => 8, 8 => 10, _ => 3 };
        self.settings.circuit_breaker_threshold = next;
        if let Err(e) = self.settings.save_to(&self.config_path) {
            self.settings.circuit_breaker_threshold = prev;
            self.push_toast(ToastItem::error("Failed to save circuit breaker", e.to_string()));
            return;
        }
        let msg = format!("Circuit breaker: {next} consecutive failures");
        self.status_whisper = msg.clone();
        self.push_toast(ToastItem::info(msg));
    }

    pub fn toggle_selected_extension(&mut self) {
        let Some(cfg_dir) = self.config_path.parent() else { return; };
        let path = crate::ext_router::ExtensionsStore::path_in(cfg_dir);
        let mut store = crate::ext_router::ExtensionsStore::load_from(&path);
        let trusted = crate::session::SessionStore::new(self.data_dir.clone()).ensure_project(&self.workspace_dir).map(|p| p.trusted_mcp_servers).unwrap_or_default();
        let skills = crate::skills::discover_skills(&self.workspace_dir, &self.data_dir, &store);
        let mcps = crate::mcp_config::discover_mcp_servers(&self.workspace_dir, cfg_dir, &self.data_dir, &store, &trusted);
        let plugins: Vec<String> = store.plugins.keys().cloned().collect();
        let total = plugins.len() + skills.len() + mcps.len();
        if total == 0 { return; }
        let idx = self.ext_cursor.min(total - 1);
        self.ext_cursor = idx;
        let def = |src: &str| crate::ext_router::ExtensionRoute { enabled: true, agents: vec![crate::ext_router::AgentRole::Specifier, crate::ext_router::AgentRole::Executor], rationale: "default".into(), locked: false, source: src.into() };
        let res: anyhow::Result<String> = if idx < plugins.len() {
            let name = &plugins[idx]; let next = !store.plugins[name].enabled;
            crate::plugins::set_plugin_enabled(name, next, cfg_dir)
                .map(|()| format!("Plugin '{name}' {}", if next { "enabled" } else { "disabled" }))
        } else if idx < plugins.len() + skills.len() {
            let sk = &skills[idx - plugins.len()]; let en = { let r = store.skills.entry(sk.name.clone()).or_insert_with(|| def(&sk.source)); r.enabled = !r.enabled; r.enabled };
            store.save_to(&path).map(|()| format!("Skill '{}' {}", sk.name, if en { "enabled" } else { "disabled" }))
        } else {
            let m = &mcps[idx - plugins.len() - skills.len()]; let en = { let r = store.mcps.entry(m.name.clone()).or_insert_with(|| def(&m.source)); r.enabled = !r.enabled; r.enabled };
            store.save_to(&path).map(|()| format!("MCP '{}' {}", m.name, if en { "enabled" } else { "disabled" }))
        };
        match res {
            Ok(msg) => {
                self.ext_rev = self.ext_rev.wrapping_add(1);
                self.status_whisper = msg.clone();
                self.push_toast(ToastItem::info(msg));
            }
            Err(e) => {
                self.push_toast(ToastItem::error("Failed to save extension state", e.to_string()));
            }
        }
    }
}

pub fn parse_palette_slash(query: &str) -> Option<UiCommand> {
    let q = query.trim();
    if q == "/chats" { return Some(UiCommand::ManageChat(ChatUiAction::List)); }
    if q == "/new" { return Some(UiCommand::ManageChat(ChatUiAction::New(None))); }
    if let Some(t) = q.strip_prefix("/new ") { return Some(UiCommand::ManageChat(ChatUiAction::New(Some(t.trim().into())))); }
    if let Some(id) = q.strip_prefix("/switch ") { return Some(UiCommand::ManageChat(ChatUiAction::Switch(id.trim().into()))); }
    if let Some(t) = q.strip_prefix("/rename ") { return Some(UiCommand::ManageChat(ChatUiAction::Rename(t.trim().into()))); }
    if let Some(id) = q.strip_prefix("/delete ") { return Some(UiCommand::ManageChat(ChatUiAction::Delete(id.trim().into()))); }
    if let Some(p) = q.strip_prefix("/attach ") { return Some(UiCommand::ManageChat(ChatUiAction::Attach(PathBuf::from(p.trim())))); }
    if let Some(p) = q.strip_prefix("/allow ") { return Some(UiCommand::ManageChat(ChatUiAction::Allow(PathBuf::from(p.trim())))); }
    None
}
