use crate::{
    clone_trainer::{CloneTuneConfig, CloneTunePreset}, companion::UserAnswer,
    config::{DeciderKind, ModelRole, UserSettings, save_persona}, model_picker::ModelPickerAction,
    sandbox::PermissionDecision, setup_wizard::{ProfileSubView, ProviderSubView, WizardAction, handle_inline_pane_key, handle_wizard_key},
    tui_dock::MAX_Q_OPTS, tui_modals::palette_entries, tui_sessions::handle_sessions_key,
    tui_state::{ActiveView, AppState, ChatFocus, ChatUiAction, CompanionPhase, PipelinePhase, RetryableAction, SettingsFocus, UiCommand},
    tui_toast::ToastItem, tui_workspace_tree::{ThreadDisplayEntry, TreeActivate},
};
use opentui::input::{KeyCode, Modifiers};
use std::path::PathBuf;

pub(crate) const PERM_DECISIONS: [PermissionDecision; 4] = [PermissionDecision::AllowOnce, PermissionDecision::AllowForConversation, PermissionDecision::AllowForProject, PermissionDecision::Deny];

fn step_cursor(cursor: &mut usize, code: KeyCode, max_idx: usize) -> bool {
    match code { KeyCode::Up | KeyCode::Char('k') => *cursor = cursor.saturating_sub(1), KeyCode::Down | KeyCode::Char('j') => *cursor = cursor.saturating_add(1).min(max_idx), _ => return false }
    true
}

fn edit_text_key(buf: &mut String, code: KeyCode) -> bool {
    match code { KeyCode::Backspace => { buf.pop(); true } KeyCode::Char(c) => { buf.push(c); true } _ => false }
}

impl AppState {
    fn clear_composer(&mut self) { self.input.clear(); self.slash_dismissed = false; self.slash_cursor = 0; }
    fn open_palette(&mut self) { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; }
    pub(crate) fn open_sessions_modal(&mut self) -> UiCommand {
        self.sessions.filter.clear();
        self.sessions.filtering = false;
        self.sessions.open = true;
        UiCommand::RefreshSessions
    }
    pub(crate) fn new_chat_in_selected_project(&self) -> UiCommand {
        let pid = self.workspace_tree.selected_project_id().or_else(|| self.project_id.clone());
        UiCommand::ManageChat(pid.map_or(ChatUiAction::New(None), |project_id| ChatUiAction::NewInProject { project_id }))
    }
    pub(crate) fn wizard_action_cmd(&self, act: &WizardAction) -> Option<UiCommand> {
        match act {
            WizardAction::StartBootstrap => Some(UiCommand::RunSetupBootstrap),
            WizardAction::StartOAuthLogin => Some(UiCommand::RunOAuthLogin { cancel: self.wizard.oauth_cancel.clone().unwrap_or_else(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))) }),
            WizardAction::FetchCatalog => Some(UiCommand::FetchCatalog(self.wizard.catalog_providers())),
            WizardAction::SyncExtensions(ok_prefix) => Some(UiCommand::SyncExtensions { ok_prefix: ok_prefix.clone(), rev: self.ext_rev }),
            _ => None,
        }
    }
    fn reload_settings_from_disk(&mut self) -> bool {
        let Ok(s) = UserSettings::load_from(&self.config_path) else { return false; };
        self.quick_picker.sync_from_settings(&s); self.settings = s;
        if self.settings.has_any_credential() {
            let before = self.chat_history.len();
            self.chat_history.retain(|e| !e.line.starts_with("No provider credentials"));
            if self.chat_history.len() != before { self.chat_epoch = self.chat_epoch.wrapping_add(1); }
        }
        true
    }
    fn update_and_save_settings(&mut self, apply_err: &str, save_err: &str, f: impl FnOnce(&mut UserSettings) -> anyhow::Result<()>) -> bool {
        let mut next = UserSettings::load_from(&self.config_path).unwrap_or_else(|_| self.settings.clone());
        if let Err(e) = f(&mut next) { self.push_toast(ToastItem::error(apply_err, e.to_string())); return false; }
        if let Err(e) = next.save_to(&self.config_path) { self.push_toast(ToastItem::error(save_err, e.to_string())); return false; }
        self.settings = next.clone(); self.quick_picker.sync_from_settings(&next); self.wizard.picker.sync_from_settings(&next);
        true
    }
    fn commit_settings(&mut self, prev: UserSettings, err_title: &str, msg: String) -> bool {
        if let Err(e) = self.settings.save_to(&self.config_path) { self.settings = prev; self.push_toast(ToastItem::error(err_title, e.to_string())); return false; }
        self.push_toast(ToastItem::info(msg)); true
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: Modifiers) -> Option<UiCommand> {
        let ctrl = modifiers.contains(Modifiers::CTRL);
        if ctrl && code == KeyCode::Char('q') { self.should_quit = true; return None; }
        if ctrl && code == KeyCode::Char('c') {
            if self.wizard.active { self.wizard.active = false; }
            else if self.view == ActiveView::Chat && self.chat_focus == ChatFocus::Composer && !self.input.is_empty() { self.clear_composer(); }
            else if self.is_busy() { return Some(self.cancel_active_work()); }
            else { self.push_toast(ToastItem::info("Press Ctrl+Q to quit")); }
            return None;
        }
        if ctrl && code == KeyCode::Char('d') && !self.has_blocking_modal() && self.view == ActiveView::Chat && self.chat_focus == ChatFocus::Composer && self.input.is_empty() {
            self.should_quit = true; return None;
        }
        if !self.wizard.active && self.pending_permission.is_none() {
            match (ctrl, code) {
                (true, KeyCode::Char('p')) => { let next = !self.palette_open; self.open_palette(); self.palette_open = next; return None; }
                (true, KeyCode::Char('s')) => { if self.sessions.open { self.sessions.open = false; return None; } return Some(self.open_sessions_modal()); }
                (true, KeyCode::Char('/' | '_')) | (_, KeyCode::F(1)) => { self.help_open = !self.help_open; return None; }
                (true, KeyCode::Char('t')) => { self.close_non_wizard_modals(); return self.switch_view(ActiveView::ALL[(self.view as usize + 1) % 4]); }
                (_, KeyCode::Char(d @ '1'..='4')) if ctrl || modifiers.contains(Modifiers::ALT) => { self.close_non_wizard_modals(); return self.switch_view(ActiveView::ALL[(d as u8 - b'1') as usize]); }
                _ => {}
            }
        }
        if self.wizard.active {
            let act = handle_wizard_key(&mut self.wizard, &mut self.chat_history, code);
            let reloaded = matches!(act, WizardAction::Close | WizardAction::Launch) && self.reload_settings_from_disk();
            return self.wizard_action_cmd(&act).or_else(|| reloaded.then_some(UiCommand::ProviderSwitched));
        }
        if self.quick_picker_open { return self.handle_quick_picker_key(code); }
        if self.profile_modal_open { return self.handle_profile_modal_key(code); }
        if self.stats_modal.open { return self.handle_stats_modal_key(code); }
        if self.report_modal.open { return self.handle_report_modal_key(code); }
        if self.help_open { if matches!(code, KeyCode::Escape | KeyCode::Char('?') | KeyCode::Enter) { self.help_open = false; } return None; }
        if self.palette_open {
            if edit_text_key(&mut self.palette_query, code) { self.palette_cursor = 0; return None; }
            let len = palette_entries(&self.palette_query).len();
            return match code {
                KeyCode::Escape => { self.palette_open = false; self.palette_query.clear(); None }
                KeyCode::Up => { self.palette_cursor = self.palette_cursor.saturating_sub(1); None }
                KeyCode::Down => { if len > 0 { self.palette_cursor = (self.palette_cursor + 1).min(len - 1); } None }
                KeyCode::Enter => self.submit_palette_selection(), _ => None,
            };
        }
        if self.sessions.open { return handle_sessions_key(&mut self.sessions, code, self.project_id.as_deref()); }
        if self.pending_permission.is_some() { return self.handle_permission_key(code); }
        if self.pending_provider_error.is_some() { return self.handle_provider_error_key(code); }
        if self.active_error.is_some() && code == KeyCode::Escape { self.active_error = None; return None; }
        if self.view == ActiveView::Chat && self.pending_escalation.is_some() && !self.esc_deferred { return self.handle_escalation_key(code); }
        match self.view {
            ActiveView::Chat => match self.chat_focus {
                ChatFocus::QuestionOptions => self.handle_question_options_key(code),
                ChatFocus::QuestionCustom => if edit_text_key(&mut self.question_custom, code) { None } else { match code {
                    KeyCode::Escape => { if self.question_custom.is_empty() { self.minimize_question(); } else { self.chat_focus = ChatFocus::QuestionOptions; } None }
                    KeyCode::Up | KeyCode::BackTab => { self.chat_focus = ChatFocus::QuestionOptions; None }
                    KeyCode::Tab => { self.chat_focus = ChatFocus::QuestionNote; None } KeyCode::Enter => self.submit_pending_question(), _ => None,
                } },
                ChatFocus::QuestionNote => if edit_text_key(&mut self.note_input, code) { None } else { match code {
                    KeyCode::Escape | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up => { self.chat_focus = ChatFocus::QuestionOptions; None }
                    KeyCode::Enter => self.submit_pending_question(), _ => None,
                } },
                ChatFocus::Composer => self.handle_composer_key(code),
                ChatFocus::WorkspaceTree => self.handle_workspace_tree_key(code),
                ChatFocus::ProgressRail => {
                    let len = self.ledger.requirements.len();
                    if !self.handle_rail_focus_key(code) && !step_cursor(&mut self.progress_cursor, code, len.saturating_sub(1)) && code == KeyCode::Enter {
                        if len > 0 { self.probe_cursor = self.progress_cursor.min(len - 1); }
                        self.switch_view(ActiveView::Probes);
                    }
                    None
                }
                ChatFocus::EscalationVerdict | ChatFocus::EscalationNote => self.handle_escalation_key(code),
                ChatFocus::Permission => self.handle_permission_key(code),
                ChatFocus::ProviderError => self.handle_provider_error_key(code),
            },
            ActiveView::Probes => {
                if !step_cursor(&mut self.probe_cursor, code, self.ledger.requirements.len().saturating_sub(1)) {
                    match code {
                        KeyCode::Escape if self.is_busy() => return Some(self.cancel_active_work()),
                        KeyCode::Char('?') => self.help_open = true, KeyCode::Char('/') => self.open_palette(),
                        KeyCode::Tab | KeyCode::BackTab => self.probes_focus_feed = !self.probes_focus_feed, _ => {}
                    }
                }
                None
            }
            ActiveView::Clone => { match code { KeyCode::Char('?') => self.help_open = true, KeyCode::Char('/') => self.open_palette(), KeyCode::Enter | KeyCode::Char('p') => self.toggle_clone_pause(), KeyCode::Char('c') => self.cycle_clone_preset(), _ => {} } None }
            ActiveView::Settings => self.handle_settings_key(code),
        }
    }

    pub fn close_non_wizard_modals(&mut self) { self.quick_picker_open = false; self.profile_modal_open = false; self.palette_open = false; self.sessions.open = false; self.help_open = false; self.stats_modal.open = false; self.report_modal.open = false; }
    pub fn has_blocking_modal(&self) -> bool { self.wizard.active || self.quick_picker_open || self.profile_modal_open || self.help_open || self.palette_open || self.sessions.open || self.stats_modal.open || self.report_modal.open }
    pub fn switch_view(&mut self, next: ActiveView) -> Option<UiCommand> {
        if self.view != next { crate::system_log::emit(None, None, crate::system_log::SystemEventKind::TuiEvent { action: "switch_view".into(), tab: format!("{next:?}"), detail: format!("{:?}->{next:?}", self.view) }); }
        if self.view == ActiveView::Settings && self.editing_persona && next != ActiveView::Settings {
            if let Err(e) = save_persona(&self.persona_path, &self.persona_text) {
                self.push_toast(ToastItem::error("Failed to save PERSONA.md", e.to_string()));
            }
            self.editing_persona = false;
        }
        self.view = next;
        match next {
            ActiveView::Settings => { self.settings_focus = SettingsFocus::Sidebar; self.reset_inline_subview(); Some(UiCommand::RefreshExtData { rev: self.ext_rev }) }
            ActiveView::Clone => Some(UiCommand::RefreshReadiness),
            _ => None,
        }
    }
    pub fn open_quick_picker(&mut self, locked_role: Option<ModelRole>, retry: Option<RetryableAction>) -> Option<UiCommand> {
        self.quick_picker.sync_from_settings(&self.settings);
        self.quick_picker.locked_role = locked_role; self.quick_picker.role = locked_role.unwrap_or(ModelRole::Companion);
        self.quick_picker.search.clear(); self.quick_picker.cursor = 0; self.quick_picker_retry = retry; self.quick_picker_open = true;
        (!self.quick_picker.catalog_live).then(|| UiCommand::FetchCatalog(self.quick_picker.providers.clone()))
    }
    pub fn open_profile_modal(&mut self, retry: Option<RetryableAction>) {
        let (profiles, want_alt) = (self.settings.available_profiles(), retry.is_some());
        self.profile_cursor = self.settings.active_profile.as_deref().and_then(|ap| profiles.iter().position(|(n, _)| n.eq_ignore_ascii_case(ap) != want_alt)).unwrap_or(0);
        self.profile_retry = retry; self.profile_modal_open = true;
    }
    pub fn open_stats_modal(&mut self) -> UiCommand {
        self.close_non_wizard_modals();
        self.stats_modal.open = true;
        self.stats_modal.loading = true;
        self.stats_modal.error = None;
        UiCommand::LoadStats { range: self.stats_modal.range, project_only: self.stats_modal.project_only }
    }
    pub fn open_report_modal(&mut self) -> UiCommand {
        self.close_non_wizard_modals();
        self.report_modal.open = true;
        self.report_modal.loading = true;
        self.report_modal.verifying = false;
        self.report_modal.live_verify = None;
        self.report_modal.error = None;
        UiCommand::LoadLatestReport
    }
    pub fn handle_stats_modal_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        use crate::usage_stats::{HEATMAP_WEEKS, UsageRange};
        let max_w = self.stats_modal.report.as_ref().map(|r| r.heatmap.weeks).unwrap_or(HEATMAP_WEEKS).saturating_sub(1);
        match code {
            KeyCode::Escape | KeyCode::Char('q') => { self.stats_modal.open = false; None }
            KeyCode::Char(d @ '1'..='5') => {
                let idx = (d as u8 - b'1') as usize;
                self.stats_modal.range = UsageRange::all_variants()[idx];
                self.stats_modal.loading = true;
                Some(UiCommand::LoadStats { range: self.stats_modal.range, project_only: self.stats_modal.project_only })
            }
            KeyCode::Char('p' | 'P') => {
                self.stats_modal.project_only = !self.stats_modal.project_only;
                self.stats_modal.loading = true;
                Some(UiCommand::LoadStats { range: self.stats_modal.range, project_only: self.stats_modal.project_only })
            }
            KeyCode::Left | KeyCode::Char('h') => { self.stats_modal.cursor_week = self.stats_modal.cursor_week.saturating_sub(1); None }
            KeyCode::Right | KeyCode::Char('l') => { self.stats_modal.cursor_week = (self.stats_modal.cursor_week + 1).min(max_w); None }
            KeyCode::Up | KeyCode::Char('k') => { self.stats_modal.cursor_day = self.stats_modal.cursor_day.saturating_sub(1); None }
            KeyCode::Down | KeyCode::Char('j') => { self.stats_modal.cursor_day = (self.stats_modal.cursor_day + 1).min(6); None }
            KeyCode::Char('e' | 'E') => Some(UiCommand::ExportStatsCard { range: self.stats_modal.range, project_only: self.stats_modal.project_only, open_after: false }),
            KeyCode::Char('o' | 'O') => {
                if let Some(p) = self.stats_modal.last_exported_path.clone().filter(|p| p.is_file()) {
                    Some(UiCommand::OpenPath(p))
                } else {
                    Some(UiCommand::ExportStatsCard { range: self.stats_modal.range, project_only: self.stats_modal.project_only, open_after: true })
                }
            }
            _ => None,
        }
    }
    pub fn handle_report_modal_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape | KeyCode::Char('q') => { self.report_modal.open = false; None }
            KeyCode::Char('o' | 'O') => self.report_modal.report.as_ref().map(|r| UiCommand::OpenPath(r.html_path.clone())),
            KeyCode::Char('v' | 'V') => {
                if self.report_modal.report.is_some() && !self.report_modal.verifying {
                    self.report_modal.verifying = true;
                    Some(UiCommand::VerifyLatestReport)
                } else { None }
            }
            KeyCode::Char('e' | 'E') => self.report_modal.report.is_some().then_some(UiCommand::ExportLatestReport),
            KeyCode::Char('r' | 'R') => { self.report_modal.loading = true; Some(UiCommand::LoadLatestReport) }
            _ => None,
        }
    }
    pub fn handle_quick_picker_key(&mut self, code: KeyCode) -> Option<UiCommand> { let act = self.quick_picker.handle_key(code); self.finish_quick_picker_action(act) }
    pub fn finish_quick_picker_action(&mut self, act: ModelPickerAction) -> Option<UiCommand> {
        let save_qp = |st: &mut Self, err: &str| { let qp = st.quick_picker.clone(); st.update_and_save_settings(err, err, |s| { qp.apply_to_settings(s); Ok(()) }) };
        match act {
            ModelPickerAction::None => None,
            ModelPickerAction::Close => { self.quick_picker_open = false; self.quick_picker_retry = None; None }
            ModelPickerAction::Assigned { role, label, .. } => {
                if !save_qp(self, "Failed to save model") { return None; }
                self.push_toast(ToastItem::success(format!("{} -> {label}", role.label())));
                if self.quick_picker.locked_role.is_some() {
                    self.quick_picker_open = false;
                    let retry = self.quick_picker_retry.take();
                    self.dispatch_retry_action(retry).or(Some(UiCommand::ProviderSwitched))
                } else { Some(UiCommand::ProviderSwitched) }
            }
            ModelPickerAction::ToggledDecider(k) => {
                if !save_qp(self, "Failed to save decider") { return None; }
                self.push_toast(ToastItem::info(format!("Decider: {}", if k == DeciderKind::Decision { "Decision API" } else { "LLM" })));
                Some(UiCommand::ProviderSwitched)
            }
        }
    }
    pub fn handle_profile_modal_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if step_cursor(&mut self.profile_cursor, code, self.settings.available_profiles().len().saturating_sub(1)) { return None; }
        match code { KeyCode::Escape => { self.profile_modal_open = false; self.profile_retry = None; None } KeyCode::Enter => self.apply_profile_at(self.profile_cursor), _ => None }
    }
    pub fn apply_profile_at(&mut self, idx: usize) -> Option<UiCommand> {
        let Some((name, _)) = self.settings.available_profiles().get(idx).cloned() else { self.profile_modal_open = false; self.profile_retry = None; return None; };
        if !self.apply_profile_named(&name) { return None; }
        self.profile_modal_open = false;
        let retry = self.profile_retry.take();
        self.dispatch_retry_action(retry).or(Some(UiCommand::ProviderSwitched))
    }
    pub fn apply_profile_named(&mut self, name: &str) -> bool {
        if !self.update_and_save_settings("Unknown profile", "Failed to save profile", |s| { s.apply_profile(name)?; Ok(()) }) { return false; }
        self.push_toast(ToastItem::success(format!("Profile: {name}"))); true
    }
    pub fn resolve_provider_error(&mut self, choice: usize) -> Option<UiCommand> {
        let err = self.pending_provider_error.take()?;
        self.error_cursor = 0; self.chat_focus = ChatFocus::Composer;
        match choice {
            0 => self.open_quick_picker(Some(err.role), err.retry_action), 1 => { self.open_profile_modal(err.retry_action); None }
            2 => self.dispatch_retry_action(err.retry_action), _ => None,
        }
    }
    fn dispatch_retry_action(&mut self, action: Option<RetryableAction>) -> Option<UiCommand> {
        match action? {
            RetryableAction::SendUserMessage(text) => { self.companion_phase = CompanionPhase::Acknowledging; Some(UiCommand::SendUserMessage { text, sent_ms: crate::llm::now_unix_ms() }) }
            RetryableAction::AnswerPendingQuestion { question, answer } => { self.companion_phase = CompanionPhase::DraftingQuestion; Some(UiCommand::AnswerPendingQuestion { question, answer }) }
        }
    }
    fn handle_provider_error_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if step_cursor(&mut self.error_cursor, code, 3) { return None; }
        match code {
            KeyCode::Char('1' | 'm') => self.resolve_provider_error(0), KeyCode::Char('2' | 'p') => self.resolve_provider_error(1),
            KeyCode::Char('3' | 'r') => self.resolve_provider_error(2), KeyCode::Char('4') | KeyCode::Escape => self.resolve_provider_error(3),
            KeyCode::Enter => self.resolve_provider_error(self.error_cursor), _ => None,
        }
    }
    pub fn decide_permission(&mut self, dec: PermissionDecision) -> UiCommand {
        self.perm_cursor = 0;
        if let Some(next) = self.pending_permissions.pop_front() {
            self.pipeline_phase = PipelinePhase::WaitingPermission { command: next.command.chars().take(48).collect() };
            self.pending_permission = Some(next); self.chat_focus = ChatFocus::Permission;
        } else {
            self.pending_permission = None;
            if matches!(self.pipeline_phase, PipelinePhase::WaitingPermission { .. }) {
                self.pipeline_phase = PipelinePhase::ExecutingWorktrees { total: self.probe_count.max(1), completed: 0, active_detail: "resumed".into() };
            }
            self.chat_focus = if self.pending_escalation.is_some() && !self.esc_deferred { ChatFocus::EscalationVerdict }
                else if self.active_question_expanded() && self.pre_perm_focus == ChatFocus::QuestionOptions { ChatFocus::QuestionOptions }
                else { self.pre_perm_focus };
        }
        UiCommand::ReplyPermission(dec)
    }
    pub fn submit_palette_selection(&mut self) -> Option<UiCommand> {
        let id = palette_entries(&self.palette_query).get(self.palette_cursor).map(|e| e.id);
        let query = self.palette_query.trim().to_string();
        self.palette_open = false; self.palette_query.clear();
        parse_palette_slash(&query).or_else(|| self.run_palette_action(id.unwrap_or("")))
    }
    pub fn execute_slash_entry(&mut self, index: usize) -> Option<UiCommand> {
        let entry = *self.slash_matches().get(index)?;
        if entry.takes_arg { self.input = format!("{} ", entry.cmd); self.slash_dismissed = true; self.slash_cursor = 0; return None; }
        self.clear_composer(); self.run_slash_command(entry.cmd)
    }
    pub fn click_question_option(&mut self, idx: usize) -> Option<UiCommand> {
        let q = self.pending_question.as_ref()?;
        let opt_count = q.options.len().min(MAX_Q_OPTS - 1);
        self.question_minimized = false;
        if idx >= opt_count { self.option_cursor = opt_count; self.chat_focus = ChatFocus::QuestionCustom; return None; }
        self.option_cursor = idx;
        if q.multi_select {
            if !self.question_selected.remove(&idx) { self.question_selected.insert(idx); }
            self.chat_focus = ChatFocus::QuestionOptions; None
        } else { self.submit_pending_question() }
    }
    pub fn submit_pending_question(&mut self) -> Option<UiCommand> {
        let pending = self.pending_question.take()?;
        let (opt_count, custom_trim) = (pending.options.len().min(MAX_Q_OPTS - 1), self.question_custom.trim().to_string());
        let note = (!self.note_input.trim().is_empty()).then(|| self.note_input.trim().to_string());
        let (selected, custom) = if pending.multi_select {
            let mut sel: Vec<String> = self.question_selected.iter().filter_map(|&i| pending.options.get(i).cloned()).collect();
            if !custom_trim.is_empty() { sel.push(custom_trim.clone()); }
            if sel.is_empty() {
                if let Some(o) = pending.options.get(self.option_cursor) { sel.push(o.clone()); }
                else { self.pending_question = Some(pending); self.chat_focus = ChatFocus::QuestionCustom; return None; }
            }
            (sel, (!custom_trim.is_empty()).then_some(custom_trim))
        } else if self.option_cursor >= opt_count {
            if custom_trim.is_empty() { self.pending_question = Some(pending); self.chat_focus = ChatFocus::QuestionCustom; return None; }
            (vec![custom_trim.clone()], Some(custom_trim))
        } else if let Some(opt) = pending.options.get(self.option_cursor) { (vec![opt.clone()], None) }
        else { self.pending_question = Some(pending); return None; };
        self.reset_question_inputs(); self.chat_focus = ChatFocus::Composer;
        self.companion_phase = CompanionPhase::DraftingQuestion; self.busy = true;
        self.push_chat_line(
            note.as_ref().map_or_else(|| format!("User: {}", selected.join("; ")), |n| format!("User: {} [Note: {n}]", selected.join("; "))),
            Some(crate::openai_types::format_utc_hm(crate::llm::now_unix_ms())),
        );
        Some(UiCommand::AnswerPendingQuestion { question: pending, answer: UserAnswer { selected, custom, note } })
    }
    pub fn submit_escalation(&mut self) -> Option<UiCommand> {
        let res = self.esc_verdict.trim().to_string();
        if res.is_empty() { return None; }
        let why = if self.esc_note.trim().is_empty() { res.clone() } else { self.esc_note.trim().to_string() };
        let esc = self.pending_escalation.take()?;
        self.esc_verdict.clear(); self.esc_note.clear(); self.esc_focus_note = false; self.esc_deferred = false;
        self.chat_focus = if self.active_question_expanded() { ChatFocus::QuestionOptions } else { ChatFocus::Composer };
        self.busy = true;
        Some(UiCommand::ResolveEscalation { escalation: esc, resolution: res, reasoning: why })
    }
    pub fn defer_escalation(&mut self) { self.esc_deferred = true; self.chat_focus = if self.active_question_expanded() { ChatFocus::QuestionOptions } else { ChatFocus::Composer }; }
    pub fn minimize_question(&mut self) { if self.pending_question.is_some() { self.question_minimized = true; self.chat_focus = ChatFocus::Composer; } }
    pub fn expand_question(&mut self) { if self.pending_question.is_some() && !self.has_inline_urgent_dock() { self.question_minimized = false; self.chat_focus = ChatFocus::QuestionOptions; } }
    pub fn dismiss_question(&mut self) { self.pending_question = None; self.reset_question_inputs(); self.chat_focus = ChatFocus::Composer; }

    fn handle_permission_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if step_cursor(&mut self.perm_cursor, code, 3) { return None; }
        let dec = match code {
            KeyCode::Enter => PERM_DECISIONS[self.perm_cursor.min(3)], KeyCode::Char('y' | 'Y' | '1') => PermissionDecision::AllowOnce,
            KeyCode::Char('c' | 'C' | '2') => PermissionDecision::AllowForConversation, KeyCode::Char('p' | 'P' | '3') => PermissionDecision::AllowForProject,
            KeyCode::Char('n' | 'N' | '4') | KeyCode::Escape => PermissionDecision::Deny, _ => return None,
        };
        Some(self.decide_permission(dec))
    }
    fn handle_escalation_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if edit_text_key(if self.esc_focus_note { &mut self.esc_note } else { &mut self.esc_verdict }, code) { return None; }
        match code {
            KeyCode::Escape => { self.defer_escalation(); None }
            KeyCode::Tab | KeyCode::BackTab => { self.esc_focus_note = !self.esc_focus_note; self.chat_focus = if self.esc_focus_note { ChatFocus::EscalationNote } else { ChatFocus::EscalationVerdict }; None }
            KeyCode::Enter => self.submit_escalation(), _ => None,
        }
    }
    fn handle_question_options_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let Some(q) = &self.pending_question else { self.chat_focus = ChatFocus::Composer; return None; };
        let (opt_count, multi) = (q.options.len().min(MAX_Q_OPTS - 1), q.multi_select);
        if step_cursor(&mut self.option_cursor, code, opt_count) { return None; }
        match code {
            KeyCode::Escape | KeyCode::BackTab => { self.minimize_question(); None }
            KeyCode::Tab => { self.chat_focus = ChatFocus::QuestionNote; None }
            KeyCode::Char(' ') if multi && self.option_cursor < opt_count => { let i = self.option_cursor; if !self.question_selected.remove(&i) { self.question_selected.insert(i); } None }
            KeyCode::Char(d @ '1'..='9') => {
                let idx = (d as u8 - b'1') as usize;
                if idx <= opt_count {
                    self.option_cursor = idx;
                    if idx == opt_count { self.chat_focus = ChatFocus::QuestionCustom; } else if multi && !self.question_selected.remove(&idx) { self.question_selected.insert(idx); }
                }
                None
            }
            KeyCode::Enter => self.submit_pending_question(),
            KeyCode::Char(c) if self.option_cursor >= opt_count => { self.question_custom.push(c); self.chat_focus = ChatFocus::QuestionCustom; None }
            _ => None,
        }
    }
    fn handle_composer_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if self.slash_popover_open() {
            let matches = self.slash_matches();
            match code {
                KeyCode::Escape => { self.slash_dismissed = true; return None; }
                KeyCode::Up => { self.slash_cursor = self.slash_cursor.saturating_sub(1); return None; }
                KeyCode::Down => { if !matches.is_empty() { self.slash_cursor = (self.slash_cursor + 1).min(matches.len() - 1); } return None; }
                KeyCode::Tab => {
                    if let Some(e) = matches.get(self.slash_cursor.min(matches.len().saturating_sub(1))) {
                        self.input = if e.takes_arg { format!("{} ", e.cmd) } else { e.cmd.into() };
                        self.slash_dismissed = e.takes_arg; self.slash_cursor = 0;
                    }
                    return None;
                }
                KeyCode::Enter if !matches.is_empty() => return self.execute_slash_entry(self.slash_cursor.min(matches.len() - 1)),
                _ => {}
            }
        }
        match code {
            KeyCode::Escape => if !self.input.is_empty() { self.clear_composer(); None } else if self.is_zoomed_thread() { self.exit_thread_zoom(); None } else if self.is_busy() { Some(self.cancel_active_work()) } else { None },
            KeyCode::Up if self.input.is_empty() && self.pending_question.is_some() => { self.expand_question(); None }
            KeyCode::Tab => { if self.pending_question.is_some() && self.question_minimized { self.expand_question(); } else { self.cycle_chat_pane_focus(false); } None }
            KeyCode::BackTab => { self.cycle_chat_pane_focus(true); None } KeyCode::Enter => self.submit_chat_input(),
            KeyCode::Backspace => { self.input.pop(); if self.input.is_empty() { self.slash_dismissed = false; } self.slash_cursor = 0; None }
            KeyCode::Char(c) => { if self.input.is_empty() && c == '/' { self.slash_dismissed = false; self.slash_cursor = 0; } self.input.push(c); if self.input.starts_with('/') { self.slash_cursor = 0; } None }
            _ => None,
        }
    }
    fn run_palette_action(&mut self, id: &str) -> Option<UiCommand> {
        use crate::tui_views_extra::{SEC_EXTENSIONS, SEC_PERSONA, SEC_SEARCH};
        let go_sec = |st: &mut Self, sec, edit| -> Option<UiCommand> { let cmd = st.switch_view(ActiveView::Settings); st.settings_section = sec; st.settings_focus = SettingsFocus::Detail; st.editing_persona = edit; cmd };
        match id {
            "view_chat" => return self.switch_view(ActiveView::Chat), "view_probes" => return self.switch_view(ActiveView::Probes),
            "view_clone" => return self.switch_view(ActiveView::Clone), "view_settings" => return self.switch_view(ActiveView::Settings),
            "models" => return self.open_quick_picker(None, None), "profile" => self.open_profile_modal(None), "setup" => self.wizard.active = true,
            "persona" => return go_sec(self, SEC_PERSONA, true), "web_search" => return go_sec(self, SEC_SEARCH, false), "extensions" => return go_sec(self, SEC_EXTENSIONS, false),
            "toggle_pause" => self.toggle_clone_pause(), "toggle_decider" => return self.toggle_decider_kind().then_some(UiCommand::ProviderSwitched),
            "preset_feather" => self.set_clone_preset(CloneTunePreset::Feather), "preset_balanced" => self.set_clone_preset(CloneTunePreset::Balanced), "preset_fast" => self.set_clone_preset(CloneTunePreset::Fast),
            "chat_new" => return Some(UiCommand::ManageChat(ChatUiAction::New(None))), "sessions" => return Some(self.open_sessions_modal()),
            "stats" => return Some(self.open_stats_modal()), "report" => return Some(self.open_report_modal()),
            "allow_net" => return Some(UiCommand::ToggleProjectNetwork),
            "escalation" => { self.esc_deferred = false; self.view = ActiveView::Chat; self.chat_focus = ChatFocus::EscalationVerdict; } _ => {}
        }
        None
    }
    fn cancel_active_work(&mut self) -> UiCommand {
        self.clear_transient_work(); self.busy = false; self.push_toast(ToastItem::info("Stopped active work")); UiCommand::CancelActiveWork
    }
    fn handle_settings_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        use crate::tui_views_extra::{SEC_APPEARANCE, SEC_EXTENSIONS, SEC_GENERAL, SEC_PERSONA, SETTINGS_SECTIONS};
        if self.settings_focus == SettingsFocus::Detail && self.settings_section == SEC_PERSONA && self.editing_persona {
            if !edit_text_key(&mut self.persona_text, code) {
                if code == KeyCode::Enter { self.persona_text.push('\n'); }
                else if code == KeyCode::Escape {
                    self.editing_persona = false; self.settings_focus = SettingsFocus::Sidebar;
                    match save_persona(&self.persona_path, &self.persona_text) {
                        Ok(()) => self.push_toast(ToastItem::success("Saved PERSONA.md")),
                        Err(e) => self.push_toast(ToastItem::error("Failed to save PERSONA.md", e.to_string())),
                    }
                }
            }
            return None;
        }
        if self.settings_focus == SettingsFocus::Sidebar {
            if step_cursor(&mut self.settings_section, code, SETTINGS_SECTIONS.len() - 1) { self.reset_inline_subview(); return None; }
            match code { KeyCode::Char('?') => self.help_open = true, KeyCode::Char('/') => self.open_palette(), KeyCode::Enter | KeyCode::Tab | KeyCode::Right => return self.enter_settings_detail(), _ => {} }
            return None;
        }
        if code == KeyCode::Tab && !self.settings_is_editing_text() && !self.settings_is_filtering_models() { self.settings_focus = SettingsFocus::Sidebar; return None; }
        if self.settings_section == SEC_EXTENSIONS && matches!(code, KeyCode::Left | KeyCode::Right) { self.ext_subview = usize::from(code == KeyCode::Right); return None; }
        if let Some(kind) = self.settings_inline_pane_kind() {
            let act = handle_inline_pane_key(&mut self.wizard, kind, &mut self.chat_history, code, kind == crate::config_panes::ConfigPaneKind::Clone);
            return self.finish_inline_pane_action(act);
        }
        if code == KeyCode::Escape { self.settings_focus = SettingsFocus::Sidebar; return None; }
        match self.settings_section {
            SEC_GENERAL => if !step_cursor(&mut self.general_cursor, code, 2) && code == KeyCode::Enter { return self.activate_general_setting(self.general_cursor); },
            SEC_APPEARANCE => if !step_cursor(&mut self.theme_cursor, code, 3) && code == KeyCode::Enter { self.apply_theme_preset(self.theme_cursor); },
            SEC_PERSONA => if code == KeyCode::Enter { self.editing_persona = true; },
            SEC_EXTENSIONS if !step_cursor(&mut self.ext_cursor, code, self.ext_rows.len().saturating_sub(1)) => {
                if code == KeyCode::Char('s') { return Some(UiCommand::SyncExtensions { ok_prefix: None, rev: self.ext_rev }); }
                else if code == KeyCode::Enter { self.toggle_selected_extension(); return Some(UiCommand::RefreshExtData { rev: self.ext_rev }); }
            }
            _ => {}
        }
        None
    }

    pub fn activate_general_setting(&mut self, idx: usize) -> Option<UiCommand> {
        self.general_cursor = idx.min(2);
        let saved = match self.general_cursor { 0 => self.cycle_turn_budget(), 1 => self.toggle_decider_kind(), _ => self.cycle_circuit_breaker() };
        saved.then_some(UiCommand::ProviderSwitched)
    }
    pub fn reset_inline_subview(&mut self) {
        self.editing_persona = false; self.wizard.provider_view = ProviderSubView::List;
        self.wizard.profile_view = ProfileSubView::List; self.wizard.search_view = ProviderSubView::List; self.wizard.reset_picker_to_active_profile();
    }
    pub fn enter_settings_detail(&mut self) -> Option<UiCommand> {
        self.settings_focus = SettingsFocus::Detail;
        if self.settings_section == crate::tui_views_extra::SEC_PERSONA { self.editing_persona = true; return None; }
        if self.settings_section == crate::tui_views_extra::SEC_EXTENSIONS { return Some(UiCommand::RefreshExtData { rev: self.ext_rev }); }
        (self.settings_section == crate::tui_views_extra::SEC_PROFILES && !self.wizard.picker.catalog_live).then(|| UiCommand::FetchCatalog(self.wizard.catalog_providers()))
    }
    pub fn finish_inline_pane_action(&mut self, act: WizardAction) -> Option<UiCommand> {
        self.reload_settings_from_disk();
        match act {
            WizardAction::BackToSidebar => { self.settings_focus = SettingsFocus::Sidebar; None }
            WizardAction::ToggleClonePause => { self.toggle_clone_pause(); None }
            WizardAction::ExtensionsSynced => { self.pending_toasts.extend(self.wizard.drain_toasts()); self.ext_rev = self.ext_rev.wrapping_add(1); Some(UiCommand::RefreshExtData { rev: self.ext_rev }) }
            WizardAction::SyncExtensions(ok_prefix) => Some(UiCommand::SyncExtensions { ok_prefix, rev: self.ext_rev }),
            other => self.wizard_action_cmd(&other).or(Some(UiCommand::ProviderSwitched)),
        }
    }
    pub fn handle_workspace_tree_activate(&mut self, idx: usize) -> Option<UiCommand> {
        match self.workspace_tree.activate_index(idx, self.conv_id.as_deref())? {
            TreeActivate::Toggled => None,
            TreeActivate::SwitchConv { project_id, conv_id } => Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv { project_id, conv_id })),
            TreeActivate::ZoomThread { project_id, conv_id, target } => if self.conv_id.as_deref() != Some(conv_id.as_str()) {
                Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv { project_id, conv_id }))
            } else { self.zoom_thread(target); None },
        }
    }
    fn handle_rail_focus_key(&mut self, code: KeyCode) -> bool {
        match code { KeyCode::Escape => { self.chat_focus = ChatFocus::Composer; true } KeyCode::Tab => { self.cycle_chat_pane_focus(false); true } KeyCode::BackTab => { self.cycle_chat_pane_focus(true); true } _ => false }
    }
    fn handle_workspace_tree_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        if self.handle_rail_focus_key(code) { return None; }
        match code {
            KeyCode::Up | KeyCode::Char('k') => { self.workspace_tree.move_cursor(-1); None } KeyCode::Down | KeyCode::Char('j') => { self.workspace_tree.move_cursor(1); None }
            KeyCode::Left | KeyCode::Char('h') => { self.workspace_tree.set_expanded(false); None } KeyCode::Right | KeyCode::Char('l') => { self.workspace_tree.set_expanded(true); None }
            KeyCode::Enter => self.handle_workspace_tree_activate(self.workspace_tree.cursor),
            KeyCode::Char('n') => { self.chat_focus = ChatFocus::Composer; Some(self.new_chat_in_selected_project()) } _ => None,
        }
    }
    pub fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let raw = self.input.trim().to_string();
        self.clear_composer(); self.chat_focus = ChatFocus::Composer;
        if raw.is_empty() { return None; }
        if raw.starts_with('/') { return self.run_slash_command(&raw); }
        let sent_ms = crate::llm::now_unix_ms();
        let ts = Some(crate::openai_types::format_utc_hm(sent_ms));
        if self.is_zoomed_thread() {
            if !self.active_thread.is_direct_steerable() { self.push_toast(ToastItem::info("Read-only worker thread — press Esc to return to Companion")); return None; }
            self.zoomed_entries.push(ThreadDisplayEntry::User { text: raw.clone(), timestamp: ts }); self.zoomed_epoch = self.zoomed_epoch.wrapping_add(1); self.busy = true;
            return Some(UiCommand::SendThreadMessage { target: self.active_thread.clone(), text: raw, sent_ms });
        }
        self.push_chat_line(format!("User: {raw}"), ts); self.companion_phase = CompanionPhase::Acknowledging; self.busy = true;
        Some(UiCommand::SendUserMessage { text: raw, sent_ms })
    }
    fn run_slash_command(&mut self, raw: &str) -> Option<UiCommand> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "/settings" | "/config" => self.switch_view(ActiveView::Settings), "/probes" | "/ledger" => self.switch_view(ActiveView::Probes),
            "/clone" => self.switch_view(ActiveView::Clone), "/chat" => { let c = self.switch_view(ActiveView::Chat); self.chat_focus = ChatFocus::Composer; c }
            "/setup" | "/providers" => { self.wizard.active = true; None } "/models" => self.open_quick_picker(None, None),
            "/profile" | "/profiles" => { self.open_profile_modal(None); None } "/sessions" => Some(self.open_sessions_modal()),
            "/stats" => Some(self.open_stats_modal()), "/report" => Some(self.open_report_modal()),
            "/allow-net" => Some(UiCommand::ToggleProjectNetwork),
            "/help" => { self.help_open = true; None } "/quit" | "/exit" => { self.should_quit = true; None }
            "/learn" => { self.push_toast(ToastItem::info("Running /learn via SystemEnhancer...")); Some(UiCommand::RunLearn { focus: None, rev: self.ext_rev }) }
            _ => if let Some(name) = trimmed.strip_prefix("/profile ").map(str::trim).filter(|s| !s.is_empty()) { self.apply_profile_named(name).then_some(UiCommand::ProviderSwitched) }
                else if let Some(focus) = trimmed.strip_prefix("/learn ").map(str::trim).filter(|s| !s.is_empty()) {
                    self.push_toast(ToastItem::info("Running /learn via SystemEnhancer..."));
                    Some(UiCommand::RunLearn { focus: Some(focus.to_string()), rev: self.ext_rev })
                }
                else if let Some(cmd) = parse_palette_slash(trimmed) { Some(cmd) }
                else { self.push_toast(ToastItem::info(format!("Unknown command: {trimmed}"))); None },
        }
    }
    fn toggle_clone_pause(&mut self) { let prev = self.settings.clone_tune.clone(); self.settings.clone_tune.paused = !prev.paused; self.persist_clone_tune(prev); }
    fn set_clone_preset(&mut self, p: CloneTunePreset) { let prev = self.settings.clone_tune.clone(); self.settings.clone_tune.apply_preset(p); self.persist_clone_tune(prev); }
    fn cycle_clone_preset(&mut self) {
        self.set_clone_preset(match self.settings.clone_tune.preset { CloneTunePreset::Feather => CloneTunePreset::Balanced, CloneTunePreset::Balanced => CloneTunePreset::Fast, _ => CloneTunePreset::Feather });
    }
    fn persist_clone_tune(&mut self, prev: CloneTuneConfig) {
        if let Err(e) = self.settings.save_to(&self.config_path) { self.settings.clone_tune = prev; self.push_toast(ToastItem::error("Failed to save clone settings", e.to_string())); return; }
        if let Err(e) = self.settings.clone_tune.save_live_config(&CloneTuneConfig::live_config_path(&self.data_dir)) { self.settings.clone_tune = prev; let _ = self.settings.save_to(&self.config_path); self.push_toast(ToastItem::error("Failed to update live trainer config", e.to_string())); return; }
        self.clone_metrics.preset = self.settings.clone_tune.preset.label().into();
        self.clone_metrics.state = if self.settings.clone_tune.paused { "paused".into() } else { "idle".into() };
        self.push_toast(ToastItem::info(format!("Clone tune: {} ({})", self.clone_metrics.preset, self.clone_metrics.state)));
    }
    fn toggle_decider_kind(&mut self) -> bool {
        let prev = self.settings.clone();
        self.settings.decider_kind = if prev.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision };
        self.settings.sync_active_profile_from_current();
        let msg = format!("Decider: {}", if self.settings.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" });
        let ok = self.commit_settings(prev, "Failed to save decider setting", msg);
        if ok { self.quick_picker.sync_from_settings(&self.settings); }
        ok
    }
    fn cycle_turn_budget(&mut self) -> bool {
        let prev = self.settings.clone();
        let next = match prev.max_executor_turns { 512 => 0, 0 => 128, 128 => 256, _ => 512 };
        (self.settings.max_specifier_turns, self.settings.max_executor_turns) = (next, next);
        self.commit_settings(prev, "Failed to save turn budget", format!("Turn budget: {}", if next == 0 { "Unlimited".into() } else { next.to_string() }))
    }
    fn cycle_circuit_breaker(&mut self) -> bool {
        let prev = self.settings.clone();
        let next = match prev.circuit_breaker_threshold { 3 => 5, 5 => 8, 8 => 10, _ => 3 };
        self.settings.circuit_breaker_threshold = next;
        self.commit_settings(prev, "Failed to save circuit breaker", format!("Circuit breaker: {next} consecutive failures"))
    }
    pub fn toggle_selected_extension(&mut self) {
        use crate::ext_router::{AgentRole, ExtensionRoute, ExtensionsStore};
        let Some(cfg_dir) = self.config_path.parent() else { return; };
        let path = ExtensionsStore::path_in(cfg_dir);
        let mut store = ExtensionsStore::load_from(&path);
        let trusted = crate::session::SessionStore::new(self.data_dir.clone()).ensure_project(&self.workspace_dir).map(|p| p.trusted_mcp_servers).unwrap_or_default();
        let (skills, mcps) = (crate::skills::discover_skills(&self.workspace_dir, &self.data_dir, &store), crate::mcp_config::discover_mcp_servers(&self.workspace_dir, &self.data_dir, &store, &trusted));
        let plugins: Vec<String> = store.plugins.keys().cloned().collect();
        let total = plugins.len() + skills.len() + mcps.len();
        if total == 0 { return; }
        let idx = self.ext_cursor.min(total - 1); self.ext_cursor = idx;
        let toggle = |map: &mut std::collections::BTreeMap<String, ExtensionRoute>, name: &str, src: &str| {
            let r = map.entry(name.to_string()).or_insert_with(|| ExtensionRoute { enabled: true, agents: vec![AgentRole::Specifier, AgentRole::Executor], rationale: "default".into(), locked: false, source: src.into() });
            r.enabled = !r.enabled; r.enabled
        };
        let lbl = |on: bool| if on { "enabled" } else { "disabled" };
        let res: anyhow::Result<String> = if idx < plugins.len() {
            let (name, next) = (&plugins[idx], !store.plugins[&plugins[idx]].enabled);
            crate::plugins::set_plugin_enabled(name, next, cfg_dir).map(|()| format!("Plugin '{name}' {}", lbl(next)))
        } else if idx < plugins.len() + skills.len() {
            let sk = &skills[idx - plugins.len()]; let en = toggle(&mut store.skills, &sk.name, &sk.source); store.save_to(&path).map(|()| format!("Skill '{}' {}", sk.name, lbl(en)))
        } else {
            let m = &mcps[idx - plugins.len() - skills.len()]; let en = toggle(&mut store.mcps, &m.name, &m.source); store.save_to(&path).map(|()| format!("MCP '{}' {}", m.name, lbl(en)))
        };
        match res { Ok(msg) => { self.ext_rev = self.ext_rev.wrapping_add(1); self.push_toast(ToastItem::info(msg)); } Err(e) => self.push_toast(ToastItem::error("Failed to save extension state", e.to_string())) }
    }
}

pub fn parse_palette_slash(query: &str) -> Option<UiCommand> {
    let q = query.trim();
    if q == "/chats" { return Some(UiCommand::ManageChat(ChatUiAction::List)); }
    if q == "/new" { return Some(UiCommand::ManageChat(ChatUiAction::New(None))); }
    let (cmd, arg) = q.split_once(' ').map(|(c, a)| (c, a.trim()))?;
    Some(UiCommand::ManageChat(match cmd {
        "/new" => ChatUiAction::New(Some(arg.into())), "/switch" => ChatUiAction::Switch(arg.into()), "/rename" => ChatUiAction::Rename(arg.into()),
        "/delete" => ChatUiAction::Delete(arg.into()), "/attach" => ChatUiAction::Attach(PathBuf::from(arg)), "/allow" => ChatUiAction::Allow(PathBuf::from(arg)),
        _ => return None,
    }))
}
