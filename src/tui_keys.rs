use crate::{
    clone_trainer::{CloneTuneConfig, CloneTunePreset}, config::{DeciderKind, UserSettings, save_persona},
    orchestrator::UserAnswer, sandbox::PermissionDecision, setup_wizard::WizardAction,
    tui_modals::{handle_wizard_key, palette_entries}, tui_sessions::handle_sessions_key,
    tui_state::{ActiveView, AppState, ChatFocus, ChatUiAction, UiCommand},
};
use opentui::input::{KeyCode, Modifiers};
use std::path::PathBuf;

impl AppState {
    pub fn handle_key(&mut self, code: KeyCode, modifiers: Modifiers) -> Option<UiCommand> {
        if code == KeyCode::Char('c') && modifiers.contains(Modifiers::CTRL) { self.should_quit = true; return None; }
        if self.quit_armed { if code == KeyCode::Char('q') { self.should_quit = true; } else { self.quit_armed = false; } return None; }
        if self.pending_permission.is_some() { return self.handle_permission_key(code); }
        if self.wizard.active {
            let act = handle_wizard_key(&mut self.wizard, &mut self.chat_history, code);
            if act == WizardAction::Close && let Ok(s) = UserSettings::load_from(&self.config_path) { self.settings = s; }
            return match act { WizardAction::StartBootstrap => Some(UiCommand::RunSetupBootstrap), WizardAction::StartOAuthLogin => Some(UiCommand::RunOAuthLogin { cancel: self.wizard.oauth_cancel.clone().unwrap_or_else(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))) }), _ => None };
        }
        if self.help_open { if matches!(code, KeyCode::Escape | KeyCode::Char('?') | KeyCode::Enter) { self.help_open = false; } return None; }
        if self.active_error.is_some() && code == KeyCode::Escape { self.active_error = None; self.status_whisper = "Ready.".into(); return None; }
        if self.palette_open { return self.handle_palette_key(code); }
        if self.sessions.open { return handle_sessions_key(&mut self.sessions, code, self.project_id.as_deref()); }
        if self.pending_escalation.is_some() && !self.esc_deferred { return self.handle_escalation_key(code); }
        if self.view == ActiveView::Chat && self.chat_focus != ChatFocus::Nav { return self.handle_chat_typing_key(code); }
        if self.view == ActiveView::Settings && self.editing_persona { return self.handle_persona_edit_key(code); }
        self.handle_nav_key(code)
    }
    pub fn has_blocking_modal(&self) -> bool {
        self.pending_permission.is_some() || self.wizard.active || self.help_open || self.palette_open
            || self.sessions.open || (self.pending_escalation.is_some() && !self.esc_deferred)
    }
    pub fn submit_palette_selection(&mut self) -> Option<UiCommand> {
        let id = palette_entries(&self.palette_query).get(self.palette_cursor).map(|e| e.id);
        let query = self.palette_query.trim().to_string();
        self.palette_open = false; self.palette_query.clear();
        if let Some(cmd) = parse_palette_slash(&query) { return Some(cmd); }
        self.run_palette_action(id.unwrap_or(""))
    }

    fn handle_permission_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        let dec = match code {
            KeyCode::Char('y' | 'Y') => PermissionDecision::AllowOnce, KeyCode::Char('c' | 'C') => PermissionDecision::AllowForConversation,
            KeyCode::Char('p' | 'P') => PermissionDecision::AllowForProject, KeyCode::Char('n' | 'N') | KeyCode::Escape => PermissionDecision::Deny,
            _ => return None,
        };
        self.pending_permission = None;
        Some(UiCommand::ReplyPermission(dec))
    }

    fn handle_escalation_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => { self.esc_deferred = true; None }
            KeyCode::Tab => { self.esc_focus_note = !self.esc_focus_note; None }
            KeyCode::Backspace => { if self.esc_focus_note { self.esc_note.pop(); } else { self.esc_verdict.pop(); } None }
            KeyCode::Char(c) => { if self.esc_focus_note { self.esc_note.push(c); } else { self.esc_verdict.push(c); } None }
            KeyCode::Enter => {
                let res = self.esc_verdict.trim().to_string();
                if res.is_empty() { return None; }
                let why = if self.esc_note.trim().is_empty() { res.clone() } else { self.esc_note.trim().to_string() };
                let esc = self.pending_escalation.take()?;
                self.esc_verdict.clear(); self.esc_note.clear(); self.busy = true;
                Some(UiCommand::ResolveEscalation { escalation: esc, resolution: res, reasoning: why })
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
            "view_chat" => self.view = ActiveView::Chat, "view_probes" => self.view = ActiveView::Probes,
            "view_clone" => self.view = ActiveView::Clone, "view_settings" => self.view = ActiveView::Settings,
            "setup" => self.wizard.active = true,
            "persona" => { self.view = ActiveView::Settings; self.settings_section = 4; self.editing_persona = true; }
            "web_search" => { self.view = ActiveView::Settings; self.settings_section = 6; }
            "extensions" => { self.view = ActiveView::Settings; self.settings_section = 7; }
            "toggle_pause" => self.toggle_clone_pause(), "toggle_decider" => self.toggle_decider_kind(),
            "preset_feather" => self.set_clone_preset(CloneTunePreset::Feather),
            "preset_balanced" => self.set_clone_preset(CloneTunePreset::Balanced),
            "preset_fast" => self.set_clone_preset(CloneTunePreset::Fast),
            "chat_new" => return Some(UiCommand::ManageChat(ChatUiAction::New(None))),
            "sessions" => self.sessions.open_and_refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref()),
            "escalation" => self.esc_deferred = false,
            _ => {}
        }
        None
    }

    fn handle_chat_typing_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => { self.chat_focus = ChatFocus::Nav; None }
            KeyCode::Tab => { self.chat_focus = if self.chat_focus == ChatFocus::Answer { ChatFocus::Note } else { ChatFocus::Answer }; None }
            KeyCode::Up if self.pending_question.is_some() => { self.option_cursor = self.option_cursor.saturating_sub(1); None }
            KeyCode::Down if self.pending_question.is_some() => {
                let max = self.pending_question.as_ref().map(|q| q.options.len()).unwrap_or(0);
                self.option_cursor = (self.option_cursor + 1).min(max); None
            }
            KeyCode::Enter => self.submit_chat_input(),
            KeyCode::Backspace => { if self.chat_focus == ChatFocus::Note { self.note_input.pop(); } else { self.input.pop(); } None }
            KeyCode::Char('/') if self.chat_focus == ChatFocus::Answer && self.input.is_empty() => { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; None }
            KeyCode::Char(c) => { if self.chat_focus == ChatFocus::Note { self.note_input.push(c); } else { self.input.push(c); } None }
            _ => None,
        }
    }

    fn handle_persona_edit_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Escape => { let _ = save_persona(&self.persona_path, &self.persona_text); self.editing_persona = false; self.status_whisper = "Saved PERSONA.md.".into(); }
            KeyCode::Enter => self.persona_text.push('\n'),
            KeyCode::Backspace => { self.persona_text.pop(); }
            KeyCode::Char(c) => self.persona_text.push(c),
            _ => {}
        }
        None
    }

    fn handle_nav_key(&mut self, code: KeyCode) -> Option<UiCommand> {
        match code {
            KeyCode::Char('1') => self.view = ActiveView::Chat, KeyCode::Char('2') => self.view = ActiveView::Probes,
            KeyCode::Char('3') => self.view = ActiveView::Clone, KeyCode::Char('4') => self.view = ActiveView::Settings,
            KeyCode::Char('/') => { self.palette_open = true; self.palette_query.clear(); self.palette_cursor = 0; }
            KeyCode::Char('s') => self.sessions.open_and_refresh(&self.data_dir, self.project_id.as_deref(), self.conv_id.as_deref()),
            KeyCode::Char('?') => self.help_open = true, KeyCode::Char('q') => self.quit_armed = true,
            KeyCode::Char('e') if self.pending_escalation.is_some() => self.esc_deferred = false,
            KeyCode::Char('i') | KeyCode::Enter if self.view == ActiveView::Chat => self.chat_focus = ChatFocus::Answer,
            KeyCode::Char('x') if self.view == ActiveView::Chat && self.pending_question.is_some() => { self.pending_question = None; self.chat_focus = ChatFocus::Answer; }
            KeyCode::Tab if self.view == ActiveView::Probes => self.probes_focus_feed = !self.probes_focus_feed,
            KeyCode::Up | KeyCode::Char('k') if self.view == ActiveView::Probes => self.probe_cursor = self.probe_cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') if self.view == ActiveView::Probes => self.probe_cursor = (self.probe_cursor + 1).min(self.ledger.requirements.len().saturating_sub(1)),
            KeyCode::Char('p') if self.view == ActiveView::Clone => self.toggle_clone_pause(),
            KeyCode::Char('f') if self.view == ActiveView::Clone => self.set_clone_preset(CloneTunePreset::Feather),
            KeyCode::Char('b') if self.view == ActiveView::Clone => self.set_clone_preset(CloneTunePreset::Balanced),
            KeyCode::Up | KeyCode::Char('k') if self.view == ActiveView::Settings => self.settings_section = self.settings_section.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') if self.view == ActiveView::Settings => self.settings_section = (self.settings_section + 1).min(7),
            KeyCode::Char('p') if self.view == ActiveView::Settings && self.settings_section == 0 => self.toggle_provider(),
            KeyCode::Char('o') if self.view == ActiveView::Settings && self.settings_section == 0 => self.toggle_provider_enabled("opencode"),
            KeyCode::Char('r') if self.view == ActiveView::Settings && self.settings_section == 0 => self.toggle_provider_enabled("openrouter"),
            KeyCode::Char('u') if self.view == ActiveView::Settings && self.settings_section == 0 => self.unset_primary_credential(),
            KeyCode::Char('l') if self.view == ActiveView::Settings && self.settings_section == 0 && crate::auth::opencode_oauth_enabled() => {
                self.wizard.active = true; self.wizard.step = crate::setup_wizard::WizardStep::ProviderKey;
                self.wizard.select_auth_row(0); self.wizard.begin_oauth_login();
                return Some(UiCommand::RunOAuthLogin { cancel: self.wizard.oauth_cancel.clone().unwrap_or_else(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))) });
            }
            KeyCode::Char('p') if self.view == ActiveView::Settings && self.settings_section == 7 => self.ext_cursor = self.ext_cursor.saturating_sub(1),
            KeyCode::Char('n') if self.view == ActiveView::Settings && self.settings_section == 7 => self.ext_cursor = self.ext_cursor.saturating_add(1),
            KeyCode::Char('t') if self.view == ActiveView::Settings && self.settings_section == 1 => self.cycle_turn_budget(),
            KeyCode::Enter | KeyCode::Char(' ') if self.view == ActiveView::Settings => match self.settings_section {
                0 | 6 => self.wizard.active = true, 1 => self.toggle_decider_kind(), 2 => self.cycle_clone_preset(),
                4 => self.editing_persona = true, 7 => self.toggle_selected_extension(), _ => {}
            },
            _ => {}
        }
        None
    }

    pub fn submit_chat_input(&mut self) -> Option<UiCommand> {
        let raw = self.input.trim().to_string();
        let note = (!self.note_input.trim().is_empty()).then(|| self.note_input.trim().to_string());
        self.input.clear(); self.note_input.clear(); self.chat_focus = ChatFocus::Answer;
        if let Some(pending) = self.pending_question.take() {
            let selected = if !raw.is_empty() {
                let nums: Vec<String> = raw.split(',').filter_map(|p| p.trim().parse::<usize>().ok().and_then(|n| n.checked_sub(1)).and_then(|i| pending.options.get(i).cloned())).collect();
                if nums.is_empty() { vec![raw.clone()] } else { nums }
            } else if let Some(opt) = pending.options.get(self.option_cursor) { vec![opt.clone()] } else { self.pending_question = Some(pending); return None; };
            self.chat_history.push(if let Some(n) = &note { format!("User: {} [Note: {n}]", selected.join("; ")) } else { format!("User: {}", selected.join("; ")) });
            self.busy = true;
            return Some(UiCommand::AnswerPendingQuestion { question: pending, answer: UserAnswer { selected, custom: None, note } });
        }
        if raw.is_empty() { return None; }
        self.chat_history.push(format!("User: {raw}"));
        self.busy = true;
        Some(UiCommand::SendUserMessage { text: raw })
    }

    fn toggle_clone_pause(&mut self) { self.settings.clone_tune.paused = !self.settings.clone_tune.paused; self.persist_clone_tune(); }
    fn set_clone_preset(&mut self, p: CloneTunePreset) { self.settings.clone_tune.apply_preset(p); self.persist_clone_tune(); }
    fn cycle_clone_preset(&mut self) { let next = match self.settings.clone_tune.preset { CloneTunePreset::Feather => CloneTunePreset::Balanced, CloneTunePreset::Balanced => CloneTunePreset::Fast, _ => CloneTunePreset::Feather }; self.set_clone_preset(next); }
    fn persist_clone_tune(&mut self) {
        let _ = self.settings.save_to(&self.config_path); let _ = self.settings.clone_tune.save_live_config(&CloneTuneConfig::live_config_path(&self.data_dir));
        self.clone_metrics.preset = self.settings.clone_tune.preset.label().into(); self.clone_metrics.state = if self.settings.clone_tune.paused { "paused".into() } else { "idle".into() };
        self.status_whisper = format!("Clone tune: {} (paused={})", self.clone_metrics.preset, self.settings.clone_tune.paused);
    }
    fn toggle_provider(&mut self) {
        let mut prio = self.settings.normalized_priority(); prio.rotate_left(1); let top = prio[0].clone();
        self.settings.apply_provider_defaults(&top); self.settings.provider_priority = prio; let _ = self.settings.save_to(&self.config_path);
        self.wizard = crate::setup_wizard::SetupWizardState::from_settings(&self.settings, self.config_path.clone(), self.data_dir.clone(), false);
        self.status_whisper = format!("Priority -> {}", self.settings.provider_priority.join(" -> "));
    }
    fn toggle_provider_enabled(&mut self, p: &str) { let next = !self.settings.is_provider_enabled(p); self.settings.set_provider_enabled(p, next); let _ = self.settings.save_to(&self.config_path); self.status_whisper = format!("{} {}.", UserSettings::provider_label_for(p), if next { "enabled" } else { "disabled" }); }
    fn unset_primary_credential(&mut self) {
        let prov = self.settings.effective_primary_provider().to_string();
        self.settings.clear_credential_for(&prov);
        let env_left = self.settings.has_credential_for(&prov);
        if !env_left { self.settings.set_provider_enabled(&prov, false); }
        let _ = self.settings.save_to(&self.config_path);
        self.wizard = crate::setup_wizard::SetupWizardState::from_settings(&self.settings, self.config_path.clone(), self.data_dir.clone(), false);
        self.status_whisper = if env_left { format!("{} credential unset; still enabled via env key.", UserSettings::provider_label_for(&prov)) } else { format!("{} logged out and disabled. Run `mochi auth login` or open Setup Wizard.", UserSettings::provider_label_for(&prov)) };
    }
    fn toggle_decider_kind(&mut self) { self.settings.decider_kind = if self.settings.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision }; let _ = self.settings.save_to(&self.config_path); self.status_whisper = format!("Judge Decider mode -> {:?}", self.settings.decider_kind); }
    fn cycle_turn_budget(&mut self) { let next = match self.settings.max_executor_turns { 512 => 0, 0 => 128, 128 => 256, _ => 512 }; self.settings.max_specifier_turns = next; self.settings.max_executor_turns = next; let _ = self.settings.save_to(&self.config_path); self.status_whisper = format!("Turn budget -> {}", if next == 0 { "Unlimited".into() } else { next.to_string() }); }
    fn toggle_selected_extension(&mut self) {
        let Some(cfg_dir) = self.config_path.parent() else { return; };
        let path = crate::ext_router::ExtensionsStore::path_in(cfg_dir);
        let mut store = crate::ext_router::ExtensionsStore::load_from(&path);
        let trusted = crate::session::SessionStore::new(self.data_dir.clone()).ensure_project(&self.workspace_dir).map(|p| p.trusted_mcp_servers).unwrap_or_default();
        let skills = crate::skills::discover_skills(&self.workspace_dir, &self.data_dir, &store);
        let mcps = crate::mcp_config::discover_mcp_servers(&self.workspace_dir, cfg_dir, &self.data_dir, &store, &trusted);
        let plugins: Vec<String> = store.plugins.keys().cloned().collect();
        let total = plugins.len() + skills.len() + mcps.len();
        if total == 0 { return; }
        let idx = self.ext_cursor.min(total - 1); self.ext_cursor = idx;
        let def = |src: &str| crate::ext_router::ExtensionRoute { enabled: true, agents: vec![crate::ext_router::AgentRole::Specifier, crate::ext_router::AgentRole::Executor], rationale: "default".into(), locked: false, source: src.into() };
        if idx < plugins.len() {
            let name = &plugins[idx]; let next = !store.plugins[name].enabled; let _ = crate::plugins::set_plugin_enabled(name, next, cfg_dir);
            self.status_whisper = format!("Plugin '{name}' {}.", if next { "enabled" } else { "disabled" });
        } else if idx < plugins.len() + skills.len() {
            let sk = &skills[idx - plugins.len()]; let en = { let r = store.skills.entry(sk.name.clone()).or_insert_with(|| def(&sk.source)); r.enabled = !r.enabled; r.enabled };
            let _ = store.save_to(&path); self.status_whisper = format!("Skill '{}' {}.", sk.name, if en { "enabled" } else { "disabled" });
        } else {
            let m = &mcps[idx - plugins.len() - skills.len()]; let en = { let r = store.mcps.entry(m.name.clone()).or_insert_with(|| def(&m.source)); r.enabled = !r.enabled; r.enabled };
            let _ = store.save_to(&path); self.status_whisper = format!("MCP '{}' {}.", m.name, if en { "enabled" } else { "disabled" });
        }
    }
}

fn parse_palette_slash(query: &str) -> Option<UiCommand> {
    let mut parts = query.splitn(2, ' ');
    let (cmd, arg) = (parts.next()?.trim_start_matches('/'), parts.next().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string));
    let act = match cmd {
        "chats" => ChatUiAction::List, "new" => ChatUiAction::New(arg), "switch" => ChatUiAction::Switch(arg?),
        "rename" => ChatUiAction::Rename(arg?), "delete" => ChatUiAction::Delete(arg?),
        "attach" => ChatUiAction::Attach(PathBuf::from(arg?)), "allow" => ChatUiAction::Allow(PathBuf::from(arg?)), _ => return None,
    };
    Some(UiCommand::ManageChat(act))
}
