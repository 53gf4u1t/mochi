use crate::auth::OauthTokens;
use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, UserSettings};
pub use crate::models_cache::{ModelOption, builtin_model_catalog_for, fetch_provider_catalog};
use crate::setup::{SetupReadiness, bootstrap_resources, check_readiness};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use anyhow::Result;
use opentui::prelude::*;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep { ProviderKey = 0, Models = 1, CloneTune = 2, Install = 3, Summary = 4 }

impl WizardStep {
    pub const ALL: [WizardStep; 5] = [Self::ProviderKey, Self::Models, Self::CloneTune, Self::Install, Self::Summary];
    pub fn index(self) -> usize { self as usize }
    pub fn title(self) -> &'static str {
        match self { Self::ProviderKey => "Providers", Self::Models => "Models", Self::CloneTune => "Clone", Self::Install => "Runtime", Self::Summary => "Ready" }
    }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderSubView { List, Configure, EditKey }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderAction { OAuthLogin, EditKey, MakePrimary, ToggleEnabled, SignOut, Back }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close, FetchCatalog, StartOAuthLogin }

#[derive(Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub provider: String, pub provider_priority: Vec<String>, pub disabled_providers: Vec<String>,
    pub opencode_key_mask: String, pub openrouter_key_mask: String,
    pub provider_view: ProviderSubView, pub provider_cursor: usize, pub action_cursor: usize, pub install_cursor: usize,
    pub api_key_input: String, pub status_msg: String, pub config_path: PathBuf, pub data_dir: PathBuf,
    pub orchestrator_model: String, pub specifier_model: String, pub executor_model: String,
    pub decider_model: String, pub decider_kind: DeciderKind, pub research_model: String,
    pub clone_model: String, pub clone_url: String, pub clone_preset: CloneTunePreset,
    pub role_idx: usize, pub model_search: String, pub model_cursor: usize,
    pub catalog: Vec<ModelOption>, pub catalog_live: bool,
    pub readiness: SetupReadiness, pub bootstrapping: bool, pub bootstrap_log: Vec<String>, pub spinner_tick: usize,
    pub oauth_in_progress: bool, pub oauth_cancel: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for SetupWizardState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SetupWizardState")
            .field("active", &self.active).field("step", &self.step).field("provider", &self.provider)
            .field("provider_view", &self.provider_view).field("api_key_input", &"[redacted]")
            .field("status_msg", &self.status_msg).field("oauth_in_progress", &self.oauth_in_progress).finish_non_exhaustive()
    }
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let readiness = check_readiness(&config_path, &data_dir, s);
        let mask_for = |p: &str| s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "Not configured".into());
        let prio = s.normalized_priority();
        let provider = s.effective_primary_provider().to_string();
        let provider_cursor = prio.iter().position(|p| p == &provider).unwrap_or(0);
        let map_m = |m: &str| if s.provider == provider { m.to_string() } else { crate::provider_chain::map_model_for_provider(m, &provider) };
        Self {
            active, step: WizardStep::ProviderKey, provider: provider.clone(), provider_priority: prio, disabled_providers: s.disabled_providers.clone(),
            opencode_key_mask: mask_for("opencode"), openrouter_key_mask: mask_for("openrouter"),
            provider_view: ProviderSubView::List, provider_cursor, action_cursor: 0, install_cursor: 0,
            api_key_input: String::new(), status_msg: String::new(), config_path, data_dir,
            orchestrator_model: map_m(&s.orchestrator_model), specifier_model: map_m(&s.specifier_model),
            executor_model: map_m(&s.executor_model), decider_model: map_m(&s.decider_model), decider_kind: s.decider_kind, research_model: map_m(&s.research_model),
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            role_idx: 0, model_search: String::new(), model_cursor: 0, catalog: builtin_model_catalog_for(&provider), catalog_live: false,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0, oauth_in_progress: false, oauth_cancel: None,
        }
    }

    pub fn key_mask_for(&self, p: &str) -> &str { if p == "opencode" { &self.opencode_key_mask } else { &self.openrouter_key_mask } }
    pub fn has_cred_for(&self, p: &str) -> bool { self.key_mask_for(p) != "Not configured" }
    pub fn is_provider_enabled(&self, p: &str) -> bool { !self.disabled_providers.iter().any(|d| d == p) }
    pub fn is_editing_key(&self) -> bool { self.step == WizardStep::ProviderKey && self.provider_view == ProviderSubView::EditKey }
    pub fn is_filtering_models(&self) -> bool { self.step == WizardStep::Models }
    pub fn provider_at(&self, idx: usize) -> Option<&str> { self.provider_priority.get(idx).map(String::as_str) }

    pub fn provider_actions(&self) -> Vec<ProviderAction> {
        let mut out = Vec::new();
        if self.provider == "opencode" && crate::auth::opencode_oauth_enabled() { out.push(ProviderAction::OAuthLogin); }
        out.push(ProviderAction::EditKey);
        if self.provider_priority.first().map(String::as_str) != Some(self.provider.as_str()) { out.push(ProviderAction::MakePrimary); }
        out.push(ProviderAction::ToggleEnabled);
        if self.has_cred_for(&self.provider) { out.push(ProviderAction::SignOut); }
        out.push(ProviderAction::Back);
        out
    }

    pub fn select_provider(&mut self, prov: &str) {
        if self.provider == prov { return; }
        self.provider = prov.into();
        let (o, s, e, d, r) = UserSettings::default_models_for(&self.provider);
        self.orchestrator_model = o.into(); self.specifier_model = s.into(); self.executor_model = e.into(); self.decider_model = d.into(); self.research_model = r.into();
        self.catalog = builtin_model_catalog_for(&self.provider); self.catalog_live = false; self.model_cursor = 0;
    }

    pub fn open_provider_config(&mut self, prov: &str) {
        self.select_provider(prov);
        self.provider_view = ProviderSubView::Configure;
        self.action_cursor = 0;
        self.status_msg.clear();
    }

    pub fn promote_selected_provider(&mut self) {
        self.provider_priority.retain(|p| p != &self.provider);
        self.provider_priority.insert(0, self.provider.clone());
        let _ = self.persist_settings();
        self.status_msg = format!("{} is now your primary provider.", UserSettings::provider_label_for(&self.provider));
    }

    pub fn toggle_selected_provider_enabled(&mut self) {
        let p = self.provider.clone();
        if self.is_provider_enabled(&p) { self.disabled_providers.push(p.clone()); } else { self.disabled_providers.retain(|d| d != &p); }
        let _ = self.persist_settings();
        self.status_msg = format!("{} {}.", UserSettings::provider_label_for(&p), if self.is_provider_enabled(&p) { "enabled" } else { "disabled" });
    }

    pub fn unset_selected_credential(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let p = self.provider.clone();
        s.clear_credential_for(&p);
        if !s.has_credential_for(&p) { self.disabled_providers.push(p.clone()); self.disabled_providers.sort(); self.disabled_providers.dedup(); }
        let _ = self.finish_persist(s);
        self.status_msg = format!("Removed {} credential.", UserSettings::provider_label_for(&p));
    }

    pub fn filtered_models(&self) -> Vec<&ModelOption> {
        let q = self.model_search.trim().to_ascii_lowercase();
        if q.is_empty() { return self.catalog.iter().collect(); }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.catalog.iter().filter(|m| { let hay = format!("{} {} {}", m.id, m.tag, if m.free { "free" } else { "paid" }).to_ascii_lowercase(); tokens.iter().all(|t| hay.contains(t)) }).collect()
    }
    pub fn decider_row_offset(&self) -> usize { usize::from(self.role_idx == 3 && self.model_search.trim().is_empty()) }
    pub fn model_list_len(&self) -> usize { self.filtered_models().len() + self.decider_row_offset() }
    pub fn current_role_model(&self) -> &str { match self.role_idx { 0 => &self.orchestrator_model, 1 => &self.specifier_model, 2 => &self.executor_model, 3 => &self.decider_model, _ => &self.research_model } }
    pub fn set_current_role_model(&mut self, id: String) { match self.role_idx { 0 => self.orchestrator_model = id, 1 => self.specifier_model = id, 2 => self.executor_model = id, 3 => self.decider_model = id, _ => self.research_model = id } }
    pub fn toggle_decider_kind(&mut self) { self.decider_kind = if self.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision }; self.status_msg = format!("Decider mode: {}", if self.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" }); }
    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) { if models.is_empty() { return; } self.catalog = models; self.catalog_live = true; let len = self.model_list_len(); self.model_cursor = if len == 0 { 0 } else { self.model_cursor.min(len - 1) }; }

    pub fn persist_settings(&mut self) -> Result<UserSettings> {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let typed = self.api_key_input.trim().to_string();
        if !typed.is_empty() { let prov = self.provider.clone(); s.set_api_key_for(&prov, typed); s.set_provider_enabled(&prov, true); self.disabled_providers.retain(|d| d != &prov); self.api_key_input.clear(); }
        self.finish_persist(s)
    }

    fn finish_persist(&mut self, mut s: UserSettings) -> Result<UserSettings> {
        s.provider = self.provider.clone(); s.provider_priority = self.provider_priority.clone(); s.disabled_providers = self.disabled_providers.clone();
        s.orchestrator_model = self.orchestrator_model.clone(); s.specifier_model = self.specifier_model.clone();
        s.executor_model = self.executor_model.clone(); s.decider_model = self.decider_model.clone();
        s.decider_kind = self.decider_kind; s.research_model = self.research_model.clone(); s.clone_tune.apply_preset(self.clone_preset);
        s.save_to(&self.config_path)?;
        self.opencode_key_mask = s.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "Not configured".into());
        self.openrouter_key_mask = s.credential_for("openrouter").map(|c| c.summary()).unwrap_or_else(|| "Not configured".into());
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s);
        Ok(s)
    }

    pub fn begin_oauth_login(&mut self) { self.oauth_in_progress = true; self.oauth_cancel = Some(Arc::new(AtomicBool::new(false))); self.status_msg = "Opening browser sign-in… approve in your browser (Esc cancels).".into(); }
    pub fn cancel_oauth_login(&mut self) { if let Some(c) = &self.oauth_cancel { c.store(true, Ordering::Relaxed); } }
    pub fn apply_oauth_code(&mut self, url: &str, code: &str) { self.push_log(format!("Open {url} and enter code {code} (Esc cancels).")); }
    pub fn apply_oauth_done(&mut self, result: std::result::Result<OauthTokens, String>) -> Result<UserSettings> {
        self.oauth_in_progress = false; self.oauth_cancel = None;
        match result {
            Ok(tokens) => {
                let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
                s.auth.set_oauth("opencode", &tokens); s.clear_legacy_key_for("opencode");
                self.disabled_providers.retain(|d| d != "opencode");
                let saved = self.finish_persist(s)?;
                let label = saved.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "OAuth".into());
                self.push_log(format!("Signed in to OpenCode ({label})."));
                self.provider_view = ProviderSubView::List;
                Ok(saved)
            }
            Err(e) => { self.push_log(format!("OpenCode sign-in failed: {e}")); Err(anyhow::anyhow!(e)) }
        }
    }
    pub fn push_log(&mut self, line: String) { self.status_msg = line.clone(); self.bootstrap_log.push(line); if self.bootstrap_log.len() > 8 { self.bootstrap_log.remove(0); } }
}

pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    if w.bootstrapping { return if code == KeyCode::Escape { w.active = false; WizardAction::Close } else { WizardAction::None }; }
    if w.oauth_in_progress { if code == KeyCode::Escape { w.cancel_oauth_login(); w.status_msg = "Cancelling sign-in…".into(); } return WizardAction::None; }
    if w.is_editing_key() { return handle_key_edit(w, chat_history, code); }
    if w.step == WizardStep::Models { return handle_models_key(w, code); }

    if code == KeyCode::Escape {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; return WizardAction::None; }
        w.active = false; return WizardAction::Close;
    }
    if matches!(code, KeyCode::BackTab | KeyCode::Left) {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; }
        else { w.step = w.step.prev(); w.provider_view = ProviderSubView::List; }
        return WizardAction::None;
    }
    match w.step {
        WizardStep::ProviderKey => handle_provider_step(w, code),
        WizardStep::CloneTune => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            let idx = presets.iter().position(|p| *p == w.clone_preset).unwrap_or(0);
            match code {
                KeyCode::Up => w.clone_preset = presets[idx.saturating_sub(1)],
                KeyCode::Down => w.clone_preset = presets[(idx + 1).min(presets.len() - 1)],
                KeyCode::Char('1') => w.clone_preset = CloneTunePreset::Feather, KeyCode::Char('2') => w.clone_preset = CloneTunePreset::Balanced,
                KeyCode::Char('3') => w.clone_preset = CloneTunePreset::Fast, KeyCode::Char('4') => w.clone_preset = CloneTunePreset::Custom,
                KeyCode::Enter | KeyCode::Right => { let _ = w.persist_settings(); w.install_cursor = 0; w.step = WizardStep::Install; }
                _ => {}
            }
            WizardAction::None
        }
        WizardStep::Install => {
            let max_i = usize::from(!w.readiness.is_complete());
            match code {
                KeyCode::Up => w.install_cursor = w.install_cursor.saturating_sub(1),
                KeyCode::Down => w.install_cursor = (w.install_cursor + 1).min(max_i),
                KeyCode::Right => w.step = WizardStep::Summary,
                KeyCode::Enter if w.readiness.is_complete() || w.install_cursor == 1 => w.step = WizardStep::Summary,
                KeyCode::Enter => { w.bootstrapping = true; w.push_log("Starting local runtime & RAG model bootstrap…".into()); return WizardAction::StartBootstrap; }
                _ => {}
            }
            WizardAction::None
        }
        WizardStep::Summary if code == KeyCode::Enter => { w.active = false; WizardAction::Close }
        _ => WizardAction::None,
    }
}

fn handle_provider_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.provider_view {
        ProviderSubView::List => match code {
            KeyCode::Up => { w.provider_cursor = w.provider_cursor.saturating_sub(1); WizardAction::None }
            KeyCode::Down => { w.provider_cursor = (w.provider_cursor + 1).min(w.provider_priority.len()); WizardAction::None }
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Models; WizardAction::FetchCatalog }
            KeyCode::Enter => {
                if let Some(p) = w.provider_at(w.provider_cursor).map(str::to_string) { w.open_provider_config(&p); WizardAction::FetchCatalog }
                else { let _ = w.persist_settings(); w.step = WizardStep::Models; WizardAction::FetchCatalog }
            }
            _ => WizardAction::None,
        },
        ProviderSubView::Configure => {
            let actions = w.provider_actions();
            match code {
                KeyCode::Up => { w.action_cursor = w.action_cursor.saturating_sub(1); WizardAction::None }
                KeyCode::Down => { w.action_cursor = (w.action_cursor + 1).min(actions.len().saturating_sub(1)); WizardAction::None }
                KeyCode::Enter => match actions.get(w.action_cursor).copied() {
                    Some(ProviderAction::OAuthLogin) => { w.begin_oauth_login(); WizardAction::StartOAuthLogin }
                    Some(ProviderAction::EditKey) => { w.provider_view = ProviderSubView::EditKey; w.api_key_input.clear(); WizardAction::None }
                    Some(ProviderAction::MakePrimary) => { w.promote_selected_provider(); w.action_cursor = 0; WizardAction::None }
                    Some(ProviderAction::ToggleEnabled) => { w.toggle_selected_provider_enabled(); WizardAction::None }
                    Some(ProviderAction::SignOut) => { w.unset_selected_credential(); w.action_cursor = 0; WizardAction::None }
                    Some(ProviderAction::Back) | None => { w.provider_view = ProviderSubView::List; WizardAction::None }
                },
                _ => WizardAction::None,
            }
        }
        ProviderSubView::EditKey => WizardAction::None,
    }
}

fn handle_key_edit(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    match code {
        KeyCode::Escape => { w.api_key_input.clear(); w.provider_view = ProviderSubView::Configure; }
        KeyCode::Backspace => { w.api_key_input.pop(); }
        KeyCode::Char(c) => { w.api_key_input.push(c); }
        KeyCode::Enter => {
            if w.api_key_input.trim().is_empty() { w.provider_view = ProviderSubView::Configure; return WizardAction::None; }
            match w.persist_settings() {
                Ok(s) => {
                    if let Some(cred) = s.credential_for(&w.provider) {
                        chat_history.push(format!("Saved {} credential ({}) 0600.", UserSettings::provider_label_for(&w.provider), cred.summary()));
                        w.status_msg = format!("Saved {} API key ({}).", UserSettings::provider_label_for(&w.provider), cred.summary());
                    }
                    w.provider_view = ProviderSubView::List;
                    w.provider_cursor = w.provider_priority.len(); // highlight "Continue to Models" next!
                }
                Err(e) => w.status_msg = format!("Save failed: {e}"),
            }
        }
        _ => {}
    }
    WizardAction::None
}

fn handle_models_key(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match code {
        KeyCode::Escape => {
            if !w.model_search.is_empty() { w.model_search.clear(); w.model_cursor = 0; }
            else { w.active = false; return WizardAction::Close; }
        }
        KeyCode::BackTab => { w.step = WizardStep::ProviderKey; w.provider_view = ProviderSubView::List; }
        KeyCode::Left if w.model_search.is_empty() => { w.step = WizardStep::ProviderKey; w.provider_view = ProviderSubView::List; }
        KeyCode::Right if w.model_search.is_empty() => { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
        KeyCode::Tab => { w.role_idx = (w.role_idx + 1) % 5; w.model_cursor = 0; }
        KeyCode::Up => { w.model_cursor = w.model_cursor.saturating_sub(1); }
        KeyCode::Down => { let len = w.model_list_len(); if len > 0 { w.model_cursor = (w.model_cursor + 1).min(len - 1); } }
        KeyCode::Backspace => { w.model_search.pop(); w.model_cursor = 0; }
        KeyCode::Char(c) => { w.model_search.push(c); w.model_cursor = 0; }
        KeyCode::Enter => {
            let off = w.decider_row_offset();
            if off == 1 && w.model_cursor == 0 { w.toggle_decider_kind(); return WizardAction::None; }
            if let Some(sel) = w.filtered_models().get(w.model_cursor.saturating_sub(off)).map(|m| m.id.clone()) {
                w.set_current_role_model(sel.clone()); w.status_msg = format!("Assigned {sel}");
            }
            if w.role_idx < 4 && !w.model_search.is_empty() { w.role_idx += 1; w.model_search.clear(); w.model_cursor = 0; }
            else { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
        }
        _ => {}
    }
    WizardAction::None
}

enum WizardEv { Catalog(Vec<ModelOption>), Log(String), OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>), Done(std::result::Result<SetupReadiness, String>) }

/// Runs the standalone full-screen interactive OpenTUI setup wizard (`mochi setup`).
pub fn run_interactive_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool) -> Result<()> {
    let theme = Theme::load_global();
    let settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    let state = Rc::new(RefCell::new(SetupWizardState::from_settings(&settings, cfg_path.to_path_buf(), data_dir.to_path_buf(), true)));
    let chat_log = Rc::new(RefCell::new(Vec::<String>::new()));
    let app = App::new(AppOptions::default().with_title("Mochi Setup").with_theme(theme.to_opentui_theme())).map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let panel = Rc::new(WizardPanel::new(&app, &theme, true));
    app.root().bg(theme.base).justify(Justify::Center).align_items(Align::Center).add(&panel.root);
    panel.sync(&state.borrow(), &theme);
    panel.focus_active(&state.borrow());

    let spawn_cat = |prov: String, proxy: AppProxy| { std::thread::spawn(move || { if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() && let Ok(list) = rt.block_on(fetch_provider_catalog(&prov)) { let _ = proxy.send(WizardEv::Catalog(list)); } }); };
    spawn_cat(state.borrow().provider.clone(), app.proxy());

    panel.key_input.on_change({ let st = Rc::clone(&state); move |_cx, v| { st.borrow_mut().api_key_input = v.to_string(); } });
    panel.model_search_input.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, v| { let mut w = st.borrow_mut(); w.model_search = v.to_string(); w.model_cursor = 0; pnl.sync(&w, &th); } });
    panel.role_tabs.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, i, _| { let mut w = st.borrow_mut(); w.role_idx = i.min(4); w.model_cursor = 0; pnl.sync(&w, &th); } });
    panel.close_btn.on_mouse(|cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { cx.quit(); } });
    for (idx, tab) in panel.step_pills.iter().enumerate() {
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        tab.on_mouse(move |_cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { let mut w = st.borrow_mut(); w.step = WizardStep::ALL[idx]; w.provider_view = ProviderSubView::List; pnl.sync(&w, &th); pnl.focus_active(&w); } });
    }

    app.on_message({
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        move |_cx, ev: &WizardEv| {
            let mut w = st.borrow_mut();
            match ev {
                WizardEv::Catalog(list) => w.apply_live_catalog(list.clone()),
                WizardEv::Log(line) => w.push_log(line.clone()),
                WizardEv::OAuthCode(url, code) => w.apply_oauth_code(url, code),
                WizardEv::OAuthDone(r) => { let _ = w.apply_oauth_done(r.clone()); }
                WizardEv::Done(Ok(r)) => { w.bootstrapping = false; w.readiness = r.clone(); w.step = WizardStep::Summary; w.push_log("Setup verification complete.".into()); }
                WizardEv::Done(Err(e)) => { w.bootstrapping = false; w.push_log(format!("Error: {e}")); }
            }
            pnl.sync(&w, &th);
        }
    });
    app.set_interval(Duration::from_millis(100), { let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx| { let mut w = st.borrow_mut(); if w.bootstrapping || w.oauth_in_progress { w.spinner_tick = w.spinner_tick.wrapping_add(1); pnl.sync(&w, &th); } } });
    app.on_resize({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, _, _| { pnl.sync(&st.borrow(), &th); } });
    let (cp, dd, proxy) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), app.proxy());
    app.on_key_capture({
        let (st, cl, pnl, th) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone());
        move |cx, key| {
            if key.matches("ctrl+c") { cx.quit(); return; }
            let (in_key, in_models, empty_q) = { let w = st.borrow(); (w.is_editing_key(), w.is_filtering_models(), w.model_search.is_empty()) };
            if in_key && !matches!(key.code, KeyCode::Escape | KeyCode::Enter) { return; }
            if in_models && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down)
                && !(empty_q && matches!(key.code, KeyCode::Left | KeyCode::Right))
            { return; }
            let mut w = st.borrow_mut();
            match handle_wizard_key(&mut w, &mut cl.borrow_mut(), key.code) {
                WizardAction::Close => { cx.quit(); return; }
                WizardAction::FetchCatalog => spawn_cat(w.provider.clone(), proxy.clone()),
                WizardAction::StartOAuthLogin => {
                    let cancel = w.oauth_cancel.clone().unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
                    let prx = proxy.clone();
                    std::thread::spawn(move || {
                        let res = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| format!("runtime error: {e}"))
                            .and_then(|rt| { let px2 = prx.clone(); rt.block_on(crate::auth::run_device_login(None, Some(&cancel), &move |u, c| { let _ = px2.send(WizardEv::OAuthCode(u.into(), c.into())); })).map_err(|e| e.to_string()) });
                        let _ = prx.send(WizardEv::OAuthDone(res));
                    });
                }
                WizardAction::StartBootstrap => {
                    let (cp2, dd2, prx) = (cp.clone(), dd.clone(), proxy.clone());
                    let cur_s = UserSettings::load_from(&cp2).unwrap_or_default();
                    std::thread::spawn(move || { let res = bootstrap_resources(&cp2, &dd2, &cur_s, skip_downloads, &mut |m| { let _ = prx.send(WizardEv::Log(m.into())); }); let _ = prx.send(WizardEv::Done(res.map_err(|e| e.to_string()))); });
                }
                WizardAction::None => {}
            }
            if !w.active { cx.quit(); return; }
            pnl.sync(&w, &th); pnl.focus_active(&w); cx.stop_propagation();
        }
    });
    app.run().map_err(|e| anyhow::anyhow!("OpenTUI setup error: {e}"))
}
