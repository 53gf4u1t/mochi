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
        match self { Self::ProviderKey => "Provider & Auth", Self::Models => "Models", Self::CloneTune => "Clone & Tune", Self::Install => "Install & Verify", Self::Summary => "Summary" }
    }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close, FetchCatalog, StartOAuthLogin }

#[derive(Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub provider: String, pub provider_priority: Vec<String>, pub disabled_providers: Vec<String>,
    pub opencode_key_mask: String, pub openrouter_key_mask: String,
    pub auth_cursor: usize, pub editing_key: bool, pub editing_search: bool,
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
            .field("api_key_input", &"[redacted]").field("status_msg", &self.status_msg)
            .field("oauth_in_progress", &self.oauth_in_progress).finish_non_exhaustive()
    }
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let readiness = check_readiness(&config_path, &data_dir, s);
        let status_msg = if readiness.is_complete() { "All mandatory components ready.".into() } else { format!("Missing: {}", readiness.missing_items().join(", ")) };
        let mask_for = |p: &str| s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "unset".into());
        let oauth_on = crate::auth::opencode_oauth_enabled();
        let auth_cursor = match (oauth_on, s.provider.as_str()) { (true, "opencode") => 1, (true, _) => 2, (false, "opencode") => 0, (false, _) => 1 };
        Self {
            active, step: WizardStep::ProviderKey, provider: s.provider.clone(), provider_priority: s.normalized_priority(), disabled_providers: s.disabled_providers.clone(),
            opencode_key_mask: mask_for("opencode"), openrouter_key_mask: mask_for("openrouter"),
            auth_cursor, editing_key: false, editing_search: false,
            api_key_input: String::new(), status_msg, config_path, data_dir,
            orchestrator_model: s.orchestrator_model.clone(), specifier_model: s.specifier_model.clone(),
            executor_model: s.executor_model.clone(), decider_model: s.decider_model.clone(), decider_kind: s.decider_kind, research_model: s.research_model.clone(),
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            role_idx: 0, model_search: String::new(), model_cursor: 0, catalog: builtin_model_catalog_for(&s.provider), catalog_live: false,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0, oauth_in_progress: false, oauth_cancel: None,
        }
    }

    pub fn auth_method_count(&self) -> usize { if crate::auth::opencode_oauth_enabled() { 3 } else { 2 } }
    pub fn is_oauth_row_selected(&self) -> bool { crate::auth::opencode_oauth_enabled() && self.auth_cursor == 0 }
    pub fn key_mask_for(&self, p: &str) -> &str { if p == "opencode" { &self.opencode_key_mask } else { &self.openrouter_key_mask } }
    pub fn is_provider_enabled(&self, p: &str) -> bool { !self.disabled_providers.iter().any(|d| d == p) }
    pub fn oauth_login_available(&self) -> bool { self.provider == "opencode" && crate::auth::opencode_oauth_enabled() }

    pub fn select_auth_row(&mut self, idx: usize) {
        let oauth_on = crate::auth::opencode_oauth_enabled();
        self.auth_cursor = idx.min(self.auth_method_count() - 1);
        let prov = match (oauth_on, self.auth_cursor) { (true, 0 | 1) | (false, 0) => "opencode", _ => "openrouter" };
        self.select_provider(prov);
    }

    pub fn select_provider(&mut self, prov: &str) {
        if self.provider == prov { return; }
        self.provider = prov.into();
        let (o, s, e, d, r) = UserSettings::default_models_for(&self.provider);
        self.orchestrator_model = o.into(); self.specifier_model = s.into(); self.executor_model = e.into(); self.decider_model = d.into(); self.research_model = r.into();
        self.catalog = builtin_model_catalog_for(&self.provider); self.catalog_live = false; self.model_cursor = 0;
        self.status_msg = format!("Selected {} · p: #1 priority · Space: ON/OFF · k: enter API key.", UserSettings::provider_label_for(&self.provider));
    }
    pub fn toggle_provider(&mut self) {
        let next = if self.provider == "opencode" { "openrouter" } else { "opencode" };
        let oauth_on = crate::auth::opencode_oauth_enabled();
        self.auth_cursor = match (oauth_on, next) { (true, "opencode") => 1, (true, _) => 2, (false, "opencode") => 0, (false, _) => 1 };
        self.select_provider(next);
    }
    pub fn promote_selected_provider(&mut self) { self.provider_priority.retain(|p| p != &self.provider); self.provider_priority.insert(0, self.provider.clone()); let _ = self.persist_settings(); self.status_msg = format!("{} promoted to #1 ({}).", UserSettings::provider_label_for(&self.provider), self.provider_priority.join(" → ")); }
    pub fn toggle_selected_provider_enabled(&mut self) { let p = self.provider.clone(); if self.is_provider_enabled(&p) { self.disabled_providers.push(p.clone()); } else { self.disabled_providers.retain(|d| d != &p); } let _ = self.persist_settings(); self.status_msg = format!("{} {}.", UserSettings::provider_label_for(&p), if self.is_provider_enabled(&p) { "enabled" } else { "disabled" }); }
    pub fn unset_selected_credential(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let p = self.provider.clone();
        s.clear_credential_for(&p);
        if !s.has_credential_for(&p) { self.disabled_providers.push(p.clone()); self.disabled_providers.sort(); self.disabled_providers.dedup(); }
        let _ = self.finish_persist(s);
        self.status_msg = format!("Cleared {} credential.", UserSettings::provider_label_for(&p));
    }
    pub fn filtered_models(&self) -> Vec<&ModelOption> {
        let q = self.model_search.trim().to_ascii_lowercase();
        if q.is_empty() { return self.catalog.iter().collect(); }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.catalog.iter().filter(|m| { let hay = format!("{} {} {}", m.id, m.tag, if m.free { "free" } else { "paid" }).to_ascii_lowercase(); tokens.iter().all(|t| hay.contains(t)) }).collect()
    }
    pub fn current_role_model(&self) -> &str { match self.role_idx { 0 => &self.orchestrator_model, 1 => &self.specifier_model, 2 => &self.executor_model, 3 => &self.decider_model, _ => &self.research_model } }
    pub fn set_current_role_model(&mut self, id: String) { match self.role_idx { 0 => self.orchestrator_model = id, 1 => self.specifier_model = id, 2 => self.executor_model = id, 3 => self.decider_model = id, _ => self.research_model = id } }
    pub fn toggle_decider_kind(&mut self) { self.decider_kind = if self.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision }; self.status_msg = format!("Decider mode: {:?}", self.decider_kind); }
    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) { if models.is_empty() { return; } self.catalog = models; self.catalog_live = true; let len = self.filtered_models().len(); self.model_cursor = if len == 0 { 0 } else { self.model_cursor.min(len - 1) }; }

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
        self.opencode_key_mask = s.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "unset".into());
        self.openrouter_key_mask = s.credential_for("openrouter").map(|c| c.summary()).unwrap_or_else(|| "unset".into());
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s);
        Ok(s)
    }
    pub fn begin_oauth_login(&mut self) { self.oauth_in_progress = true; self.oauth_cancel = Some(Arc::new(AtomicBool::new(false))); self.status_msg = "Opening OpenCode sign-in… approve in your browser (Esc cancels).".into(); }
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
                Ok(saved)
            }
            Err(e) => { self.push_log(format!("OpenCode sign-in failed: {e}")); Err(anyhow::anyhow!(e)) }
        }
    }
    pub fn push_log(&mut self, line: String) { self.status_msg = line.clone(); self.bootstrap_log.push(line); if self.bootstrap_log.len() > 8 { self.bootstrap_log.remove(0); } }
}

pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    if w.bootstrapping { return if code == KeyCode::Escape { w.active = false; WizardAction::Close } else { WizardAction::None }; }
    if w.oauth_in_progress { if code == KeyCode::Escape { w.cancel_oauth_login(); w.status_msg = "Cancelling OpenCode sign-in…".into(); } return WizardAction::None; }
    if w.step == WizardStep::ProviderKey && w.editing_key {
        return match code {
            KeyCode::Escape | KeyCode::Tab => { w.editing_key = false; WizardAction::None }
            KeyCode::Backspace => { w.api_key_input.pop(); WizardAction::None }
            KeyCode::Char(c) => { w.api_key_input.push(c); WizardAction::None }
            KeyCode::Enter => save_provider_and_advance(w, chat_history),
            _ => WizardAction::None,
        };
    }
    if w.step == WizardStep::Models && w.editing_search {
        return match code {
            KeyCode::Escape => { w.editing_search = false; w.model_search.clear(); w.model_cursor = 0; WizardAction::None }
            KeyCode::Tab => { w.role_idx = (w.role_idx + 1) % 5; w.model_cursor = 0; WizardAction::None }
            KeyCode::Up => { w.model_cursor = w.model_cursor.saturating_sub(1); WizardAction::None }
            KeyCode::Down => { let len = w.filtered_models().len(); if len > 0 { w.model_cursor = (w.model_cursor + 1).min(len - 1); } WizardAction::None }
            KeyCode::Backspace => { w.model_search.pop(); w.model_cursor = 0; WizardAction::None }
            KeyCode::Char(c) => { w.model_search.push(c); w.model_cursor = 0; WizardAction::None }
            KeyCode::Enter => { assign_model_or_advance(w); w.editing_search = false; WizardAction::None }
            _ => WizardAction::None,
        };
    }
    if code == KeyCode::Escape { w.active = false; return WizardAction::Close; }
    if matches!(code, KeyCode::BackTab | KeyCode::Left) { w.step = w.step.prev(); return WizardAction::None; }
    match w.step {
        WizardStep::ProviderKey => match code {
            KeyCode::Up => { w.select_auth_row(w.auth_cursor.saturating_sub(1)); return WizardAction::FetchCatalog; }
            KeyCode::Down => { w.select_auth_row(w.auth_cursor + 1); return WizardAction::FetchCatalog; }
            KeyCode::Tab => { w.toggle_provider(); return WizardAction::FetchCatalog; }
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Models; }
            KeyCode::Char('p' | 'P') => w.promote_selected_provider(),
            KeyCode::Char(' ') => w.toggle_selected_provider_enabled(),
            KeyCode::Char('u' | 'U') => w.unset_selected_credential(),
            KeyCode::Char('k' | 'K') => { if w.is_oauth_row_selected() { w.select_auth_row(1); } w.editing_key = true; }
            KeyCode::Enter if w.is_oauth_row_selected() => { w.begin_oauth_login(); return WizardAction::StartOAuthLogin; }
            KeyCode::Enter => {
                if w.key_mask_for(&w.provider) == "unset" && w.api_key_input.trim().is_empty() { w.editing_key = true; }
                else { return save_provider_and_advance(w, chat_history); }
            }
            _ => {}
        },
        WizardStep::Models => match code {
            KeyCode::Tab => { w.role_idx = (w.role_idx + 1) % 5; w.model_cursor = 0; }
            KeyCode::Char('/') => { w.editing_search = true; }
            KeyCode::Char('d' | 'D') => w.toggle_decider_kind(),
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
            KeyCode::Up => w.model_cursor = w.model_cursor.saturating_sub(1),
            KeyCode::Down => { let len = w.filtered_models().len(); if len > 0 { w.model_cursor = (w.model_cursor + 1).min(len - 1); } }
            KeyCode::Enter => assign_model_or_advance(w),
            _ => {}
        },
        WizardStep::CloneTune => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            let idx = presets.iter().position(|p| *p == w.clone_preset).unwrap_or(0);
            match code {
                KeyCode::Up => w.clone_preset = presets[idx.saturating_sub(1)],
                KeyCode::Down => w.clone_preset = presets[(idx + 1).min(presets.len() - 1)],
                KeyCode::Char('1') => w.clone_preset = CloneTunePreset::Feather, KeyCode::Char('2') => w.clone_preset = CloneTunePreset::Balanced,
                KeyCode::Char('3') => w.clone_preset = CloneTunePreset::Fast, KeyCode::Char('4') => w.clone_preset = CloneTunePreset::Custom,
                KeyCode::Enter | KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Install; }
                _ => {}
            }
        }
        WizardStep::Install => match code {
            KeyCode::Enter if w.readiness.is_complete() => w.step = WizardStep::Summary,
            KeyCode::Enter => { w.bootstrapping = true; w.push_log("Starting local runtime & RAG model bootstrap…".into()); return WizardAction::StartBootstrap; }
            KeyCode::Char('s' | 'S') | KeyCode::Right => w.step = WizardStep::Summary,
            _ => {}
        },
        WizardStep::Summary if code == KeyCode::Enter => { w.active = false; return WizardAction::Close; }
        WizardStep::Summary => {}
    }
    WizardAction::None
}

fn save_provider_and_advance(w: &mut SetupWizardState, chat_history: &mut Vec<String>) -> WizardAction {
    w.editing_key = false;
    match w.persist_settings() {
        Ok(s) => if let Some(cred) = s.credential_for(&w.provider) {
            chat_history.push(format!("Saved {} config ({}) 0600.", UserSettings::provider_label_for(&w.provider), cred.summary()));
            w.status_msg = "Provider saved. Choose or search models next.".into(); w.step = WizardStep::Models;
        } else { w.status_msg = format!("{} credential required (press k to enter API key, or Esc).", UserSettings::provider_label_for(&w.provider)); },
        Err(e) => w.status_msg = format!("Save failed: {e}"),
    }
    WizardAction::None
}

fn assign_model_or_advance(w: &mut SetupWizardState) {
    if let Some(sel) = w.filtered_models().get(w.model_cursor).map(|m| m.id.clone()) { w.set_current_role_model(sel.clone()); w.status_msg = format!("Assigned {sel}"); }
    if w.role_idx < 4 && !w.model_search.is_empty() { w.role_idx += 1; w.model_search.clear(); w.model_cursor = 0; }
    else { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
}

pub fn builtin_model_catalog() -> Vec<ModelOption> { builtin_model_catalog_for("openrouter") }
pub async fn fetch_openrouter_catalog() -> Result<Vec<ModelOption>> { fetch_provider_catalog("openrouter").await }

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
    panel.step_list.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, i, _| { let mut w = st.borrow_mut(); w.editing_key = false; w.editing_search = false; w.step = WizardStep::ALL[i.min(4)]; pnl.sync(&w, &th); pnl.focus_active(&w); } });
    panel.role_tabs.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, i, _| { let mut w = st.borrow_mut(); w.role_idx = i.min(4); w.model_cursor = 0; pnl.sync(&w, &th); } });
    panel.provider_list.on_change({ let (st, pnl, th, prx) = (Rc::clone(&state), Rc::clone(&panel), theme.clone(), app.proxy()); move |_cx, i, _| { let mut w = st.borrow_mut(); w.select_auth_row(i); spawn_cat(w.provider.clone(), prx.clone()); pnl.sync(&w, &th); } });
    panel.close_btn.on_mouse(|cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { cx.quit(); } });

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
    let (cp, dd, proxy) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), app.proxy());
    app.on_key_capture({
        let (st, cl, pnl, th) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone());
        move |cx, key| {
            if key.matches("ctrl+c") { cx.quit(); return; }
            let (in_key, in_search) = { let w = st.borrow(); (w.step == WizardStep::ProviderKey && w.editing_key, w.step == WizardStep::Models && w.editing_search) };
            if in_key && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab) { return; }
            if in_search && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::Up | KeyCode::Down) { return; }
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
