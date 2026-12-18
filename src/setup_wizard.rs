use crate::{
    auth::OauthTokens, clone_trainer::CloneTunePreset, config::{DeciderKind, ExtensionsSettings, ModelRole, UserSettings},
    config_panes::ConfigPaneKind, model_picker::{ModelPickerAction, ModelPickerState},
    setup::{SetupReadiness, bootstrap_resources, check_readiness}, setup_wizard_ui::WizardPanel, theme::Theme, tui_toast::{ToastHost, ToastItem},
};
pub use crate::models_cache::{ModelOption, builtin_model_catalog_for, builtin_model_catalog_for_providers, fetch_catalogs_for_providers, fetch_provider_catalog};
use anyhow::Result;
use opentui::prelude::*;
use std::{cell::{Cell, RefCell}, path::{Path, PathBuf}, rc::Rc, sync::{Arc, atomic::{AtomicBool, Ordering}}, time::Duration};

pub const MAX_WIZARD_CARDS: usize = 8;
const CLONE_PRESETS: [CloneTunePreset; 4] = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep { ProviderKey = 0, Profiles = 1, Search = 2, Extensions = 3, CloneTune = 4, Install = 5, Summary = 6 }
impl WizardStep {
    pub const ALL: [WizardStep; 7] = [Self::ProviderKey, Self::Profiles, Self::Search, Self::Extensions, Self::CloneTune, Self::Install, Self::Summary];
    pub fn index(self) -> usize { self as usize }
    pub fn title(self) -> &'static str { match self { Self::ProviderKey => "Providers", Self::Profiles => "Profiles", Self::Search => "Search", Self::Extensions => "Extensions", Self::CloneTune => "Clone", Self::Install => "Runtime", Self::Summary => "Ready" } }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ProviderSubView { List, Configure, EditKey }
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ProfileSubView { List, Configure, EditModels, Create, Rename }
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ProfileAction { SetActive, EditModels, Rename, Delete }
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ProviderAction { OAuthLogin, EditKey, EditEndpoint, ToggleEnabled, SignOut }
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close, Launch, FetchCatalog, StartOAuthLogin, BackToSidebar, CycleTurnBudget, ToggleClonePause, ExtensionsSynced, SyncExtensions(Option<String>) }

#[derive(Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub editing_provider: String, pub opencode_key_mask: String, pub opencode_is_oauth: bool,
    pub openrouter_key_mask: String, pub freellmapi_key_mask: String, pub freellmapi_url: String, pub editing_endpoint: bool,
    pub provider_view: ProviderSubView, pub provider_cursor: usize, pub action_cursor: usize, pub clone_cursor: usize,
    pub profile_view: ProfileSubView, pub profile_cursor: usize, pub profile_action_cursor: usize, pub editing_profile: String, pub profile_name_input: String,
    pub search_view: ProviderSubView, pub search_cursor: usize, pub search_action_cursor: usize,
    pub tinyfish_enabled: bool, pub tinyfish_key_mask: String, pub firecrawl_enabled: Option<bool>, pub firecrawl_key_mask: String,
    pub exa_enabled: bool, pub exa_key_mask: String, pub freellmapi_search_enabled: bool, pub rustxng_enabled: bool,
    pub extensions: ExtensionsSettings, pub ext_pane_cursor: usize, pub workspace_dir: PathBuf,
    pub api_key_input: String, pub oauth_prompt: Option<String>, pub pending_toasts: Vec<ToastItem>,
    pub config_path: PathBuf, pub data_dir: PathBuf, pub picker: ModelPickerState,
    pub clone_model: String, pub clone_url: String, pub clone_preset: CloneTunePreset,
    pub readiness: SetupReadiness, pub bootstrapping: bool, pub bootstrap_log: Vec<String>, pub spinner_tick: usize,
    pub oauth_in_progress: bool, pub oauth_cancel: Option<Arc<AtomicBool>>,
}
impl std::fmt::Debug for SetupWizardState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SetupWizardState").field("active", &self.active).field("step", &self.step)
            .field("provider_view", &self.provider_view).field("api_key_input", &"[redacted]").field("oauth_in_progress", &self.oauth_in_progress).finish_non_exhaustive()
    }
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let (readiness, active_prof) = (check_readiness(&config_path, &data_dir, s), s.active_profile_name());
        let clone_cursor = CLONE_PRESETS.iter().position(|p| *p == s.clone_tune.preset).unwrap_or(0);
        let mut picker = ModelPickerState::from_settings(s, None);
        picker.active_profile = Some(active_prof.clone());
        let mut st = Self {
            active, step: WizardStep::ProviderKey, editing_provider: "opencode".into(), opencode_key_mask: String::new(), opencode_is_oauth: false,
            openrouter_key_mask: String::new(), freellmapi_key_mask: String::new(), freellmapi_url: String::new(), editing_endpoint: false,
            provider_view: ProviderSubView::List, provider_cursor: 0, action_cursor: 0, clone_cursor, profile_view: ProfileSubView::List,
            profile_cursor: 0, profile_action_cursor: 0, editing_profile: active_prof, profile_name_input: String::new(),
            search_view: ProviderSubView::List, search_cursor: 0, search_action_cursor: 0, tinyfish_enabled: s.tinyfish_enabled,
            tinyfish_key_mask: String::new(), firecrawl_enabled: s.firecrawl_enabled, firecrawl_key_mask: String::new(), exa_enabled: s.exa_enabled,
            exa_key_mask: String::new(), freellmapi_search_enabled: s.freellmapi_search_enabled, rustxng_enabled: s.rustxng_enabled,
            extensions: s.extensions.clone(), ext_pane_cursor: 0, workspace_dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            api_key_input: String::new(), oauth_prompt: None, pending_toasts: Vec::new(), config_path, data_dir, picker,
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0, oauth_in_progress: false, oauth_cancel: None,
        };
        st.sync_masks(s); st
    }
    fn load_settings(&self) -> UserSettings { UserSettings::load_from(&self.config_path).unwrap_or_default() }
    fn sync_masks(&mut self, s: &UserSettings) {
        let cred = |p| s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        let skey = |k: Option<String>| k.map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        self.opencode_key_mask = cred("opencode"); self.opencode_is_oauth = s.credential_for("opencode").is_some_and(|c| c.is_oauth());
        self.openrouter_key_mask = cred("openrouter"); self.freellmapi_key_mask = cred("freellmapi"); self.freellmapi_url = s.freellmapi_base_url();
        self.tinyfish_key_mask = skey(s.resolve_tinyfish_api_key()); self.firecrawl_key_mask = skey(s.resolve_firecrawl_api_key()); self.exa_key_mask = skey(s.resolve_exa_api_key());
    }
    fn load_profile_by_name(&mut self, name: &str) {
        if let Some((_, prof)) = self.picker.profiles.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).cloned() { self.picker.load_profile(&prof); }
    }
    pub fn key_mask_for(&self, p: &str) -> &str { match p { "opencode" => &self.opencode_key_mask, "freellmapi" => &self.freellmapi_key_mask, _ => &self.openrouter_key_mask } }
    pub fn has_cred_for(&self, p: &str) -> bool { self.key_mask_for(p) != "Not signed in" }
    pub fn is_oauth_for(&self, p: &str) -> bool { p == "opencode" && self.opencode_is_oauth }
    pub fn auth_summary_for(&self, p: &str) -> String { if self.is_oauth_for(p) { format!("Signed in via {}", self.key_mask_for(p)) } else if self.has_cred_for(p) { format!("Signed in via API key ({})", self.key_mask_for(p)) } else { "Not signed in".into() } }
    pub fn connected_providers(&self) -> Vec<String> { UserSettings::ALL_PROVIDERS.iter().filter(|p| self.has_cred_for(p)).map(|p| (*p).to_string()).collect() }
    pub fn is_editing_key(&self) -> bool { (self.step == WizardStep::ProviderKey && self.provider_view == ProviderSubView::EditKey) || (self.step == WizardStep::Search && self.search_view == ProviderSubView::EditKey) }
    pub fn is_editing_profile_name(&self) -> bool { self.step == WizardStep::Profiles && matches!(self.profile_view, ProfileSubView::Create | ProfileSubView::Rename) }
    pub fn is_editing_text(&self) -> bool { self.is_editing_key() || self.is_editing_profile_name() }
    pub fn active_text_input(&self) -> &str { if self.is_editing_profile_name() { &self.profile_name_input } else { &self.api_key_input } }
    pub fn set_active_text_input(&mut self, v: String) { if self.is_editing_profile_name() { self.profile_name_input = v; } else { self.api_key_input = v; } }
    pub fn search_engine_label(&self) -> &'static str { match self.search_cursor { 0 => "TinyFish", 1 => "Firecrawl", 2 => "Exa", 3 => "FreeLLMApi", _ => "RustXNG" } }
    pub fn search_has_key(&self, idx: usize) -> bool { match idx { 0 => self.tinyfish_key_mask != "Not set", 1 => self.firecrawl_key_mask != "Not set", 2 => self.exa_key_mask != "Not set", 3 => self.has_cred_for("freellmapi"), _ => true } }
    pub fn is_firecrawl_active(&self) -> bool { self.firecrawl_enabled.unwrap_or_else(|| self.search_has_key(1)) }
    pub fn search_actions(&self) -> Vec<ProviderAction> {
        let mut out = vec![ProviderAction::EditKey, ProviderAction::ToggleEnabled];
        if self.search_has_key(self.search_cursor) { out.push(ProviderAction::SignOut); } out
    }
    pub fn active_search_summary(&self) -> String {
        let p: Vec<&str> = [(self.tinyfish_enabled && self.search_has_key(0), "TinyFish"), (self.is_firecrawl_active(), "Firecrawl"), (self.exa_enabled && self.search_has_key(2), "Exa"), (self.freellmapi_search_enabled && self.search_has_key(3), "FreeLLMApi"), (self.rustxng_enabled, "RustXNG")]
            .into_iter().filter_map(|(on, n)| on.then_some(n)).collect();
        if p.is_empty() { "None configured".into() } else { p.join(" · ") }
    }
    pub fn extensions_summary(&self) -> String { format!("{}  ·  {}  ·  {}", self.extensions.enabled_sources_summary(), if self.extensions.auto_evolve { "Auto-evolve" } else { "Manual" }, if self.extensions.confirm_new_mcps { "Ask MCP" } else { "Auto-trust MCP" }) }
    pub fn is_filtering_models(&self) -> bool { self.step == WizardStep::Profiles && self.profile_view == ProfileSubView::EditModels }
    pub fn active_profile_name(&self) -> String { self.picker.active_profile.clone().or_else(|| self.picker.profiles.first().map(|(n, _)| n.clone())).unwrap_or_else(|| "default".into()) }
    pub fn profile_list_len(&self) -> usize { self.picker.profiles.len() + 1 }
    pub fn profile_list_window(&self) -> usize { let t = self.profile_list_len(); if t <= MAX_WIZARD_CARDS { 0 } else { self.profile_cursor.min(t - 1).saturating_sub(MAX_WIZARD_CARDS - 1).min(t - MAX_WIZARD_CARDS) } }
    pub fn editing_profile_is_active(&self) -> bool { self.active_profile_name().eq_ignore_ascii_case(&self.editing_profile) }
    pub fn editing_profile_data(&self) -> Option<&crate::config::ModelProfile> { self.picker.profiles.iter().find(|(n, _)| n.eq_ignore_ascii_case(&self.editing_profile)).map(|(_, p)| p) }
    pub fn profile_actions(&self) -> Vec<ProfileAction> {
        let mut out = Vec::new(); if !self.editing_profile_is_active() { out.push(ProfileAction::SetActive); }
        out.extend([ProfileAction::EditModels, ProfileAction::Rename]); if self.picker.profiles.len() > 1 { out.push(ProfileAction::Delete); } out
    }
    pub fn open_profile_config(&mut self, name: &str) { self.editing_profile = name.to_string(); self.load_profile_by_name(name); self.profile_view = ProfileSubView::Configure; self.profile_action_cursor = 0; }
    pub fn reset_picker_to_active_profile(&mut self) { let a = self.active_profile_name(); self.load_profile_by_name(&a); }
    pub fn provider_at(&self, idx: usize) -> Option<&'static str> { UserSettings::ALL_PROVIDERS.get(idx).copied() }
    pub fn provider_actions(&self) -> Vec<ProviderAction> {
        let mut out = Vec::new();
        if self.editing_provider == "opencode" && crate::auth::opencode_oauth_enabled() { out.push(ProviderAction::OAuthLogin); }
        out.push(ProviderAction::EditKey);
        if self.editing_provider == "freellmapi" { out.push(ProviderAction::EditEndpoint); }
        if self.has_cred_for(&self.editing_provider) { out.push(ProviderAction::SignOut); } out
    }
    pub fn push_toast(&mut self, item: ToastItem) { self.pending_toasts.push(item); }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> { std::mem::take(&mut self.pending_toasts) }
    pub fn catalog_providers(&self) -> Vec<String> { let c = self.connected_providers(); if c.is_empty() { UserSettings::ALL_PROVIDERS.iter().map(|p| (*p).to_string()).collect() } else { c } }
    pub fn display_name_for_model(&self, id: &str) -> String { self.picker.display_name_for_model(id) }
    pub fn model_for(&self, role: ModelRole) -> &str { &self.picker.models[role.index()] }
    pub fn decider_kind(&self) -> DeciderKind { self.picker.decider_kind }
    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) { self.picker.apply_live_catalog(models); }
    pub fn open_provider_config(&mut self, prov: &str) { self.editing_provider = prov.into(); self.provider_view = ProviderSubView::Configure; self.action_cursor = 0; }
    fn persist_info(&mut self, ok: String, err: &str, f: impl FnOnce(&mut UserSettings)) {
        let mut s = self.load_settings(); f(&mut s);
        match self.finish_persist(s) { Ok(_) => self.push_toast(ToastItem::info(ok)), Err(e) => self.push_toast(ToastItem::error(err, e.to_string())) }
    }
    pub fn unset_selected_credential(&mut self) {
        let p = self.editing_provider.clone();
        self.persist_info(format!("Removed {} credential", UserSettings::provider_label_for(&p)), "Failed to remove credential", |s| s.clear_credential_for(&p));
    }
    pub fn clear_selected_search_key(&mut self) {
        let (idx, lbl) = (self.search_cursor, self.search_engine_label());
        self.persist_info(format!("Removed {lbl} API key"), "Failed to update settings", |s| match idx { 0 => s.tinyfish_api_key = None, 1 => s.firecrawl_api_key = None, 2 => s.exa_api_key = None, _ => {} });
    }
    pub fn persist_settings(&mut self) -> Result<UserSettings> {
        let (mut s, typed) = (self.load_settings(), self.api_key_input.trim().to_string());
        if !typed.is_empty() {
            if self.step == WizardStep::Search { match self.search_cursor {
                0 => { s.tinyfish_api_key = Some(typed); s.tinyfish_enabled = true; self.tinyfish_enabled = true; }
                1 => { s.firecrawl_api_key = Some(typed); s.firecrawl_enabled = Some(true); self.firecrawl_enabled = Some(true); }
                2 => { s.exa_api_key = Some(typed); s.exa_enabled = true; self.exa_enabled = true; }
                _ => {}
            }} else if self.editing_endpoint { s.freellmapi_url = Some(typed); self.editing_endpoint = false; }
            else {
                let (prov, had_any) = (self.editing_provider.clone(), s.has_any_credential());
                s.set_api_key_for(&prov, typed);
                if !had_any { s.apply_provider_defaults(&prov); self.picker.sync_from_settings(&s); }
            }
            self.api_key_input.clear();
        }
        self.finish_persist(s)
    }
    fn finish_persist(&mut self, mut s: UserSettings) -> Result<UserSettings> {
        s.ensure_default_profile();
        if self.is_filtering_models() { let _ = s.update_profile(&self.editing_profile, self.picker.to_profile()); }
        s.clone_tune.apply_preset(self.clone_preset);
        s.tinyfish_enabled = self.tinyfish_enabled; s.firecrawl_enabled = self.firecrawl_enabled; s.exa_enabled = self.exa_enabled;
        s.freellmapi_search_enabled = self.freellmapi_search_enabled; s.rustxng_enabled = self.rustxng_enabled; s.extensions = self.extensions.clone();
        s.save_to(&self.config_path)?; self.sync_masks(&s);
        let editing_other = self.is_filtering_models() && !self.editing_profile_is_active();
        self.picker.sync_from_settings(&s);
        if editing_other && let Some((_, prof)) = s.resolve_profile(&self.editing_profile) { self.picker.load_profile(&prof); }
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s); Ok(s)
    }
    fn mutate_profile<E: std::fmt::Display>(&mut self, err_title: &str, f: impl FnOnce(&mut UserSettings) -> std::result::Result<String, E>, on_ok: impl FnOnce(&mut Self, String)) {
        let mut s = self.load_settings();
        match f(&mut s) {
            Ok(v) => match self.finish_persist(s) { Ok(_) => on_ok(self, v), Err(e) => self.push_toast(ToastItem::error("Failed to save profile", e.to_string())) },
            Err(e) => self.push_toast(ToastItem::error(err_title, e.to_string())),
        }
    }
    pub fn activate_editing_profile(&mut self) { let t = self.editing_profile.clone(); self.mutate_profile("Failed to activate profile", |s| s.apply_profile(&t), |w, c| { w.editing_profile = c.clone(); w.profile_action_cursor = 0; w.push_toast(ToastItem::success(format!("Active profile: {c}"))); }); }
    pub fn create_profile_from_input(&mut self) { let r = self.profile_name_input.trim().to_string(); self.mutate_profile("Invalid profile name", |s| s.create_profile(&r, None), |w, c| { w.profile_name_input.clear(); w.open_profile_config(&c); w.push_toast(ToastItem::success(format!("Created profile '{c}'"))); }); }
    pub fn rename_editing_profile_from_input(&mut self) { let (r, o) = (self.profile_name_input.trim().to_string(), self.editing_profile.clone()); self.mutate_profile("Invalid profile name", |s| s.rename_profile(&o, &r), |w, n| { w.profile_name_input.clear(); w.open_profile_config(&n); w.push_toast(ToastItem::success(format!("Renamed profile to '{n}'"))); }); }
    pub fn delete_editing_profile(&mut self) { let t = self.editing_profile.clone(); self.mutate_profile("Cannot delete profile", |s| s.delete_profile(&t), |w, r| { w.profile_view = ProfileSubView::List; w.profile_cursor = w.profile_cursor.min(w.profile_list_len().saturating_sub(1)); w.editing_profile = w.active_profile_name(); w.push_toast(ToastItem::info(format!("Deleted profile '{r}'"))); }); }
    pub fn begin_oauth_login(&mut self) { self.oauth_in_progress = true; self.oauth_cancel = Some(Arc::new(AtomicBool::new(false))); self.oauth_prompt = Some("Opening browser… approve sign-in to continue.".into()); }
    pub fn cancel_oauth_login(&mut self) { if let Some(c) = &self.oauth_cancel { c.store(true, Ordering::Relaxed); } self.oauth_prompt = Some("Cancelling sign-in…".into()); }
    pub fn apply_oauth_code(&mut self, url: &str, code: &str) { self.oauth_prompt = Some(format!("Open {url}  ·  Code: {code}")); }
    pub fn apply_oauth_done(&mut self, result: std::result::Result<OauthTokens, String>) -> Result<UserSettings> {
        self.oauth_in_progress = false; self.oauth_cancel = None; self.oauth_prompt = None;
        let tokens = match result {
            Ok(t) => t,
            Err(e) => {
                if e.to_ascii_lowercase().contains("cancelled") { self.push_toast(ToastItem::info("OpenCode sign-in cancelled")); } else { self.push_toast(ToastItem::error("OpenCode sign-in failed", e.clone())); }
                return Err(anyhow::anyhow!(e));
            }
        };
        let mut s = self.load_settings(); let had_any = s.has_any_credential();
        s.set_oauth_for("opencode", &tokens);
        if !had_any { s.apply_provider_defaults("opencode"); self.picker.sync_from_settings(&s); }
        let saved = self.finish_persist(s)?;
        let lbl = saved.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "OAuth".into());
        self.push_toast(ToastItem::success(format!("Signed in to OpenCode ({lbl})"))); self.provider_view = ProviderSubView::List; Ok(saved)
    }
    pub fn push_log(&mut self, line: String) { self.bootstrap_log.push(line); if self.bootstrap_log.len() > 8 { self.bootstrap_log.remove(0); } }
}

fn step_cursor(code: KeyCode, len: usize, cur: &mut usize) -> bool {
    match code { KeyCode::Up => { *cur = cur.saturating_sub(1); true } KeyCode::Down => { *cur = (*cur + 1).min(len.saturating_sub(1)); true } _ => false }
}
fn back_from_subview(w: &mut SetupWizardState) -> bool {
    match w.step {
        WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => { w.provider_view = ProviderSubView::List; true }
        WizardStep::Profiles if w.profile_view == ProfileSubView::Configure => { w.profile_view = ProfileSubView::List; w.reset_picker_to_active_profile(); true }
        WizardStep::Search if w.search_view == ProviderSubView::Configure => { w.search_view = ProviderSubView::List; true }
        _ => false,
    }
}
fn persist_toast(w: &mut SetupWizardState, ok_msg: &str) {
    match w.persist_settings() { Ok(_) => w.push_toast(ToastItem::success(ok_msg)), Err(e) => w.push_toast(ToastItem::error("Failed to save settings", e.to_string())) }
}
fn sync_ext_store(w: &mut SetupWizardState, ok_prefix: Option<&str>) {
    let saved = match w.persist_settings() { Ok(s) => s, Err(e) => { w.push_toast(ToastItem::error("Failed to save settings", e.to_string())); return; } };
    match crate::ext_store::sync_from_settings(&w.workspace_dir, &w.data_dir, &saved) {
        Ok(rep) => w.push_toast(match ok_prefix { Some(m) => ToastItem::success(format!("{m} · {}", rep.summary())), None => ToastItem::info(format!("Extensions sync: {}", rep.summary())) }),
        Err(e) => w.push_toast(ToastItem::error("Sync failed", e.to_string())),
    }
}
pub fn run_ext_sync_with_toast(w: &mut SetupWizardState) { sync_ext_store(w, None); }

fn handle_step_key(w: &mut SetupWizardState, chat_history: &mut Vec<crate::tui_state::ChatEntry>, code: KeyCode, standalone: bool, has_turn_budget: bool, has_clone_pause: bool) -> WizardAction {
    if w.bootstrapping { return if code != KeyCode::Escape { WizardAction::None } else if standalone { w.active = false; WizardAction::Close } else { WizardAction::BackToSidebar }; }
    if w.oauth_in_progress { if code == KeyCode::Escape { w.cancel_oauth_login(); } return WizardAction::None; }
    if w.is_editing_key() { return handle_key_edit(w, chat_history, code); }
    if w.is_editing_profile_name() {
        match code {
            KeyCode::Escape => { w.profile_name_input.clear(); w.profile_view = if w.profile_view == ProfileSubView::Rename { ProfileSubView::Configure } else { ProfileSubView::List }; }
            KeyCode::Backspace => { w.profile_name_input.pop(); }
            KeyCode::Char(c) => { w.profile_name_input.push(c); }
            KeyCode::Enter => if w.profile_view == ProfileSubView::Create { w.create_profile_from_input(); } else { w.rename_editing_profile_from_input(); },
            _ => {}
        }
        return WizardAction::None;
    }
    if w.is_filtering_models() {
        match w.picker.handle_key(code, false) {
            ModelPickerAction::Assigned { role, label, .. } => persist_toast(w, &format!("{} → {label}", role.label())),
            ModelPickerAction::ToggledDecider(k) => persist_toast(w, &format!("Decider: {}", if k == DeciderKind::Decision { "Decision API" } else { "LLM" })),
            ModelPickerAction::Close => w.profile_view = ProfileSubView::Configure, _ => {}
        }
        return WizardAction::None;
    }
    if code == KeyCode::Escape { return if back_from_subview(w) { WizardAction::None } else if standalone { w.active = false; WizardAction::Close } else { WizardAction::BackToSidebar }; }
    if code == KeyCode::Left {
        if !back_from_subview(w) && standalone {
            w.step = w.step.prev(); w.provider_view = ProviderSubView::List; w.profile_view = ProfileSubView::List; w.search_view = ProviderSubView::List; w.reset_picker_to_active_profile();
        }
        return WizardAction::None;
    }
    if code == KeyCode::Right && !standalone { return WizardAction::None; }
    match w.step {
        WizardStep::ProviderKey => handle_provider_step(w, code),
        WizardStep::Profiles => handle_profiles_step(w, code, has_turn_budget),
        WizardStep::Search => handle_search_step(w, code),
        WizardStep::Extensions => handle_extensions_step(w, code, standalone),
        WizardStep::CloneTune => {
            if !step_cursor(code, CLONE_PRESETS.len() + usize::from(has_clone_pause), &mut w.clone_cursor) { match code {
                KeyCode::Char(c @ '1'..='4') if standalone => { let i = (c as u8 - b'1') as usize; w.clone_cursor = i; w.clone_preset = CLONE_PRESETS[i]; persist_toast(w, &format!("Clone tier: {}", CLONE_PRESETS[i].label())); }
                KeyCode::Enter if has_clone_pause && w.clone_cursor == CLONE_PRESETS.len() => return WizardAction::ToggleClonePause,
                KeyCode::Enter => { let p = CLONE_PRESETS[w.clone_cursor.min(CLONE_PRESETS.len() - 1)]; w.clone_preset = p; persist_toast(w, &format!("Clone tier: {}", p.label())); }
                KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Install; } _ => {}
            }}
            WizardAction::None
        }
        WizardStep::Install => match code {
            KeyCode::Right => { w.step = WizardStep::Summary; WizardAction::None }
            KeyCode::Enter if !w.readiness.is_complete() => { w.bootstrapping = true; w.push_log(if standalone { "Starting local runtime & RAG model bootstrap…" } else { "Preparing local runtime & memory model — this may take a minute…" }.into()); WizardAction::StartBootstrap }
            _ => WizardAction::None,
        },
        WizardStep::Summary if code == KeyCode::Enter => { persist_if_err_toast(w); w.active = false; WizardAction::Launch }
        _ => WizardAction::None,
    }
}

pub fn handle_inline_pane_key(w: &mut SetupWizardState, kind: ConfigPaneKind, chat_history: &mut Vec<crate::tui_state::ChatEntry>, code: KeyCode, has_turn_budget: bool, has_clone_pause: bool) -> WizardAction {
    w.step = match kind {
        ConfigPaneKind::Providers => WizardStep::ProviderKey, ConfigPaneKind::Profiles => WizardStep::Profiles, ConfigPaneKind::Search => WizardStep::Search,
        ConfigPaneKind::Extensions => WizardStep::Extensions, ConfigPaneKind::Clone => WizardStep::CloneTune, ConfigPaneKind::Runtime => WizardStep::Install,
    };
    handle_step_key(w, chat_history, code, false, has_turn_budget, has_clone_pause)
}
pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<crate::tui_state::ChatEntry>, code: KeyCode) -> WizardAction { handle_wizard_key_mod(w, chat_history, code, Modifiers::NONE) }
pub fn handle_wizard_key_mod(w: &mut SetupWizardState, chat_history: &mut Vec<crate::tui_state::ChatEntry>, code: KeyCode, _mods: Modifiers) -> WizardAction { handle_step_key(w, chat_history, code, true, false, false) }

fn persist_if_err_toast(w: &mut SetupWizardState) {
    if let Err(e) = w.persist_settings() { w.push_toast(ToastItem::error("Failed to save settings", e.to_string())); }
}

fn handle_provider_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.provider_view {
        ProviderSubView::List if !step_cursor(code, UserSettings::ALL_PROVIDERS.len(), &mut w.provider_cursor) => match code {
            KeyCode::Right => { persist_if_err_toast(w); w.step = WizardStep::Profiles; w.profile_view = ProfileSubView::List; WizardAction::FetchCatalog }
            KeyCode::Enter => { if let Some(p) = w.provider_at(w.provider_cursor) { w.open_provider_config(p); } WizardAction::None }
            _ => WizardAction::None,
        },
        ProviderSubView::Configure => {
            let actions = w.provider_actions();
            if step_cursor(code, actions.len(), &mut w.action_cursor) || code != KeyCode::Enter { return WizardAction::None; }
            match actions.get(w.action_cursor).copied() {
                Some(ProviderAction::OAuthLogin) => { w.begin_oauth_login(); WizardAction::StartOAuthLogin }
                Some(ProviderAction::EditKey) => { w.editing_endpoint = false; w.provider_view = ProviderSubView::EditKey; w.api_key_input.clear(); WizardAction::None }
                Some(ProviderAction::EditEndpoint) => { w.editing_endpoint = true; w.provider_view = ProviderSubView::EditKey; w.api_key_input = w.freellmapi_url.clone(); WizardAction::None }
                Some(ProviderAction::SignOut) => { w.unset_selected_credential(); w.action_cursor = 0; WizardAction::FetchCatalog }
                _ => WizardAction::None,
            }
        }
        _ => WizardAction::None,
    }
}

fn handle_search_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.search_view {
        ProviderSubView::List if !step_cursor(code, 5, &mut w.search_cursor) => match code {
            KeyCode::Right => { persist_if_err_toast(w); w.step = WizardStep::Extensions; }
            KeyCode::Enter => match w.search_cursor {
                3 => { w.freellmapi_search_enabled = !w.freellmapi_search_enabled; persist_toast(w, if w.freellmapi_search_enabled { "FreeLLMApi search enabled" } else { "FreeLLMApi search disabled" }); }
                4 => { w.rustxng_enabled = !w.rustxng_enabled; persist_toast(w, if w.rustxng_enabled { "RustXNG enabled (installs lazily on first use or in Runtime)" } else { "RustXNG disabled" }); }
                _ => { w.search_view = ProviderSubView::Configure; w.search_action_cursor = 0; }
            },
            _ => {}
        },
        ProviderSubView::Configure => {
            let actions = w.search_actions();
            if !step_cursor(code, actions.len(), &mut w.search_action_cursor) && code == KeyCode::Enter { match actions.get(w.search_action_cursor).copied() {
                Some(ProviderAction::EditKey) => { w.search_view = ProviderSubView::EditKey; w.api_key_input.clear(); }
                Some(ProviderAction::ToggleEnabled) => {
                    let (lbl, on) = (w.search_engine_label(), match w.search_cursor { 0 => { w.tinyfish_enabled = !w.tinyfish_enabled; w.tinyfish_enabled } 1 => { let n = !w.is_firecrawl_active(); w.firecrawl_enabled = Some(n); n } _ => { w.exa_enabled = !w.exa_enabled; w.exa_enabled } });
                    persist_toast(w, &format!("{lbl} {}", if on { "enabled" } else { "disabled" }));
                }
                Some(ProviderAction::SignOut) => { w.clear_selected_search_key(); w.search_action_cursor = 0; } _ => {}
            }}
        }
        _ => {}
    }
    WizardAction::None
}

fn handle_extensions_step(w: &mut SetupWizardState, code: KeyCode, allow_next_step: bool) -> WizardAction {
    let flip = |b: &mut bool, on, off| { *b = !*b; if *b { on } else { off } };
    match code {
        KeyCode::Up | KeyCode::Char('k') => { w.ext_pane_cursor = w.ext_pane_cursor.saturating_sub(1); WizardAction::None }
        KeyCode::Down | KeyCode::Char('j') => { w.ext_pane_cursor = (w.ext_pane_cursor + 1).min(5); WizardAction::None }
        KeyCode::Right if allow_next_step => { persist_if_err_toast(w); w.step = WizardStep::CloneTune; WizardAction::None }
        KeyCode::Char('s') => {
            if let Err(e) = w.persist_settings() { w.push_toast(ToastItem::error("Failed to save settings", e.to_string())); return WizardAction::None; }
            WizardAction::SyncExtensions(None)
        }
        KeyCode::Enter => {
            let (sync, msg) = match w.ext_pane_cursor {
                0 => (true, flip(&mut w.extensions.sync_user_agents_skills, "Mirrored ~/.agents/skills (read-only)", "Disabled ~/.agents/skills mirror")),
                1 => (true, flip(&mut w.extensions.sync_project_shared_skills, "Mirrored project .agents/.claude skills", "Disabled project shared skills")),
                2 => (true, flip(&mut w.extensions.sync_project_mcp, "Enabled project .mcp.json discovery", "Disabled project .mcp.json discovery")),
                3 => (true, flip(&mut w.extensions.sync_external_plugins, "Mirrored external Claude/Codex folders", "Disabled external plugins mirror")),
                4 => (false, flip(&mut w.extensions.auto_evolve, "Self-improving extensions: Auto", "Self-improving extensions: Manual")),
                _ => (false, flip(&mut w.extensions.confirm_new_mcps, "Confirm new host MCPs: Ask", "Confirm new host MCPs: Auto-trust")),
            };
            if sync {
                if let Err(e) = w.persist_settings() { w.push_toast(ToastItem::error("Failed to save settings", e.to_string())); return WizardAction::None; }
                WizardAction::SyncExtensions(Some(msg.to_string()))
            } else {
                persist_toast(w, msg);
                WizardAction::ExtensionsSynced
            }
        }
        _ => WizardAction::None,
    }
}

fn handle_key_edit(w: &mut SetupWizardState, chat_history: &mut Vec<crate::tui_state::ChatEntry>, code: KeyCode) -> WizardAction {
    let is_search = w.step == WizardStep::Search;
    let back = |w: &mut SetupWizardState| if is_search { w.search_view = ProviderSubView::Configure; } else { w.provider_view = ProviderSubView::Configure; };
    match code {
        KeyCode::Escape => { w.api_key_input.clear(); w.editing_endpoint = false; back(w); }
        KeyCode::Backspace => { w.api_key_input.pop(); }
        KeyCode::Char(c) => { w.api_key_input.push(c); }
        KeyCode::Enter if w.api_key_input.trim().is_empty() => back(w),
        KeyCode::Enter => {
            let was_ep = w.editing_endpoint;
            match w.persist_settings() {
                Ok(_) if is_search => { w.push_toast(ToastItem::success(format!("Saved {} API key", w.search_engine_label()))); w.search_view = ProviderSubView::List; }
                Ok(s) if was_ep => { w.push_toast(ToastItem::success(format!("Saved FreeLLMApi endpoint ({})", s.freellmapi_base_url()))); w.provider_view = ProviderSubView::Configure; }
                Ok(s) => {
                    let p = w.editing_provider.clone();
                    if let Some(c) = s.credential_for(&p) {
                        chat_history.push(crate::tui_state::ChatEntry::new(format!("Saved {} credential ({}) 0600.", UserSettings::provider_label_for(&p), c.summary()), None));
                        w.push_toast(ToastItem::success(format!("Saved {} API key", UserSettings::provider_label_for(&p))));
                    }
                    w.provider_view = ProviderSubView::List; return WizardAction::FetchCatalog;
                }
                Err(e) => w.push_toast(ToastItem::error("Failed to save setting", e.to_string())),
            }
        }
        _ => {}
    }
    WizardAction::None
}

fn handle_profiles_step(w: &mut SetupWizardState, code: KeyCode, has_turn_budget: bool) -> WizardAction {
    match w.profile_view {
        ProfileSubView::List if !step_cursor(code, w.profile_list_len() + usize::from(has_turn_budget), &mut w.profile_cursor) => match code {
            KeyCode::Right => { persist_if_err_toast(w); w.step = WizardStep::Search; w.search_view = ProviderSubView::List; WizardAction::None }
            KeyCode::Enter if has_turn_budget && w.profile_cursor == w.profile_list_len() => WizardAction::CycleTurnBudget,
            KeyCode::Enter => { if let Some((n, _)) = w.picker.profiles.get(w.profile_cursor).cloned() { w.open_profile_config(&n); } else { w.profile_name_input.clear(); w.profile_view = ProfileSubView::Create; } WizardAction::None }
            _ => WizardAction::None,
        },
        ProfileSubView::Configure => {
            let actions = w.profile_actions();
            if step_cursor(code, actions.len(), &mut w.profile_action_cursor) || code != KeyCode::Enter { return WizardAction::None; }
            match actions.get(w.profile_action_cursor).copied() {
                Some(ProfileAction::SetActive) => { w.activate_editing_profile(); WizardAction::None }
                Some(ProfileAction::EditModels) => { let n = w.editing_profile.clone(); w.open_profile_config(&n); w.picker.role = ModelRole::Companion; w.profile_view = ProfileSubView::EditModels; WizardAction::FetchCatalog }
                Some(ProfileAction::Rename) => { w.profile_name_input = w.editing_profile.clone(); w.profile_view = ProfileSubView::Rename; WizardAction::None }
                Some(ProfileAction::Delete) => { w.delete_editing_profile(); WizardAction::None }
                None => WizardAction::None,
            }
        }
        _ => WizardAction::None,
    }
}

enum WizardEv { Catalog(Vec<ModelOption>), Log(String), OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>), Done(std::result::Result<SetupReadiness, String>), Toast(ToastItem) }

#[derive(Clone)]
struct WizardCtx {
    state: Rc<RefCell<SetupWizardState>>, chat_log: Rc<RefCell<Vec<crate::tui_state::ChatEntry>>>, panel: Rc<WizardPanel>,
    theme: Theme, toasts: ToastHost, proxy: AppProxy, cp: PathBuf, dd: PathBuf, skip_downloads: bool, launch_flag: Rc<Cell<bool>>,
}
impl WizardCtx {
    fn dispatch(&self, act: WizardAction, w: &SetupWizardState) -> bool {
        match act {
            WizardAction::Close => return true,
            WizardAction::Launch => { self.launch_flag.set(true); return true; }
            WizardAction::SyncExtensions(ok_prefix) => {
                let (ws, dd, cur_s, prx) = (w.workspace_dir.clone(), self.dd.clone(), w.load_settings(), self.proxy.clone());
                std::thread::spawn(move || {
                    let toast = match crate::ext_store::sync_from_settings(&ws, &dd, &cur_s) {
                        Ok(rep) => match ok_prefix {
                            Some(m) => ToastItem::success(format!("{m} · {}", rep.summary())),
                            None => ToastItem::info(format!("Extensions sync: {}", rep.summary())),
                        },
                        Err(e) => ToastItem::error("Sync failed", e.to_string()),
                    };
                    let _ = prx.send(WizardEv::Toast(toast));
                });
            }
            WizardAction::FetchCatalog => {
                let (provs, prx) = (w.catalog_providers(), self.proxy.clone());
                std::thread::spawn(move || if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() {
                    let list = rt.block_on(fetch_catalogs_for_providers(&provs));
                    if !list.is_empty() { let _ = prx.send(WizardEv::Catalog(list)); }
                });
            }
            WizardAction::StartOAuthLogin => {
                let (cancel, prx) = (w.oauth_cancel.clone().unwrap_or_else(|| Arc::new(AtomicBool::new(false))), self.proxy.clone());
                std::thread::spawn(move || {
                    let res = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| format!("runtime error: {e}")).and_then(|rt| {
                        let px2 = prx.clone();
                        rt.block_on(crate::auth::run_device_login(None, Some(&cancel), &move |u, c| { crate::auth::open_browser(u); let _ = px2.send(WizardEv::OAuthCode(u.into(), c.into())); })).map_err(|e| e.to_string())
                    });
                    let _ = prx.send(WizardEv::OAuthDone(res));
                });
            }
            WizardAction::StartBootstrap => {
                let (cp2, dd2, prx, skip, cur_s) = (self.cp.clone(), self.dd.clone(), self.proxy.clone(), self.skip_downloads, w.load_settings());
                std::thread::spawn(move || {
                    let res = bootstrap_resources(&cp2, &dd2, &cur_s, skip, &mut |m| { let _ = prx.send(WizardEv::Log(m.into())); });
                    let _ = prx.send(WizardEv::Done(res.map_err(|e| format!("{e:#}"))));
                });
            }
            _ => {}
        }
        false
    }
    fn press(&self, w: &mut SetupWizardState, code: KeyCode, mods: Modifiers, focus: bool) -> bool {
        let act = handle_wizard_key_mod(w, &mut self.chat_log.borrow_mut(), code, mods);
        if self.dispatch(act, w) { return true; }
        for item in w.drain_toasts() { self.toasts.show(item); }
        if !w.active { return true; }
        self.panel.sync(w, &self.theme); if focus { self.panel.focus_active(w); } false
    }
}

/// Runs the standalone full-screen interactive OpenTUI setup wizard (`mochi setup`).
pub fn run_interactive_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool) -> Result<bool> {
    let settings = if cfg_path.exists() { UserSettings::load_from(cfg_path)? } else { UserSettings::default() };
    let theme = Theme::load_global();
    let app = App::new(AppOptions::default().with_title("Mochi Setup").with_theme(theme.to_opentui_theme())).map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let (panel, toasts) = (Rc::new(WizardPanel::new(&app, &theme, true)), ToastHost::new(&app, &theme));
    app.root().bg(theme.crust).justify(Justify::Center).align_items(Align::Center).add(&panel.root).add(&toasts.container);
    let ctx = WizardCtx {
        state: Rc::new(RefCell::new(SetupWizardState::from_settings(&settings, cfg_path.to_path_buf(), data_dir.to_path_buf(), true))),
        chat_log: Rc::new(RefCell::new(Vec::new())), panel, theme, toasts, proxy: app.proxy(),
        cp: cfg_path.to_path_buf(), dd: data_dir.to_path_buf(), skip_downloads, launch_flag: Rc::new(Cell::new(false)),
    };
    { let w = ctx.state.borrow(); ctx.panel.sync(&w, &ctx.theme); ctx.panel.focus_active(&w); ctx.dispatch(WizardAction::FetchCatalog, &w); }
    ctx.panel.pane.key_input.on_change({ let c = ctx.clone(); move |_, v| c.state.borrow_mut().set_active_text_input(v.to_string()) });
    ctx.panel.pane.picker.search_input.on_change({ let c = ctx.clone(); move |_, v| { let mut w = c.state.borrow_mut(); w.picker.search = v.to_string(); w.picker.cursor = 0; c.panel.sync(&w, &c.theme); } });
    ctx.panel.pane.picker.on_role_click({ let c = ctx.clone(); move |i| { let mut w = c.state.borrow_mut(); w.picker.role = ModelRole::from_index(i); w.picker.cursor = 0; c.panel.sync(&w, &c.theme); } });
    for (idx, tab) in ctx.panel.step_pills.iter().enumerate() {
        let c = ctx.clone();
        tab.on_mouse(move |_, ev| if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
            let mut w = c.state.borrow_mut(); w.step = WizardStep::ALL[idx]; w.provider_view = ProviderSubView::List; w.profile_view = ProfileSubView::List; w.search_view = ProviderSubView::List;
            w.reset_picker_to_active_profile(); c.panel.sync(&w, &c.theme); c.panel.focus_active(&w);
        });
    }
    ctx.panel.pane.picker.on_item_click({ let (c, a) = (ctx.clone(), app.clone()); move |idx| { let mut w = c.state.borrow_mut(); w.picker.cursor = idx; if c.press(&mut w, KeyCode::Enter, Modifiers::NONE, false) { a.quit(); } }});
    for (idx, row) in ctx.panel.option_row_views().into_iter().enumerate() {
        let c = ctx.clone();
        row.on_mouse(move |cx, ev| if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
            let mut w = c.state.borrow_mut();
            match w.step {
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::List => w.provider_cursor = idx,
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => w.action_cursor = idx,
                WizardStep::Profiles if w.profile_view == ProfileSubView::List => w.profile_cursor = w.profile_list_window() + idx,
                WizardStep::Profiles if w.profile_view == ProfileSubView::Configure => w.profile_action_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::List => w.search_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::Configure => w.search_action_cursor = idx,
                WizardStep::Extensions => w.ext_pane_cursor = idx.min(5),
                WizardStep::CloneTune => w.clone_cursor = idx, _ => {}
            }
            if c.press(&mut w, KeyCode::Enter, Modifiers::NONE, true) { cx.quit(); }
        });
    }
    app.on_message({ let c = ctx.clone(); move |_, ev: &WizardEv| {
        let mut w = c.state.borrow_mut();
        match ev {
            WizardEv::Catalog(l) => w.apply_live_catalog(l.clone()), WizardEv::Log(l) => w.push_log(l.clone()), WizardEv::OAuthCode(u, cd) => w.apply_oauth_code(u, cd),
            WizardEv::OAuthDone(r) => if w.apply_oauth_done(r.clone()).is_ok() { c.dispatch(WizardAction::FetchCatalog, &w); },
            WizardEv::Done(Ok(r)) => { w.bootstrapping = false; w.readiness = r.clone(); w.step = WizardStep::Summary; w.push_toast(ToastItem::success("Runtime setup complete")); }
            WizardEv::Done(Err(e)) => { w.bootstrapping = false; w.push_log(format!("Error: {e}")); w.push_toast(ToastItem::error("Setup failed", e.clone())); }
            WizardEv::Toast(t) => w.push_toast(t.clone()),
        }
        for item in w.drain_toasts() { c.toasts.show(item); } c.panel.sync(&w, &c.theme);
    }});
    app.set_interval(Duration::from_millis(100), { let c = ctx.clone(); move |_| { let mut w = c.state.borrow_mut(); if w.bootstrapping || w.oauth_in_progress { w.spinner_tick = w.spinner_tick.wrapping_add(1); c.panel.sync(&w, &c.theme); } }});
    app.on_resize({ let c = ctx.clone(); move |_, _, _| c.panel.sync(&c.state.borrow(), &c.theme) });
    app.on_key_capture({ let c = ctx.clone(); move |cx, key| {
        if key.matches("ctrl+q") { cx.quit(); return; }
        if key.matches("ctrl+c") {
            let mut w = c.state.borrow_mut();
            if w.is_editing_text() && !w.active_text_input().is_empty() { w.set_active_text_input(String::new()); c.panel.sync(&w, &c.theme); cx.stop_propagation(); return; }
            cx.quit(); return;
        }
        let (in_text, in_models) = { let w = c.state.borrow(); (w.is_editing_text(), w.is_filtering_models()) };
        if (in_text && !matches!(key.code, KeyCode::Escape | KeyCode::Enter)) || (in_models && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down)) { return; }
        if c.press(&mut c.state.borrow_mut(), key.code, key.modifiers, true) { cx.quit(); return; }
        cx.stop_propagation();
    }});
    app.run().map_err(|e| anyhow::anyhow!("OpenTUI setup error: {e}"))?;
    Ok(ctx.launch_flag.get())
}
