use crate::auth::OauthTokens;
use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, ExtensionsSettings, ModelRole, UserSettings};
use crate::config_panes::ConfigPaneKind;
use crate::model_picker::{ModelPickerAction, ModelPickerState};
pub use crate::models_cache::{ModelOption, builtin_model_catalog_for, builtin_model_catalog_for_providers, fetch_catalogs_for_providers, fetch_provider_catalog};
use crate::setup::{SetupReadiness, bootstrap_resources, check_readiness};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_toast::{ToastHost, ToastItem};
use anyhow::Result;
use opentui::prelude::*;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::Duration;

pub const MAX_WIZARD_CARDS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep { ProviderKey = 0, Profiles = 1, Search = 2, Extensions = 3, CloneTune = 4, Install = 5, Summary = 6 }

impl WizardStep {
    pub const ALL: [WizardStep; 7] = [Self::ProviderKey, Self::Profiles, Self::Search, Self::Extensions, Self::CloneTune, Self::Install, Self::Summary];
    pub fn index(self) -> usize { self as usize }
    pub fn title(self) -> &'static str {
        match self { Self::ProviderKey => "Providers", Self::Profiles => "Profiles", Self::Search => "Search", Self::Extensions => "Extensions", Self::CloneTune => "Clone", Self::Install => "Runtime", Self::Summary => "Ready" }
    }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderSubView { List, Configure, EditKey }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileSubView { List, Configure, EditModels, Create, Rename }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileAction { SetActive, EditModels, Rename, Delete }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderAction { OAuthLogin, EditKey, EditEndpoint, ToggleEnabled, SignOut }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction {
    None,
    StartBootstrap,
    Close,
    Launch,
    FetchCatalog,
    StartOAuthLogin,
    BackToSidebar,
    CycleTurnBudget,
    ToggleClonePause,
    ExtensionsSynced,
}

#[derive(Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub editing_provider: String,
    pub opencode_key_mask: String, pub opencode_is_oauth: bool, pub openrouter_key_mask: String,
    pub freellmapi_key_mask: String, pub freellmapi_url: String, pub editing_endpoint: bool,
    pub provider_view: ProviderSubView, pub provider_cursor: usize, pub action_cursor: usize, pub clone_cursor: usize,
    pub profile_view: ProfileSubView, pub profile_cursor: usize, pub profile_action_cursor: usize,
    pub editing_profile: String, pub profile_name_input: String,
    pub search_view: ProviderSubView, pub search_cursor: usize, pub search_action_cursor: usize,
    pub tinyfish_enabled: bool, pub tinyfish_key_mask: String,
    pub firecrawl_enabled: Option<bool>, pub firecrawl_key_mask: String,
    pub exa_enabled: bool, pub exa_key_mask: String,
    pub freellmapi_search_enabled: bool,
    pub rustxng_enabled: bool,
    pub extensions: ExtensionsSettings,
    pub ext_pane_cursor: usize,
    pub workspace_dir: PathBuf,
    pub api_key_input: String, pub oauth_prompt: Option<String>, pub pending_toasts: Vec<ToastItem>,
    pub config_path: PathBuf, pub data_dir: PathBuf,
    /// Shared Model Picker (single source of truth across Wizard, Settings, and Error Recovery).
    pub picker: ModelPickerState,
    pub clone_model: String, pub clone_url: String, pub clone_preset: CloneTunePreset,
    pub readiness: SetupReadiness, pub bootstrapping: bool, pub bootstrap_log: Vec<String>, pub spinner_tick: usize,
    pub oauth_in_progress: bool, pub oauth_cancel: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for SetupWizardState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SetupWizardState")
            .field("active", &self.active).field("step", &self.step)
            .field("provider_view", &self.provider_view).field("api_key_input", &"[redacted]")
            .field("oauth_in_progress", &self.oauth_in_progress).finish_non_exhaustive()
    }
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let readiness = check_readiness(&config_path, &data_dir, s);
        let mask_for = |p: &str| s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        let opencode_is_oauth = s.credential_for("opencode").is_some_and(|c| c.is_oauth());
        let clone_cursor = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom]
            .iter().position(|p| *p == s.clone_tune.preset).unwrap_or(0);
        let mut picker = ModelPickerState::from_settings(s, None);
        let active_prof = s.active_profile_name();
        picker.active_profile = Some(active_prof.clone());
        Self {
            active, step: WizardStep::ProviderKey, editing_provider: "opencode".into(),
            opencode_key_mask: mask_for("opencode"), opencode_is_oauth, openrouter_key_mask: mask_for("openrouter"),
            freellmapi_key_mask: mask_for("freellmapi"), freellmapi_url: s.freellmapi_base_url(), editing_endpoint: false,
            provider_view: ProviderSubView::List, provider_cursor: 0, action_cursor: 0, clone_cursor,
            profile_view: ProfileSubView::List, profile_cursor: 0, profile_action_cursor: 0,
            editing_profile: active_prof, profile_name_input: String::new(),
            search_view: ProviderSubView::List, search_cursor: 0, search_action_cursor: 0,
            tinyfish_enabled: s.tinyfish_enabled,
            tinyfish_key_mask: s.resolve_tinyfish_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into()),
            firecrawl_enabled: s.firecrawl_enabled,
            firecrawl_key_mask: s.resolve_firecrawl_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into()),
            exa_enabled: s.exa_enabled,
            exa_key_mask: s.resolve_exa_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into()),
            freellmapi_search_enabled: s.freellmapi_search_enabled,
            rustxng_enabled: s.rustxng_enabled,
            extensions: s.extensions.clone(),
            ext_pane_cursor: 0,
            workspace_dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            api_key_input: String::new(), oauth_prompt: None, pending_toasts: Vec::new(), config_path, data_dir,
            picker,
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0, oauth_in_progress: false, oauth_cancel: None,
        }
    }

    pub fn key_mask_for(&self, p: &str) -> &str {
        match p {
            "opencode" => &self.opencode_key_mask,
            "freellmapi" => &self.freellmapi_key_mask,
            _ => &self.openrouter_key_mask,
        }
    }
    pub fn has_cred_for(&self, p: &str) -> bool { self.key_mask_for(p) != "Not signed in" }
    pub fn is_oauth_for(&self, p: &str) -> bool { p == "opencode" && self.opencode_is_oauth }
    pub fn auth_summary_for(&self, p: &str) -> String {
        if self.is_oauth_for(p) { format!("Signed in via {}", self.key_mask_for(p)) }
        else if self.has_cred_for(p) { format!("Signed in via API key ({})", self.key_mask_for(p)) }
        else { "Not signed in".into() }
    }
    pub fn connected_providers(&self) -> Vec<String> {
        UserSettings::ALL_PROVIDERS.iter().filter(|p| self.has_cred_for(p)).map(|p| (*p).to_string()).collect()
    }
    pub fn is_editing_key(&self) -> bool {
        (self.step == WizardStep::ProviderKey && self.provider_view == ProviderSubView::EditKey)
            || (self.step == WizardStep::Search && self.search_view == ProviderSubView::EditKey)
    }
    pub fn is_editing_profile_name(&self) -> bool {
        self.step == WizardStep::Profiles && matches!(self.profile_view, ProfileSubView::Create | ProfileSubView::Rename)
    }
    pub fn is_editing_text(&self) -> bool {
        self.is_editing_key() || self.is_editing_profile_name()
    }
    pub fn active_text_input(&self) -> &str {
        if self.is_editing_profile_name() { &self.profile_name_input } else { &self.api_key_input }
    }
    pub fn set_active_text_input(&mut self, v: String) {
        if self.is_editing_profile_name() { self.profile_name_input = v; } else { self.api_key_input = v; }
    }
    pub fn search_engine_label(&self) -> &'static str { match self.search_cursor { 0 => "TinyFish", 1 => "Firecrawl", 2 => "Exa", 3 => "FreeLLMApi", _ => "RustXNG" } }
    pub fn search_has_key(&self, idx: usize) -> bool { match idx { 0 => self.tinyfish_key_mask != "Not set", 1 => self.firecrawl_key_mask != "Not set", 2 => self.exa_key_mask != "Not set", 3 => self.has_cred_for("freellmapi"), _ => true } }
    pub fn is_firecrawl_active(&self) -> bool { self.firecrawl_enabled.unwrap_or_else(|| self.search_has_key(1)) }
    pub fn search_actions(&self) -> Vec<ProviderAction> {
        let mut out = vec![ProviderAction::EditKey, ProviderAction::ToggleEnabled];
        if self.search_has_key(self.search_cursor) { out.push(ProviderAction::SignOut); }
        out
    }
    pub fn active_search_summary(&self) -> String {
        let mut parts = Vec::new();
        if self.tinyfish_enabled && self.search_has_key(0) { parts.push("TinyFish"); }
        if self.is_firecrawl_active() { parts.push("Firecrawl"); }
        if self.exa_enabled && self.search_has_key(2) { parts.push("Exa"); }
        if self.freellmapi_search_enabled && self.search_has_key(3) { parts.push("FreeLLMApi"); }
        if self.rustxng_enabled { parts.push("RustXNG"); }
        if parts.is_empty() { "None configured".into() } else { parts.join(" · ") }
    }
    pub fn extensions_summary(&self) -> String {
        let srcs = self.extensions.enabled_sources_summary();
        let ev = if self.extensions.auto_evolve { "Auto-evolve" } else { "Manual" };
        let mcp = if self.extensions.confirm_new_mcps { "Ask MCP" } else { "Auto-trust MCP" };
        format!("{srcs}  ·  {ev}  ·  {mcp}")
    }
    pub fn is_filtering_models(&self) -> bool { self.step == WizardStep::Profiles && self.profile_view == ProfileSubView::EditModels }
    pub fn active_profile_name(&self) -> String {
        self.picker.active_profile.clone()
            .or_else(|| self.picker.profiles.first().map(|(n, _)| n.clone()))
            .unwrap_or_else(|| "default".into())
    }
    pub fn profile_list_len(&self) -> usize { self.picker.profiles.len() + 1 }
    pub fn profile_list_window(&self) -> usize {
        let total = self.profile_list_len();
        if total <= MAX_WIZARD_CARDS { return 0; }
        let cursor = self.profile_cursor.min(total - 1);
        cursor.saturating_sub(MAX_WIZARD_CARDS - 1).min(total - MAX_WIZARD_CARDS)
    }
    pub fn editing_profile_is_active(&self) -> bool {
        self.active_profile_name().eq_ignore_ascii_case(&self.editing_profile)
    }
    pub fn editing_profile_data(&self) -> Option<&crate::config::ModelProfile> {
        self.picker.profiles.iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(&self.editing_profile))
            .map(|(_, p)| p)
    }
    pub fn profile_actions(&self) -> Vec<ProfileAction> {
        let mut out = Vec::new();
        if !self.editing_profile_is_active() { out.push(ProfileAction::SetActive); }
        out.push(ProfileAction::EditModels);
        out.push(ProfileAction::Rename);
        if self.picker.profiles.len() > 1 { out.push(ProfileAction::Delete); }
        out
    }
    pub fn open_profile_config(&mut self, name: &str) {
        self.editing_profile = name.to_string();
        if let Some((_, prof)) = self.picker.profiles.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).cloned() {
            self.picker.load_profile(&prof);
        }
        self.profile_view = ProfileSubView::Configure;
        self.profile_action_cursor = 0;
    }
    pub fn reset_picker_to_active_profile(&mut self) {
        let active = self.active_profile_name();
        if let Some((_, prof)) = self.picker.profiles.iter().find(|(n, _)| n.eq_ignore_ascii_case(&active)).cloned() {
            self.picker.load_profile(&prof);
        }
    }
    pub fn provider_at(&self, idx: usize) -> Option<&'static str> { UserSettings::ALL_PROVIDERS.get(idx).copied() }

    pub fn provider_actions(&self) -> Vec<ProviderAction> {
        let mut out = Vec::new();
        if self.editing_provider == "opencode" && crate::auth::opencode_oauth_enabled() { out.push(ProviderAction::OAuthLogin); }
        out.push(ProviderAction::EditKey);
        if self.editing_provider == "freellmapi" { out.push(ProviderAction::EditEndpoint); }
        if self.has_cred_for(&self.editing_provider) { out.push(ProviderAction::SignOut); }
        out
    }

    pub fn push_toast(&mut self, item: ToastItem) { self.pending_toasts.push(item); }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> { std::mem::take(&mut self.pending_toasts) }

    /// Returns all connected providers (or all providers if none signed in yet) so Models step shows
    /// models from every authenticated provider simultaneously.
    pub fn catalog_providers(&self) -> Vec<String> {
        let conn = self.connected_providers();
        if conn.is_empty() { UserSettings::ALL_PROVIDERS.iter().map(|p| (*p).to_string()).collect() } else { conn }
    }

    pub fn display_name_for_model(&self, id: &str) -> String { self.picker.display_name_for_model(id) }
    pub fn model_for(&self, role: ModelRole) -> &str { &self.picker.models[role.index()] }
    pub fn decider_kind(&self) -> DeciderKind { self.picker.decider_kind }
    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) { self.picker.apply_live_catalog(models); }

    pub fn open_provider_config(&mut self, prov: &str) {
        self.editing_provider = prov.into();
        self.provider_view = ProviderSubView::Configure;
        self.action_cursor = 0;
    }

    pub fn unset_selected_credential(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let p = self.editing_provider.clone();
        s.clear_credential_for(&p);
        match self.finish_persist(s) {
            Ok(_) => self.push_toast(ToastItem::info(format!("Removed {} credential", UserSettings::provider_label_for(&p)))),
            Err(e) => self.push_toast(ToastItem::error("Failed to remove credential", e.to_string())),
        }
    }

    pub fn persist_settings(&mut self) -> Result<UserSettings> {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let typed = self.api_key_input.trim().to_string();
        if !typed.is_empty() {
            if self.step == WizardStep::Search {
                if self.search_cursor == 0 { s.tinyfish_api_key = Some(typed); s.tinyfish_enabled = true; self.tinyfish_enabled = true; }
                else if self.search_cursor == 1 { s.firecrawl_api_key = Some(typed); s.firecrawl_enabled = Some(true); self.firecrawl_enabled = Some(true); }
                else if self.search_cursor == 2 { s.exa_api_key = Some(typed); s.exa_enabled = true; self.exa_enabled = true; }
            } else if self.editing_endpoint {
                s.freellmapi_url = Some(typed);
                self.editing_endpoint = false;
            } else {
                let prov = self.editing_provider.clone();
                let had_any = s.has_any_credential();
                s.set_api_key_for(&prov, typed);
                // If this is the user's very first connected provider, seed its default profile cleanly.
                if !had_any {
                    s.apply_provider_defaults(&prov);
                    self.picker.sync_from_settings(&s);
                }
            }
            self.api_key_input.clear();
        }
        self.finish_persist(s)
    }

    pub fn clear_selected_search_key(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let lbl = self.search_engine_label();
        if self.search_cursor == 0 { s.tinyfish_api_key = None; }
        else if self.search_cursor == 1 { s.firecrawl_api_key = None; }
        else if self.search_cursor == 2 { s.exa_api_key = None; }
        match self.finish_persist(s) {
            Ok(_) => self.push_toast(ToastItem::info(format!("Removed {lbl} API key"))),
            Err(e) => self.push_toast(ToastItem::error("Failed to update settings", e.to_string())),
        }
    }

    fn finish_persist(&mut self, mut s: UserSettings) -> Result<UserSettings> {
        s.ensure_default_profile();
        if self.is_filtering_models() {
            let prof = self.picker.to_profile();
            let _ = s.update_profile(&self.editing_profile, prof);
        }
        s.clone_tune.apply_preset(self.clone_preset);
        s.tinyfish_enabled = self.tinyfish_enabled; s.firecrawl_enabled = self.firecrawl_enabled; s.exa_enabled = self.exa_enabled; s.freellmapi_search_enabled = self.freellmapi_search_enabled; s.rustxng_enabled = self.rustxng_enabled;
        s.extensions = self.extensions.clone();
        s.save_to(&self.config_path)?;
        self.opencode_key_mask = s.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        self.opencode_is_oauth = s.credential_for("opencode").is_some_and(|c| c.is_oauth());
        self.openrouter_key_mask = s.credential_for("openrouter").map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        self.freellmapi_key_mask = s.credential_for("freellmapi").map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        self.freellmapi_url = s.freellmapi_base_url();
        self.tinyfish_key_mask = s.resolve_tinyfish_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        self.firecrawl_key_mask = s.resolve_firecrawl_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        self.exa_key_mask = s.resolve_exa_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        let editing_other = self.is_filtering_models() && !self.editing_profile_is_active();
        self.picker.sync_from_settings(&s);
        if editing_other
            && let Some((_, prof)) = s.resolve_profile(&self.editing_profile)
        {
            self.picker.load_profile(&prof);
        }
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s);
        Ok(s)
    }

    pub fn activate_editing_profile(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let target = self.editing_profile.clone();
        match s.apply_profile(&target) {
            Ok(canon) => match self.finish_persist(s) {
                Ok(_) => {
                    self.editing_profile = canon.clone();
                    self.profile_action_cursor = 0;
                    self.push_toast(ToastItem::success(format!("Active profile: {canon}")));
                }
                Err(e) => self.push_toast(ToastItem::error("Failed to save profile", e.to_string())),
            },
            Err(e) => self.push_toast(ToastItem::error("Failed to activate profile", e.to_string())),
        }
    }

    pub fn create_profile_from_input(&mut self) {
        let raw = self.profile_name_input.trim().to_string();
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        match s.create_profile(&raw, None) {
            Ok(created) => match self.finish_persist(s) {
                Ok(_) => {
                    self.profile_name_input.clear();
                    self.open_profile_config(&created);
                    self.push_toast(ToastItem::success(format!("Created profile '{created}'")));
                }
                Err(e) => self.push_toast(ToastItem::error("Failed to save profile", e.to_string())),
            },
            Err(e) => self.push_toast(ToastItem::error("Invalid profile name", e.to_string())),
        }
    }

    pub fn rename_editing_profile_from_input(&mut self) {
        let raw = self.profile_name_input.trim().to_string();
        let old = self.editing_profile.clone();
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        match s.rename_profile(&old, &raw) {
            Ok(renamed) => match self.finish_persist(s) {
                Ok(_) => {
                    self.profile_name_input.clear();
                    self.open_profile_config(&renamed);
                    self.push_toast(ToastItem::success(format!("Renamed profile to '{renamed}'")));
                }
                Err(e) => self.push_toast(ToastItem::error("Failed to save profile", e.to_string())),
            },
            Err(e) => self.push_toast(ToastItem::error("Invalid profile name", e.to_string())),
        }
    }

    pub fn delete_editing_profile(&mut self) {
        let target = self.editing_profile.clone();
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        match s.delete_profile(&target) {
            Ok(removed) => match self.finish_persist(s) {
                Ok(_) => {
                    self.profile_view = ProfileSubView::List;
                    self.profile_cursor = self.profile_cursor.min(self.profile_list_len().saturating_sub(1));
                    self.editing_profile = self.active_profile_name();
                    self.push_toast(ToastItem::info(format!("Deleted profile '{removed}'")));
                }
                Err(e) => self.push_toast(ToastItem::error("Failed to save profile", e.to_string())),
            },
            Err(e) => self.push_toast(ToastItem::error("Cannot delete profile", e.to_string())),
        }
    }

    pub fn begin_oauth_login(&mut self) { self.oauth_in_progress = true; self.oauth_cancel = Some(Arc::new(AtomicBool::new(false))); self.oauth_prompt = Some("Opening browser… approve sign-in to continue.".into()); }
    pub fn cancel_oauth_login(&mut self) { if let Some(c) = &self.oauth_cancel { c.store(true, Ordering::Relaxed); } self.oauth_prompt = Some("Cancelling sign-in…".into()); }
    pub fn apply_oauth_code(&mut self, url: &str, code: &str) { self.oauth_prompt = Some(format!("Open {url}  ·  Code: {code}")); }
    pub fn apply_oauth_done(&mut self, result: std::result::Result<OauthTokens, String>) -> Result<UserSettings> {
        self.oauth_in_progress = false; self.oauth_cancel = None; self.oauth_prompt = None;
        match result {
            Ok(tokens) => {
                let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
                let had_any = s.has_any_credential();
                s.set_oauth_for("opencode", &tokens);
                if !had_any {
                    s.apply_provider_defaults("opencode");
                    self.picker.sync_from_settings(&s);
                }
                let saved = self.finish_persist(s)?;
                let label = saved.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "OAuth".into());
                self.push_toast(ToastItem::success(format!("Signed in to OpenCode ({label})")));
                self.provider_view = ProviderSubView::List;
                Ok(saved)
            }
            Err(e) => {
                if e.to_ascii_lowercase().contains("cancelled") { self.push_toast(ToastItem::info("OpenCode sign-in cancelled")); }
                else { self.push_toast(ToastItem::error("OpenCode sign-in failed", e.clone())); }
                Err(anyhow::anyhow!(e))
            }
        }
    }
    pub fn push_log(&mut self, line: String) { self.bootstrap_log.push(line); if self.bootstrap_log.len() > 8 { self.bootstrap_log.remove(0); } }
}

/// Shared inline key handler used directly inside Settings (reusing the exact same state & logic
/// as Setup Wizard, without wizard-step arrows or closing the app on top-level Esc).
pub fn handle_inline_pane_key(
    w: &mut SetupWizardState,
    kind: ConfigPaneKind,
    chat_history: &mut Vec<String>,
    code: KeyCode,
    has_turn_budget: bool,
    has_clone_pause: bool,
) -> WizardAction {
    w.step = match kind {
        ConfigPaneKind::Providers => WizardStep::ProviderKey,
        ConfigPaneKind::Profiles => WizardStep::Profiles,
        ConfigPaneKind::Search => WizardStep::Search,
        ConfigPaneKind::Extensions => WizardStep::Extensions,
        ConfigPaneKind::Clone => WizardStep::CloneTune,
        ConfigPaneKind::Runtime => WizardStep::Install,
    };
    if w.bootstrapping {
        return if code == KeyCode::Escape { WizardAction::BackToSidebar } else { WizardAction::None };
    }
    if w.oauth_in_progress {
        if code == KeyCode::Escape { w.cancel_oauth_login(); }
        return WizardAction::None;
    }
    if w.is_editing_key() { return handle_key_edit(w, chat_history, code); }
    if w.is_editing_profile_name() { return handle_profile_name_edit(w, code); }
    if w.is_filtering_models() { return handle_models_key(w, code); }

    match kind {
        ConfigPaneKind::Providers => match code {
            KeyCode::Escape => {
                if w.provider_view == ProviderSubView::Configure {
                    w.provider_view = ProviderSubView::List;
                    WizardAction::None
                } else {
                    WizardAction::BackToSidebar
                }
            }
            KeyCode::Left if w.provider_view == ProviderSubView::Configure => {
                w.provider_view = ProviderSubView::List;
                WizardAction::None
            }
            KeyCode::Right => WizardAction::None,
            _ => handle_provider_step(w, code),
        },
        ConfigPaneKind::Profiles => match w.profile_view {
            ProfileSubView::List => {
                let total = w.profile_list_len() + usize::from(has_turn_budget);
                match code {
                    KeyCode::Escape => WizardAction::BackToSidebar,
                    KeyCode::Up => { w.profile_cursor = w.profile_cursor.saturating_sub(1); WizardAction::None }
                    KeyCode::Down => { w.profile_cursor = (w.profile_cursor + 1).min(total.saturating_sub(1)); WizardAction::None }
                    KeyCode::Enter => {
                        if has_turn_budget && w.profile_cursor == w.profile_list_len() {
                            return WizardAction::CycleTurnBudget;
                        }
                        handle_profiles_step(w, KeyCode::Enter)
                    }
                    _ => WizardAction::None,
                }
            }
            ProfileSubView::Configure => match code {
                KeyCode::Escape | KeyCode::Left => {
                    w.profile_view = ProfileSubView::List;
                    w.reset_picker_to_active_profile();
                    WizardAction::None
                }
                _ => handle_profiles_step(w, code),
            },
            _ => WizardAction::None,
        },
        ConfigPaneKind::Search => match code {
            KeyCode::Escape => {
                if w.search_view == ProviderSubView::Configure {
                    w.search_view = ProviderSubView::List;
                    WizardAction::None
                } else {
                    WizardAction::BackToSidebar
                }
            }
            KeyCode::Left if w.search_view == ProviderSubView::Configure => {
                w.search_view = ProviderSubView::List;
                WizardAction::None
            }
            KeyCode::Right => WizardAction::None,
            _ => handle_search_step(w, code),
        },
        ConfigPaneKind::Extensions => match code {
            KeyCode::Escape => WizardAction::BackToSidebar,
            KeyCode::Left | KeyCode::Right => WizardAction::None,
            _ => handle_extensions_step(w, code, false),
        },
        ConfigPaneKind::Clone => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            let max_idx = presets.len().saturating_sub(1) + usize::from(has_clone_pause);
            match code {
                KeyCode::Escape => WizardAction::BackToSidebar,
                KeyCode::Up => { w.clone_cursor = w.clone_cursor.saturating_sub(1); WizardAction::None }
                KeyCode::Down => { w.clone_cursor = (w.clone_cursor + 1).min(max_idx); WizardAction::None }
                KeyCode::Enter => {
                    if has_clone_pause && w.clone_cursor == presets.len() {
                        return WizardAction::ToggleClonePause;
                    }
                    let p = presets[w.clone_cursor.min(presets.len() - 1)];
                    w.clone_preset = p;
                    persist_toast(w, &format!("Clone tier: {}", p.label()));
                    WizardAction::None
                }
                _ => WizardAction::None,
            }
        }
        ConfigPaneKind::Runtime => match code {
            KeyCode::Escape => WizardAction::BackToSidebar,
            KeyCode::Enter if !w.readiness.is_complete() => {
                w.bootstrapping = true;
                w.push_log("Preparing local runtime & memory model — this may take a minute…".into());
                WizardAction::StartBootstrap
            }
            _ => WizardAction::None,
        },
    }
}

pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    handle_wizard_key_mod(w, chat_history, code, Modifiers::NONE)
}

pub fn handle_wizard_key_mod(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode, _mods: Modifiers) -> WizardAction {
    if w.bootstrapping { return if code == KeyCode::Escape { w.active = false; WizardAction::Close } else { WizardAction::None }; }
    if w.oauth_in_progress { if code == KeyCode::Escape { w.cancel_oauth_login(); } return WizardAction::None; }
    if w.is_editing_key() { return handle_key_edit(w, chat_history, code); }
    if w.is_editing_profile_name() { return handle_profile_name_edit(w, code); }
    if w.is_filtering_models() { return handle_models_key(w, code); }

    if code == KeyCode::Escape {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; return WizardAction::None; }
        if w.step == WizardStep::Profiles && w.profile_view == ProfileSubView::Configure {
            w.profile_view = ProfileSubView::List;
            w.reset_picker_to_active_profile();
            return WizardAction::None;
        }
        if w.step == WizardStep::Search && w.search_view == ProviderSubView::Configure { w.search_view = ProviderSubView::List; return WizardAction::None; }
        w.active = false; return WizardAction::Close;
    }
    if code == KeyCode::Left {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; }
        else if w.step == WizardStep::Profiles && w.profile_view == ProfileSubView::Configure {
            w.profile_view = ProfileSubView::List;
            w.reset_picker_to_active_profile();
        }
        else if w.step == WizardStep::Search && w.search_view == ProviderSubView::Configure { w.search_view = ProviderSubView::List; }
        else {
            w.step = w.step.prev();
            w.provider_view = ProviderSubView::List;
            w.profile_view = ProfileSubView::List;
            w.search_view = ProviderSubView::List;
            w.reset_picker_to_active_profile();
        }
        return WizardAction::None;
    }
    match w.step {
        WizardStep::ProviderKey => handle_provider_step(w, code),
        WizardStep::Profiles => handle_profiles_step(w, code),
        WizardStep::Search => handle_search_step(w, code),
        WizardStep::Extensions => handle_extensions_step(w, code, true),
        WizardStep::CloneTune => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            match code {
                KeyCode::Up => w.clone_cursor = w.clone_cursor.saturating_sub(1),
                KeyCode::Down => w.clone_cursor = (w.clone_cursor + 1).min(presets.len() - 1),
                KeyCode::Char('1') => { w.clone_cursor = 0; w.clone_preset = presets[0]; persist_toast(w, "Clone tier: feather"); }
                KeyCode::Char('2') => { w.clone_cursor = 1; w.clone_preset = presets[1]; persist_toast(w, "Clone tier: balanced"); }
                KeyCode::Char('3') => { w.clone_cursor = 2; w.clone_preset = presets[2]; persist_toast(w, "Clone tier: fast"); }
                KeyCode::Char('4') => { w.clone_cursor = 3; w.clone_preset = presets[3]; persist_toast(w, "Clone tier: custom"); }
                KeyCode::Enter => {
                    let p = presets[w.clone_cursor.min(presets.len() - 1)];
                    w.clone_preset = p;
                    persist_toast(w, &format!("Clone tier: {}", p.label()));
                }
                KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Install; }
                _ => {}
            }
            WizardAction::None
        }
        WizardStep::Install => {
            match code {
                KeyCode::Right => w.step = WizardStep::Summary,
                KeyCode::Enter if !w.readiness.is_complete() => { w.bootstrapping = true; w.push_log("Starting local runtime & RAG model bootstrap…".into()); return WizardAction::StartBootstrap; }
                _ => {}
            }
            WizardAction::None
        }
        WizardStep::Summary if code == KeyCode::Enter => { let _ = w.persist_settings(); w.active = false; WizardAction::Launch }
        _ => WizardAction::None,
    }
}

fn persist_toast(w: &mut SetupWizardState, ok_msg: &str) {
    match w.persist_settings() {
        Ok(_) => w.push_toast(ToastItem::success(ok_msg)),
        Err(e) => w.push_toast(ToastItem::error("Failed to save settings", e.to_string())),
    }
}

fn handle_provider_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.provider_view {
        ProviderSubView::List => match code {
            KeyCode::Up => { w.provider_cursor = w.provider_cursor.saturating_sub(1); WizardAction::None }
            KeyCode::Down => { w.provider_cursor = (w.provider_cursor + 1).min(UserSettings::ALL_PROVIDERS.len().saturating_sub(1)); WizardAction::None }
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Profiles; w.profile_view = ProfileSubView::List; WizardAction::FetchCatalog }
            KeyCode::Enter => {
                if let Some(p) = w.provider_at(w.provider_cursor) { w.open_provider_config(p); }
                WizardAction::None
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
                    Some(ProviderAction::EditKey) => { w.editing_endpoint = false; w.provider_view = ProviderSubView::EditKey; w.api_key_input.clear(); WizardAction::None }
                    Some(ProviderAction::EditEndpoint) => { w.editing_endpoint = true; w.provider_view = ProviderSubView::EditKey; w.api_key_input = w.freellmapi_url.clone(); WizardAction::None }
                    Some(ProviderAction::SignOut) => { w.unset_selected_credential(); w.action_cursor = 0; WizardAction::FetchCatalog }
                    Some(ProviderAction::ToggleEnabled) | None => WizardAction::None,
                },
                _ => WizardAction::None,
            }
        }
        ProviderSubView::EditKey => WizardAction::None,
    }
}

fn handle_search_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.search_view {
        ProviderSubView::List => match code {
            KeyCode::Up => w.search_cursor = w.search_cursor.saturating_sub(1),
            KeyCode::Down => w.search_cursor = (w.search_cursor + 1).min(4),
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Extensions; }
            KeyCode::Enter => {
                if w.search_cursor == 3 {
                    w.freellmapi_search_enabled = !w.freellmapi_search_enabled;
                    let msg = if w.freellmapi_search_enabled { "FreeLLMApi search enabled" } else { "FreeLLMApi search disabled" };
                    persist_toast(w, msg);
                } else if w.search_cursor == 4 {
                    w.rustxng_enabled = !w.rustxng_enabled;
                    let msg = if w.rustxng_enabled { "RustXNG enabled (installs lazily on first use or in Runtime)" } else { "RustXNG disabled" };
                    persist_toast(w, msg);
                } else {
                    w.search_view = ProviderSubView::Configure;
                    w.search_action_cursor = 0;
                }
            }
            _ => {}
        },
        ProviderSubView::Configure => {
            let actions = w.search_actions();
            match code {
                KeyCode::Up => w.search_action_cursor = w.search_action_cursor.saturating_sub(1),
                KeyCode::Down => w.search_action_cursor = (w.search_action_cursor + 1).min(actions.len().saturating_sub(1)),
                KeyCode::Enter => match actions.get(w.search_action_cursor).copied() {
                    Some(ProviderAction::EditKey) => { w.search_view = ProviderSubView::EditKey; w.api_key_input.clear(); }
                    Some(ProviderAction::ToggleEnabled) => {
                        let lbl = w.search_engine_label();
                        let on = match w.search_cursor {
                            0 => { w.tinyfish_enabled = !w.tinyfish_enabled; w.tinyfish_enabled }
                            1 => { let next = !w.is_firecrawl_active(); w.firecrawl_enabled = Some(next); next }
                            _ => { w.exa_enabled = !w.exa_enabled; w.exa_enabled }
                        };
                        persist_toast(w, &format!("{lbl} {}", if on { "enabled" } else { "disabled" }));
                    }
                    Some(ProviderAction::SignOut) => { w.clear_selected_search_key(); w.search_action_cursor = 0; }
                    _ => {}
                },
                _ => {}
            }
        }
        ProviderSubView::EditKey => {}
    }
    WizardAction::None
}

fn handle_extensions_step(w: &mut SetupWizardState, code: KeyCode, allow_next_step: bool) -> WizardAction {
    const EXT_ROWS: usize = 6;
    match code {
        KeyCode::Up | KeyCode::Char('k') => {
            w.ext_pane_cursor = w.ext_pane_cursor.saturating_sub(1);
            WizardAction::None
        }
        KeyCode::Down | KeyCode::Char('j') => {
            w.ext_pane_cursor = (w.ext_pane_cursor + 1).min(EXT_ROWS - 1);
            WizardAction::None
        }
        KeyCode::Right if allow_next_step => {
            let _ = w.persist_settings();
            w.step = WizardStep::CloneTune;
            WizardAction::None
        }
        KeyCode::Char('s') => {
            run_ext_sync_with_toast(w);
            WizardAction::ExtensionsSynced
        }
        KeyCode::Enter => {
            let mut needs_sync = false;
            let msg = match w.ext_pane_cursor {
                0 => {
                    w.extensions.sync_user_agents_skills = !w.extensions.sync_user_agents_skills;
                    needs_sync = true;
                    if w.extensions.sync_user_agents_skills { "Mirrored ~/.agents/skills (read-only)" } else { "Disabled ~/.agents/skills mirror" }
                }
                1 => {
                    w.extensions.sync_project_shared_skills = !w.extensions.sync_project_shared_skills;
                    needs_sync = true;
                    if w.extensions.sync_project_shared_skills { "Mirrored project .agents/.claude skills" } else { "Disabled project shared skills" }
                }
                2 => {
                    w.extensions.sync_project_mcp = !w.extensions.sync_project_mcp;
                    needs_sync = true;
                    if w.extensions.sync_project_mcp { "Enabled project .mcp.json discovery" } else { "Disabled project .mcp.json discovery" }
                }
                3 => {
                    w.extensions.sync_external_plugins = !w.extensions.sync_external_plugins;
                    needs_sync = true;
                    if w.extensions.sync_external_plugins { "Mirrored external Claude/Codex folders" } else { "Disabled external plugins mirror" }
                }
                4 => {
                    w.extensions.auto_evolve = !w.extensions.auto_evolve;
                    if w.extensions.auto_evolve { "Self-improving extensions: Auto" } else { "Self-improving extensions: Manual" }
                }
                _ => {
                    w.extensions.confirm_new_mcps = !w.extensions.confirm_new_mcps;
                    if w.extensions.confirm_new_mcps { "Confirm new host MCPs: Ask" } else { "Confirm new host MCPs: Auto-trust" }
                }
            };
            match w.persist_settings() {
                Ok(saved) => {
                    if needs_sync {
                        let cfg_dir = w.config_path.parent().map(Path::to_path_buf).unwrap_or_else(UserSettings::config_dir);
                        match crate::ext_store::sync_from_settings(&w.workspace_dir, &w.data_dir, &cfg_dir, &saved) {
                            Ok(rep) => w.push_toast(ToastItem::success(format!("{msg} · {}", rep.summary()))),
                            Err(e) => w.push_toast(ToastItem::error("Sync failed", e.to_string())),
                        }
                    } else {
                        w.push_toast(ToastItem::success(msg));
                    }
                }
                Err(e) => w.push_toast(ToastItem::error("Failed to save settings", e.to_string())),
            }
            WizardAction::ExtensionsSynced
        }
        _ => WizardAction::None,
    }
}

pub fn run_ext_sync_with_toast(w: &mut SetupWizardState) {
    let cfg_dir = w.config_path.parent().map(Path::to_path_buf).unwrap_or_else(UserSettings::config_dir);
    let saved = match w.persist_settings() {
        Ok(s) => s,
        Err(e) => {
            w.push_toast(ToastItem::error("Failed to save settings", e.to_string()));
            return;
        }
    };
    match crate::ext_store::sync_from_settings(&w.workspace_dir, &w.data_dir, &cfg_dir, &saved) {
        Ok(rep) => w.push_toast(ToastItem::info(format!("Extensions sync: {}", rep.summary()))),
        Err(e) => w.push_toast(ToastItem::error("Sync failed", e.to_string())),
    }
}

fn handle_key_edit(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    let is_search = w.step == WizardStep::Search;
    match code {
        KeyCode::Escape => {
            w.api_key_input.clear();
            w.editing_endpoint = false;
            if is_search { w.search_view = ProviderSubView::Configure; } else { w.provider_view = ProviderSubView::Configure; }
        }
        KeyCode::Backspace => { w.api_key_input.pop(); }
        KeyCode::Char(c) => { w.api_key_input.push(c); }
        KeyCode::Enter => {
            if w.api_key_input.trim().is_empty() {
                if is_search { w.search_view = ProviderSubView::Configure; } else { w.provider_view = ProviderSubView::Configure; }
                return WizardAction::None;
            }
            let was_endpoint = w.editing_endpoint;
            match w.persist_settings() {
                Ok(s) => {
                    if is_search {
                        let lbl = w.search_engine_label();
                        w.push_toast(ToastItem::success(format!("Saved {lbl} API key")));
                        w.search_view = ProviderSubView::List;
                    } else if was_endpoint {
                        w.push_toast(ToastItem::success(format!("Saved FreeLLMApi endpoint ({})", s.freellmapi_base_url())));
                        w.provider_view = ProviderSubView::Configure;
                    } else {
                        let prov = w.editing_provider.clone();
                        if let Some(cred) = s.credential_for(&prov) {
                            chat_history.push(format!("Saved {} credential ({}) 0600.", UserSettings::provider_label_for(&prov), cred.summary()));
                            w.push_toast(ToastItem::success(format!("Saved {} API key", UserSettings::provider_label_for(&prov))));
                        }
                        w.provider_view = ProviderSubView::List;
                        return WizardAction::FetchCatalog;
                    }
                }
                Err(e) => w.push_toast(ToastItem::error("Failed to save setting", e.to_string())),
            }
        }
        _ => {}
    }
    WizardAction::None
}

fn handle_profiles_step(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.profile_view {
        ProfileSubView::List => match code {
            KeyCode::Up => { w.profile_cursor = w.profile_cursor.saturating_sub(1); WizardAction::None }
            KeyCode::Down => {
                let max = w.profile_list_len().saturating_sub(1);
                w.profile_cursor = (w.profile_cursor + 1).min(max);
                WizardAction::None
            }
            KeyCode::Right => {
                let _ = w.persist_settings();
                w.step = WizardStep::Search;
                w.search_view = ProviderSubView::List;
                WizardAction::None
            }
            KeyCode::Enter => {
                if let Some((name, _)) = w.picker.profiles.get(w.profile_cursor).cloned() {
                    w.open_profile_config(&name);
                } else {
                    w.profile_name_input.clear();
                    w.profile_view = ProfileSubView::Create;
                }
                WizardAction::None
            }
            _ => WizardAction::None,
        },
        ProfileSubView::Configure => {
            let actions = w.profile_actions();
            match code {
                KeyCode::Up => { w.profile_action_cursor = w.profile_action_cursor.saturating_sub(1); WizardAction::None }
                KeyCode::Down => {
                    w.profile_action_cursor = (w.profile_action_cursor + 1).min(actions.len().saturating_sub(1));
                    WizardAction::None
                }
                KeyCode::Enter => match actions.get(w.profile_action_cursor).copied() {
                    Some(ProfileAction::SetActive) => { w.activate_editing_profile(); WizardAction::None }
                    Some(ProfileAction::EditModels) => {
                        let name = w.editing_profile.clone();
                        w.open_profile_config(&name);
                        w.picker.role = ModelRole::Companion;
                        w.profile_view = ProfileSubView::EditModels;
                        WizardAction::FetchCatalog
                    }
                    Some(ProfileAction::Rename) => {
                        w.profile_name_input = w.editing_profile.clone();
                        w.profile_view = ProfileSubView::Rename;
                        WizardAction::None
                    }
                    Some(ProfileAction::Delete) => { w.delete_editing_profile(); WizardAction::None }
                    None => WizardAction::None,
                },
                _ => WizardAction::None,
            }
        }
        ProfileSubView::EditModels | ProfileSubView::Create | ProfileSubView::Rename => WizardAction::None,
    }
}

fn handle_profile_name_edit(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match code {
        KeyCode::Escape => {
            w.profile_name_input.clear();
            w.profile_view = if w.profile_view == ProfileSubView::Rename {
                ProfileSubView::Configure
            } else {
                ProfileSubView::List
            };
        }
        KeyCode::Backspace => { w.profile_name_input.pop(); }
        KeyCode::Char(c) => { w.profile_name_input.push(c); }
        KeyCode::Enter => {
            if w.profile_view == ProfileSubView::Create {
                w.create_profile_from_input();
            } else {
                w.rename_editing_profile_from_input();
            }
        }
        _ => {}
    }
    WizardAction::None
}

fn handle_models_key(w: &mut SetupWizardState, code: KeyCode) -> WizardAction {
    match w.picker.handle_key(code, false) {
        ModelPickerAction::None | ModelPickerAction::StepPrev | ModelPickerAction::StepNext => WizardAction::None,
        ModelPickerAction::Assigned { role, label, .. } => {
            persist_toast(w, &format!("{} → {label}", role.label()));
            WizardAction::None
        }
        ModelPickerAction::ToggledDecider(kind) => {
            persist_toast(w, &format!("Decider: {}", if kind == DeciderKind::Decision { "Decision API" } else { "LLM" }));
            WizardAction::None
        }
        ModelPickerAction::Close => {
            w.profile_view = ProfileSubView::Configure;
            WizardAction::None
        }
    }
}

enum WizardEv { Catalog(Vec<ModelOption>), Log(String), OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>), Done(std::result::Result<SetupReadiness, String>) }

fn dispatch_standalone_action(
    act: WizardAction,
    w: &SetupWizardState,
    proxy: &AppProxy,
    cp: &Path,
    dd: &Path,
    skip_downloads: bool,
    launch_flag: &std::cell::Cell<bool>,
) -> bool {
    match act {
        WizardAction::Close => return true,
        WizardAction::Launch => { launch_flag.set(true); return true; }
        WizardAction::FetchCatalog => {
            let provs = w.catalog_providers();
            let prx = proxy.clone();
            std::thread::spawn(move || {
                if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() {
                    let list = rt.block_on(fetch_catalogs_for_providers(&provs));
                    if !list.is_empty() { let _ = prx.send(WizardEv::Catalog(list)); }
                }
            });
        }
        WizardAction::StartOAuthLogin => {
            let cancel = w.oauth_cancel.clone().unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            let prx = proxy.clone();
            std::thread::spawn(move || {
                let res = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| format!("runtime error: {e}"))
                    .and_then(|rt| {
                        let px2 = prx.clone();
                        rt.block_on(crate::auth::run_device_login(None, Some(&cancel), &move |u, c| {
                            crate::auth::open_browser(u);
                            let _ = px2.send(WizardEv::OAuthCode(u.into(), c.into()));
                        })).map_err(|e| e.to_string())
                    });
                let _ = prx.send(WizardEv::OAuthDone(res));
            });
        }
        WizardAction::StartBootstrap => {
            let (cp2, dd2, prx) = (cp.to_path_buf(), dd.to_path_buf(), proxy.clone());
            let cur_s = UserSettings::load_from(&cp2).unwrap_or_default();
            std::thread::spawn(move || {
                let res = bootstrap_resources(&cp2, &dd2, &cur_s, skip_downloads, &mut |m| { let _ = prx.send(WizardEv::Log(m.into())); });
                let _ = prx.send(WizardEv::Done(res.map_err(|e| format!("{e:#}"))));
            });
        }
        WizardAction::None
        | WizardAction::BackToSidebar
        | WizardAction::CycleTurnBudget
        | WizardAction::ToggleClonePause
        | WizardAction::ExtensionsSynced => {}
    }
    false
}

/// Runs the standalone full-screen interactive OpenTUI setup wizard (`mochi setup`).
/// Returns `Ok(true)` when the user confirms Launch on the final Ready step, or `Ok(false)` on Esc/close.
pub fn run_interactive_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool) -> Result<bool> {
    let theme = Theme::load_global();
    let settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    let state = Rc::new(RefCell::new(SetupWizardState::from_settings(&settings, cfg_path.to_path_buf(), data_dir.to_path_buf(), true)));
    let chat_log = Rc::new(RefCell::new(Vec::<String>::new()));
    let launch_requested = Rc::new(std::cell::Cell::new(false));
    let app = App::new(AppOptions::default().with_title("Mochi Setup").with_theme(theme.to_opentui_theme())).map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let panel = Rc::new(WizardPanel::new(&app, &theme, true));
    let toasts = ToastHost::new(&app, &theme);
    app.root().bg(theme.crust).justify(Justify::Center).align_items(Align::Center).add(&panel.root).add(&toasts.container);
    panel.sync(&state.borrow(), &theme);
    panel.focus_active(&state.borrow());

    let (cp, dd, proxy) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), app.proxy());
    dispatch_standalone_action(WizardAction::FetchCatalog, &state.borrow(), &proxy, &cp, &dd, skip_downloads, &launch_requested);

    panel.pane.key_input.on_change({ let st = Rc::clone(&state); move |_cx, v| { st.borrow_mut().set_active_text_input(v.to_string()); } });
    panel.pane.picker.search_input.on_change({
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        move |_cx, v| { let mut w = st.borrow_mut(); w.picker.search = v.to_string(); w.picker.cursor = 0; pnl.sync(&w, &th); }
    });
    panel.pane.picker.on_role_click({
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        move |i| { let mut w = st.borrow_mut(); w.picker.role = ModelRole::from_index(i); w.picker.cursor = 0; pnl.sync(&w, &th); }
    });
    for (idx, tab) in panel.step_pills.iter().enumerate() {
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        tab.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut w = st.borrow_mut(); w.step = WizardStep::ALL[idx];
                w.provider_view = ProviderSubView::List; w.profile_view = ProfileSubView::List; w.search_view = ProviderSubView::List;
                w.reset_picker_to_active_profile();
                pnl.sync(&w, &th); pnl.focus_active(&w);
            }
        });
    }
    panel.pane.picker.on_item_click({
        let (app_h, st, cl, pnl, th, tst, prx, cp2, dd2, lf) = (
            app.clone(), Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone(),
            proxy.clone(), cp.clone(), dd.clone(), Rc::clone(&launch_requested),
        );
        move |idx| {
            let mut w = st.borrow_mut();
            w.picker.cursor = idx;
            let act = handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), KeyCode::Enter, Modifiers::NONE);
            if dispatch_standalone_action(act, &w, &prx, &cp2, &dd2, skip_downloads, &lf) { app_h.quit(); return; }
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
        }
    });
    for (idx, row) in panel.option_row_views().into_iter().enumerate() {
        let (st, cl, pnl, th, tst, prx, cp2, dd2, lf) = (
            Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone(),
            proxy.clone(), cp.clone(), dd.clone(), Rc::clone(&launch_requested),
        );
        row.on_mouse(move |cx, ev| if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
            let mut w = st.borrow_mut();
            match w.step {
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::List => w.provider_cursor = idx,
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => w.action_cursor = idx,
                WizardStep::Profiles if w.profile_view == ProfileSubView::List => w.profile_cursor = w.profile_list_window() + idx,
                WizardStep::Profiles if w.profile_view == ProfileSubView::Configure => w.profile_action_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::List => w.search_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::Configure => w.search_action_cursor = idx,
                WizardStep::CloneTune => w.clone_cursor = idx,
                _ => {}
            }
            let act = handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), KeyCode::Enter, Modifiers::NONE);
            if dispatch_standalone_action(act, &w, &prx, &cp2, &dd2, skip_downloads, &lf) { cx.quit(); return; }
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
            pnl.focus_active(&w);
        });
    }

    app.on_message({
        let (st, pnl, th, tst, prx, cp2, dd2, lf) = (
            Rc::clone(&state), Rc::clone(&panel), theme.clone(), toasts.clone(),
            proxy.clone(), cp.clone(), dd.clone(), Rc::clone(&launch_requested),
        );
        move |_cx, ev: &WizardEv| {
            let mut w = st.borrow_mut();
            match ev {
                WizardEv::Catalog(list) => w.apply_live_catalog(list.clone()),
                WizardEv::Log(line) => w.push_log(line.clone()),
                WizardEv::OAuthCode(url, code) => w.apply_oauth_code(url, code),
                WizardEv::OAuthDone(r) => {
                    if w.apply_oauth_done(r.clone()).is_ok() {
                        dispatch_standalone_action(WizardAction::FetchCatalog, &w, &prx, &cp2, &dd2, skip_downloads, &lf);
                    }
                }
                WizardEv::Done(Ok(r)) => { w.bootstrapping = false; w.readiness = r.clone(); w.step = WizardStep::Summary; w.push_toast(ToastItem::success("Runtime setup complete")); }
                WizardEv::Done(Err(e)) => { w.bootstrapping = false; w.push_log(format!("Error: {e}")); w.push_toast(ToastItem::error("Setup failed", e.clone())); }
            }
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
        }
    });
    app.set_interval(Duration::from_millis(100), {
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        move |_cx| { let mut w = st.borrow_mut(); if w.bootstrapping || w.oauth_in_progress { w.spinner_tick = w.spinner_tick.wrapping_add(1); pnl.sync(&w, &th); } }
    });
    app.on_resize({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, _, _| { pnl.sync(&st.borrow(), &th); } });
    app.on_key_capture({
        let (st, cl, pnl, th, tst, launch_flag) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone(), Rc::clone(&launch_requested));
        move |cx, key| {
            if key.matches("ctrl+q") { cx.quit(); return; }
            if key.matches("ctrl+c") {
                let mut w = st.borrow_mut();
                if w.is_editing_text() && !w.active_text_input().is_empty() {
                    w.set_active_text_input(String::new());
                    pnl.sync(&w, &th);
                    cx.stop_propagation();
                    return;
                }
                cx.quit();
                return;
            }
            let (in_text, in_models) = { let w = st.borrow(); (w.is_editing_text(), w.is_filtering_models()) };
            if in_text && !matches!(key.code, KeyCode::Escape | KeyCode::Enter) { return; }
            if in_models && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down)
            { return; }
            let mut w = st.borrow_mut();
            let act = handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), key.code, key.modifiers);
            if dispatch_standalone_action(act, &w, &proxy, &cp, &dd, skip_downloads, &launch_flag) { cx.quit(); return; }
            for item in w.drain_toasts() { tst.show(item); }
            if !w.active { cx.quit(); return; }
            pnl.sync(&w, &th); pnl.focus_active(&w); cx.stop_propagation();
        }
    });
    app.run().map_err(|e| anyhow::anyhow!("OpenTUI setup error: {e}"))?;
    Ok(launch_requested.get())
}
