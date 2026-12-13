use crate::auth::OauthTokens;
use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, UserSettings};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep { ProviderKey = 0, Models = 1, Search = 2, CloneTune = 3, Install = 4, Summary = 5 }

impl WizardStep {
    pub const ALL: [WizardStep; 6] = [Self::ProviderKey, Self::Models, Self::Search, Self::CloneTune, Self::Install, Self::Summary];
    pub fn index(self) -> usize { self as usize }
    pub fn title(self) -> &'static str {
        match self { Self::ProviderKey => "Providers", Self::Models => "Models", Self::Search => "Search", Self::CloneTune => "Clone", Self::Install => "Runtime", Self::Summary => "Ready" }
    }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderSubView { List, Configure, EditKey }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderAction { OAuthLogin, EditKey, ToggleEnabled, SignOut }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close, Launch, FetchCatalog, StartOAuthLogin }

#[derive(Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub provider: String, pub provider_priority: Vec<String>, pub disabled_providers: Vec<String>,
    pub opencode_key_mask: String, pub opencode_is_oauth: bool, pub openrouter_key_mask: String,
    pub provider_view: ProviderSubView, pub provider_cursor: usize, pub action_cursor: usize, pub clone_cursor: usize,
    pub search_view: ProviderSubView, pub search_cursor: usize, pub search_action_cursor: usize,
    pub tinyfish_enabled: bool, pub tinyfish_key_mask: String,
    pub exa_enabled: bool, pub exa_key_mask: String,
    pub rustxng_enabled: bool,
    pub api_key_input: String, pub oauth_prompt: Option<String>, pub pending_toasts: Vec<ToastItem>,
    pub config_path: PathBuf, pub data_dir: PathBuf,
    pub companion_model: String, pub specifier_model: String, pub executor_model: String,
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
            .field("oauth_in_progress", &self.oauth_in_progress).finish_non_exhaustive()
    }
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let readiness = check_readiness(&config_path, &data_dir, s);
        let mask_for = |p: &str| s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        let opencode_is_oauth = s.credential_for("opencode").is_some_and(|c| c.is_oauth());
        let prio = s.normalized_priority();
        let provider = s.effective_primary_provider().to_string();
        let provider_cursor = prio.iter().position(|p| p == &provider).unwrap_or(0);
        let map_m = |m: &str| if s.provider == provider { m.to_string() } else { crate::provider_chain::map_model_for_provider(m, &provider) };
        let clone_cursor = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom]
            .iter().position(|p| *p == s.clone_tune.preset).unwrap_or(0);
        let enabled_provs: Vec<String> = {
            let v: Vec<String> = prio.iter().filter(|p| !s.disabled_providers.iter().any(|d| d == *p)).cloned().collect();
            if v.is_empty() { prio.clone() } else { v }
        };
        let init_catalog = builtin_model_catalog_for_providers(&enabled_provs);
        Self {
            active, step: WizardStep::ProviderKey, provider: provider.clone(), provider_priority: prio, disabled_providers: s.disabled_providers.clone(),
            opencode_key_mask: mask_for("opencode"), opencode_is_oauth, openrouter_key_mask: mask_for("openrouter"),
            provider_view: ProviderSubView::List, provider_cursor, action_cursor: 0, clone_cursor,
            search_view: ProviderSubView::List, search_cursor: 0, search_action_cursor: 0,
            tinyfish_enabled: s.tinyfish_enabled,
            tinyfish_key_mask: s.resolve_tinyfish_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into()),
            exa_enabled: s.exa_enabled,
            exa_key_mask: s.resolve_exa_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into()),
            rustxng_enabled: s.rustxng_enabled,
            api_key_input: String::new(), oauth_prompt: None, pending_toasts: Vec::new(), config_path, data_dir,
            companion_model: map_m(&s.companion_model), specifier_model: map_m(&s.specifier_model),
            executor_model: map_m(&s.executor_model), decider_model: map_m(&s.decider_model), decider_kind: s.decider_kind, research_model: map_m(&s.research_model),
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            role_idx: 0, model_search: String::new(), model_cursor: 0, catalog: init_catalog, catalog_live: false,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0, oauth_in_progress: false, oauth_cancel: None,
        }
    }

    pub fn key_mask_for(&self, p: &str) -> &str { if p == "opencode" { &self.opencode_key_mask } else { &self.openrouter_key_mask } }
    pub fn has_cred_for(&self, p: &str) -> bool { self.key_mask_for(p) != "Not signed in" }
    pub fn is_oauth_for(&self, p: &str) -> bool { p == "opencode" && self.opencode_is_oauth }
    pub fn auth_summary_for(&self, p: &str) -> String {
        if self.is_oauth_for(p) { format!("Signed in via {}", self.key_mask_for(p)) }
        else if self.has_cred_for(p) { format!("Signed in via API key ({})", self.key_mask_for(p)) }
        else { "Not signed in".into() }
    }
    pub fn is_provider_enabled(&self, p: &str) -> bool { !self.disabled_providers.iter().any(|d| d == p) }
    pub fn is_editing_key(&self) -> bool {
        (self.step == WizardStep::ProviderKey && self.provider_view == ProviderSubView::EditKey)
            || (self.step == WizardStep::Search && self.search_view == ProviderSubView::EditKey)
    }
    pub fn search_engine_id(&self) -> &'static str { match self.search_cursor { 0 => "tinyfish", 1 => "exa", _ => "rustxng" } }
    pub fn search_engine_label(&self) -> &'static str { match self.search_cursor { 0 => "TinyFish", 1 => "Exa", _ => "RustXNG" } }
    pub fn search_has_key(&self, idx: usize) -> bool { match idx { 0 => self.tinyfish_key_mask != "Not set", 1 => self.exa_key_mask != "Not set", _ => true } }
    pub fn search_actions(&self) -> Vec<ProviderAction> {
        let mut out = vec![ProviderAction::EditKey, ProviderAction::ToggleEnabled];
        if self.search_has_key(self.search_cursor) { out.push(ProviderAction::SignOut); }
        out
    }
    pub fn active_search_summary(&self) -> String {
        let mut parts = Vec::new();
        if self.tinyfish_enabled && self.search_has_key(0) { parts.push("TinyFish"); }
        if self.exa_enabled && self.search_has_key(1) { parts.push("Exa"); }
        if self.rustxng_enabled { parts.push("RustXNG"); }
        if parts.is_empty() { "None configured".into() } else { parts.join(" · ") }
    }
    pub fn is_filtering_models(&self) -> bool { self.step == WizardStep::Models }
    pub fn provider_at(&self, idx: usize) -> Option<&str> { self.provider_priority.get(idx).map(String::as_str) }

    pub fn provider_actions(&self) -> Vec<ProviderAction> {
        let mut out = Vec::new();
        if self.provider == "opencode" && crate::auth::opencode_oauth_enabled() { out.push(ProviderAction::OAuthLogin); }
        out.push(ProviderAction::EditKey);
        out.push(ProviderAction::ToggleEnabled);
        if self.has_cred_for(&self.provider) { out.push(ProviderAction::SignOut); }
        out
    }

    pub fn push_toast(&mut self, item: ToastItem) { self.pending_toasts.push(item); }
    pub fn drain_toasts(&mut self) -> Vec<ToastItem> { std::mem::take(&mut self.pending_toasts) }

    pub fn catalog_providers(&self) -> Vec<String> {
        let enabled: Vec<String> = self.provider_priority.iter().filter(|p| self.is_provider_enabled(p)).cloned().collect();
        if enabled.is_empty() { self.provider_priority.clone() } else { enabled }
    }

    pub fn display_name_for_model(&self, id: &str) -> String {
        if let Some(m) = self.catalog.iter().find(|m| m.id == id) {
            format!("{} ({})", m.name, UserSettings::provider_label_for(&m.provider))
        } else {
            id.to_string()
        }
    }

    pub fn select_provider(&mut self, prov: &str) {
        if self.provider == prov { return; }
        self.provider = prov.into();
        let (o, s, e, d, r) = UserSettings::default_models_for(&self.provider);
        self.companion_model = o.into(); self.specifier_model = s.into(); self.executor_model = e.into(); self.decider_model = d.into(); self.research_model = r.into();
        self.catalog = builtin_model_catalog_for_providers(&self.catalog_providers()); self.catalog_live = false; self.model_cursor = 0;
    }

    pub fn open_provider_config(&mut self, prov: &str) {
        self.select_provider(prov);
        self.provider_view = ProviderSubView::Configure;
        self.action_cursor = 0;
    }

    pub fn move_selected_provider(&mut self, delta: isize) {
        let len = self.provider_priority.len();
        if len < 2 || self.provider_cursor >= len { return; }
        let target = (self.provider_cursor as isize + delta).clamp(0, (len - 1) as isize) as usize;
        if target == self.provider_cursor { return; }
        self.provider_priority.swap(self.provider_cursor, target);
        self.provider_cursor = target;
        let moved = self.provider_priority[target].clone();
        self.select_provider(&self.provider_priority[0].clone());
        let _ = self.persist_settings();
        self.push_toast(ToastItem::info(format!("{} moved to #{}", UserSettings::provider_label_for(&moved), target + 1)));
    }

    pub fn toggle_selected_provider_enabled(&mut self) {
        let p = self.provider.clone();
        if self.is_provider_enabled(&p) { self.disabled_providers.push(p.clone()); } else { self.disabled_providers.retain(|d| d != &p); }
        let _ = self.persist_settings();
        let state = if self.is_provider_enabled(&p) { "enabled" } else { "disabled" };
        self.push_toast(ToastItem::info(format!("{} {state}", UserSettings::provider_label_for(&p))));
    }

    pub fn unset_selected_credential(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let p = self.provider.clone();
        s.clear_credential_for(&p);
        if !s.has_credential_for(&p) { self.disabled_providers.push(p.clone()); self.disabled_providers.sort(); self.disabled_providers.dedup(); }
        let _ = self.finish_persist(s);
        self.push_toast(ToastItem::info(format!("Removed {} credential", UserSettings::provider_label_for(&p))));
    }

    pub fn filtered_models(&self) -> Vec<&ModelOption> {
        let q = self.model_search.trim().to_ascii_lowercase();
        if q.is_empty() { return self.catalog.iter().collect(); }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.catalog.iter().filter(|m| {
            let hay = format!("{} {} {} {}", m.name, m.id, m.provider, if m.free { "free" } else { "paid" }).to_ascii_lowercase();
            tokens.iter().all(|t| hay.contains(t))
        }).collect()
    }
    pub fn decider_row_offset(&self) -> usize { usize::from(self.role_idx == 3 && self.model_search.trim().is_empty()) }
    pub fn model_list_len(&self) -> usize { self.filtered_models().len() + self.decider_row_offset() }
    pub fn current_role_model(&self) -> &str { match self.role_idx { 0 => &self.companion_model, 1 => &self.specifier_model, 2 => &self.executor_model, 3 => &self.decider_model, _ => &self.research_model } }
    pub fn set_current_role_model(&mut self, id: String) { match self.role_idx { 0 => self.companion_model = id, 1 => self.specifier_model = id, 2 => self.executor_model = id, 3 => self.decider_model = id, _ => self.research_model = id } }
    pub fn toggle_decider_kind(&mut self) { self.decider_kind = if self.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision }; self.push_toast(ToastItem::info(format!("Decider: {}", if self.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" }))); }
    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) { if models.is_empty() { return; } self.catalog = models; self.catalog_live = true; let len = self.model_list_len(); self.model_cursor = if len == 0 { 0 } else { self.model_cursor.min(len - 1) }; }

    pub fn persist_settings(&mut self) -> Result<UserSettings> {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let typed = self.api_key_input.trim().to_string();
        if !typed.is_empty() {
            if self.step == WizardStep::Search {
                if self.search_cursor == 0 { s.tinyfish_api_key = Some(typed); s.tinyfish_enabled = true; self.tinyfish_enabled = true; }
                else if self.search_cursor == 1 { s.exa_api_key = Some(typed); s.exa_enabled = true; self.exa_enabled = true; }
            } else {
                let prov = self.provider.clone(); s.set_api_key_for(&prov, typed); s.set_provider_enabled(&prov, true); self.disabled_providers.retain(|d| d != &prov);
            }
            self.api_key_input.clear();
        }
        self.finish_persist(s)
    }

    pub fn clear_selected_search_key(&mut self) {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        let lbl = self.search_engine_label();
        if self.search_cursor == 0 { s.tinyfish_api_key = None; } else if self.search_cursor == 1 { s.exa_api_key = None; }
        let _ = self.finish_persist(s);
        self.push_toast(ToastItem::info(format!("Removed {lbl} API key")));
    }

    fn finish_persist(&mut self, mut s: UserSettings) -> Result<UserSettings> {
        s.provider = self.provider.clone(); s.provider_priority = self.provider_priority.clone(); s.disabled_providers = self.disabled_providers.clone();
        s.companion_model = self.companion_model.clone(); s.specifier_model = self.specifier_model.clone();
        s.executor_model = self.executor_model.clone(); s.decider_model = self.decider_model.clone();
        s.decider_kind = self.decider_kind; s.research_model = self.research_model.clone(); s.clone_tune.apply_preset(self.clone_preset);
        s.tinyfish_enabled = self.tinyfish_enabled; s.exa_enabled = self.exa_enabled; s.rustxng_enabled = self.rustxng_enabled;
        s.save_to(&self.config_path)?;
        self.opencode_key_mask = s.credential_for("opencode").map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        self.opencode_is_oauth = s.credential_for("opencode").is_some_and(|c| c.is_oauth());
        self.openrouter_key_mask = s.credential_for("openrouter").map(|c| c.summary()).unwrap_or_else(|| "Not signed in".into());
        self.tinyfish_key_mask = s.resolve_tinyfish_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        self.exa_key_mask = s.resolve_exa_api_key().map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "Not set".into());
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s);
        Ok(s)
    }

    pub fn begin_oauth_login(&mut self) { self.oauth_in_progress = true; self.oauth_cancel = Some(Arc::new(AtomicBool::new(false))); self.oauth_prompt = Some("Opening browser… approve sign-in to continue.".into()); }
    pub fn cancel_oauth_login(&mut self) { if let Some(c) = &self.oauth_cancel { c.store(true, Ordering::Relaxed); } self.oauth_prompt = Some("Cancelling sign-in…".into()); }
    pub fn apply_oauth_code(&mut self, url: &str, code: &str) { self.oauth_prompt = Some(format!("Open {url}  ·  Code: {code}")); }
    pub fn apply_oauth_done(&mut self, result: std::result::Result<OauthTokens, String>) -> Result<UserSettings> {
        self.oauth_in_progress = false; self.oauth_cancel = None; self.oauth_prompt = None;
        match result {
            Ok(tokens) => {
                let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
                s.auth.set_oauth("opencode", &tokens); s.clear_legacy_key_for("opencode");
                self.disabled_providers.retain(|d| d != "opencode");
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

pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    handle_wizard_key_mod(w, chat_history, code, Modifiers::NONE)
}

pub fn handle_wizard_key_mod(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode, mods: Modifiers) -> WizardAction {
    if w.bootstrapping { return if code == KeyCode::Escape { w.active = false; WizardAction::Close } else { WizardAction::None }; }
    if w.oauth_in_progress { if code == KeyCode::Escape { w.cancel_oauth_login(); } return WizardAction::None; }
    if w.is_editing_key() { return handle_key_edit(w, chat_history, code); }
    if w.step == WizardStep::Models { return handle_models_key(w, code); }

    if code == KeyCode::Escape {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; return WizardAction::None; }
        if w.step == WizardStep::Search && w.search_view == ProviderSubView::Configure { w.search_view = ProviderSubView::List; return WizardAction::None; }
        w.active = false; return WizardAction::Close;
    }
    if code == KeyCode::Left {
        if w.step == WizardStep::ProviderKey && w.provider_view == ProviderSubView::Configure { w.provider_view = ProviderSubView::List; }
        else if w.step == WizardStep::Search && w.search_view == ProviderSubView::Configure { w.search_view = ProviderSubView::List; }
        else { w.step = w.step.prev(); w.provider_view = ProviderSubView::List; w.search_view = ProviderSubView::List; }
        return WizardAction::None;
    }
    match w.step {
        WizardStep::ProviderKey => handle_provider_step(w, code, mods),
        WizardStep::Search => handle_search_step(w, code),
        WizardStep::CloneTune => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            match code {
                KeyCode::Up => w.clone_cursor = w.clone_cursor.saturating_sub(1),
                KeyCode::Down => w.clone_cursor = (w.clone_cursor + 1).min(presets.len() - 1),
                KeyCode::Char('1') => { w.clone_cursor = 0; w.clone_preset = presets[0]; let _ = w.persist_settings(); w.push_toast(ToastItem::success("Clone tier: feather")); }
                KeyCode::Char('2') => { w.clone_cursor = 1; w.clone_preset = presets[1]; let _ = w.persist_settings(); w.push_toast(ToastItem::success("Clone tier: balanced")); }
                KeyCode::Char('3') => { w.clone_cursor = 2; w.clone_preset = presets[2]; let _ = w.persist_settings(); w.push_toast(ToastItem::success("Clone tier: fast")); }
                KeyCode::Char('4') => { w.clone_cursor = 3; w.clone_preset = presets[3]; let _ = w.persist_settings(); w.push_toast(ToastItem::success("Clone tier: custom")); }
                KeyCode::Enter => {
                    let p = presets[w.clone_cursor.min(presets.len() - 1)];
                    w.clone_preset = p;
                    let _ = w.persist_settings();
                    w.push_toast(ToastItem::success(format!("Clone tier: {}", p.label())));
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

fn handle_provider_step(w: &mut SetupWizardState, code: KeyCode, mods: Modifiers) -> WizardAction {
    match w.provider_view {
        ProviderSubView::List => match code {
            KeyCode::Up if mods.contains(Modifiers::SHIFT) => { w.move_selected_provider(-1); WizardAction::FetchCatalog }
            KeyCode::Down if mods.contains(Modifiers::SHIFT) => { w.move_selected_provider(1); WizardAction::FetchCatalog }
            KeyCode::Up => { w.provider_cursor = w.provider_cursor.saturating_sub(1); WizardAction::None }
            KeyCode::Down => { w.provider_cursor = (w.provider_cursor + 1).min(w.provider_priority.len().saturating_sub(1)); WizardAction::None }
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::Models; WizardAction::FetchCatalog }
            KeyCode::Enter => {
                if let Some(p) = w.provider_at(w.provider_cursor).map(str::to_string) { w.open_provider_config(&p); WizardAction::FetchCatalog }
                else { WizardAction::None }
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
                    Some(ProviderAction::ToggleEnabled) => { w.toggle_selected_provider_enabled(); WizardAction::FetchCatalog }
                    Some(ProviderAction::SignOut) => { w.unset_selected_credential(); w.action_cursor = 0; WizardAction::None }
                    None => WizardAction::None,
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
            KeyCode::Down => w.search_cursor = (w.search_cursor + 1).min(2),
            KeyCode::Right => { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
            KeyCode::Enter => {
                if w.search_cursor == 2 {
                    w.rustxng_enabled = !w.rustxng_enabled;
                    let _ = w.persist_settings();
                    let msg = if w.rustxng_enabled { "RustXNG enabled (installs lazily on first use or in Runtime)" } else { "RustXNG disabled" };
                    w.push_toast(ToastItem::info(msg));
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
                        let on = if w.search_cursor == 0 { w.tinyfish_enabled = !w.tinyfish_enabled; w.tinyfish_enabled } else { w.exa_enabled = !w.exa_enabled; w.exa_enabled };
                        let _ = w.persist_settings();
                        w.push_toast(ToastItem::info(format!("{lbl} {}", if on { "enabled" } else { "disabled" })));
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

fn handle_key_edit(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    let is_search = w.step == WizardStep::Search;
    match code {
        KeyCode::Escape => {
            w.api_key_input.clear();
            if is_search { w.search_view = ProviderSubView::Configure; } else { w.provider_view = ProviderSubView::Configure; }
        }
        KeyCode::Backspace => { w.api_key_input.pop(); }
        KeyCode::Char(c) => { w.api_key_input.push(c); }
        KeyCode::Enter => {
            if w.api_key_input.trim().is_empty() {
                if is_search { w.search_view = ProviderSubView::Configure; } else { w.provider_view = ProviderSubView::Configure; }
                return WizardAction::None;
            }
            match w.persist_settings() {
                Ok(s) => {
                    if is_search {
                        let lbl = w.search_engine_label();
                        w.push_toast(ToastItem::success(format!("Saved {lbl} API key")));
                        w.search_view = ProviderSubView::List;
                    } else {
                        if let Some(cred) = s.credential_for(&w.provider) {
                            chat_history.push(format!("Saved {} credential ({}) 0600.", UserSettings::provider_label_for(&w.provider), cred.summary()));
                            w.push_toast(ToastItem::success(format!("Saved {} API key", UserSettings::provider_label_for(&w.provider))));
                        }
                        w.provider_view = ProviderSubView::List;
                    }
                }
                Err(e) => w.push_toast(ToastItem::error("Failed to save API key", e.to_string())),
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
        KeyCode::BackTab => { w.role_idx = (w.role_idx + 4) % 5; w.model_cursor = 0; }
        KeyCode::Left if w.model_search.is_empty() => { w.step = WizardStep::ProviderKey; w.provider_view = ProviderSubView::List; }
        KeyCode::Right if w.model_search.is_empty() => { let _ = w.persist_settings(); w.step = WizardStep::Search; w.search_view = ProviderSubView::List; }
        KeyCode::Tab => { w.role_idx = (w.role_idx + 1) % 5; w.model_cursor = 0; }
        KeyCode::Up => { w.model_cursor = w.model_cursor.saturating_sub(1); }
        KeyCode::Down => { let len = w.model_list_len(); if len > 0 { w.model_cursor = (w.model_cursor + 1).min(len - 1); } }
        KeyCode::Backspace => { w.model_search.pop(); w.model_cursor = 0; }
        KeyCode::Char(c) => { w.model_search.push(c); w.model_cursor = 0; }
        KeyCode::Enter => {
            let off = w.decider_row_offset();
            if off == 1 && w.model_cursor == 0 { w.toggle_decider_kind(); return WizardAction::None; }
            if let Some(sel) = w.filtered_models().get(w.model_cursor.saturating_sub(off)).cloned().cloned() {
                w.set_current_role_model(sel.id.clone());
                let _ = w.persist_settings();
                w.push_toast(ToastItem::success(format!("Assigned {} ({})", sel.name, UserSettings::provider_label_for(&sel.provider))));
                w.model_search.clear();
                w.model_cursor = 0;
                if w.role_idx < 4 { w.role_idx += 1; }
            }
        }
        _ => {}
    }
    WizardAction::None
}

enum WizardEv { Catalog(Vec<ModelOption>), Log(String), OAuthCode(String, String), OAuthDone(std::result::Result<OauthTokens, String>), Done(std::result::Result<SetupReadiness, String>) }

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
    app.root().bg(theme.base).justify(Justify::Center).align_items(Align::Center).add(&panel.root).add(&toasts.container);
    panel.sync(&state.borrow(), &theme);
    panel.focus_active(&state.borrow());

    let spawn_cat = |provs: Vec<String>, proxy: AppProxy| {
        std::thread::spawn(move || {
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() {
                let list = rt.block_on(fetch_catalogs_for_providers(&provs));
                if !list.is_empty() { let _ = proxy.send(WizardEv::Catalog(list)); }
            }
        });
    };
    spawn_cat(state.borrow().catalog_providers(), app.proxy());

    panel.key_input.on_change({ let st = Rc::clone(&state); move |_cx, v| { st.borrow_mut().api_key_input = v.to_string(); } });
    panel.model_search_input.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, v| { let mut w = st.borrow_mut(); w.model_search = v.to_string(); w.model_cursor = 0; pnl.sync(&w, &th); } });
    panel.role_tabs.on_change({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, i, _| { let mut w = st.borrow_mut(); w.role_idx = i.min(4); w.model_cursor = 0; pnl.sync(&w, &th); } });
    for (idx, tab) in panel.step_pills.iter().enumerate() {
        let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone());
        tab.on_mouse(move |_cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { let mut w = st.borrow_mut(); w.step = WizardStep::ALL[idx]; w.provider_view = ProviderSubView::List; w.search_view = ProviderSubView::List; pnl.sync(&w, &th); pnl.focus_active(&w); } });
    }
    panel.models_list.on_select({
        let (st, cl, pnl, th, tst) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone());
        move |_cx, idx, _| {
            let mut w = st.borrow_mut();
            w.model_cursor = idx;
            let _ = handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), KeyCode::Enter, Modifiers::NONE);
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
        }
    });
    for (idx, row) in panel.option_row_views().into_iter().enumerate() {
        let (st, cl, pnl, th, tst) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone());
        row.on_mouse(move |_cx, ev| if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
            let mut w = st.borrow_mut();
            match w.step {
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::List => w.provider_cursor = idx,
                WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => w.action_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::List => w.search_cursor = idx,
                WizardStep::Search if w.search_view == ProviderSubView::Configure => w.search_action_cursor = idx,
                WizardStep::CloneTune => w.clone_cursor = idx,
                _ => {}
            }
            let _ = handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), KeyCode::Enter, Modifiers::NONE);
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
            pnl.focus_active(&w);
        });
    }

    app.on_message({
        let (st, pnl, th, tst) = (Rc::clone(&state), Rc::clone(&panel), theme.clone(), toasts.clone());
        move |_cx, ev: &WizardEv| {
            let mut w = st.borrow_mut();
            match ev {
                WizardEv::Catalog(list) => w.apply_live_catalog(list.clone()),
                WizardEv::Log(line) => w.push_log(line.clone()),
                WizardEv::OAuthCode(url, code) => w.apply_oauth_code(url, code),
                WizardEv::OAuthDone(r) => { let _ = w.apply_oauth_done(r.clone()); }
                WizardEv::Done(Ok(r)) => { w.bootstrapping = false; w.readiness = r.clone(); w.step = WizardStep::Summary; w.push_toast(ToastItem::success("Runtime setup complete")); }
                WizardEv::Done(Err(e)) => { w.bootstrapping = false; w.push_log(format!("Error: {e}")); w.push_toast(ToastItem::error("Setup failed", e.clone())); }
            }
            for item in w.drain_toasts() { tst.show(item); }
            pnl.sync(&w, &th);
        }
    });
    app.set_interval(Duration::from_millis(100), { let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx| { let mut w = st.borrow_mut(); if w.bootstrapping || w.oauth_in_progress { w.spinner_tick = w.spinner_tick.wrapping_add(1); pnl.sync(&w, &th); } } });
    app.on_resize({ let (st, pnl, th) = (Rc::clone(&state), Rc::clone(&panel), theme.clone()); move |_cx, _, _| { pnl.sync(&st.borrow(), &th); } });
    let (cp, dd, proxy) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), app.proxy());
    app.on_key_capture({
        let (st, cl, pnl, th, tst, launch_flag) = (Rc::clone(&state), Rc::clone(&chat_log), Rc::clone(&panel), theme.clone(), toasts.clone(), Rc::clone(&launch_requested));
        move |cx, key| {
            if key.matches("ctrl+c") { cx.quit(); return; }
            let (in_key, in_models, empty_q) = { let w = st.borrow(); (w.is_editing_key(), w.is_filtering_models(), w.model_search.is_empty()) };
            if in_key && !matches!(key.code, KeyCode::Escape | KeyCode::Enter) { return; }
            if in_models && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down)
                && !(empty_q && matches!(key.code, KeyCode::Left | KeyCode::Right))
            { return; }
            let mut w = st.borrow_mut();
            match handle_wizard_key_mod(&mut w, &mut cl.borrow_mut(), key.code, key.modifiers) {
                WizardAction::Close => { cx.quit(); return; }
                WizardAction::Launch => { launch_flag.set(true); cx.quit(); return; }
                WizardAction::FetchCatalog => spawn_cat(w.catalog_providers(), proxy.clone()),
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
                    let (cp2, dd2, prx) = (cp.clone(), dd.clone(), proxy.clone());
                    let cur_s = UserSettings::load_from(&cp2).unwrap_or_default();
                    std::thread::spawn(move || { let res = bootstrap_resources(&cp2, &dd2, &cur_s, skip_downloads, &mut |m| { let _ = prx.send(WizardEv::Log(m.into())); }); let _ = prx.send(WizardEv::Done(res.map_err(|e| e.to_string()))); });
                }
                WizardAction::None => {}
            }
            for item in w.drain_toasts() { tst.show(item); }
            if !w.active { cx.quit(); return; }
            pnl.sync(&w, &th); pnl.focus_active(&w); cx.stop_propagation();
        }
    });
    app.run().map_err(|e| anyhow::anyhow!("OpenTUI setup error: {e}"))?;
    Ok(launch_requested.get())
}
