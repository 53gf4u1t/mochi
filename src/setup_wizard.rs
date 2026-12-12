use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, UserSettings, mask_api_key};
pub use crate::models_cache::{ModelOption, builtin_model_catalog_for, fetch_provider_catalog};
use crate::setup::{SetupReadiness, bootstrap_resources, check_readiness};
use crate::setup_wizard_ui::render_standalone_wizard;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use std::io::{self, Stdout};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep { ProviderKey = 0, Models = 1, CloneTune = 2, Install = 3, Summary = 4 }

impl WizardStep {
    pub const ALL: [WizardStep; 5] = [Self::ProviderKey, Self::Models, Self::CloneTune, Self::Install, Self::Summary];
    pub fn index(self) -> usize { self as usize }
    pub fn title(self) -> &'static str {
        match self { Self::ProviderKey => "Provider & API Key", Self::Models => "Model Selection", Self::CloneTune => "Local Clone & Tune", Self::Install => "Install & Verify", Self::Summary => "Ready to Launch" }
    }
    pub fn next(self) -> Self { Self::ALL[(self.index() + 1).min(Self::ALL.len() - 1)] }
    pub fn prev(self) -> Self { Self::ALL[self.index().saturating_sub(1)] }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close, FetchCatalog }

#[derive(Debug, Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub provider: String, pub provider_priority: Vec<String>, pub disabled_providers: Vec<String>,
    pub opencode_key_mask: String, pub openrouter_key_mask: String,
    pub api_key_input: String, pub status_msg: String, pub config_path: PathBuf, pub data_dir: PathBuf,
    pub orchestrator_model: String, pub specifier_model: String, pub executor_model: String,
    pub decider_model: String, pub decider_kind: DeciderKind, pub research_model: String,
    pub clone_model: String, pub clone_url: String, pub clone_preset: CloneTunePreset,
    pub role_idx: usize, pub model_search: String, pub model_cursor: usize,
    pub catalog: Vec<ModelOption>, pub catalog_live: bool,
    pub readiness: SetupReadiness, pub bootstrapping: bool, pub bootstrap_log: Vec<String>, pub spinner_tick: usize,
}

impl SetupWizardState {
    pub fn from_settings(s: &UserSettings, config_path: PathBuf, data_dir: PathBuf, active: bool) -> Self {
        let readiness = check_readiness(&config_path, &data_dir, s);
        let status_msg = if readiness.is_complete() { "All mandatory components ready.".into() } else { format!("Missing: {}", readiness.missing_items().join(", ")) };
        let mask_for = |p: &str| s.resolve_api_key_for(p).map(|k| mask_api_key(&k)).unwrap_or_else(|| "unset".into());
        Self {
            active, step: WizardStep::ProviderKey, provider: s.provider.clone(), provider_priority: s.normalized_priority(), disabled_providers: s.disabled_providers.clone(),
            opencode_key_mask: mask_for("opencode"), openrouter_key_mask: mask_for("openrouter"),
            api_key_input: String::new(), status_msg, config_path, data_dir,
            orchestrator_model: s.orchestrator_model.clone(), specifier_model: s.specifier_model.clone(),
            executor_model: s.executor_model.clone(), decider_model: s.decider_model.clone(), decider_kind: s.decider_kind, research_model: s.research_model.clone(),
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            role_idx: 0, model_search: String::new(), model_cursor: 0, catalog: builtin_model_catalog_for(&s.provider), catalog_live: false,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0,
        }
    }

    pub fn key_mask_for(&self, p: &str) -> &str { if p == "opencode" { &self.opencode_key_mask } else { &self.openrouter_key_mask } }

    pub fn is_provider_enabled(&self, p: &str) -> bool { !self.disabled_providers.iter().any(|d| d == p) }

    pub fn toggle_provider(&mut self) {
        self.provider = if self.provider == "opencode" { "openrouter".into() } else { "opencode".into() };
        let (o, s, e, d, r) = UserSettings::default_models_for(&self.provider);
        self.orchestrator_model = o.into(); self.specifier_model = s.into(); self.executor_model = e.into(); self.decider_model = d.into(); self.research_model = r.into();
        self.catalog = builtin_model_catalog_for(&self.provider); self.catalog_live = false; self.model_cursor = 0;
        self.status_msg = format!("Selected {} (Tab/←/→ switch · ↑ set #1 priority · ↓ toggle ON/OFF).", UserSettings::provider_label_for(&self.provider));
    }

    pub fn promote_selected_provider(&mut self) {
        self.provider_priority.retain(|p| p != &self.provider);
        self.provider_priority.insert(0, self.provider.clone());
        let _ = self.persist_settings();
        self.status_msg = format!("{} promoted to priority #1 ({}).", UserSettings::provider_label_for(&self.provider), self.provider_priority.join(" -> "));
    }

    pub fn toggle_selected_provider_enabled(&mut self) {
        let p = self.provider.clone();
        if self.is_provider_enabled(&p) { self.disabled_providers.push(p.clone()); } else { self.disabled_providers.retain(|d| d != &p); }
        let _ = self.persist_settings();
        self.status_msg = format!("{} {}.", UserSettings::provider_label_for(&p), if self.is_provider_enabled(&p) { "enabled" } else { "disabled" });
    }

    pub fn filtered_models(&self) -> Vec<&ModelOption> {
        let q = self.model_search.trim().to_ascii_lowercase();
        if q.is_empty() { return self.catalog.iter().collect(); }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.catalog.iter().filter(|m| {
            let hay = format!("{} {} {}", m.id, m.tag, if m.free { "free" } else { "paid" }).to_ascii_lowercase();
            tokens.iter().all(|t| hay.contains(t))
        }).collect()
    }

    pub fn current_role_model(&self) -> &str {
        match self.role_idx { 0 => &self.orchestrator_model, 1 => &self.specifier_model, 2 => &self.executor_model, 3 => &self.decider_model, _ => &self.research_model }
    }

    fn set_current_role_model(&mut self, id: String) {
        match self.role_idx { 0 => self.orchestrator_model = id, 1 => self.specifier_model = id, 2 => self.executor_model = id, 3 => self.decider_model = id, _ => self.research_model = id }
    }

    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) {
        if models.is_empty() { return; }
        self.catalog = models; self.catalog_live = true;
        let len = self.filtered_models().len();
        self.model_cursor = if len == 0 { 0 } else { self.model_cursor.min(len - 1) };
    }

    pub fn persist_settings(&mut self) -> Result<UserSettings> {
        let mut s = UserSettings::load_from(&self.config_path).unwrap_or_default();
        s.provider = self.provider.clone(); s.provider_priority = self.provider_priority.clone(); s.disabled_providers = self.disabled_providers.clone();
        let typed = self.api_key_input.trim().to_string();
        if !typed.is_empty() { s.set_api_key_for(&self.provider, typed); self.api_key_input.clear(); }
        s.orchestrator_model = self.orchestrator_model.clone(); s.specifier_model = self.specifier_model.clone();
        s.executor_model = self.executor_model.clone(); s.decider_model = self.decider_model.clone();
        s.decider_kind = self.decider_kind; s.research_model = self.research_model.clone(); s.clone_tune.apply_preset(self.clone_preset);
        s.save_to(&self.config_path)?;
        self.opencode_key_mask = s.resolve_api_key_for("opencode").map(|k| mask_api_key(&k)).unwrap_or_else(|| "unset".into());
        self.openrouter_key_mask = s.resolve_api_key_for("openrouter").map(|k| mask_api_key(&k)).unwrap_or_else(|| "unset".into());
        self.readiness = check_readiness(&self.config_path, &self.data_dir, &s);
        Ok(s)
    }

    pub fn push_log(&mut self, line: String) {
        self.status_msg = line.clone(); self.bootstrap_log.push(line);
        if self.bootstrap_log.len() > 8 { self.bootstrap_log.remove(0); }
    }
}

pub fn handle_wizard_key(w: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> WizardAction {
    if w.bootstrapping { return if code == KeyCode::Esc { w.active = false; WizardAction::Close } else { WizardAction::None }; }
    if code == KeyCode::Esc { w.active = false; return WizardAction::Close; }
    if code == KeyCode::BackTab { w.step = w.step.prev(); return WizardAction::None; }
    match w.step {
        WizardStep::ProviderKey => match code {
            KeyCode::Tab | KeyCode::Left | KeyCode::Right if w.api_key_input.is_empty() => { w.toggle_provider(); return WizardAction::FetchCatalog; }
            KeyCode::Up if w.api_key_input.is_empty() => { w.promote_selected_provider(); }
            KeyCode::Down if w.api_key_input.is_empty() => { w.toggle_selected_provider_enabled(); }
            KeyCode::Backspace => { w.api_key_input.pop(); }
            KeyCode::Char(c) => w.api_key_input.push(c),
            KeyCode::Enter => match w.persist_settings() {
                Ok(s) => if let Some(k) = s.resolve_api_key() {
                    chat_history.push(format!("Saved {} config ({}) 0600.", UserSettings::provider_label_for(&w.provider), mask_api_key(&k)));
                    w.status_msg = "Provider config saved. Choose or search models next.".into(); w.step = WizardStep::Models;
                } else { w.status_msg = format!("{} API key required (paste key + Enter, or Esc for offline).", UserSettings::provider_label_for(&w.provider)); },
                Err(e) => w.status_msg = format!("Save failed: {e}"),
            },
            _ => {}
        },
        WizardStep::Models => match code {
            KeyCode::Tab => { w.role_idx = (w.role_idx + 1) % 5; w.model_cursor = 0; }
            KeyCode::Right if w.role_idx == 3 && w.model_search.is_empty() => {
                w.decider_kind = if w.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision };
                w.status_msg = format!("Decider mode: {:?}", w.decider_kind);
            }
            KeyCode::Up => { w.model_cursor = w.model_cursor.saturating_sub(1); }
            KeyCode::Down => { let len = w.filtered_models().len(); if len > 0 { w.model_cursor = (w.model_cursor + 1).min(len - 1); } }
            KeyCode::Backspace => { w.model_search.pop(); w.model_cursor = 0; }
            KeyCode::Char(c) => { w.model_search.push(c); w.model_cursor = 0; }
            KeyCode::Enter => {
                if let Some(sel) = w.filtered_models().get(w.model_cursor).map(|m| m.id.clone()) {
                    w.set_current_role_model(sel.clone()); w.status_msg = format!("Assigned {sel}");
                }
                if w.role_idx < 4 && !w.model_search.is_empty() { w.role_idx += 1; w.model_search.clear(); w.model_cursor = 0; }
                else { let _ = w.persist_settings(); w.step = WizardStep::CloneTune; }
            }
            _ => {}
        },
        WizardStep::CloneTune => {
            let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
            let idx = presets.iter().position(|p| *p == w.clone_preset).unwrap_or(0);
            match code {
                KeyCode::Up => w.clone_preset = presets[idx.saturating_sub(1)],
                KeyCode::Down => w.clone_preset = presets[(idx + 1).min(presets.len() - 1)],
                KeyCode::Char('1') => w.clone_preset = CloneTunePreset::Feather,
                KeyCode::Char('2') => w.clone_preset = CloneTunePreset::Balanced,
                KeyCode::Char('3') => w.clone_preset = CloneTunePreset::Fast,
                KeyCode::Char('4') => w.clone_preset = CloneTunePreset::Custom,
                KeyCode::Enter => { let _ = w.persist_settings(); w.step = WizardStep::Install; }
                _ => {}
            }
        }
        WizardStep::Install => match code {
            KeyCode::Enter if w.readiness.is_complete() => w.step = WizardStep::Summary,
            KeyCode::Enter => { w.bootstrapping = true; w.push_log("Starting local runtime & RAG model bootstrap...".into()); return WizardAction::StartBootstrap; }
            KeyCode::Char('s') | KeyCode::Char('S') => w.step = WizardStep::Summary,
            _ => {}
        },
        WizardStep::Summary if code == KeyCode::Enter => { w.active = false; return WizardAction::Close; }
        WizardStep::Summary => {}
    }
    WizardAction::None
}

pub fn builtin_model_catalog() -> Vec<ModelOption> { builtin_model_catalog_for("openrouter") }
pub async fn fetch_openrouter_catalog() -> Result<Vec<ModelOption>> { fetch_provider_catalog("openrouter").await }

/// Runs the standalone full-screen interactive stepper setup wizard (`mochi setup`).
pub fn run_interactive_setup_wizard(cfg_path: &Path, data_dir: &Path, skip_downloads: bool) -> Result<()> {
    let settings = UserSettings::load_from(cfg_path).unwrap_or_default();
    let mut state = SetupWizardState::from_settings(&settings, cfg_path.to_path_buf(), data_dir.to_path_buf(), true);
    let mut chat_log = Vec::new();
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    struct Guard(Terminal<CrosstermBackend<Stdout>>);
    impl Drop for Guard { fn drop(&mut self) { let _ = disable_raw_mode(); let _ = execute!(self.0.backend_mut(), LeaveAlternateScreen); let _ = self.0.show_cursor(); } }
    let mut g = Guard(Terminal::new(CrosstermBackend::new(stdout))?);

    enum Ev { Catalog(Vec<ModelOption>), Log(String), Done(Result<SetupReadiness, String>) }
    let (tx, mut rx) = mpsc::unbounded_channel::<Ev>();
    let spawn_cat = |prov: String, tx_c: mpsc::UnboundedSender<Ev>| {
        std::thread::spawn(move || { if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() && let Ok(list) = rt.block_on(fetch_provider_catalog(&prov)) { let _ = tx_c.send(Ev::Catalog(list)); } });
    };
    spawn_cat(state.provider.clone(), tx.clone());
    while state.active {
        state.spinner_tick = state.spinner_tick.wrapping_add(1);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                Ev::Catalog(list) => state.apply_live_catalog(list),
                Ev::Log(line) => state.push_log(line),
                Ev::Done(Ok(r)) => { state.bootstrapping = false; state.readiness = r; state.step = WizardStep::Summary; state.push_log("Setup verification complete.".into()); }
                Ev::Done(Err(e)) => { state.bootstrapping = false; state.push_log(format!("Error: {e}")); }
            }
        }
        g.0.draw(|f| render_standalone_wizard(f, &state))?;
        if event::poll(Duration::from_millis(80))? && let Event::Key(k) = event::read()? && k.kind == KeyEventKind::Press {
            match handle_wizard_key(&mut state, &mut chat_log, k.code) {
                WizardAction::FetchCatalog => spawn_cat(state.provider.clone(), tx.clone()),
                WizardAction::StartBootstrap => {
                    let (cp, dd, tx_b) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), tx.clone());
                    let cur_s = UserSettings::load_from(&cp).unwrap_or_default();
                    std::thread::spawn(move || {
                        let res = bootstrap_resources(&cp, &dd, &cur_s, skip_downloads, &mut |m| { let _ = tx_b.send(Ev::Log(m.into())); });
                        let _ = tx_b.send(Ev::Done(res.map_err(|e| e.to_string())));
                    });
                }
                _ => {}
            }
        }
    }
    Ok(())
}
