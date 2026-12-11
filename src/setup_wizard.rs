use crate::clone_trainer::CloneTunePreset;
use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, DeciderKind, UserSettings, mask_api_key};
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption { pub id: String, pub context_label: String, pub free: bool, pub tag: String }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardAction { None, StartBootstrap, Close }

#[derive(Debug, Clone)]
pub struct SetupWizardState {
    pub active: bool, pub step: WizardStep, pub api_key_input: String, pub status_msg: String,
    pub config_path: PathBuf, pub data_dir: PathBuf,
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
        Self {
            active, step: WizardStep::ProviderKey, api_key_input: String::new(), status_msg, config_path, data_dir,
            orchestrator_model: s.orchestrator_model.clone(), specifier_model: s.specifier_model.clone(),
            executor_model: s.executor_model.clone(), decider_model: s.decider_model.clone(), decider_kind: s.decider_kind, research_model: s.research_model.clone(),
            clone_model: s.clone_model.clone(), clone_url: s.clone_url.clone(), clone_preset: s.clone_tune.preset,
            role_idx: 0, model_search: String::new(), model_cursor: 0, catalog: builtin_model_catalog(), catalog_live: false,
            readiness, bootstrapping: false, bootstrap_log: Vec::new(), spinner_tick: 0,
        }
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
        let typed = self.api_key_input.trim().to_string();
        if !typed.is_empty() { s.openrouter_api_key = Some(typed); self.api_key_input.clear(); }
        s.orchestrator_model = self.orchestrator_model.clone(); s.specifier_model = self.specifier_model.clone();
        s.executor_model = self.executor_model.clone(); s.decider_model = self.decider_model.clone();
        s.decider_kind = self.decider_kind; s.research_model = self.research_model.clone(); s.clone_tune.apply_preset(self.clone_preset);
        s.save_to(&self.config_path)?;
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
            KeyCode::Backspace => { w.api_key_input.pop(); }
            KeyCode::Char(c) => w.api_key_input.push(c),
            KeyCode::Enter => match w.persist_settings() {
                Ok(s) => if let Some(k) = s.resolve_api_key() {
                    chat_history.push(format!("Saved OpenRouter key ({}) 0600.", mask_api_key(&k)));
                    w.status_msg = "API key saved. Choose or search models next.".into(); w.step = WizardStep::Models;
                } else { w.status_msg = "OpenRouter API key required (paste key + Enter, or Esc for offline).".into(); },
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

pub fn builtin_model_catalog() -> Vec<ModelOption> {
    vec![
        ModelOption { id: DEFAULT_DECIDER_MODEL.into(), context_label: "S1".into(), free: true, tag: "Default Decision API".into() },
        ModelOption { id: DEFAULT_ORCHESTRATOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Orch/Spec".into() },
        ModelOption { id: DEFAULT_EXECUTOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Executor".into() },
        ModelOption { id: "liquid/lfm-3-1.7b:free".into(), context_label: "262K".into(), free: true, tag: "Fast LLM Decider".into() },
        ModelOption { id: "nvidia/nemotron-3.5-lightning:free".into(), context_label: "1M".into(), free: true, tag: "Default Web Research".into() },
        ModelOption { id: "nvidia/nemotron-3.5-super-vl:free".into(), context_label: "1M".into(), free: true, tag: "Vision + Tools".into() },
        ModelOption { id: "google/gemma-4-31b-it:free".into(), context_label: "262K".into(), free: true, tag: "Multimodal".into() },
        ModelOption { id: "anthropic/claude-sonnet-4".into(), context_label: "200K".into(), free: false, tag: "Paid Frontier".into() },
        ModelOption { id: "openai/gpt-4.1".into(), context_label: "1M".into(), free: false, tag: "Paid Frontier".into() },
        ModelOption { id: "qwen/qwen3-coder".into(), context_label: "262K".into(), free: false, tag: "Paid Coding".into() },
    ]
}

pub async fn fetch_openrouter_catalog() -> Result<Vec<ModelOption>> {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(6)).build()?;
    let val: serde_json::Value = client.get("https://openrouter.ai/api/v1/models").send().await?.json().await?;
    let mut out = vec![ModelOption { id: DEFAULT_DECIDER_MODEL.into(), context_label: "S1".into(), free: true, tag: "Decision API".into() }];
    if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
        for m in arr {
            let Some(id) = m.get("id").and_then(|v| v.as_str()) else { continue; };
            let ctx = m.get("context_length").and_then(|v| v.as_u64()).unwrap_or(0);
            let context_label = if ctx >= 1_000_000 { format!("{}M", ctx / 1_000_000) } else if ctx >= 1000 { format!("{}K", ctx / 1000) } else { "-".into() };
            let free = id.ends_with(":free") || m.pointer("/pricing/prompt").and_then(|v| v.as_str()).is_some_and(|p| p == "0");
            let tag = m.get("name").and_then(|v| v.as_str()).unwrap_or("").chars().take(26).collect();
            out.push(ModelOption { id: id.into(), context_label, free, tag });
        }
    }
    out.sort_by(|a, b| b.free.cmp(&a.free).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}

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
    let tx_cat = tx.clone();
    std::thread::spawn(move || {
        if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build()
            && let Ok(list) = rt.block_on(fetch_openrouter_catalog()) { let _ = tx_cat.send(Ev::Catalog(list)); }
    });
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
        if event::poll(Duration::from_millis(80))? && let Event::Key(k) = event::read()? && k.kind == KeyEventKind::Press
            && let WizardAction::StartBootstrap = handle_wizard_key(&mut state, &mut chat_log, k.code)
        {
            let (cp, dd, tx_b) = (cfg_path.to_path_buf(), data_dir.to_path_buf(), tx.clone());
            let cur_s = UserSettings::load_from(&cp).unwrap_or_default();
            std::thread::spawn(move || {
                let res = bootstrap_resources(&cp, &dd, &cur_s, skip_downloads, &mut |m| { let _ = tx_b.send(Ev::Log(m.into())); });
                let _ = tx_b.send(Ev::Done(res.map_err(|e| e.to_string())));
            });
        }
    }
    Ok(())
}
