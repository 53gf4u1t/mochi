//! Single-source-of-truth Model & Profile Picker shared across Setup Wizard, Settings, and Error Recovery.
//!
//! Displays models across ALL authenticated providers with unambiguous provider badges (e.g.
//! `Muse Ember 1.1` on `OpenCode` vs `OpenRouter`) and supports instant Profile switching.

use crate::config::{
    DeciderKind, ModelProfile, ModelRole, UserSettings, bare_model_id, format_model_ref,
    parse_model_ref,
};
use crate::models_cache::{ModelOption, builtin_model_catalog_for_providers};
use crate::theme::Theme;
use opentui::input::KeyCode;
use opentui::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPickerAction {
    None,
    Assigned { role: ModelRole, model_ref: String, label: String },
    ToggledDecider(DeciderKind),
    StepPrev,
    StepNext,
    Close,
}

#[derive(Debug, Clone)]
pub struct ModelPickerState {
    pub role: ModelRole,
    /// When `Some(r)`, locks the picker to a single role (used by Error Recovery to change just that role).
    pub locked_role: Option<ModelRole>,
    pub models: [String; 5],
    pub decider_kind: DeciderKind,
    pub fallback_provider: String,
    pub active_profile: Option<String>,
    pub profiles: Vec<(String, ModelProfile)>,
    pub search: String,
    pub cursor: usize,
    pub catalog: Vec<ModelOption>,
    pub catalog_live: bool,
    pub providers: Vec<String>,
}

impl ModelPickerState {
    pub fn from_settings(s: &UserSettings, locked_role: Option<ModelRole>) -> Self {
        let mut providers = s.authenticated_providers();
        if providers.is_empty() {
            providers = UserSettings::ALL_PROVIDERS.iter().map(|p| (*p).to_string()).collect();
        }
        let catalog = builtin_model_catalog_for_providers(&providers);
        let role = locked_role.unwrap_or(ModelRole::Companion);
        Self {
            role,
            locked_role,
            models: [
                s.companion_model.clone(),
                s.specifier_model.clone(),
                s.executor_model.clone(),
                s.decider_model.clone(),
                s.research_model.clone(),
            ],
            decider_kind: s.decider_kind,
            fallback_provider: s.active_provider().to_string(),
            active_profile: s.active_profile.clone(),
            profiles: s.available_profiles(),
            search: String::new(),
            cursor: 0,
            catalog,
            catalog_live: false,
            providers,
        }
    }

    pub fn sync_from_settings(&mut self, s: &UserSettings) {
        self.models = [
            s.companion_model.clone(),
            s.specifier_model.clone(),
            s.executor_model.clone(),
            s.decider_model.clone(),
            s.research_model.clone(),
        ];
        self.decider_kind = s.decider_kind;
        self.fallback_provider = s.active_provider().to_string();
        self.active_profile = s.active_profile.clone();
        self.profiles = s.available_profiles();
        let mut providers = s.authenticated_providers();
        if providers.is_empty() {
            providers = UserSettings::ALL_PROVIDERS.iter().map(|p| (*p).to_string()).collect();
        }
        if providers != self.providers {
            self.providers = providers;
            self.catalog = builtin_model_catalog_for_providers(&self.providers);
            self.catalog_live = false;
            self.cursor = 0;
        }
    }

    pub fn apply_to_settings(&self, s: &mut UserSettings) {
        s.companion_model = self.models[0].clone();
        s.specifier_model = self.models[1].clone();
        s.executor_model = self.models[2].clone();
        s.decider_model = self.models[3].clone();
        s.decider_kind = self.decider_kind;
        s.research_model = self.models[4].clone();
        s.sync_active_profile_from_current();
    }

    pub fn load_profile(&mut self, prof: &ModelProfile) {
        self.models = [
            prof.companion_model.clone(),
            prof.specifier_model.clone(),
            prof.executor_model.clone(),
            prof.decider_model.clone(),
            prof.research_model.clone(),
        ];
        self.decider_kind = prof.decider_kind;
        self.search.clear();
        self.cursor = 0;
    }

    pub fn to_profile(&self) -> ModelProfile {
        ModelProfile {
            companion_model: self.models[0].clone(),
            specifier_model: self.models[1].clone(),
            executor_model: self.models[2].clone(),
            decider_model: self.models[3].clone(),
            decider_kind: self.decider_kind,
            research_model: self.models[4].clone(),
        }
    }

    pub fn apply_live_catalog(&mut self, models: Vec<ModelOption>) {
        if models.is_empty() { return; }
        self.catalog = models;
        self.catalog_live = true;
        let len = self.list_len();
        self.cursor = if len == 0 { 0 } else { self.cursor.min(len - 1) };
    }

    pub fn current_role_model(&self) -> &str {
        &self.models[self.role.index()]
    }

    pub fn set_role_model(&mut self, role: ModelRole, model_ref: String) {
        self.models[role.index()] = model_ref;
    }

    pub fn display_name_for_model(&self, raw: &str) -> String {
        let (prov, bare) = parse_model_ref(raw, &self.fallback_provider);
        if let Some(m) = self.catalog.iter().find(|m| m.provider == prov && m.id == bare)
            .or_else(|| self.catalog.iter().find(|m| m.id == bare))
        {
            format!("{} ({})", m.name, UserSettings::provider_label_for(&m.provider))
        } else {
            format!("{} ({})", bare, UserSettings::provider_label_for(prov))
        }
    }

    pub fn filtered_models(&self) -> Vec<&ModelOption> {
        let q = self.search.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.catalog.iter().collect();
        }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.catalog.iter().filter(|m| {
            let prov_lbl = UserSettings::provider_label_for(&m.provider);
            let hay = format!("{} {} {} {} {}", m.name, m.id, m.provider, prov_lbl, if m.free { "free" } else { "paid" })
                .to_ascii_lowercase();
            tokens.iter().all(|t| hay.contains(t))
        }).collect()
    }

    pub fn decider_row_offset(&self) -> usize {
        usize::from(self.role == ModelRole::Decider && self.search.trim().is_empty())
    }

    pub fn list_len(&self) -> usize {
        self.filtered_models().len() + self.decider_row_offset()
    }

    pub fn handle_key(&mut self, code: KeyCode, allow_step_arrows: bool) -> ModelPickerAction {
        match code {
            KeyCode::Escape => {
                if !self.search.is_empty() {
                    self.search.clear();
                    self.cursor = 0;
                    ModelPickerAction::None
                } else {
                    ModelPickerAction::Close
                }
            }
            KeyCode::Tab if self.locked_role.is_none() => {
                self.role = ModelRole::from_index((self.role.index() + 1) % 5);
                self.cursor = 0;
                ModelPickerAction::None
            }
            KeyCode::BackTab if self.locked_role.is_none() => {
                self.role = ModelRole::from_index((self.role.index() + 4) % 5);
                self.cursor = 0;
                ModelPickerAction::None
            }
            KeyCode::Left if allow_step_arrows && self.search.is_empty() => ModelPickerAction::StepPrev,
            KeyCode::Right if allow_step_arrows && self.search.is_empty() => ModelPickerAction::StepNext,
            KeyCode::Up => {
                self.cursor = self.cursor.saturating_sub(1);
                ModelPickerAction::None
            }
            KeyCode::Down => {
                let len = self.list_len();
                if len > 0 { self.cursor = (self.cursor + 1).min(len - 1); }
                ModelPickerAction::None
            }
            KeyCode::Backspace => {
                self.search.pop();
                self.cursor = 0;
                ModelPickerAction::None
            }
            KeyCode::Char(c) => {
                self.search.push(c);
                self.cursor = 0;
                ModelPickerAction::None
            }
            KeyCode::Enter => self.confirm_selection(),
            _ => ModelPickerAction::None,
        }
    }

    pub fn confirm_selection(&mut self) -> ModelPickerAction {
        let off = self.decider_row_offset();
        if off == 1 && self.cursor == 0 {
            self.decider_kind = if self.decider_kind == DeciderKind::Decision { DeciderKind::Llm } else { DeciderKind::Decision };
            return ModelPickerAction::ToggledDecider(self.decider_kind);
        }
        let Some(sel) = self.filtered_models().get(self.cursor.saturating_sub(off)).cloned().cloned() else {
            return ModelPickerAction::None;
        };
        let role = self.role;
        let model_ref = format_model_ref(&sel.provider, &sel.id);
        let label = format!("{} ({})", sel.name, UserSettings::provider_label_for(&sel.provider));
        self.set_role_model(role, model_ref.clone());
        self.search.clear();
        self.cursor = 0;
        if self.locked_role.is_none() && self.role.index() < 4 {
            self.role = ModelRole::from_index(self.role.index() + 1);
        }
        ModelPickerAction::Assigned { role, model_ref, label }
    }
}

/// Reusable OpenTUI Model Picker widget (Rounded Pill Role Tabs + Rounded Search `Input` + Provider-badged `Select`).
/// Mounted inside Setup Wizard, Settings, and the Error Recovery Model-Change modal.
pub struct ModelPickerWidget {
    pub root: View,
    role_tabs_row: View,
    pub role_tabs: [Text; 5],
    pub search_box: View,
    pub search_input: Input,
    pub list: Select,
}

const ROLE_LABELS: [&str; 5] = ["Companion", "Specifier", "Executor", "Decider", "Research"];

impl ModelPickerWidget {
    pub fn new(app: &App, t: &Theme) -> Self {
        let role_tabs = std::array::from_fn(|i| {
            Text::new(app, ROLE_LABELS[i]).fg(t.overlay1).shrink(0.0)
        });
        let mut role_tabs_row = View::new(app)
            .row()
            .gap(0)
            .align_items(Align::Center)
            .shrink(0.0);
        for tab in &role_tabs {
            role_tabs_row = role_tabs_row.child(tab);
        }
        let search_input = Input::new(app)
            .placeholder("Filter models or providers (e.g. free, opencode, openrouter, claude)…")
            .bind("ctrl+v", EditorAction::Paste);
        let search_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface1)
            .bg(t.surface0)
            .padding_x(2)
            .height(1)
            .child(&search_input);
        let list = Select::new(app)
            .show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.base).selected_colors(t.text, t.surface0).height(9);
        let root = View::new(app).gap(1).child(&role_tabs_row).child(&search_box).child(&list);
        Self { root, role_tabs_row, role_tabs, search_box, search_input, list }
    }

    pub fn on_role_click(&self, f: impl Fn(usize) + Clone + 'static) {
        for (i, tab) in self.role_tabs.iter().enumerate() {
            let cb = f.clone();
            tab.on_mouse(move |_cx, ev| {
                if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                    cb(i);
                }
            });
        }
    }

    pub fn sync(&self, st: &ModelPickerState, t: &Theme, inner_w: usize, list_h: u32) {
        let show_tabs = st.locked_role.is_none();
        self.role_tabs_row.visible(show_tabs).gap(0);
        if show_tabs {
            let active_idx = st.role.index();
            let total = ROLE_LABELS.len();
            for (i, label) in ROLE_LABELS.iter().enumerate() {
                self.role_tabs[i].set_text(t.segmented_tab_spans(
                    label,
                    i,
                    total,
                    i == active_idx,
                    t.crust,
                    t.accent,
                    t.subtext1,
                    t.surface0,
                    t.base,
                ));
            }
        }
        self.search_box
            .bg(t.surface0)
            .border_color(if st.search.is_empty() { t.surface1 } else { t.accent });
        self.list.colors(t.subtext1, t.base).selected_colors(t.text, t.surface0);
        if self.search_input.value() != st.search {
            self.search_input.set_value(&st.search);
        }

        let (cur_prov, cur_bare) = parse_model_ref(st.current_role_model(), &st.fallback_provider);
        let name_col = inner_w.saturating_sub(26).clamp(16, 46);
        let mut opts = Vec::new();
        if st.decider_row_offset() == 1 {
            let d_mode = if st.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
            opts.push(SelectOption::new(format!("  ⇄ Decider Mode: {d_mode}  (Enter to toggle)"), ""));
        }
        for m in st.filtered_models() {
            let is_assigned = m.provider == cur_prov && m.id == cur_bare;
            let mark = if is_assigned { "● " } else { "  " };
            let name = truncate_chars(&m.name, name_col);
            let prov = UserSettings::provider_label_for(&m.provider);
            let tier = if m.free { "free" } else { "paid" };
            let label = format!("{mark}{name:<width$}  {prov:<10}  {:<4}  {tier}", m.context_label, width = name_col);
            opts.push(SelectOption::new(label, ""));
        }
        if opts.is_empty() {
            opts.push(SelectOption::new("  No models match — type to clear filter", ""));
        }
        let sel = st.cursor.min(opts.len().saturating_sub(1));
        self.list.height(list_h.clamp(4, 16)).options(opts).select(sel);
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max.saturating_sub(1)).collect();
    if chars.next().is_some() { format!("{head}…") } else { s.to_string() }
}

/// Formats a compact human-readable model label for status bars & error titles (e.g. `OpenCode · muse-ember-1.1-free`).
pub fn format_role_model_badge(raw: &str, fallback_provider: &str) -> String {
    let (prov, bare) = parse_model_ref(raw, fallback_provider);
    format!("{} · {}", UserSettings::provider_label_for(prov), bare_model_id(bare))
}
