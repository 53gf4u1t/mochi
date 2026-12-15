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
use opentui::widget::MacOsScroll;
use std::cell::RefCell;
use std::rc::Rc;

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
    pub models: [String; 6],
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
                s.effective_enhancer_model().to_string(),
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
            s.effective_enhancer_model().to_string(),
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
        s.enhancer_model = self.models[5].clone();
        s.sync_active_profile_from_current();
    }

    pub fn load_profile(&mut self, prof: &ModelProfile) {
        self.models = [
            prof.companion_model.clone(),
            prof.specifier_model.clone(),
            prof.executor_model.clone(),
            prof.decider_model.clone(),
            prof.research_model.clone(),
            prof.effective_enhancer_model().to_string(),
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
            enhancer_model: self.models[5].clone(),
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
        let q = self.search.trim();
        if q.is_empty() {
            return self.catalog.iter().collect();
        }
        let mut scored: Vec<(f32, usize, &ModelOption)> = self
            .catalog
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| {
                let prov_lbl = UserSettings::provider_label_for(&m.provider);
                let tier = if m.free { "free" } else { "paid" };
                let score = crate::fuzzy::score_fields_all(
                    q,
                    &[
                        (&m.name, 4.0),
                        (&m.id, 3.0),
                        (prov_lbl, 2.0),
                        (&m.provider, 1.5),
                        (tier, 1.0),
                    ],
                )?;
                Some((score, idx, m))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, _, m)| m).collect()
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
                self.role = ModelRole::from_index((self.role.index() + 1) % ModelRole::ALL.len());
                self.cursor = 0;
                ModelPickerAction::None
            }
            KeyCode::BackTab if self.locked_role.is_none() => {
                let n = ModelRole::ALL.len();
                self.role = ModelRole::from_index((self.role.index() + n - 1) % n);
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
        if self.locked_role.is_none() && self.role.index() + 1 < ModelRole::ALL.len() {
            self.role = ModelRole::from_index(self.role.index() + 1);
        }
        ModelPickerAction::Assigned { role, model_ref, label }
    }
}

struct ModelRowWidget {
    row: View,
    left: Text,
    right: Text,
}

type ModelClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

/// Reusable OpenTUI Model Picker widget (Segmented Pill Role Tabs + Padded Search `Input` + Colorful Pill Model List).
/// Mounted inside Setup Wizard, Settings, and the Error Recovery Model-Change modal.
pub struct ModelPickerWidget {
    app: App,
    pub root: View,
    role_tabs_row: View,
    pub role_tabs: [Text; 6],
    pub search_box: View,
    pub search_input: Input,
    list_scroll: ScrollBox,
    rows: RefCell<Vec<ModelRowWidget>>,
    empty_hint: Text,
    on_click: ModelClickCb,
}

const ROLE_LABELS: [&str; 6] = ["Companion", "Specifier", "Executor", "Decider", "Research", "Enhancer"];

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
            .placeholder("Filter models or providers (e.g. free, opencode, openrouter, freellmapi, claude)…")
            .bind("ctrl+v", EditorAction::Paste);
        let search_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.surface0)
            .padding_x(3)
            .padding_y(1)
            .shrink(0.0)
            .child(&search_input);
        let list_scroll = ScrollBox::new(app)
            .scroll_acceleration(MacOsScroll::default())
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .content_gap(0)
            .height(9);
        let empty_hint = Text::new(app, "  No models match — type or press Esc to clear filter")
            .fg(t.overlay1)
            .visible(false);
        let root = View::new(app)
            .gap(1)
            .child(&role_tabs_row)
            .child(&search_box)
            .child(&list_scroll)
            .child(&empty_hint);
        Self {
            app: app.clone(),
            root,
            role_tabs_row,
            role_tabs,
            search_box,
            search_input,
            list_scroll,
            rows: RefCell::new(Vec::new()),
            empty_hint,
            on_click: Rc::new(RefCell::new(None)),
        }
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

    pub fn on_item_click(&self, f: impl Fn(usize) + 'static) {
        *self.on_click.borrow_mut() = Some(Box::new(f));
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
        let roomy = list_h >= 7;
        self.search_box
            .bg(t.surface0)
            .border_color(if st.search.is_empty() { t.lavender } else { t.accent })
            .padding_x(if inner_w < 54 { 2 } else { 3 })
            .padding_y(u32::from(roomy));
        if self.search_input.value() != st.search {
            self.search_input.set_value(&st.search);
        }

        let (cur_prov, cur_bare) = parse_model_ref(st.current_role_model(), &st.fallback_provider);
        let filtered = st.filtered_models();
        let has_decider = st.decider_row_offset() == 1;
        let total = filtered.len() + usize::from(has_decider);
        self.list_scroll.scrollbar_colors(t.surface2, t.base);

        if total == 0 {
            self.list_scroll.visible(false);
            self.empty_hint.fg(t.overlay1).visible(true);
            return;
        }
        self.empty_hint.visible(false);
        self.list_scroll.height(list_h.clamp(4, 16)).visible(true);

        // Rebuild widget pool only when item count changes (cap at 64 visible items around cursor for instant perf on huge catalogs).
        let max_pool = 64usize;
        let sel = st.cursor.min(total - 1);
        let win_start = if total <= max_pool {
            0
        } else {
            sel.saturating_sub(max_pool / 2).min(total - max_pool)
        };
        let win_len = (total - win_start).min(max_pool);

        let mut pool = self.rows.borrow_mut();
        if pool.len() != win_len {
            self.list_scroll.clear();
            pool.clear();
            for slot in 0..win_len {
                let left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let row = View::new(&self.app)
                    .row()
                    .justify(Justify::SpaceBetween)
                    .align_items(Align::Center)
                    .gap(2)
                    .border(BorderStyle::Single)
                    .border_sides(Sides::LEFT)
                    .border_color(t.base)
                    .bg(t.base)
                    .padding_x(2)
                    .height(1)
                    .shrink(0.0)
                    .child(&left)
                    .child(&right);
                self.list_scroll.add(&row);
                pool.push(ModelRowWidget { row, left, right });
                let _ = slot;
            }
        }

        let name_col = inner_w.saturating_sub(30).clamp(16, 46);
        for (slot, w) in pool.iter().enumerate() {
            let abs_idx = win_start + slot;
            let is_sel = abs_idx == sel;
            let fill = if is_sel { t.surface0 } else { t.base };
            let border = if is_sel { t.accent } else { t.base };
            w.row.bg(fill).border_color(border);

            let cb = Rc::clone(&self.on_click);
            w.row.on_mouse(move |_cx, ev| {
                if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left))
                    && let Some(f) = cb.borrow().as_ref()
                {
                    f(abs_idx);
                }
            });

            if has_decider && abs_idx == 0 {
                let d_mode = if st.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
                let d_col = if st.decider_kind == DeciderKind::Decision { t.accent } else { t.blue };
                let mut lsp = t.pill_spans("Decider", t.crust, d_col, fill);
                lsp.push("  ".into());
                lsp.push("Judge evaluation mode".fg(if is_sel { t.text } else { t.subtext1 }).bold());
                w.left.set_text(lsp);
                let mut rsp = t.pill_spans(d_mode, t.crust, t.teal, fill);
                rsp.push("  enter toggle".fg(t.overlay0));
                w.right.set_text(rsp);
            } else if let Some(m) = filtered.get(abs_idx.saturating_sub(usize::from(has_decider))) {
                let is_assigned = m.provider == cur_prov && m.id == cur_bare;
                let prov_lbl = UserSettings::provider_label_for(&m.provider);
                let prov_col = match m.provider.as_str() {
                    "opencode" => t.peach,
                    "openrouter" => t.blue,
                    "freellmapi" => t.teal,
                    _ => t.teal,
                };
                let mut lsp: Vec<Span<'static>> = Vec::new();
                if is_assigned {
                    lsp.push("● ".fg(t.green).bold());
                } else {
                    lsp.push("  ".into());
                }
                let nm = truncate_chars(&m.name, name_col);
                if is_sel || is_assigned {
                    lsp.push(nm.fg(t.text).bold());
                } else {
                    lsp.push(nm.fg(t.subtext1));
                }
                w.left.set_text(lsp);

                let mut rsp: Vec<Span<'static>> = Vec::new();
                rsp.push(prov_lbl.fg(prov_col));
                rsp.push("  ".into());
                rsp.push(format!("{:<4}", m.context_label).fg(t.overlay1));
                rsp.push("  ".into());
                if m.free {
                    rsp.push("free".fg(t.green).bold());
                } else {
                    rsp.push("paid".fg(t.overlay0));
                }
                w.right.set_text(rsp);
            }
        }
        if let Some(sel_w) = pool.get(sel.saturating_sub(win_start)) {
            self.list_scroll.scroll_into_view(&sel_w.row);
        }
    }
}

use crate::fs_util::truncate_chars;

/// Formats a compact human-readable model label for status bars & error titles (e.g. `OpenCode · muse-ember-1.1-free`).
pub fn format_role_model_badge(raw: &str, fallback_provider: &str) -> String {
    let (prov, bare) = parse_model_ref(raw, fallback_provider);
    format!("{} · {}", UserSettings::provider_label_for(prov), bare_model_id(bare))
}
