use crate::{
    banner::ASCII_LINES, clone_trainer::CloneTunePreset, config::{DeciderKind, UserSettings},
    setup::resources_dir, setup_wizard::{SetupWizardState, WizardStep}, theme::Theme,
};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Reusable OpenCode-grade OpenTUI Setup Wizard (real Input + Select + TabSelect + ScrollBox, zero Alt/Ctrl clutter).
pub struct WizardPanel {
    pub root: View, pub close_btn: Text, banner: Text, pub step_list: Select,
    step_header: Text, step_body: Text, pub provider_list: Select, pub key_input: Input, key_box: View,
    pub role_tabs: TabSelect, pub model_search_input: Input, search_box: View, pub models_list: Select,
    pub presets_list: Select, install_scroll: ScrollBox, install_text: Text, status_line: Text, footer: Text,
}

impl WizardPanel {
    pub fn new(app: &App, t: &Theme, standalone: bool) -> Self {
        let close_btn = Text::new(app, "esc").fg(t.overlay0).shrink(0.0);
        let top_bar = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center)
            .child(&Text::new(app, "◆ MOCHI SETUP").fg(t.accent).bold()).child(&close_btn);
        let banner = Text::new(app, "").fg(t.text);

        let step_opts: Vec<String> = WizardStep::ALL.iter().enumerate().map(|(i, s)| format!("{}. {}", i + 1, s.title())).collect();
        let step_list = Select::new(app).options(step_opts).show_description(false)
            .colors(t.subtext0, t.mantle).selected_colors(t.crust, t.accent).grow(1.0);
        let sidebar = View::new(app).border(BorderStyle::Single).border_sides(Sides::RIGHT).border_color(t.surface0)
            .width(25).padding_x(1).child(&step_list);

        let step_header = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word);
        let step_body = Text::new(app, "").fg(t.subtext1).wrap(WrapMode::Word);

        let provider_list = Select::new(app).show_description(true)
            .colors(t.text, t.mantle).selected_colors(t.text, t.surface0).height(6).visible(false);
        let key_input = Input::new(app).placeholder("Paste or type API key · Enter saves · Esc back").bind("ctrl+v", EditorAction::Paste);
        let key_box = View::new(app).border(BorderStyle::Rounded).border_color(t.surface1).bg(t.base)
            .title(" API Key (0600 auth.json) ").title_color(t.subtext0).padding_x(1).visible(false).child(&key_input);

        let role_tabs = TabSelect::new(app).options(["Orch", "Spec", "Exec", "Decider", "Research"])
            .tab_width(11).show_description(false).show_underline(false).height(1).visible(false)
            .colors(t.subtext0, t.mantle).focused_colors(t.text, t.mantle).selected_colors(t.crust, t.accent);
        let model_search_input = Input::new(app).placeholder("Press / to filter models (e.g. free, nemotron, claude)…").bind("ctrl+v", EditorAction::Paste);
        let search_box = View::new(app).border(BorderStyle::Rounded).border_color(t.surface1).bg(t.base)
            .title(" Filter [/] ").title_color(t.subtext0).padding_x(1).visible(false).child(&model_search_input);
        let models_list = Select::new(app).show_description(false).show_scroll_indicator(true)
            .selected_colors(t.yellow, t.surface0).grow(1.0).visible(false);

        let presets_list = Select::new(app).show_description(true).selected_colors(t.green, t.surface0).height(8).visible(false);

        let install_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let install_scroll = ScrollBox::new(app).sticky(true).scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle).scroll_acceleration(MacOsScroll::default()).grow(1.0).visible(false);
        install_scroll.add(&install_text);

        let status_line = Text::new(app, "").fg(t.yellow).wrap(WrapMode::Word);
        let step_panel = View::new(app).padding_x(2).gap(1).grow(1.0)
            .child(&step_header).child(&step_body).child(&provider_list).child(&key_box)
            .child(&role_tabs).child(&search_box).child(&models_list)
            .child(&presets_list).child(&install_scroll).child(&status_line);

        let body = View::new(app).row().grow(1.0).child(&sidebar).child(&step_panel);
        let footer = Text::new(app, "").bg(t.mantle);
        let (wp, hp) = if standalone { (94.0, 92.0) } else { (88.0, 84.0) };
        let root = View::new(app).bg(t.mantle).width(Length::percent(wp)).max_width(114)
            .height(Length::percent(hp)).max_height(34).padding_x(2).padding_y(1).gap(1)
            .child(&top_bar).child(&banner).child(&body).child(&footer);

        Self {
            root, close_btn, banner, step_list, step_header, step_body, provider_list, key_input, key_box,
            role_tabs, model_search_input, search_box, models_list, presets_list, install_scroll, install_text, status_line, footer,
        }
    }

    pub fn sync(&self, w: &SetupWizardState, t: &Theme) {
        let step_badge = format!("Step {} of 5 — {}", w.step.index() + 1, w.step.title());
        self.banner.set_text(vec![
            format!("{}  ", ASCII_LINES[0]).fg(t.accent).bold(), "Done right, not just done.\n".fg(t.text).bold(),
            format!("{}  ", ASCII_LINES[1]).fg(t.accent).bold(), format!("{step_badge}\n").fg(t.yellow).bold(),
            format!("{}  ", ASCII_LINES[2]).fg(t.accent).bold(), w.config_path.display().to_string().fg(t.overlay0),
        ]);
        let cur = w.step.index();
        let step_opts: Vec<String> = WizardStep::ALL.iter().enumerate().map(|(i, s)| {
            let dot = if i < cur { "✓" } else if i == cur { "●" } else { "○" };
            format!("{dot} {}. {}", i + 1, s.title())
        }).collect();
        self.step_list.options(step_opts).select(cur);

        self.provider_list.visible(w.step == WizardStep::ProviderKey);
        self.key_box.visible(w.step == WizardStep::ProviderKey && !w.is_oauth_row_selected());
        self.role_tabs.visible(w.step == WizardStep::Models);
        self.search_box.visible(w.step == WizardStep::Models);
        self.models_list.visible(w.step == WizardStep::Models);
        self.presets_list.visible(w.step == WizardStep::CloneTune);
        self.install_scroll.visible(w.step == WizardStep::Install);
        if w.step != WizardStep::ProviderKey { self.status_line.set_text("").visible(false); }

        match w.step {
            WizardStep::ProviderKey => self.sync_provider(w, t),
            WizardStep::Models => self.sync_models(w, t),
            WizardStep::CloneTune => self.sync_clone(w, t),
            WizardStep::Install => self.sync_install(w, t),
            WizardStep::Summary => self.sync_summary(w, t),
        }
        self.sync_footer(w, t);
    }

    fn sync_provider(&self, w: &SetupWizardState, t: &Theme) {
        self.step_header.set_text("Choose Auth Method, Priority & Credentials".fg(t.text).bold());
        let chain = w.provider_priority.iter().map(|p| UserSettings::provider_label_for(p)).collect::<Vec<_>>().join(" → ");
        self.step_body.set_text(vec!["Fallback chain: ".fg(t.subtext0), chain.fg(t.green).bold(), "   (stored in 0600 auth.json)".fg(t.overlay0)]);
        let mut opts: Vec<SelectOption> = Vec::new();
        let rank_of = |p: &str| w.provider_priority.iter().position(|x| x == p).map(|i| i + 1).unwrap_or(2);
        let on_str = |p: &str| if w.is_provider_enabled(p) { "ON" } else { "OFF" };
        if crate::auth::opencode_oauth_enabled() {
            let spin = SPINNER[w.spinner_tick % SPINNER.len()];
            let sub = if w.oauth_in_progress { format!("{spin} Waiting for browser sign-in… (Esc cancels)") } else { format!("Current: {} · Enter opens browser sign-in", w.key_mask_for("opencode")) };
            opts.push(SelectOption::new(format!("#{} OpenCode — Browser Sign-In (OAuth)  [{}]", rank_of("opencode"), on_str("opencode")), sub));
        }
        opts.push(SelectOption::new(
            format!("#{} OpenCode — API Key  [{}]", rank_of("opencode"), on_str("opencode")),
            format!("Credential: {} · env OPENCODE_API_KEY", w.key_mask_for("opencode")),
        ));
        opts.push(SelectOption::new(
            format!("#{} OpenRouter — API Key  [{}]", rank_of("openrouter"), on_str("openrouter")),
            format!("Credential: {} · env OPENROUTER_API_KEY", w.key_mask_for("openrouter")),
        ));
        self.provider_list.height((opts.len() * 2) as u32).options(opts).select(w.auth_cursor.min(w.auth_method_count() - 1)).visible(true);
        let key_border = if w.editing_key { t.accent } else { t.surface1 };
        let key_title = if w.editing_key { format!(" › {} API Key (typing · Enter saves · Esc back) ", UserSettings::provider_label_for(&w.provider)) }
            else { format!(" {} API Key [press k to edit] ", UserSettings::provider_label_for(&w.provider)) };
        self.key_box.border_color(key_border).title(key_title).title_color(if w.editing_key { t.accent } else { t.subtext0 }).visible(!w.is_oauth_row_selected());
        if self.key_input.value() != w.api_key_input { self.key_input.set_value(&w.api_key_input); }
        self.status_line.set_text(w.status_msg.as_str()).visible(!w.status_msg.is_empty());
    }

    fn sync_models(&self, w: &SetupWizardState, t: &Theme) {
        let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
        let filtered = w.filtered_models();
        let cat_tag = if w.catalog_live { format!("{} live", w.catalog.len()) } else { "curated (loading live…)".into() };
        self.step_header.set_text(format!("Assign Models by Role  ·  Decider: {d_mode} ({} matches · {cat_tag})", filtered.len()).fg(t.text).bold());
        self.step_body.set_text(vec!["Active: ".fg(t.subtext0), w.current_role_model().to_string().fg(t.green).bold()]);
        self.role_tabs.select(w.role_idx.min(4)).visible(true);
        self.search_box.border_color(if w.editing_search { t.accent } else { t.surface1 })
            .title(if w.editing_search { " › Filter Models (typing · Enter picks · Esc clears) " } else { " Filter Models [press / to search] " })
            .title_color(if w.editing_search { t.accent } else { t.subtext0 }).visible(true);
        if self.model_search_input.value() != w.model_search { self.model_search_input.set_value(&w.model_search); }
        let opts: Vec<String> = filtered.iter().map(|m| {
            let badge = if m.free { "[FREE]" } else { "[PAID]" };
            format!("{:<38} {badge} {:<4} {}", m.id, m.context_label, m.tag)
        }).collect();
        let len = opts.len();
        self.models_list.options(opts).select(w.model_cursor.min(len.saturating_sub(1))).visible(true);
    }

    fn sync_clone(&self, w: &SetupWizardState, t: &Theme) {
        self.step_header.set_text("Local User Clone & Background QLoRA Preset".fg(t.text).bold());
        self.step_body.set_text(vec!["Base Model : ".fg(t.subtext0), format!("{}   ", w.clone_model).fg(t.accent), "Endpoint : ".fg(t.subtext0), w.clone_url.clone().fg(t.overlay0)]);
        let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
        let opts: Vec<SelectOption> = presets.iter().enumerate().map(|(i, p)| SelectOption::new(format!("{} ({}) {}", if *p == w.clone_preset { "●" } else { "○" }, i + 1, p.label()), p.description())).collect();
        self.presets_list.options(opts).select(presets.iter().position(|p| *p == w.clone_preset).unwrap_or(0)).visible(true);
    }

    fn sync_install(&self, w: &SetupWizardState, t: &Theme) {
        let spin = SPINNER[w.spinner_tick % SPINNER.len()];
        self.step_header.set_text("Install & Verify Local Runtime".fg(t.text).bold());
        self.step_body.set_text(vec!["Resources: ".fg(t.subtext0), resources_dir(&w.data_dir).display().to_string().fg(t.overlay0)]);
        let mut sp: Vec<Span<'static>> = Vec::new();
        for item in w.readiness.checklist_lines() {
            let ok = item.starts_with("[x]");
            let (sym, col) = if ok { ("✓", t.green) } else if w.bootstrapping { (spin, t.accent) } else { ("○", t.yellow) };
            sp.push(format!("{sym} {}\n", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")).fg(col));
        }
        if !w.bootstrap_log.is_empty() { sp.push("\n".into()); for l in &w.bootstrap_log { sp.push(format!("› {l}\n").fg(t.overlay0)); } }
        let prompt = if w.bootstrapping { format!("\n{spin} Installing local dependencies & RAG model…") }
            else if w.readiness.is_complete() { "\n✓ Everything is installed! Press Enter to review summary.".into() }
            else { "\nPress Enter to install missing components, or S to skip for now.".into() };
        sp.push(prompt.fg(t.yellow));
        self.install_text.set_text(sp);
        self.install_scroll.visible(true);
    }

    fn sync_summary(&self, w: &SetupWizardState, t: &Theme) {
        let key = w.key_mask_for(&w.provider);
        let (lbl, col) = if w.readiness.is_complete() { ("✓ Ready — all components verified", t.green) } else { ("● Partial — some local items skipped", t.yellow) };
        self.step_header.set_text(lbl.fg(col).bold());
        self.step_body.set_text(vec![
            "Provider     : ".fg(t.subtext0), format!("{} ({key})\n", w.provider).fg(t.text),
            "Priority     : ".fg(t.subtext0), format!("{}\n", w.provider_priority.join(" → ")).fg(t.green),
            "Orchestrator : ".fg(t.subtext0), format!("{}\n", w.orchestrator_model).fg(t.text),
            "Specifier    : ".fg(t.subtext0), format!("{}\n", w.specifier_model).fg(t.text),
            "Executor     : ".fg(t.subtext0), format!("{}\n", w.executor_model).fg(t.text),
            "Decider      : ".fg(t.subtext0), format!("{} ({:?})\n", w.decider_model, w.decider_kind).fg(t.blue),
            "Web Research : ".fg(t.subtext0), format!("{}\n", w.research_model).fg(t.text),
            "Clone Preset : ".fg(t.subtext0), format!("{} ({})\n", w.clone_preset.label(), w.clone_model).fg(t.accent),
            "Config Path  : ".fg(t.subtext0), format!("{}\n\n", w.config_path.display()).fg(t.overlay0),
            "Press Enter to launch Mochi!".fg(t.accent).bold(),
        ]);
    }

    fn sync_footer(&self, w: &SetupWizardState, t: &Theme) {
        let pairs: &[(&str, &str)] = match w.step {
            WizardStep::ProviderKey if w.editing_key => &[("Enter", "Save & Next"), ("Esc", "Back to List")],
            WizardStep::ProviderKey if w.oauth_in_progress => &[("Esc", "Cancel Sign-In")],
            WizardStep::ProviderKey => &[("↑/↓", "Auth"), ("Enter", "Select/Next"), ("k", "Key"), ("p", "#1"), ("Space", "ON/OFF"), ("u", "Logout"), ("Esc", "Close")],
            WizardStep::Models if w.editing_search => &[("Type", "Filter"), ("↑/↓", "Pick"), ("Enter", "Assign"), ("Esc", "Clear")],
            WizardStep::Models => &[("↑/↓", "Pick"), ("/", "Search"), ("Tab", "Role"), ("d", "Decider"), ("Enter", "Assign/Next"), ("←/→", "Steps")],
            WizardStep::CloneTune => &[("↑/↓", "Preset"), ("1-4", "Pick"), ("Enter", "Next"), ("←", "Back"), ("Esc", "Close")],
            WizardStep::Install => &[("Enter", "Install/Next"), ("S", "Skip"), ("←", "Back"), ("Esc", "Close")],
            WizardStep::Summary => &[("Enter", "Launch Mochi"), ("←", "Back"), ("Esc", "Close")],
        };
        self.footer.set_text(t.keycap_spans(pairs));
    }

    pub fn focus_active(&self, w: &SetupWizardState) {
        match w.step {
            WizardStep::ProviderKey if w.editing_key => { self.key_input.focus(); }
            WizardStep::ProviderKey => { self.provider_list.focus(); }
            WizardStep::Models if w.editing_search => { self.model_search_input.focus(); }
            WizardStep::Models => { self.models_list.focus(); }
            WizardStep::CloneTune => { self.presets_list.focus(); }
            _ => { self.step_list.focus(); }
        }
    }
}
