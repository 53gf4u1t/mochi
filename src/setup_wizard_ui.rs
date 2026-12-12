use crate::{
    banner::ASCII_LINES, clone_trainer::CloneTunePreset, config::{DeciderKind, UserSettings},
    setup_wizard::{ProviderAction, ProviderSubView, SetupWizardState, WizardStep}, theme::Theme,
};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_CARDS: usize = 6;

fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

fn strip_preset_prefix<'a>(desc: &'a str, label: &str) -> &'a str {
    let cap = cap_first(label);
    desc.strip_prefix(&cap).map(|r| r.trim().trim_start_matches('(').trim_end_matches(')')).unwrap_or(desc)
}

struct OptionRow { row: View, title: Text, right: Text, desc: Text }

impl OptionRow {
    fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, "").fg(t.text);
        let right = Text::new(app, "").fg(t.subtext0).shrink(0.0);
        let top = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2).child(&title).child(&right);
        let desc = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word);
        let row = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.mantle)
            .bg(t.mantle).padding_x(2).visible(false).child(&top).child(&desc);
        Self { row, title, right, desc }
    }

    #[allow(clippy::too_many_arguments)]
    fn set(&self, t: &Theme, selected: bool, compact: bool, separated: bool, title: impl Into<String>, right: impl Into<String>, right_col: Color, desc: impl Into<String>) {
        let desc_s = desc.into();
        let bg = if selected { t.surface0 } else { t.mantle };
        self.row.bg(bg).border_color(if selected { t.accent } else { t.mantle })
            .padding_x(if compact { 1 } else { 2 }).margin_edge(Edge::Top, if separated && !compact { 1 } else { 0 }).visible(true);
        let title_s = title.into();
        if selected { self.title.set_text(title_s.fg(t.text).bold()); } else { self.title.set_text(title_s.fg(t.subtext1)); }
        let right_s = right.into();
        self.right.set_text(right_s.as_str().fg(right_col)).visible(!right_s.is_empty());
        self.desc.set_text(desc_s.as_str().fg(if selected { t.subtext0 } else { t.overlay0 })).visible(!desc_s.is_empty() && (!compact || selected));
    }

    fn hide(&self) { self.row.visible(false); }
}

/// Responsive centered-hero Setup Wizard: adapts smoothly from compact 80×24 to ultra-wide 200×60 terminals.
pub struct WizardPanel {
    app: App, pub root: View, hero_full: View, hero_compact: Text, pub close_btn: Text, pub step_pills: [Text; 5],
    card: View, card_title: Text, card_sub: Text, options_box: View, option_rows: Vec<OptionRow>,
    pub key_input: Input, key_box: View,
    pub role_tabs: TabSelect, pub model_search_input: Input, search_box: View, pub models_list: Select,
    install_scroll: ScrollBox, install_text: Text, summary_text: Text, status_line: Text, footer: Text,
}

impl WizardPanel {
    pub fn new(app: &App, t: &Theme, _standalone: bool) -> Self {
        let logo = Text::new(app, format!("{}\n{}\n{}", ASCII_LINES[0], ASCII_LINES[1], ASCII_LINES[2])).fg(t.accent).bold();
        let tagline = Text::new(app, "Done right, not just done.").fg(t.subtext0);
        let hero_full = View::new(app).align_items(Align::Center).gap(0).child(&logo).child(&tagline);
        let hero_compact = Text::new(app, vec!["◆ MOCHI".fg(t.accent).bold(), "  Done right, not just done.".fg(t.subtext0)]).visible(false);

        let step_pills = std::array::from_fn(|_| Text::new(app, "").fg(t.overlay0).shrink(0.0));
        let mut stepper = View::new(app).row().justify(Justify::Center).align_items(Align::Center).gap(2);
        for (i, pill) in step_pills.iter().enumerate() {
            if i > 0 { stepper = stepper.child(&Text::new(app, "·").fg(t.surface1)); }
            stepper = stepper.child(pill);
        }

        let card_title = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word);
        let close_btn = Text::new(app, "esc").fg(t.overlay0).shrink(0.0);
        let card_hdr = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2).child(&card_title).child(&close_btn);
        let card_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word);

        let install_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let install_scroll = ScrollBox::new(app).sticky(true).scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle).scroll_acceleration(MacOsScroll::default()).height(7).visible(false);
        install_scroll.add(&install_text);

        let option_rows: Vec<OptionRow> = (0..MAX_CARDS).map(|_| OptionRow::new(app, t)).collect();
        let mut options_box = View::new(app).gap(1).visible(false);
        for r in &option_rows { options_box = options_box.child(&r.row); }

        let key_input = Input::new(app).placeholder("Paste or type API key…").bind("ctrl+v", EditorAction::Paste);
        let key_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.base).padding_x(2).padding_y(1).visible(false).child(&key_input);

        let role_tabs = TabSelect::new(app).options(["Orchestrator", "Specifier", "Executor", "Decider", "Research"])
            .tab_width(14).show_description(false).show_underline(true).height(2).visible(false)
            .colors(t.subtext0, t.mantle).focused_colors(t.text, t.mantle).selected_colors(t.accent, t.mantle);
        let model_search_input = Input::new(app).placeholder("Type to filter models (e.g. free, nemotron, claude)…").bind("ctrl+v", EditorAction::Paste);
        let search_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.base).padding_x(2).height(1).visible(false).child(&model_search_input);
        let models_list = Select::new(app).show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.text, t.surface0).height(9).visible(false);

        let summary_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).visible(false);
        let status_line = Text::new(app, "").fg(t.green).wrap(WrapMode::Word).visible(false);

        let header_group = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&card_hdr).child(&card_sub);
        // OpenCode-style borderless tonal card with generous inner padding and clear hierarchy
        let card = View::new(app).bg(t.mantle)
            .width(Length::percent(88.0)).max_width(98).padding_x(4).padding_y(2).gap(1)
            .child(&header_group).child(&install_scroll).child(&options_box).child(&key_box)
            .child(&role_tabs).child(&search_box).child(&models_list).child(&summary_text).child(&status_line);

        let footer = Text::new(app, "").fg(t.overlay0);
        let root = View::new(app).bg(t.base).width(Length::percent(100.0)).height(Length::percent(100.0))
            .justify(Justify::Center).align_items(Align::Center).gap(1).padding_x(2).padding_y(1)
            .child(&hero_full).child(&hero_compact).child(&stepper).child(&card).child(&footer);

        Self {
            app: app.clone(), root, hero_full, hero_compact, close_btn, step_pills, card,
            card_title, card_sub, options_box, option_rows, key_input, key_box,
            role_tabs, model_search_input, search_box, models_list,
            install_scroll, install_text, summary_text, status_line, footer,
        }
    }

    pub fn sync(&self, w: &SetupWizardState, t: &Theme) {
        let (tw, th) = self.app.size();
        let short = th < 32;
        let narrow = tw < 96;
        self.hero_full.visible(!short);
        self.hero_compact.visible(short);
        self.root.gap(if short { 0 } else if th >= 42 { 2 } else { 1 }).padding_y(if short { 0 } else { 1 }).padding_x(if narrow { 1 } else { 3 });
        self.card.width(Length::percent(if narrow { 96.0 } else { 88.0 })).padding_x(if narrow { 2 } else { 4 }).padding_y(if short { 1 } else { 2 }).gap(if short { 0 } else { 1 });
        self.options_box.gap(if short { 0 } else { 1 });

        let cur = w.step.index();
        for (i, step) in WizardStep::ALL.iter().enumerate() {
            let lbl = if i < cur { format!("✓ {}", step.title()).fg(t.green) }
                else if i == cur { format!("● {}", step.title()).fg(t.accent).bold() }
                else { format!("○ {}", step.title()).fg(t.overlay0) };
            self.step_pills[i].set_text(lbl);
        }

        let show_opts = matches!(w.step, WizardStep::ProviderKey if w.provider_view != ProviderSubView::EditKey)
            || matches!(w.step, WizardStep::CloneTune | WizardStep::Install);
        self.options_box.visible(show_opts);
        self.key_box.visible(w.is_editing_key());
        self.role_tabs.visible(w.step == WizardStep::Models);
        self.search_box.visible(w.step == WizardStep::Models);
        self.models_list.visible(w.step == WizardStep::Models);
        self.install_scroll.visible(w.step == WizardStep::Install);
        self.summary_text.visible(w.step == WizardStep::Summary);
        if !show_opts { for r in &self.option_rows { r.hide(); } }

        match w.step {
            WizardStep::ProviderKey => self.sync_provider(w, t, short),
            WizardStep::Models => self.sync_models(w, t, tw, th),
            WizardStep::CloneTune => self.sync_clone(w, t, short),
            WizardStep::Install => self.sync_install(w, t, th, short),
            WizardStep::Summary => self.sync_summary(w, t),
        }
        let show_status = !w.status_msg.is_empty() && w.step != WizardStep::Summary;
        self.status_line.set_text(w.status_msg.as_str().fg(if w.oauth_in_progress || w.bootstrapping { t.yellow } else { t.green })).visible(show_status);
        self.sync_footer(w, t);
    }

    fn sync_provider(&self, w: &SetupWizardState, t: &Theme, compact: bool) {
        for r in &self.option_rows { r.hide(); }
        match w.provider_view {
            ProviderSubView::List => {
                self.card_title.set_text("Providers & Fallback Order".fg(t.text).bold());
                self.card_sub.set_text("Select a provider to sign in, update keys, change priority, or toggle status.".fg(t.subtext0));
                for (i, prov) in w.provider_priority.iter().enumerate() {
                    let role = if i == 0 { "Primary" } else { "Fallback" };
                    let enabled = w.is_provider_enabled(prov);
                    let status = if enabled && w.has_cred_for(prov) { format!("{role} · Enabled") } else if enabled { format!("{role} · No key") } else { format!("{role} · Disabled") };
                    let col = if enabled && w.has_cred_for(prov) { t.green } else if enabled { t.yellow } else { t.overlay0 };
                    self.option_rows[i].set(t, w.provider_cursor == i, compact, false,
                        format!("{}. {}", i + 1, UserSettings::provider_label_for(prov)), status, col,
                        format!("Credential: {}   ·   Enter to configure", w.key_mask_for(prov)));
                }
                let cont_i = w.provider_priority.len();
                self.option_rows[cont_i].set(t, w.provider_cursor == cont_i, compact, true, "Continue to Models →", "", t.accent, "Keep current provider settings and choose models");
            }
            ProviderSubView::Configure => {
                let lbl = UserSettings::provider_label_for(&w.provider);
                let enabled = w.is_provider_enabled(&w.provider);
                self.card_title.set_text(format!("Providers  ›  {lbl}").fg(t.text).bold());
                self.card_sub.set_text(format!("Credential: {}   ·   Status: {}", w.key_mask_for(&w.provider), if enabled { "Enabled" } else { "Disabled" }).fg(t.subtext0));
                let spin = SPINNER[w.spinner_tick % SPINNER.len()];
                for (i, act) in w.provider_actions().into_iter().enumerate().take(MAX_CARDS) {
                    let sep = act == ProviderAction::Back;
                    let (title, badge, col, desc) = match act {
                        ProviderAction::OAuthLogin => (if w.oauth_in_progress { format!("{spin} Waiting for browser approval…") } else { "Sign in with browser (OAuth)".into() }, "Recommended", t.accent, "Authenticate via OpenCode Console (saved to 0600 auth.json)"),
                        ProviderAction::EditKey => ("Set or update API key".into(), "0600 auth.json", t.subtext0, "Paste your API key directly — stored locally with 0600 permissions"),
                        ProviderAction::MakePrimary => ("Set as primary provider".into(), "#1 priority", t.blue, "Use this provider first before falling back"),
                        ProviderAction::ToggleEnabled => (if enabled { "Disable provider".into() } else { "Enable provider".into() }, if enabled { "Currently ON" } else { "Currently OFF" }, if enabled { t.green } else { t.yellow }, "Include or exclude this provider from the fallback chain"),
                        ProviderAction::SignOut => ("Sign out / remove credential".into(), "", t.red, "Delete saved API key or OAuth tokens from auth.json"),
                        ProviderAction::Back => ("← Back to providers".into(), "", t.overlay0, ""),
                    };
                    self.option_rows[i].set(t, w.action_cursor == i, compact, sep, title, badge, col, desc);
                }
            }
            ProviderSubView::EditKey => {
                let lbl = UserSettings::provider_label_for(&w.provider);
                self.card_title.set_text(format!("{lbl}  ›  API Key").fg(t.text).bold());
                self.card_sub.set_text("Paste or type your API key below. Saved locally to 0600 auth.json.".fg(t.subtext0));
                if self.key_input.value() != w.api_key_input { self.key_input.set_value(&w.api_key_input); }
            }
        }
    }

    fn sync_models(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
        let filtered = w.filtered_models();
        let cat = if w.catalog_live { format!("{} live", w.catalog.len()) } else { "curated".into() };
        self.card_title.set_text(format!("Models  ·  {} ({cat})", UserSettings::provider_label_for(&w.provider)).fg(t.text).bold());
        self.card_sub.set_text(vec!["Selected: ".fg(t.subtext0), w.current_role_model().to_string().fg(t.green).bold(), format!("   ·   Decider: {d_mode}").fg(t.overlay0)]);
        if tw < 96 { self.role_tabs.options(["Orch", "Spec", "Exec", "Decider", "Research"]).tab_width(11).select(w.role_idx.min(4)); }
        else { self.role_tabs.options(["Orchestrator", "Specifier", "Executor", "Decider", "Research"]).tab_width(14).select(w.role_idx.min(4)); }
        if self.model_search_input.value() != w.model_search { self.model_search_input.set_value(&w.model_search); }
        let id_w = if tw < 96 { 28 } else { 40 };
        let mut opts: Vec<String> = Vec::with_capacity(filtered.len() + 1);
        if w.decider_row_offset() == 1 { opts.push(format!("⇄  Switch Decider Mode  (current: {d_mode} — press Enter to toggle)")); }
        for m in filtered {
            let badge = if m.free { "FREE" } else { "PAID" };
            let id: String = m.id.chars().take(id_w).collect();
            opts.push(format!("  {id:<id_w$} {badge:<5} {:<5} {}", m.context_label, m.tag));
        }
        let len = opts.len();
        let list_h = (th.saturating_sub(if th < 32 { 13 } else { 21 })).clamp(4, 15) as u32;
        self.models_list.height(list_h).options(opts).select(w.model_cursor.min(len.saturating_sub(1)));
    }

    fn sync_clone(&self, w: &SetupWizardState, t: &Theme, compact: bool) {
        self.card_title.set_text("Local User Clone & Fine-Tuning Preset".fg(t.text).bold());
        let base = w.clone_model.rsplit('/').next().unwrap_or(&w.clone_model);
        let ep = w.clone_url.trim_start_matches("http://").trim_start_matches("https://").split('/').next().unwrap_or(&w.clone_url);
        self.card_sub.set_text(format!("Base model: {base}   ·   Endpoint: {ep}").fg(t.subtext0));
        for r in &self.option_rows { r.hide(); }
        let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
        for (i, p) in presets.iter().enumerate() {
            let tag = if *p == CloneTunePreset::Feather { "Recommended" } else { "" };
            self.option_rows[i].set(t, *p == w.clone_preset, compact, false, cap_first(p.label()), tag, t.green, strip_preset_prefix(p.description(), p.label()));
        }
    }

    fn sync_install(&self, w: &SetupWizardState, t: &Theme, th: u16, compact: bool) {
        let spin = SPINNER[w.spinner_tick % SPINNER.len()];
        self.card_title.set_text("Local Runtime & Dependencies".fg(t.text).bold());
        self.card_sub.set_text("Verify host tools and optional local runtime components.".fg(t.subtext0));
        let mut sp: Vec<Span<'static>> = Vec::new();
        for item in w.readiness.checklist_lines() {
            let ok = item.starts_with("[x]");
            let (sym, col) = if ok { ("✓", t.green) } else if w.bootstrapping { (spin, t.accent) } else { ("○", t.yellow) };
            sp.push(format!("  {sym} {}\n", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")).fg(col));
        }
        if !w.bootstrap_log.is_empty() { sp.push("\n".into()); for l in &w.bootstrap_log { sp.push(format!("  › {l}\n").fg(t.overlay0)); } }
        let max_h = (th.saturating_sub(if compact { 14 } else { 23 })).clamp(6, 12) as usize;
        let content_lines = w.readiness.checklist_lines().len() + 1 + if w.bootstrap_log.is_empty() { 0 } else { w.bootstrap_log.len() + 1 };
        let scroll_h = content_lines.clamp(6, max_h) as u32;
        self.install_scroll.height(scroll_h);
        self.install_text.set_text(sp);
        for r in &self.option_rows { r.hide(); }
        if w.bootstrapping {
            self.option_rows[0].set(t, true, compact, true, format!("{spin} Installing local dependencies & RAG model…"), "Running", t.yellow, "Press Esc to close and continue later");
        } else if w.readiness.is_complete() {
            self.option_rows[0].set(t, true, compact, true, "Continue to Summary →", "Ready", t.green, "All local runtime components are verified");
        } else {
            self.option_rows[0].set(t, w.install_cursor == 0, compact, true, "Install missing components", "Recommended", t.accent, "Downloads local RAG embedder, RustXNG search, and clone runtime");
            self.option_rows[1].set(t, w.install_cursor == 1, compact, false, "Skip for now →", "", t.overlay0, "Proceed to summary and install later with `mochi setup`");
        }
    }

    fn sync_summary(&self, w: &SetupWizardState, t: &Theme) {
        let (lbl, col) = if w.readiness.is_complete() { ("Ready to Launch Mochi", t.green) } else { ("Setup Saved — Ready to Launch", t.accent) };
        self.card_title.set_text(lbl.fg(col).bold());
        self.card_sub.set_text("Review your setup below and press Enter to start.".fg(t.subtext0));
        let chain = w.provider_priority.iter().map(|p| {
            let st = if w.is_provider_enabled(p) && w.has_cred_for(p) { "ON" } else { "OFF" };
            format!("{} ({st})", UserSettings::provider_label_for(p))
        }).collect::<Vec<_>>().join("  →  ");
        self.summary_text.set_text(vec![
            "  Providers     ".fg(t.subtext0), format!("{chain}\n").fg(t.green).bold(),
            "  Orchestrator  ".fg(t.subtext0), format!("{}\n", w.orchestrator_model).fg(t.text),
            "  Specifier     ".fg(t.subtext0), format!("{}\n", w.specifier_model).fg(t.text),
            "  Executor      ".fg(t.subtext0), format!("{}\n", w.executor_model).fg(t.text),
            "  Decider       ".fg(t.subtext0), format!("{} ({:?})\n", w.decider_model, w.decider_kind).fg(t.blue),
            "  Web Research  ".fg(t.subtext0), format!("{}\n", w.research_model).fg(t.text),
            "  Clone Preset  ".fg(t.subtext0), format!("{} ({})\n\n", cap_first(w.clone_preset.label()), w.clone_model.rsplit('/').next().unwrap_or(&w.clone_model)).fg(t.accent),
            "  Press Enter to launch Mochi →".fg(t.accent).bold(),
        ]);
    }

    fn sync_footer(&self, w: &SetupWizardState, t: &Theme) {
        let pairs: &[(&str, &str)] = match w.step {
            WizardStep::ProviderKey if w.is_editing_key() => &[("enter", "save key"), ("esc", "cancel")],
            WizardStep::ProviderKey if w.oauth_in_progress => &[("esc", "cancel sign-in")],
            WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => &[("↑/↓", "move"), ("enter", "select"), ("esc", "back")],
            WizardStep::ProviderKey => &[("↑/↓", "move"), ("enter", "configure / continue"), ("esc", "close")],
            WizardStep::Models => &[("type", "filter"), ("↑/↓", "select"), ("enter", "assign"), ("tab", "role"), ("←/→", "steps")],
            WizardStep::CloneTune => &[("↑/↓", "move"), ("enter", "select & continue"), ("←", "back"), ("esc", "close")],
            WizardStep::Install => &[("↑/↓", "move"), ("enter", "select"), ("←", "back"), ("esc", "close")],
            WizardStep::Summary => &[("enter", "launch mochi"), ("←", "back"), ("esc", "close")],
        };
        self.footer.set_text(t.keycap_spans(pairs));
    }

    pub fn focus_active(&self, w: &SetupWizardState) {
        if w.is_editing_key() { self.key_input.focus(); }
        else if w.is_filtering_models() { self.model_search_input.focus(); }
    }
}
