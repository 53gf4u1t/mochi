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
        let title = Text::new(app, "").fg(t.text).shrink(0.0);
        let right = Text::new(app, "").fg(t.subtext0).shrink(0.0);
        let top = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2).shrink(0.0).child(&title).child(&right);
        let desc = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0);
        let row = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.mantle)
            .bg(t.mantle).padding_x(2).shrink(0.0).visible(false).child(&top).child(&desc);
        Self { row, title, right, desc }
    }

    #[allow(clippy::too_many_arguments)]
    fn set(&self, t: &Theme, selected: bool, pad_x: u32, pad_y: u32, show_desc: bool, separated: bool, title: impl Into<String>, right: impl Into<String>, right_col: Color, desc: impl Into<String>) {
        let desc_s = desc.into();
        let bg = if selected { t.surface0 } else { t.mantle };
        self.row.bg(bg).border_color(if selected { t.accent } else { t.mantle })
            .padding_edge(Edge::Left, pad_x)
            .padding_edge(Edge::Right, pad_x + 1)
            .padding_y(pad_y)
            .margin_edge(Edge::Top, if separated { 1 } else { 0 })
            .visible(true);
        let title_s = title.into();
        if selected { self.title.set_text(title_s.fg(t.text).bold()); } else { self.title.set_text(title_s.fg(t.subtext1)); }
        let right_s = right.into();
        self.right.set_text(right_s.as_str().fg(right_col)).visible(!right_s.is_empty());
        self.desc.set_text(desc_s.as_str().fg(if selected { t.subtext0 } else { t.overlay0 })).visible(!desc_s.is_empty() && show_desc);
    }

    fn hide(&self) { self.row.visible(false); }
}

/// Responsive centered-hero Setup Wizard: adapts smoothly from compact 80×24 to ultra-wide 200×60 terminals.
pub struct WizardPanel {
    app: App, pub root: View, hero_wrap: View, hero_full: View, hero_compact: Text, pub step_pills: [Text; 6],
    card: View, header_group: View, card_title: Text, card_sub: Text, options_box: View, option_rows: Vec<OptionRow>,
    pub key_input: Input, key_box: View,
    pub role_tabs: TabSelect, pub model_search_input: Input, search_box: View, pub models_list: Select,
    install_scroll: ScrollBox, install_text: Text, summary_text: Text, footer: Text,
}

impl WizardPanel {
    pub fn new(app: &App, t: &Theme, _standalone: bool) -> Self {
        let logo = Text::new(app, format!("{}\n{}\n{}", ASCII_LINES[0], ASCII_LINES[1], ASCII_LINES[2])).fg(t.accent).bold();
        let tagline = Text::new(app, "Done right, not just done.").fg(t.subtext0);
        let hero_full = View::new(app).align_items(Align::Center).gap(0).child(&logo).child(&tagline);
        let hero_compact = Text::new(app, vec!["◆ MOCHI".fg(t.accent).bold(), "  Done right, not just done.".fg(t.subtext0)]).visible(false);
        let hero_wrap = View::new(app).align_items(Align::Center).child(&hero_full).child(&hero_compact);

        let step_pills = std::array::from_fn(|_| Text::new(app, "").fg(t.overlay0).shrink(0.0));
        let mut stepper = View::new(app).row().justify(Justify::Center).align_items(Align::Center).gap(2);
        for (i, pill) in step_pills.iter().enumerate() {
            if i > 0 { stepper = stepper.child(&Text::new(app, "·").fg(t.surface1)); }
            stepper = stepper.child(pill);
        }

        let card_title = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word).shrink(0.0);
        let card_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word).shrink(0.0);

        let install_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let install_scroll = ScrollBox::new(app).sticky(true).scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle).scroll_acceleration(MacOsScroll::default()).height(7).visible(false);
        install_scroll.add(&install_text);

        let option_rows: Vec<OptionRow> = (0..MAX_CARDS).map(|_| OptionRow::new(app, t)).collect();
        let mut options_box = View::new(app).gap(1).visible(false);
        for r in &option_rows { options_box = options_box.child(&r.row); }

        let key_input = Input::new(app).placeholder("Paste or type API key…").bind("ctrl+v", EditorAction::Paste);
        let key_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle).padding_x(2).padding_y(1).visible(false).child(&key_input);

        let role_tabs = TabSelect::new(app).options(["Companion", "Specifier", "Executor", "Decider", "Research"])
            .tab_width(14).show_description(false).show_underline(true).height(2).visible(false)
            .colors(t.subtext0, t.mantle).focused_colors(t.text, t.mantle).selected_colors(t.accent, t.mantle);
        let model_search_input = Input::new(app).placeholder("Type to filter models (e.g. free, nemotron, claude)…").bind("ctrl+v", EditorAction::Paste);
        let search_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle).padding_x(2).height(1).visible(false).child(&model_search_input);
        let models_list = Select::new(app).show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.text, t.surface0).height(9).visible(false);

        let summary_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).visible(false);

        let header_group = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).shrink(0.0).child(&card_title).child(&card_sub);
        // OpenCode-style borderless tonal card with generous inner padding and clear hierarchy
        let card = View::new(app).bg(t.mantle)
            .width(Length::percent(88.0)).max_width(98).padding_x(4).padding_y(2).gap(1)
            .child(&header_group).child(&install_scroll).child(&options_box).child(&key_box)
            .child(&role_tabs).child(&search_box).child(&models_list).child(&summary_text);

        let footer = Text::new(app, "").fg(t.overlay0);
        let root = View::new(app).bg(t.base).width(Length::percent(100.0)).height(Length::percent(100.0))
            .justify(Justify::Center).align_items(Align::Center).gap(1).padding_x(2).padding_y(1)
            .child(&hero_wrap).child(&stepper).child(&card).child(&footer);

        Self {
            app: app.clone(), root, hero_wrap, hero_full, hero_compact, step_pills, card, header_group,
            card_title, card_sub, options_box, option_rows, key_input, key_box,
            role_tabs, model_search_input, search_box, models_list,
            install_scroll, install_text, summary_text, footer,
        }
    }

    pub fn sync(&self, w: &SetupWizardState, t: &Theme) {
        let (tw, th) = self.app.size();
        let micro = th < 20;
        let full_hero = th >= 35;
        let narrow = tw < 96;
        self.hero_full.visible(full_hero);
        self.hero_compact.visible(!full_hero && !micro);
        self.hero_wrap.visible(!micro);
        // Non-uniform proximity hierarchy:
        //   Hero --(2..3 rows)--> [Stepper --(1 row)--> Card --(1 row)--> Footer]
        //   Inside card: Header --(2 rows)--> Group --(1 row siblings)--> Action Group (+2 rows)
        let hero_gap_extra = if th >= 42 { 2 } else if th >= 22 { 1 } else { 0 };
        self.hero_wrap.margin_edge(Edge::Bottom, hero_gap_extra);
        let card_px = if narrow { 2 } else { 4 };
        let card_py = if th >= 34 { 2 } else { 1 };
        self.root.gap(1).padding_y(if th >= 30 { 1 } else { 0 }).padding_x(if narrow { 1 } else { 3 });
        self.card.width(Length::percent(if narrow { 96.0 } else { 88.0 })).padding_x(card_px).padding_y(card_py).gap(if micro { 0 } else { 1 });
        self.header_group.padding_edge(Edge::Bottom, if th >= 30 { 1 } else { 0 });
        self.options_box.gap(if micro { 0 } else { 1 });

        let cur = w.step.index();
        for (i, step) in WizardStep::ALL.iter().enumerate() {
            let lbl = if i < cur { format!("✓ {}", step.title()).fg(t.green) }
                else if i == cur { format!("● {}", step.title()).fg(t.accent).bold() }
                else { format!("○ {}", step.title()).fg(t.overlay0) };
            self.step_pills[i].set_text(lbl);
        }

        let show_opts = matches!(w.step, WizardStep::ProviderKey if w.provider_view != ProviderSubView::EditKey)
            || matches!(w.step, WizardStep::Search if w.search_view != ProviderSubView::EditKey)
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
            WizardStep::ProviderKey => self.sync_provider(w, t, tw, th),
            WizardStep::Models => self.sync_models(w, t, tw, th),
            WizardStep::Search => self.sync_search(w, t, tw, th),
            WizardStep::CloneTune => self.sync_clone(w, t, tw, th),
            WizardStep::Install => self.sync_install(w, t, tw, th),
            WizardStep::Summary => self.sync_summary(w, t),
        }
        self.sync_footer(w, t);
    }

    fn sync_provider(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if tw < 86 { 2 } else { 3 };
        match w.provider_view {
            ProviderSubView::List => {
                let pad_y = u32::from(th >= 24);
                self.options_box.gap(u32::from(pad_y == 0 && th >= 20));
                let show_desc = th >= 20;
                self.card_title.set_text("Providers & Fallback Order".fg(t.text).bold());
                self.card_sub.set_text("Select a provider to sign in or configure, or reorder fallback priority.".fg(t.subtext0));
                for (i, prov) in w.provider_priority.iter().enumerate() {
                    let role = if i == 0 { "Primary" } else { "Fallback" };
                    let (enabled, has_cred) = (w.is_provider_enabled(prov), w.has_cred_for(prov));
                    let (status, col) = if has_cred && enabled { (format!("{role} · ● Enabled"), t.green) }
                        else if has_cred { (format!("{role} · ○ Disabled"), t.overlay0) }
                        else { (format!("{role} · ○ Not signed in"), t.yellow) };
                    let desc = if has_cred { w.auth_summary_for(prov) } else { "Not signed in — select to sign in or add an API key".into() };
                    self.option_rows[i].set(t, w.provider_cursor == i, pad_x, pad_y, show_desc, false,
                        format!("{}. {}", i + 1, UserSettings::provider_label_for(prov)), status, col, desc);
                }
            }
            ProviderSubView::Configure => {
                let lbl = UserSettings::provider_label_for(&w.provider);
                let enabled = w.is_provider_enabled(&w.provider);
                let actions = w.provider_actions();
                let dense_five = actions.len() >= 5;
                // Keep full pad_y(1) inside every option card (tighten outer chrome slightly only if 5 items on short terminals).
                let pad_y = u32::from(th >= 36 || (th >= 30 && !dense_five));
                if pad_y > 0 && dense_five && th < 43 {
                    self.root.padding_y(0);
                    self.hero_wrap.margin_edge(Edge::Bottom, 0);
                    self.card.padding_y(1);
                    self.header_group.padding_edge(Edge::Bottom, 0);
                }
                self.options_box.gap(u32::from(pad_y == 0 && th >= 20));
                let show_desc = th >= 26 || (th >= 22 && !dense_five);
                let (has_cred, is_oauth, mask) = (w.has_cred_for(&w.provider), w.is_oauth_for(&w.provider), w.key_mask_for(&w.provider));
                self.card_title.set_text(format!("Providers › {lbl}").fg(t.text).bold());
                let auth_dot = if has_cred { format!("● {}", w.auth_summary_for(&w.provider)) } else { "○ Not signed in".into() };
                self.card_sub.set_text(format!("{auth_dot}  ·  {}", if enabled { "Enabled" } else { "Disabled" }).fg(t.subtext0));
                let spin = SPINNER[w.spinner_tick % SPINNER.len()];
                let oauth_prompt = w.oauth_prompt.as_deref().unwrap_or("Approve sign-in in your browser");
                let oauth_acct = mask.strip_prefix("OAuth (").and_then(|s| s.strip_suffix(')')).unwrap_or(mask);
                for (i, act) in actions.into_iter().enumerate().take(MAX_CARDS) {
                    let (title, badge, col, desc): (String, &str, Color, String) = match act {
                        ProviderAction::OAuthLogin if w.oauth_in_progress => (format!("{spin} Waiting for browser approval…"), "Waiting", t.yellow, oauth_prompt.into()),
                        ProviderAction::OAuthLogin if is_oauth => ("Sign in with browser (OAuth)".into(), "● Signed in", t.green, format!("Account: {oauth_acct} · select to switch")),
                        ProviderAction::OAuthLogin if has_cred => ("Sign in with browser (OAuth)".into(), "Not signed in", t.overlay0, "Switch from API key to browser sign-in".into()),
                        ProviderAction::OAuthLogin => ("Sign in with browser (OAuth)".into(), "Recommended", t.accent, "Authenticate via OpenCode Console (saved 0600)".into()),
                        ProviderAction::EditKey if has_cred && !is_oauth => ("Set or update API key".into(), "● Active", t.green, format!("Current key: {mask} (stored 0600)")),
                        ProviderAction::EditKey => ("Set or update API key".into(), "Not set", t.overlay0, "Paste your API key directly (stored 0600)".into()),
                        ProviderAction::ToggleEnabled => (if enabled { "Disable provider".into() } else { "Enable provider".into() }, if enabled { "● ON" } else { "○ OFF" }, if enabled { t.green } else { t.yellow }, "Include or exclude this provider from the fallback chain".into()),
                        ProviderAction::SignOut => (if is_oauth { "Sign out (OAuth)".into() } else { "Remove API key".into() }, "", t.red, "Delete saved credential from local auth store".into()),
                    };
                    self.option_rows[i].set(t, w.action_cursor == i, pad_x, pad_y, show_desc, false, title, badge, col, desc);
                }
            }
            ProviderSubView::EditKey => {
                let lbl = UserSettings::provider_label_for(&w.provider);
                self.card_title.set_text(format!("{lbl} › API Key").fg(t.text).bold());
                self.card_sub.set_text("Paste or type your API key below. Saved locally to 0600 auth.json.".fg(t.subtext0));
                if self.key_input.value() != w.api_key_input { self.key_input.set_value(&w.api_key_input); }
            }
        }
    }

    fn sync_models(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
        let filtered = w.filtered_models();
        let provs_lbl = w.catalog_providers().iter().map(|p| UserSettings::provider_label_for(p)).collect::<Vec<_>>().join(" + ");
        let cat = if w.catalog_live { format!("{} live", w.catalog.len()) } else { format!("{} cached · loading…", w.catalog.len()) };
        self.card_title.set_text(format!("Models · {provs_lbl} ({cat})").fg(t.text).bold());
        self.card_sub.set_text(format!("Assigned: {}  ·  Decider: {d_mode}", w.display_name_for_model(w.current_role_model())).fg(t.subtext0));
        let card_w = ((tw as usize * if tw < 96 { 96 } else { 88 }) / 100).min(98);
        let inner_w = card_w.saturating_sub(if tw < 96 { 4 } else { 8 });
        let tab_w = (inner_w / 5).clamp(10, 22) as u32;
        if tab_w < 13 { self.role_tabs.options(["Comp", "Spec", "Exec", "Decider", "Research"]).tab_width(tab_w).select(w.role_idx.min(4)); }
        else { self.role_tabs.options(["Companion", "Specifier", "Executor", "Decider", "Research"]).tab_width(tab_w).select(w.role_idx.min(4)); }
        if self.model_search_input.value() != w.model_search { self.model_search_input.set_value(&w.model_search); }
        // Columns: [✓ ] [Model Name]  [Provider]  [Tier]  [Context] — zero raw slugs, zero useless notes!
        let name_w = inner_w.saturating_sub(28).clamp(22, 58);
        let mut opts: Vec<String> = Vec::with_capacity(filtered.len() + 1);
        if w.decider_row_offset() == 1 { opts.push(format!("⇄  Switch Decider Mode  (current: {d_mode})")); }
        let cur_model = w.current_role_model();
        for m in filtered {
            let mark = if m.id == cur_model { "✓" } else { " " };
            let badge = if m.free { "FREE" } else { "PAID" };
            let prov = UserSettings::provider_label_for(&m.provider);
            let name: String = m.name.chars().take(name_w).collect();
            opts.push(format!("{mark} {name:<name_w$}  {prov:<11}  {badge:<4}  {:>4}", m.context_label));
        }
        let len = opts.len();
        let overhead = if th >= 44 { 26 } else if th >= 35 { 23 } else { 16 };
        let list_h = (th.saturating_sub(overhead)).clamp(4, 15) as u32;
        self.models_list.height(list_h).options(opts).select(w.model_cursor.min(len.saturating_sub(1)));
    }

    fn sync_search(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if tw < 86 { 2 } else { 3 };
        let pad_y = u32::from(th >= 28);
        self.options_box.gap(u32::from(pad_y == 0 && th >= 20));
        let show_desc = th >= 22;
        match w.search_view {
            ProviderSubView::List => {
                self.card_title.set_text("Web Search & Fetch".fg(t.text).bold());
                self.card_sub.set_text("Choose which search engines to enable. Local RustXNG stays off unless enabled.".fg(t.subtext0));
                let tf_key = w.search_has_key(0);
                let (tf_st, tf_col) = if w.tinyfish_enabled && tf_key { ("● Enabled", t.green) }
                    else if !w.tinyfish_enabled { ("○ Disabled", t.overlay0) }
                    else { ("Recommended · Free", t.accent) };
                let tf_desc = if tf_key { format!("Free 12k searches + 1k JS fetches/day · key {}", w.tinyfish_key_mask) }
                    else { "Free 12k searches/day + 1k JS/Cloudflare fetches/day (add free API key)".into() };
                self.option_rows[0].set(t, w.search_cursor == 0, pad_x, pad_y, show_desc, false, "1. TinyFish", tf_st, tf_col, tf_desc);

                let exa_key = w.search_has_key(1);
                let (ex_st, ex_col) = if w.exa_enabled && exa_key { ("● Enabled", t.green) }
                    else if !w.exa_enabled { ("○ Disabled", t.overlay0) }
                    else { ("○ Optional", t.overlay0) };
                let ex_desc = if exa_key { format!("Semantic & entity search (papers, companies, fresh) · key {}", w.exa_key_mask) }
                    else { "Semantic & entity search (papers, companies, people, fresh)".into() };
                self.option_rows[1].set(t, w.search_cursor == 1, pad_x, pad_y, show_desc, false, "2. Exa", ex_st, ex_col, ex_desc);

                let (rx_st, rx_col) = if w.rustxng_enabled && w.readiness.rustxng_installed { ("● Enabled · Ready", t.green) }
                    else if w.rustxng_enabled { ("● Enabled · Lazy", t.yellow) }
                    else { ("○ Off (default)", t.overlay0) };
                let rx_desc = if w.rustxng_enabled { "Local zero-key metasearch — installs lazily on first use or in Runtime" }
                    else { "Local zero-key metasearch — select to enable lazy installation" };
                self.option_rows[2].set(t, w.search_cursor == 2, pad_x, pad_y, show_desc, false, "3. RustXNG (Local)", rx_st, rx_col, rx_desc);
            }
            ProviderSubView::Configure => {
                let lbl = w.search_engine_label();
                let is_tf = w.search_cursor == 0;
                let enabled = if is_tf { w.tinyfish_enabled } else { w.exa_enabled };
                let mask = if is_tf { &w.tinyfish_key_mask } else { &w.exa_key_mask };
                let has_key = w.search_has_key(w.search_cursor);
                self.card_title.set_text(format!("Search › {lbl}").fg(t.text).bold());
                self.card_sub.set_text(format!("{}  ·  {}", if has_key { format!("API key ({mask})") } else { "No API key set".into() }, if enabled { "Enabled" } else { "Disabled" }).fg(t.subtext0));
                for (i, act) in w.search_actions().into_iter().enumerate() {
                    let (title, badge, col, desc): (String, &str, Color, String) = match act {
                        ProviderAction::EditKey if has_key => ("Set or update API key".into(), "● Active", t.green, format!("Current key: {mask}")),
                        ProviderAction::EditKey => ("Set API key".into(), "Not set", t.overlay0, if is_tf { "Free key from tinyfish.ai (or TINYFISH_API_KEY env)".into() } else { "Key from exa.ai (or EXA_API_KEY env)".into() }),
                        ProviderAction::ToggleEnabled => (if enabled { format!("Disable {lbl}") } else { format!("Enable {lbl}") }, if enabled { "● ON" } else { "○ OFF" }, if enabled { t.green } else { t.yellow }, "Include or exclude this engine from web search routing".into()),
                        _ => ("Remove API key".into(), "", t.red, "Clear saved API key from local config".into()),
                    };
                    self.option_rows[i].set(t, w.search_action_cursor == i, pad_x, pad_y, show_desc, false, title, badge, col, desc);
                }
            }
            ProviderSubView::EditKey => {
                let lbl = w.search_engine_label();
                self.card_title.set_text(format!("Search › {lbl} API Key").fg(t.text).bold());
                self.card_sub.set_text("Paste or type your API key below. Stored locally in 0600 config.json.".fg(t.subtext0));
                if self.key_input.value() != w.api_key_input { self.key_input.set_value(&w.api_key_input); }
            }
        }
    }

    fn sync_clone(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        let pad_x = if tw < 86 { 2 } else { 3 };
        let show_desc = th >= 25;
        let pad_y = u32::from(th >= 34);
        self.options_box.gap(u32::from(pad_y == 0 && th >= 20));
        self.card_title.set_text("Local User Clone".fg(t.text).bold());
        self.card_sub.set_text("Learns your style privately on-device — pick the tier matching your machine.".fg(t.subtext0));
        for r in &self.option_rows { r.hide(); }
        let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
        for (i, p) in presets.iter().enumerate() {
            let active = *p == w.clone_preset;
            let (tag, col) = if active { ("● Active", t.green) } else if *p == CloneTunePreset::Feather { ("Recommended", t.accent) } else { ("", t.overlay0) };
            self.option_rows[i].set(t, i == w.clone_cursor, pad_x, pad_y, show_desc, false, cap_first(p.label()), tag, col, strip_preset_prefix(p.description(), p.label()));
        }
    }

    fn sync_install(&self, w: &SetupWizardState, t: &Theme, tw: u16, th: u16) {
        let pad_x = if tw < 86 { 2 } else { 3 };
        let pad_y = u32::from(th >= 34);
        self.options_box.gap(u32::from(pad_y == 0 && th >= 20));
        let show_desc = th >= 25;
        let sep = th >= 28;
        let spin = SPINNER[w.spinner_tick % SPINNER.len()];
        self.card_title.set_text("Local Runtime & Dependencies".fg(t.text).bold());
        self.card_sub.set_text("Verify host tools and optional local runtime components.".fg(t.subtext0));
        let mut sp: Vec<Span<'static>> = Vec::new();
        let items = w.readiness.checklist_lines();
        for (idx, item) in items.iter().enumerate() {
            let ok = item.starts_with("[x]");
            let (sym, col) = if ok { ("✓", t.green) } else if w.bootstrapping { (spin, t.accent) } else { ("○", t.yellow) };
            let nl = if idx + 1 < items.len() || !w.bootstrap_log.is_empty() { "\n" } else { "" };
            sp.push(format!("  {sym} {}{nl}", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")).fg(col));
        }
        if !w.bootstrap_log.is_empty() {
            sp.push("\n".into());
            for (idx, l) in w.bootstrap_log.iter().enumerate() {
                let nl = if idx + 1 < w.bootstrap_log.len() { "\n" } else { "" };
                sp.push(format!("  › {l}{nl}").fg(t.overlay0));
            }
        }
        let max_h = (th.saturating_sub(if th < 35 { 14 } else { 25 })).clamp(5, 11) as usize;
        let content_lines = items.len() + if w.bootstrap_log.is_empty() { 0 } else { w.bootstrap_log.len() + 1 };
        let scroll_h = content_lines.clamp(5, max_h) as u32;
        self.install_scroll.height(scroll_h);
        self.install_text.set_text(sp);
        for r in &self.option_rows { r.hide(); }
        if w.bootstrapping {
            self.option_rows[0].set(t, true, pad_x, pad_y, show_desc, sep, format!("{spin} Installing local dependencies & RAG model…"), "Running", t.yellow, "Running in background — safe to close and continue later");
        } else if !w.readiness.is_complete() {
            let desc = if w.rustxng_enabled { "Downloads local RAG embedder, RustXNG search, and clone runtime" } else { "Downloads local RAG embedder and clone runtime" };
            self.option_rows[0].set(t, true, pad_x, pad_y, show_desc, sep, "Install missing components", "Recommended", t.accent, desc);
        }
    }

    fn sync_summary(&self, w: &SetupWizardState, t: &Theme) {
        let (lbl, col) = if w.readiness.is_complete() { ("Ready to Launch Mochi", t.green) } else { ("Setup Saved — Ready to Launch", t.accent) };
        self.card_title.set_text(lbl.fg(col).bold());
        self.card_sub.set_text("Review your active configuration below.".fg(t.subtext0));
        let chain = w.provider_priority.iter().map(|p| {
            let st = if w.is_provider_enabled(p) && w.has_cred_for(p) { "ON" } else { "OFF" };
            format!("{} ({st})", UserSettings::provider_label_for(p))
        }).collect::<Vec<_>>().join("  →  ");
        self.summary_text.set_text(vec![
            "  Providers     ".fg(t.subtext0), format!("{chain}\n").fg(t.green).bold(),
            "  Companion  ".fg(t.subtext0), format!("{}\n", w.display_name_for_model(&w.companion_model)).fg(t.text),
            "  Specifier     ".fg(t.subtext0), format!("{}\n", w.display_name_for_model(&w.specifier_model)).fg(t.text),
            "  Executor      ".fg(t.subtext0), format!("{}\n", w.display_name_for_model(&w.executor_model)).fg(t.text),
            "  Decider       ".fg(t.subtext0), format!("{} ({:?})\n", w.display_name_for_model(&w.decider_model), w.decider_kind).fg(t.blue),
            "  Web Research  ".fg(t.subtext0), format!("{}\n", w.display_name_for_model(&w.research_model)).fg(t.text),
            "  Web Search    ".fg(t.subtext0), format!("{}\n", w.active_search_summary()).fg(t.blue),
            "  Clone Tier    ".fg(t.subtext0), cap_first(w.clone_preset.label()).fg(t.accent),
        ]);
    }

    fn sync_footer(&self, w: &SetupWizardState, t: &Theme) {
        let pairs: &[(&str, &str)] = match w.step {
            WizardStep::ProviderKey if w.is_editing_key() => &[("enter", "save"), ("esc", "back")],
            WizardStep::ProviderKey if w.oauth_in_progress => &[("esc", "cancel sign-in")],
            WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => &[("↑/↓", "move"), ("enter", "select"), ("esc", "back")],
            WizardStep::ProviderKey => &[("↑/↓", "move"), ("shift+↑/↓", "reorder"), ("enter", "select"), ("→", "next"), ("esc", "close")],
            WizardStep::Models if !w.model_search.is_empty() => &[("type", "filter"), ("↑/↓", "select"), ("tab", "role"), ("enter", "assign"), ("esc", "clear")],
            WizardStep::Models => &[("type", "filter"), ("↑/↓", "select"), ("tab", "role"), ("enter", "assign"), ("←/→", "step"), ("esc", "close")],
            WizardStep::Search if w.is_editing_key() => &[("enter", "save"), ("esc", "back")],
            WizardStep::Search if w.search_view == ProviderSubView::Configure => &[("↑/↓", "move"), ("enter", "select"), ("esc", "back")],
            WizardStep::Search => &[("↑/↓", "move"), ("enter", "configure / toggle"), ("←/→", "step"), ("esc", "close")],
            WizardStep::CloneTune => &[("↑/↓", "move"), ("enter", "select"), ("←/→", "step"), ("esc", "close")],
            WizardStep::Install if w.bootstrapping => &[("esc", "close")],
            WizardStep::Install if w.readiness.is_complete() => &[("←/→", "step"), ("esc", "close")],
            WizardStep::Install => &[("enter", "install"), ("←/→", "step"), ("esc", "close")],
            WizardStep::Summary => &[("enter", "launch"), ("←", "prev"), ("esc", "close")],
        };
        self.footer.set_text(t.keycap_spans(pairs));
    }

    pub fn option_row_views(&self) -> Vec<View> {
        self.option_rows.iter().map(|r| r.row.clone()).collect()
    }

    pub fn focus_active(&self, w: &SetupWizardState) {
        if w.is_editing_key() { self.key_input.focus(); }
        else if w.is_filtering_models() { self.model_search_input.focus(); }
    }
}
