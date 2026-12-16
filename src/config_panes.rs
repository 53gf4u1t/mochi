//! Unified interactive configuration pane shared by BOTH Setup Wizard and inline Settings.
//! Single source of truth for Providers, Profiles & Models, Web Search, Local Clone, and Runtime.

use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, UserSettings};
use crate::model_picker::ModelPickerWidget;
use crate::setup_wizard::{
    MAX_WIZARD_CARDS, ProfileAction, ProfileSubView, ProviderAction, ProviderSubView,
    SetupWizardState,
};
use crate::theme::Theme;
use crate::tui_components::{OptionRow, RowBadge, cap_first, strip_preset_prefix};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigPaneKind {
    Providers,
    Profiles,
    Search,
    Extensions,
    Clone,
    Runtime,
}

/// Optional Settings-only inline rows appended cleanly inside the shared pane.
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineExtras<'a> {
    pub clone_paused: Option<bool>,
    pub footnote: Option<&'a str>,
    pub hide_title: bool,
}

/// Single reusable OpenTUI configuration pane mounted inside Setup Wizard AND Settings.
pub struct ConfigPaneWidget {
    pub root: View,
    pub header_group: View,
    pub card_title: Text,
    pub card_sub: Text,
    pub options_box: View,
    option_rows: Vec<OptionRow>,
    pub key_box: View,
    pub key_input: Input,
    pub picker: ModelPickerWidget,
    pub install_scroll: ScrollBox,
    install_text: Text,
    pub footnote: Text,
}

impl ConfigPaneWidget {
    pub fn new(app: &App, t: &Theme) -> Self {
        let card_title = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word).shrink(0.0);
        let card_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word).shrink(0.0);
        let header_group = View::new(app)
            .gap(0)
            .margin_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .child(&card_title)
            .child(&card_sub);

        let install_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let install_scroll = ScrollBox::new(app)
            .sticky(true)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.mantle)
            .scroll_acceleration(MacOsScroll::default())
            .height(7)
            .visible(false);
        install_scroll.add(&install_text);

        let option_rows: Vec<OptionRow> = (0..MAX_WIZARD_CARDS).map(|_| OptionRow::new(app, t)).collect();
        let mut options_box = View::new(app).gap(1).visible(false);
        for r in &option_rows {
            options_box = options_box.child(&r.row);
        }

        let key_input = Input::new(app)
            .placeholder("Paste or type API key…")
            .bind("ctrl+v", EditorAction::Paste);
        let key_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.surface0)
            .padding_x(3)
            .padding_y(1)
            .visible(false)
            .child(&key_input);

        let picker = ModelPickerWidget::new(app, t);
        picker.root.visible(false);

        let footnote = Text::new(app, "")
            .fg(t.overlay0)
            .margin_edge(Edge::Top, 1)
            .wrap(WrapMode::Word)
            .shrink(0.0)
            .visible(false);

        let root = View::new(app)
            .gap(0)
            .shrink(0.0)
            .child(&header_group)
            .child(&install_scroll)
            .child(&options_box)
            .child(&key_box)
            .child(&picker.root)
            .child(&footnote);

        Self {
            root,
            header_group,
            card_title,
            card_sub,
            options_box,
            option_rows,
            key_box,
            key_input,
            picker,
            install_scroll,
            install_text,
            footnote,
        }
    }

    pub fn option_row_views(&self) -> Vec<View> {
        self.option_rows.iter().map(|r| r.row.clone()).collect()
    }

    pub fn focus_active(&self, w: &SetupWizardState) {
        if w.is_editing_text() {
            self.key_input.focus();
        } else if w.is_filtering_models() {
            self.picker.search_input.focus();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        &self,
        kind: ConfigPaneKind,
        w: &SetupWizardState,
        t: &Theme,
        focused: bool,
        avail_w: usize,
        avail_h: u16,
        extras: InlineExtras<'_>,
    ) {
        let show_opts = match kind {
            ConfigPaneKind::Providers => w.provider_view != ProviderSubView::EditKey,
            ConfigPaneKind::Profiles => matches!(w.profile_view, ProfileSubView::List | ProfileSubView::Configure),
            ConfigPaneKind::Search => w.search_view != ProviderSubView::EditKey,
            ConfigPaneKind::Extensions | ConfigPaneKind::Clone | ConfigPaneKind::Runtime => true,
        };
        let show_key = match kind {
            ConfigPaneKind::Providers => w.provider_view == ProviderSubView::EditKey,
            ConfigPaneKind::Search => w.search_view == ProviderSubView::EditKey,
            ConfigPaneKind::Profiles => matches!(w.profile_view, ProfileSubView::Create | ProfileSubView::Rename),
            _ => false,
        };
        let show_picker = kind == ConfigPaneKind::Profiles && w.profile_view == ProfileSubView::EditModels;

        self.card_title.visible(!extras.hide_title);
        self.header_group.margin_edge(Edge::Bottom, u32::from(avail_h >= 10));
        self.options_box.visible(show_opts).gap(u32::from(avail_h >= 10));
        self.key_box
            .visible(show_key)
            .bg(t.surface0)
            .border_color(if focused { t.accent } else { t.surface1 });
        self.picker.root.visible(show_picker);
        self.install_scroll.visible(kind == ConfigPaneKind::Runtime);
        if !show_opts {
            for r in &self.option_rows {
                r.hide();
            }
        }

        if let Some(note) = extras.footnote.filter(|s| !s.is_empty() && !show_picker) {
            self.footnote.set_text(note.to_string().fg(t.overlay0)).visible(true);
        } else {
            self.footnote.visible(false);
        }

        match kind {
            ConfigPaneKind::Providers => self.sync_providers(w, t, focused, avail_w, avail_h),
            ConfigPaneKind::Profiles => self.sync_profiles(w, t, focused, avail_w, avail_h),
            ConfigPaneKind::Search => self.sync_search(w, t, focused, avail_w, avail_h),
            ConfigPaneKind::Extensions => self.sync_extensions_pane(w, t, focused, avail_w, avail_h),
            ConfigPaneKind::Clone => self.sync_clone(w, t, focused, avail_w, avail_h, extras.clone_paused),
            ConfigPaneKind::Runtime => self.sync_runtime(w, t, focused, avail_w, avail_h),
        }
    }

    fn sync_providers(&self, w: &SetupWizardState, t: &Theme, focused: bool, avail_w: usize, avail_h: u16) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 20;
        match w.provider_view {
            ProviderSubView::List => {
                self.card_title.set_text("Providers".fg(t.text).bold());
                self.card_sub.set_text("Connect OpenCode, OpenRouter, or FreeLLMApi. Each role model routes directly to its provider.".fg(t.subtext0));
                for (i, prov) in UserSettings::ALL_PROVIDERS.iter().enumerate() {
                    let has_cred = w.has_cred_for(prov);
                    let badge = if has_cred {
                        RowBadge::Pill("Connected", t.green)
                    } else {
                        RowBadge::Muted("Not signed in")
                    };
                    let desc = if has_cred {
                        if *prov == "freellmapi" {
                            format!("{} · {}", w.auth_summary_for(prov), w.freellmapi_url)
                        } else {
                            w.auth_summary_for(prov)
                        }
                    } else if *prov == "opencode" {
                        "Choose browser OAuth or an API key".into()
                    } else if *prov == "freellmapi" {
                        format!("Local free-tier gateway ({}) · exposes Auto model", w.freellmapi_url)
                    } else {
                        "Add your OpenRouter API key".into()
                    };
                    self.option_rows[i].set(
                        t,
                        w.provider_cursor == i,
                        focused,
                        pad_x,
                        show_desc,
                        false,
                        UserSettings::provider_label_for(prov),
                        badge,
                        desc,
                    );
                }
            }
            ProviderSubView::Configure => {
                let prov = w.editing_provider.as_str();
                let lbl = UserSettings::provider_label_for(prov);
                let actions = w.provider_actions();
                let (has_cred, is_oauth, mask) = (w.has_cred_for(prov), w.is_oauth_for(prov), w.key_mask_for(prov));
                self.card_title.set_text(format!("Providers  ›  {lbl}").fg(t.text).bold());
                let sub = if prov == "opencode" {
                    format!(
                        "{}  ·  Choose one method (setting one replaces the other)",
                        if has_cred { format!("● {}", w.auth_summary_for(prov)) } else { "○ Not signed in".into() }
                    )
                } else if has_cred {
                    format!("● {}", w.auth_summary_for(prov))
                } else {
                    "○ Not signed in".into()
                };
                self.card_sub.set_text(sub.fg(t.subtext0));
                let spin = SPINNER[w.spinner_tick % SPINNER.len()];
                let oauth_prompt = w.oauth_prompt.as_deref().unwrap_or("Approve sign-in in your browser");
                let oauth_acct = mask.strip_prefix("OAuth (").and_then(|s| s.strip_suffix(')')).unwrap_or(mask);
                for (i, act) in actions.into_iter().enumerate().take(MAX_WIZARD_CARDS) {
                    let (title, badge, desc): (String, RowBadge<'_>, String) = match act {
                        ProviderAction::OAuthLogin if w.oauth_in_progress => (
                            format!("{spin} Waiting for browser approval…"),
                            RowBadge::Pill("Waiting", t.yellow),
                            oauth_prompt.into(),
                        ),
                        ProviderAction::OAuthLogin if is_oauth => (
                            "Sign in with browser (OAuth)".into(),
                            RowBadge::Pill("Active", t.green),
                            format!("Account: {oauth_acct} · select to re-authenticate"),
                        ),
                        ProviderAction::OAuthLogin if has_cred => (
                            "Sign in with browser (OAuth)".into(),
                            RowBadge::Pill("Switch", t.blue),
                            "Replaces your OpenCode API key with browser OAuth".into(),
                        ),
                        ProviderAction::OAuthLogin => (
                            "Sign in with browser (OAuth)".into(),
                            RowBadge::Pill("Recommended", t.accent),
                            "Authenticate via OpenCode Console (saved 0600)".into(),
                        ),
                        ProviderAction::EditKey if has_cred && !is_oauth => (
                            "Set or update API key".into(),
                            RowBadge::Pill("Active", t.green),
                            format!("Current key: {mask} (stored 0600)"),
                        ),
                        ProviderAction::EditKey if prov == "opencode" && is_oauth => (
                            "Use API key instead".into(),
                            RowBadge::Pill("Switch", t.yellow),
                            "Replaces browser OAuth with an OpenCode API key".into(),
                        ),
                        ProviderAction::EditKey => (
                            "Set or update API key".into(),
                            RowBadge::Muted("Not set"),
                            "Paste your API key directly (stored 0600)".into(),
                        ),
                        ProviderAction::EditEndpoint => (
                            "Set endpoint URL".into(),
                            RowBadge::Muted("Local"),
                            format!("Current: {} (default http://127.0.0.1:31415)", w.freellmapi_url),
                        ),
                        ProviderAction::SignOut => (
                            if is_oauth { "Sign out (OAuth)".into() } else { "Remove API key".into() },
                            RowBadge::Pill("Remove", t.red),
                            "Delete saved credential from local auth store".into(),
                        ),
                        ProviderAction::ToggleEnabled => continue,
                    };
                    self.option_rows[i].set(t, w.action_cursor == i, focused, pad_x, show_desc, false, title, badge, desc);
                }
            }
            ProviderSubView::EditKey => {
                let lbl = UserSettings::provider_label_for(&w.editing_provider);
                if w.editing_endpoint {
                    self.card_title.set_text(format!("{lbl}  ›  Endpoint URL").fg(t.text).bold());
                    self.card_sub.set_text("Base URL of your FreeLLMApi gateway (default: http://127.0.0.1:31415).".fg(t.subtext0));
                    self.key_input.placeholder("http://127.0.0.1:31415");
                } else {
                    self.card_title.set_text(format!("{lbl}  ›  API Key").fg(t.text).bold());
                    self.card_sub.set_text("Paste or type your API key below. Stored locally in 0600 auth.json.".fg(t.subtext0));
                    self.key_input.placeholder("Paste or type API key…");
                }
                if self.key_input.value() != w.api_key_input {
                    self.key_input.set_value(&w.api_key_input);
                }
            }
        }
    }

    fn sync_profiles(
        &self,
        w: &SetupWizardState,
        t: &Theme,
        focused: bool,
        avail_w: usize,
        avail_h: u16,
    ) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 22;
        let fb = w.picker.fallback_provider.as_str();
        match w.profile_view {
            ProfileSubView::List => {
                self.card_title.set_text("Profiles".fg(t.text).bold());
                self.card_sub.set_text("Named model sets across any connected provider. Switch profiles anytime.".fg(t.subtext0));
                let active_name = w.active_profile_name();
                let total = w.profile_list_len();
                let max_slots = MAX_WIZARD_CARDS;
                let start = if total <= max_slots {
                    0
                } else {
                    let cur = w.profile_cursor.min(total - 1);
                    cur.saturating_sub(max_slots - 1).min(total - max_slots)
                };
                let visible_n = total.saturating_sub(start).min(max_slots);
                for (slot, row) in self.option_rows.iter().enumerate().take(visible_n) {
                    let idx = start + slot;
                    let selected = w.profile_cursor == idx;
                    if let Some((name, prof)) = w.picker.profiles.get(idx) {
                        let is_active = name.eq_ignore_ascii_case(&active_name);
                        let provs = prof
                            .providers_used(fb)
                            .into_iter()
                            .map(UserSettings::provider_label_for)
                            .collect::<Vec<_>>()
                            .join(" + ");
                        let desc = format!(
                            "Comp: {}  ·  Exec: {}",
                            w.display_name_for_model(&prof.companion_model),
                            w.display_name_for_model(&prof.executor_model),
                        );
                        if is_active {
                            row.set(t, selected, focused, pad_x, show_desc, false, name.clone(), RowBadge::Pill("Active", t.green), desc);
                        } else {
                            row.set(t, selected, focused, pad_x, show_desc, false, name.clone(), RowBadge::Muted(&provs), desc);
                        }
                    } else if idx == w.picker.profiles.len() {
                        row.set(
                            t,
                            selected,
                            focused,
                            pad_x,
                            show_desc,
                            slot > 0 && avail_h >= 28,
                            "+ Create new profile",
                            RowBadge::None,
                            "Add a named profile with its own role models",
                        );
                    }
                }
            }
            ProfileSubView::Configure => {
                let actions = w.profile_actions();
                let is_active = w.editing_profile_is_active();
                let prof = w.editing_profile_data().cloned().unwrap_or_else(|| w.picker.to_profile());
                let provs = prof
                    .providers_used(fb)
                    .into_iter()
                    .map(UserSettings::provider_label_for)
                    .collect::<Vec<_>>()
                    .join(" + ");
                self.card_title.set_text(format!("Profiles  ›  {}", w.editing_profile).fg(t.text).bold());
                self.card_sub.set_text(
                    format!("{}  ·  {provs}", if is_active { "● Active profile" } else { "○ Inactive profile" }).fg(t.subtext0),
                );
                let models_desc = format!(
                    "Comp: {}  ·  Exec: {}",
                    w.display_name_for_model(&prof.companion_model),
                    w.display_name_for_model(&prof.executor_model),
                );
                for (i, act) in actions.into_iter().enumerate().take(MAX_WIZARD_CARDS) {
                    let (title, badge, desc): (&str, RowBadge<'_>, String) = match act {
                        ProfileAction::SetActive => (
                            "Set as active profile",
                            RowBadge::Pill("Activate", t.green),
                            "Use this profile's models across Mochi".into(),
                        ),
                        ProfileAction::EditModels => (
                            "Change models",
                            RowBadge::Pill("6 roles", t.blue),
                            models_desc.clone(),
                        ),
                        ProfileAction::Rename => (
                            "Rename profile",
                            RowBadge::Muted("Edit"),
                            "Change this profile's name".into(),
                        ),
                        ProfileAction::Delete => (
                            "Delete profile",
                            RowBadge::Pill("Delete", t.red),
                            "Remove this profile from saved settings".into(),
                        ),
                    };
                    self.option_rows[i].set(t, w.profile_action_cursor == i, focused, pad_x, show_desc, false, title, badge, desc);
                }
            }
            ProfileSubView::EditModels => {
                let d_mode = if w.picker.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
                let provs_lbl = w
                    .catalog_providers()
                    .iter()
                    .map(|p| UserSettings::provider_label_for(p))
                    .collect::<Vec<_>>()
                    .join(" + ");
                let cat = if w.picker.catalog_live {
                    format!("{} live", w.picker.catalog.len())
                } else {
                    format!("{} cached · loading…", w.picker.catalog.len())
                };
                self.card_title.set_text(format!("Profiles  ›  {}  ·  Models ({cat})", w.editing_profile).fg(t.text).bold());
                self.card_sub.set_text(format!("{provs_lbl}  ·  Decider: {d_mode}").fg(t.subtext0));
                let list_h = avail_h.saturating_sub(11).clamp(4, 15) as u32;
                self.picker.sync(&w.picker, t, avail_w, list_h);
            }
            ProfileSubView::Create => {
                self.card_title.set_text("Profiles  ›  New Profile".fg(t.text).bold());
                self.card_sub.set_text("Enter a name for your new profile (letters, numbers, hyphens, underscores).".fg(t.subtext0));
                self.key_input.placeholder("e.g. fast-free, coding, hybrid…");
                if self.key_input.value() != w.profile_name_input {
                    self.key_input.set_value(&w.profile_name_input);
                }
            }
            ProfileSubView::Rename => {
                self.card_title.set_text(format!("Profiles  ›  Rename '{}'", w.editing_profile).fg(t.text).bold());
                self.card_sub.set_text("Enter a new name for this profile.".fg(t.subtext0));
                self.key_input.placeholder("New profile name…");
                if self.key_input.value() != w.profile_name_input {
                    self.key_input.set_value(&w.profile_name_input);
                }
            }
        }
    }

    fn sync_search(&self, w: &SetupWizardState, t: &Theme, focused: bool, avail_w: usize, avail_h: u16) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 24;
        let pad_y = avail_h >= 42;
        match w.search_view {
            ProviderSubView::List => {
                self.card_title.set_text("Web Search & Fetch".fg(t.text).bold());
                self.card_sub.set_text("Choose which search engines to enable. Local RustXNG stays off unless enabled.".fg(t.subtext0));
                let tf_key = w.search_has_key(0);
                let tf_badge = if w.tinyfish_enabled && tf_key {
                    RowBadge::Pill("Enabled", t.green)
                } else if !w.tinyfish_enabled {
                    RowBadge::Muted("Disabled")
                } else {
                    RowBadge::Pill("Free · Recommended", t.teal)
                };
                let tf_desc = if tf_key {
                    format!("Free 12k searches + 1k JS fetches/day · key {}", w.tinyfish_key_mask)
                } else {
                    "Free 12k searches/day + 1k JS/Cloudflare fetches/day (add free API key)".into()
                };
                self.option_rows[0].set(t, w.search_cursor == 0, focused, pad_x, show_desc, pad_y, "TinyFish", tf_badge, tf_desc);

                let fc_key = w.search_has_key(1);
                let fc_active = w.is_firecrawl_active();
                let fc_badge = if fc_active && fc_key {
                    RowBadge::Pill("Enabled", t.green)
                } else if fc_active {
                    RowBadge::Pill("Keyless", t.green)
                } else if w.firecrawl_enabled == Some(false) {
                    RowBadge::Muted("Disabled")
                } else {
                    RowBadge::Muted("Optional")
                };
                let fc_desc = if fc_key {
                    format!("Search + JS/PDF/DOCX Markdown scrape · key {}", w.firecrawl_key_mask)
                } else if fc_active {
                    "Keyless mode enabled · search + JS/PDF/DOCX scrape (add key for higher limits)".into()
                } else {
                    "Search + JS/PDF/DOCX Markdown scrape (enable keyless or add firecrawl.dev key)".into()
                };
                self.option_rows[1].set(t, w.search_cursor == 1, focused, pad_x, show_desc, pad_y, "Firecrawl", fc_badge, fc_desc);

                let exa_key = w.search_has_key(2);
                let ex_badge = if w.exa_enabled && exa_key {
                    RowBadge::Pill("Enabled", t.green)
                } else if !w.exa_enabled {
                    RowBadge::Muted("Disabled")
                } else {
                    RowBadge::Muted("Optional")
                };
                let ex_desc = if exa_key {
                    format!("Semantic & entity search (papers, companies, fresh) · key {}", w.exa_key_mask)
                } else {
                    "Semantic & entity search (papers, companies, people, fresh)".into()
                };
                self.option_rows[2].set(t, w.search_cursor == 2, focused, pad_x, show_desc, pad_y, "Exa", ex_badge, ex_desc);

                let fl_key = w.search_has_key(3);
                let fl_badge = if w.freellmapi_search_enabled && fl_key {
                    RowBadge::Pill("Enabled", t.green)
                } else if !w.freellmapi_search_enabled {
                    RowBadge::Muted("Off")
                } else {
                    RowBadge::Muted("Needs key")
                };
                let fl_desc = if fl_key {
                    "Unified search via FreeLLMApi key · direct keys unlock richer filters"
                } else {
                    "Connect FreeLLMApi in Providers to enable · direct keys add richer filters"
                };
                self.option_rows[3].set(t, w.search_cursor == 3, focused, pad_x, show_desc, pad_y, "FreeLLMApi", fl_badge, fl_desc);

                let rx_badge = if w.rustxng_enabled && w.readiness.rustxng_installed {
                    RowBadge::Pill("Ready", t.green)
                } else if w.rustxng_enabled {
                    RowBadge::Pill("Lazy", t.yellow)
                } else {
                    RowBadge::Muted("Off")
                };
                let rx_desc = if w.rustxng_enabled {
                    "Local zero-key metasearch — installs lazily on first use or in Runtime"
                } else {
                    "Local zero-key metasearch — select to enable lazy installation"
                };
                self.option_rows[4].set(t, w.search_cursor == 4, focused, pad_x, show_desc, pad_y, "RustXNG (Local)", rx_badge, rx_desc);
            }
            ProviderSubView::Configure => {
                let lbl = w.search_engine_label();
                let (enabled, mask) = match w.search_cursor {
                    0 => (w.tinyfish_enabled, &w.tinyfish_key_mask),
                    1 => (w.is_firecrawl_active(), &w.firecrawl_key_mask),
                    _ => (w.exa_enabled, &w.exa_key_mask),
                };
                let has_key = w.search_has_key(w.search_cursor);
                self.card_title.set_text(format!("Web Search  ›  {lbl}").fg(t.text).bold());
                self.card_sub.set_text(
                    format!(
                        "{}  ·  {}",
                        if has_key {
                            format!("API key ({mask})")
                        } else if w.search_cursor == 1 && enabled {
                            "Keyless tier".into()
                        } else {
                            "No API key set".into()
                        },
                        if enabled { "Enabled" } else { "Disabled" }
                    )
                    .fg(t.subtext0),
                );
                for (i, act) in w.search_actions().into_iter().enumerate() {
                    let (title, badge, desc): (String, RowBadge<'_>, String) = match act {
                        ProviderAction::EditKey if has_key => (
                            "Set or update API key".into(),
                            RowBadge::Pill("Active", t.green),
                            format!("Current key: {mask}"),
                        ),
                        ProviderAction::EditKey => (
                            "Set API key".into(),
                            RowBadge::Muted("Not set"),
                            match w.search_cursor {
                                0 => "Free key from tinyfish.ai (or TINYFISH_API_KEY env)".into(),
                                1 => "Key from firecrawl.dev (or FIRECRAWL_API_KEY env; optional for keyless)".into(),
                                _ => "Key from exa.ai (or EXA_API_KEY env)".into(),
                            },
                        ),
                        ProviderAction::ToggleEnabled => (
                            if enabled { format!("Disable {lbl}") } else { format!("Enable {lbl}") },
                            if enabled { RowBadge::Pill("ON", t.green) } else { RowBadge::Pill("OFF", t.yellow) },
                            "Include or exclude this engine from web search & fetch routing".into(),
                        ),
                        _ => (
                            "Remove API key".into(),
                            RowBadge::Pill("Remove", t.red),
                            "Clear saved API key from local config".into(),
                        ),
                    };
                    self.option_rows[i].set(t, w.search_action_cursor == i, focused, pad_x, show_desc, false, title, badge, desc);
                }
            }
            ProviderSubView::EditKey => {
                let lbl = w.search_engine_label();
                self.card_title.set_text(format!("Web Search  ›  {lbl} API Key").fg(t.text).bold());
                self.card_sub.set_text("Paste or type your API key below. Stored locally in 0600 config.json.".fg(t.subtext0));
                self.key_input.placeholder("Paste or type API key…");
                if self.key_input.value() != w.api_key_input {
                    self.key_input.set_value(&w.api_key_input);
                }
            }
        }
    }

    fn sync_extensions_pane(
        &self,
        w: &SetupWizardState,
        t: &Theme,
        focused: bool,
        avail_w: usize,
        avail_h: u16,
    ) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let narrow = avail_w < 78;
        // Keep all 6 rows + footnote comfortably above the fold without vertical scroll on 160x44.
        let show_desc = avail_h >= 40;
        self.options_box.gap(u32::from(avail_h >= 16));
        self.card_title.set_text("Extensions  ·  Sources & Policy".fg(t.text).bold());
        let sub = if narrow {
            "Mochi evolves its own extensions; shared folders are optional."
        } else {
            "Mochi builds and evolves its own multi-agent skills, MCPs & plugins. Shared folders are optional, stay read-only, and single-agent skills may be suboptimal until adapted."
        };
        self.card_sub.set_text(sub.fg(t.subtext0));

        let ext = &w.extensions;
        let sep_policy = avail_h >= 20;
        let rows: [(String, RowBadge<'_>, &'static str, bool); 6] = [
            (
                if show_desc {
                    "Shared Agent Skills".into()
                } else {
                    "Shared Agent Skills  ·  ~/.agents/skills".into()
                },
                if ext.sync_user_agents_skills { RowBadge::Pill("Synced", t.green) } else { RowBadge::Muted("Off") },
                "~/.agents/skills · read-only mirror into Mochi's git repo",
                false,
            ),
            (
                if show_desc {
                    "Project Shared Skills".into()
                } else {
                    "Project Shared Skills  ·  .agents / .claude".into()
                },
                if ext.sync_project_shared_skills { RowBadge::Pill("Synced", t.green) } else { RowBadge::Muted("Off") },
                ".agents/skills & .claude/skills · read-only mirror",
                false,
            ),
            (
                if show_desc {
                    "Project MCP Config".into()
                } else {
                    "Project MCP Config  ·  .mcp.json".into()
                },
                if ext.sync_project_mcp { RowBadge::Pill("Synced", t.green) } else { RowBadge::Muted("Off") },
                "Workspace .mcp.json servers · trust-gated before launch",
                false,
            ),
            (
                if show_desc {
                    "External Plugins & Skills".into()
                } else {
                    "External Plugins & Skills  ·  Claude / Codex".into()
                },
                if ext.sync_external_plugins { RowBadge::Pill("Synced", t.green) } else { RowBadge::Muted("Off") },
                "~/.claude/plugins & ~/.codex/skills · read-only mirror",
                false,
            ),
            (
                if show_desc {
                    "Self-Improving Extensions".into()
                } else if narrow {
                    "Self-Improving Extensions  ·  auto-evolve".into()
                } else {
                    "Self-Improving Extensions  ·  promote verified & revert regressions".into()
                },
                if ext.auto_evolve { RowBadge::Pill("Auto", t.teal) } else { RowBadge::Muted("Manual") },
                "Promote verified workflows and revert regressions automatically after runs",
                sep_policy,
            ),
            (
                if show_desc {
                    "Confirm New MCP Launches".into()
                } else if narrow {
                    "Confirm New MCP Launches  ·  host MCP guard".into()
                } else {
                    "Confirm New MCP Launches  ·  prompt on new/modified host MCPs".into()
                },
                if ext.confirm_new_mcps { RowBadge::Pill("Ask", t.peach) } else { RowBadge::Muted("Auto-trust") },
                "Prompt before launching newly added or modified host MCP servers",
                false,
            ),
        ];

        for (i, (title, badge, desc, sep_top)) in rows.into_iter().enumerate() {
            self.option_rows[i].set(
                t,
                w.ext_pane_cursor == i,
                focused,
                pad_x,
                show_desc,
                sep_top,
                title,
                badge,
                desc,
            );
        }
    }

    fn sync_clone(
        &self,
        w: &SetupWizardState,
        t: &Theme,
        focused: bool,
        avail_w: usize,
        avail_h: u16,
        clone_paused: Option<bool>,
    ) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 24;
        self.card_title.set_text("Local User Clone".fg(t.text).bold());
        self.card_sub.set_text("Learns your preferences privately on-device — choose the tier matching your machine.".fg(t.subtext0));
        let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
        for (i, p) in presets.iter().enumerate() {
            let active = *p == w.clone_preset;
            let badge = if active {
                RowBadge::Pill("Active", t.green)
            } else if *p == CloneTunePreset::Feather {
                RowBadge::Pill("Recommended", t.accent)
            } else {
                RowBadge::None
            };
            self.option_rows[i].set(
                t,
                i == w.clone_cursor,
                focused,
                pad_x,
                show_desc,
                false,
                cap_first(p.label()),
                badge,
                strip_preset_prefix(p.description(), p.label()),
            );
        }
        if let Some(paused) = clone_paused {
            let (title, badge, desc) = if paused {
                ("Resume background training", RowBadge::Pill("Paused", t.yellow), "Allow your local Clone to learn from new Q&A and verdicts")
            } else {
                ("Pause background training", RowBadge::Pill("Running", t.green), "Temporarily halt background fine-tuning steps")
            };
            self.option_rows[4].set(t, w.clone_cursor == 4, focused, pad_x, show_desc, avail_h >= 28, title, badge, desc);
        }
    }

    fn sync_runtime(&self, w: &SetupWizardState, t: &Theme, focused: bool, avail_w: usize, avail_h: u16) {
        for r in &self.option_rows { r.hide(); }
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 24;
        let spin = SPINNER[w.spinner_tick % SPINNER.len()];
        self.card_title.set_text("Local Runtime & Dependencies".fg(t.text).bold());
        self.card_sub.set_text("Verify host tools and local memory / Clone runtime components.".fg(t.subtext0));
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
                sp.push(format!("  › {l}{nl}").fg(t.overlay1));
            }
        }
        let max_h = avail_h.saturating_sub(12).clamp(5, 11) as usize;
        let content_lines = items.len() + if w.bootstrap_log.is_empty() { 0 } else { w.bootstrap_log.len() + 1 };
        let scroll_h = content_lines.clamp(5, max_h) as u32;
        self.install_scroll.height(scroll_h).scrollbar_colors(t.surface2, t.mantle);
        self.install_text.set_text(sp);
        if w.bootstrapping {
            self.option_rows[0].set(
                t,
                true,
                focused,
                pad_x,
                show_desc,
                true,
                format!("{spin} Installing local runtime & memory model…"),
                RowBadge::Pill("Running", t.yellow),
                "Running in background — this may take a minute",
            );
        } else if !w.readiness.is_complete() {
            let desc = if w.rustxng_enabled {
                "Downloads local memory embedder, RustXNG search, and Clone runtime"
            } else {
                "Downloads local memory embedder and Clone runtime"
            };
            self.option_rows[0].set(
                t,
                true,
                focused,
                pad_x,
                show_desc,
                true,
                "Install missing components",
                RowBadge::Pill("Recommended", t.accent),
                desc,
            );
        }
    }
}
