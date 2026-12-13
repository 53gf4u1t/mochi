//! Responsive centered-hero Setup Wizard: wraps the single shared `ConfigPaneWidget`
//! with Catppuccin rounded-bubble stepper pills and card chrome.

use crate::{
    banner::ASCII_LINES,
    config::{ModelRole, UserSettings},
    config_panes::{ConfigPaneKind, ConfigPaneWidget, InlineExtras},
    setup_wizard::{ProfileSubView, ProviderSubView, SetupWizardState, WizardStep},
    theme::Theme,
    tui_components::cap_first,
};
use opentui::prelude::*;

pub struct WizardPanel {
    app: App,
    pub root: View,
    hero_wrap: View,
    hero_full: View,
    hero_compact: Text,
    pub step_pills: [Text; 6],
    card: View,
    card_inner: View,
    pub pane: ConfigPaneWidget,
    summary_wrap: View,
    summary_title: Text,
    summary_sub: Text,
    summary_text: Text,
    footer: Text,
}

impl WizardPanel {
    pub fn new(app: &App, t: &Theme, _standalone: bool) -> Self {
        let logo = Text::new(app, format!("{}\n{}\n{}", ASCII_LINES[0], ASCII_LINES[1], ASCII_LINES[2]))
            .fg(t.accent)
            .bold();
        let tagline = Text::new(app, "Done right, not just done.").fg(t.subtext0);
        let hero_full = View::new(app).align_items(Align::Center).gap(0).child(&logo).child(&tagline);
        let hero_compact = Text::new(
            app,
            vec!["MOCHI".fg(t.accent).bold(), "  Done right, not just done.".fg(t.subtext0)],
        )
        .visible(false);
        let hero_wrap = View::new(app).align_items(Align::Center).child(&hero_full).child(&hero_compact);

        let step_pills = std::array::from_fn(|_| Text::new(app, "").fg(t.overlay1).shrink(0.0));
        let mut stepper = View::new(app)
            .row()
            .justify(Justify::Center)
            .align_items(Align::Center)
            .gap(2);
        for (i, pill) in step_pills.iter().enumerate() {
            if i > 0 {
                stepper = stepper.child(&Text::new(app, "·").fg(t.surface1));
            }
            stepper = stepper.child(pill);
        }

        let pane = ConfigPaneWidget::new(app, t);

        let summary_title = Text::new(app, "").fg(t.green).bold().wrap(WrapMode::Word).shrink(0.0);
        let summary_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word).shrink(0.0);
        let summary_hdr = View::new(app)
            .gap(0)
            .margin_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .child(&summary_title)
            .child(&summary_sub);
        let summary_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let summary_wrap = View::new(app)
            .gap(0)
            .visible(false)
            .child(&summary_hdr)
            .child(&summary_text);

        let card_inner = View::new(app)
            .bg(t.base)
            .padding_x(4)
            .padding_y(2)
            .gap(1)
            .child(&pane.root)
            .child(&summary_wrap);
        let card = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.crust)
            .width(Length::percent(88.0))
            .max_width(98)
            .shrink(0.0)
            .child(&card_inner);

        let footer = Text::new(app, "").fg(t.overlay1);
        let root = View::new(app)
            .bg(t.crust)
            .width(Length::percent(100.0))
            .height(Length::percent(100.0))
            .justify(Justify::Center)
            .align_items(Align::Center)
            .gap(1)
            .padding_x(2)
            .padding_y(1)
            .child(&hero_wrap)
            .child(&stepper)
            .child(&card)
            .child(&footer);

        Self {
            app: app.clone(),
            root,
            hero_wrap,
            hero_full,
            hero_compact,
            step_pills,
            card,
            card_inner,
            pane,
            summary_wrap,
            summary_title,
            summary_sub,
            summary_text,
            footer,
        }
    }

    pub fn sync(&self, w: &SetupWizardState, t: &Theme) {
        let (tw, th) = self.app.size();
        let micro = th < 20;
        let compact = th <= 26;
        let full_hero = th >= 36;
        let narrow = tw < 96;
        self.hero_full.visible(full_hero);
        self.hero_compact.visible(!full_hero && !micro);
        self.hero_wrap.visible(!micro);
        self.hero_wrap.margin_edge(Edge::Bottom, if th >= 42 { 2 } else if !compact { 1 } else { 0 });

        let card_px = if narrow { 2 } else { 4 };
        let card_py = if th >= 36 { 2 } else if !compact { 1 } else { 0 };
        self.root
            .bg(t.crust)
            .gap(u32::from(!compact))
            .padding_y(u32::from(th >= 30))
            .padding_x(if narrow { 1 } else { 3 });
        self.card
            .bg(t.crust)
            .border_color(t.surface1)
            .width(Length::percent(if narrow { 96.0 } else { 88.0 }));
        self.card_inner
            .bg(t.base)
            .padding_x(card_px)
            .padding_y(card_py)
            .gap(u32::from(!compact));

        let cur = w.step.index();
        for (i, step) in WizardStep::ALL.iter().enumerate() {
            if i == cur {
                self.step_pills[i].set_text(t.pill_spans(step.title(), t.crust, t.accent, t.crust));
            } else if i < cur {
                self.step_pills[i].set_text(format!("✓ {}", step.title()).fg(t.green));
            } else {
                self.step_pills[i].set_text(format!("○ {}", step.title()).fg(t.overlay1));
            }
        }

        let is_summary = w.step == WizardStep::Summary;
        self.pane.root.visible(!is_summary);
        self.summary_wrap.visible(is_summary);

        let card_w = ((tw as usize * if narrow { 96 } else { 88 }) / 100).min(98);
        let inner_w = card_w.saturating_sub(if narrow { 6 } else { 10 });
        let avail_h = th.saturating_sub(if full_hero { 14 } else { 9 });

        match w.step {
            WizardStep::ProviderKey => self.pane.sync(ConfigPaneKind::Providers, w, t, true, inner_w, avail_h, InlineExtras::default()),
            WizardStep::Profiles => self.pane.sync(ConfigPaneKind::Profiles, w, t, true, inner_w, avail_h, InlineExtras::default()),
            WizardStep::Search => self.pane.sync(ConfigPaneKind::Search, w, t, true, inner_w, avail_h, InlineExtras::default()),
            WizardStep::CloneTune => self.pane.sync(ConfigPaneKind::Clone, w, t, true, inner_w, avail_h, InlineExtras::default()),
            WizardStep::Install => self.pane.sync(ConfigPaneKind::Runtime, w, t, true, inner_w, avail_h, InlineExtras::default()),
            WizardStep::Summary => self.sync_summary(w, t),
        }
        self.sync_footer(w, t);
    }

    fn sync_summary(&self, w: &SetupWizardState, t: &Theme) {
        let (lbl, col) = if w.readiness.is_complete() {
            ("Ready to Launch Mochi", t.green)
        } else {
            ("Setup Saved — Ready to Launch", t.accent)
        };
        self.summary_title.set_text(lbl.fg(col).bold());
        self.summary_sub.set_text("Review your connected providers, active profile, and role models below.".fg(t.subtext0));
        let conn = w.connected_providers();
        let prov_summary = if conn.is_empty() {
            "None signed in".into()
        } else {
            conn.iter()
                .map(|p| format!("{} ({})", UserSettings::provider_label_for(p), w.key_mask_for(p)))
                .collect::<Vec<_>>()
                .join("  ·  ")
        };
        let prof = w.active_profile_name();
        self.summary_text.set_text(vec![
            "  Providers     ".fg(t.overlay1), format!("{prov_summary}\n").fg(t.green).bold(),
            "  Profile       ".fg(t.overlay1), format!("{prof}\n").fg(t.teal).bold(),
            "  Companion     ".fg(t.overlay1), format!("{}\n", w.display_name_for_model(w.model_for(ModelRole::Companion))).fg(t.text),
            "  Specifier     ".fg(t.overlay1), format!("{}\n", w.display_name_for_model(w.model_for(ModelRole::Specifier))).fg(t.text),
            "  Executor      ".fg(t.overlay1), format!("{}\n", w.display_name_for_model(w.model_for(ModelRole::Executor))).fg(t.text),
            "  Decider       ".fg(t.overlay1), format!("{} ({:?})\n", w.display_name_for_model(w.model_for(ModelRole::Decider)), w.decider_kind()).fg(t.blue),
            "  Web Research  ".fg(t.overlay1), format!("{}\n", w.display_name_for_model(w.model_for(ModelRole::Research))).fg(t.text),
            "  Web Search    ".fg(t.overlay1), format!("{}\n", w.active_search_summary()).fg(t.blue),
            "  Clone Tier    ".fg(t.overlay1), cap_first(w.clone_preset.label()).fg(t.accent),
        ]);
    }

    fn sync_footer(&self, w: &SetupWizardState, t: &Theme) {
        let pairs: &[(&str, &str)] = match w.step {
            WizardStep::ProviderKey if w.is_editing_key() => &[("enter", "save"), ("esc", "back")],
            WizardStep::ProviderKey if w.oauth_in_progress => &[("esc", "cancel sign-in")],
            WizardStep::ProviderKey if w.provider_view == ProviderSubView::Configure => &[("↑/↓", "move"), ("enter", "select"), ("esc", "back")],
            WizardStep::ProviderKey => &[("↑/↓", "move"), ("enter", "configure"), ("→", "next"), ("esc", "close")],
            WizardStep::Profiles if w.is_editing_profile_name() => &[("enter", "save"), ("esc", "back")],
            WizardStep::Profiles if w.profile_view == ProfileSubView::EditModels && !w.picker.search.is_empty() => &[("type", "filter"), ("↑/↓", "select"), ("tab", "role"), ("enter", "assign"), ("esc", "clear")],
            WizardStep::Profiles if w.profile_view == ProfileSubView::EditModels => &[("type", "filter"), ("↑/↓", "select"), ("tab", "role"), ("enter", "assign"), ("esc", "back")],
            WizardStep::Profiles if w.profile_view == ProfileSubView::Configure => &[("↑/↓", "move"), ("enter", "select"), ("esc", "back")],
            WizardStep::Profiles => &[("↑/↓", "move"), ("enter", "configure / create"), ("←/→", "step"), ("esc", "close")],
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
        self.pane.option_row_views()
    }

    pub fn focus_active(&self, w: &SetupWizardState) {
        self.pane.focus_active(w);
    }
}
