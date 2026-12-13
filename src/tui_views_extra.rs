//! Local Clone Lab view and completely redesigned inline Settings view (zero Wizard detours,
//! zero decorative icons, spacious pure-typography sidebar, rounded Catppuccin bubble cards).

use crate::config::{PERSONA_WRITING_GUIDE, UserSettings};
use crate::config_panes::{ConfigPaneKind, ConfigPaneWidget, InlineExtras};
use crate::ext_cli::format_badges;
use crate::ext_router::ExtensionsStore;
use crate::mcp_config::discover_mcp_servers;
use crate::session::SessionStore;
use crate::setup::{SetupReadiness, check_readiness};
use crate::skills::discover_skills;
use crate::theme::{Theme, ThemePalette, render_braille_chart};
use crate::tui_components::{KpiCard, OptionRow, RowBadge, SwatchCard, cap_first};
use crate::tui_state::{AppState, SettingsFocus};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::RefCell;
use std::time::{Duration, Instant};

/// Pure typographic section labels — zero numbers, zero decorative icons, ample right breathing room.
pub const SETTINGS_SECTIONS: [&str; 8] = [
    "Providers",
    "Profiles",
    "Web Search",
    "Local Clone",
    "Appearance",
    "Persona",
    "Extensions",
    "Runtime",
];

/// Local Clone Lab & Telemetry (4 rounded KPI cards + teal Braille EMA loss chart + Config/Health).
pub struct CloneView {
    app: App,
    pub root: View,
    kpis: [KpiCard; 4],
    chart_panel: View,
    chart_title: Text,
    chart_stats: Text,
    chart_text: Text,
    cfg_card: View,
    cfg_title: Text,
    cfg_text: Text,
    health_card: View,
    health_title: Text,
    health_text: Text,
    readiness_cache: RefCell<Option<(Instant, SetupReadiness)>>,
}

impl CloneView {
    pub fn new(app: &App, t: &Theme) -> Self {
        let kpis = [
            KpiCard::new(app, "Clone Base", t),
            KpiCard::new(app, "Tier & State", t),
            KpiCard::new(app, "EMA Loss", t),
            KpiCard::new(app, "Steps & RAM", t),
        ];
        let kpi_row = View::new(app)
            .row()
            .gap(2)
            .child(&kpis[0].card)
            .child(&kpis[1].card)
            .child(&kpis[2].card)
            .child(&kpis[3].card);

        let chart_title = Text::new(app, "Continuous QLoRA EMA Loss").fg(t.text).bold().shrink(0.0);
        let chart_stats = Text::new(app, "").fg(t.overlay1).shrink(0.0);
        let chart_hdr = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(2)
            .shrink(0.0)
            .child(&chart_title)
            .child(&chart_stats);
        let chart_text = Text::new(app, "").fg(t.teal);
        let chart_panel = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(1)
            .grow(1.0)
            .child(&chart_hdr)
            .child(&chart_text);

        let cfg_title = Text::new(app, "Training Configuration").fg(t.subtext0).bold().shrink(0.0);
        let cfg_text = Text::new(app, "").fg(t.text);
        let cfg_card = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(0)
            .height(7)
            .grow(1.2)
            .child(&cfg_title)
            .child(&cfg_text);

        let health_title = Text::new(app, "Local Runtime Health").fg(t.subtext0).bold().shrink(0.0);
        let health_text = Text::new(app, "").fg(t.text);
        let health_card = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(0)
            .height(7)
            .grow(1.0)
            .child(&health_title)
            .child(&health_text);

        let bottom = View::new(app).row().gap(2).child(&cfg_card).child(&health_card);
        let root = View::new(app)
            .gap(1)
            .padding_x(2)
            .grow(1.0)
            .visible(false)
            .child(&kpi_row)
            .child(&chart_panel)
            .child(&bottom);

        Self {
            app: app.clone(),
            root,
            kpis,
            chart_panel,
            chart_title,
            chart_stats,
            chart_text,
            cfg_card,
            cfg_title,
            cfg_text,
            health_card,
            health_title,
            health_text,
            readiness_cache: RefCell::new(None),
        }
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let base = s.settings.clone_model.rsplit('/').next().unwrap_or("Qwen3.5-2B").to_string();
        let loss_s = s.clone_metrics.ema_loss.map(|l| format!("{l:.4}")).unwrap_or_else(|| "warming".into());
        let preset_lbl = cap_first(&s.clone_metrics.preset);
        let (state_lbl, state_col) = match s.clone_metrics.state.as_str() {
            "waiting_data" => ("Waiting", t.teal),
            "idle" => ("Idle", t.green),
            "paused" => ("Paused", t.yellow),
            "training" => ("Training", t.green),
            other => (other, t.subtext1),
        };
        let (tw, th) = self.app.size();
        let compact = th < 30;
        let box_px = if tw < 96 { 2 } else { 3 };
        let kpi_px = if tw < 96 { 1 } else { 2 };

        let short_base = if tw < 96 {
            base.split('-').take(2).collect::<Vec<_>>().join("-")
        } else {
            base
        };
        self.kpis[0].sync(t, t.surface1, short_base, t.accent, kpi_px);
        self.kpis[1].sync(t, state_col, format!("{preset_lbl} · {state_lbl}"), state_col, kpi_px);
        self.kpis[2].sync(t, t.surface1, loss_s, t.teal, kpi_px);
        self.kpis[3].sync(
            t,
            t.surface1,
            format!("{} st · {} MB", s.clone_metrics.total_trained_steps, s.clone_metrics.mem_mb.unwrap_or(0)),
            t.blue,
            kpi_px,
        );

        self.chart_panel.bg(t.mantle).border_color(t.surface1).padding_x(box_px);
        self.chart_title.fg(t.text);
        self.chart_stats.set_text(
            format!(
                "{} examples  ·  {:.2} st/s",
                s.clone_metrics.examples,
                s.clone_metrics.ema_steps_per_sec.unwrap_or(0.0)
            )
            .fg(t.overlay1),
        );

        let bottom_h = if compact { 7 } else { 8 };
        self.cfg_card.bg(t.mantle).border_color(t.surface1).height(bottom_h).padding_x(box_px).padding_y(0).gap(0);
        self.health_card.bg(t.mantle).border_color(t.surface1).height(bottom_h).padding_x(box_px).padding_y(0).gap(0);
        self.cfg_title.fg(t.subtext0);
        self.health_title.fg(t.subtext0);

        let mut sp: Vec<Span<'static>> = Vec::new();
        if s.loss_history.is_empty() {
            sp.push(format!("{}\n\n", s.clone_metrics.message).fg(t.subtext0));
            sp.push("  No training steps yet — your Clone learns automatically as you answer questions and review verdicts.".fg(t.overlay1));
        } else {
            let (lo, hi) = s.loss_history.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.70, 1.50) };
            let root_px = if tw < 92 { 1 } else if tw >= 150 { 3 } else { 2 };
            let root_py = usize::from(th >= 26);
            let overhead_x = 2 * root_px + 2 + 2 * (box_px as usize) + 7;
            let overhead_y = 2 + 2 * root_py + 4 + (bottom_h as usize) + 8;
            let chart_cols = (tw as usize).saturating_sub(overhead_x).max(20);
            let chart_rows = (th as usize).saturating_sub(overhead_y).max(4);
            let rows = render_braille_chart(&s.loss_history, chart_cols, chart_rows);
            let total = rows.len().max(1);
            for (idx, row) in rows.into_iter().enumerate() {
                let axis = if idx == 0 {
                    format!("{hi:>4.2} ┤ ")
                } else if idx + 1 == total {
                    format!("{lo:>4.2} ┤ ")
                } else if idx == total / 2 {
                    format!("{:>4.2} ┤ ", (lo + hi) * 0.5)
                } else {
                    "     │ ".into()
                };
                sp.push(axis.fg(t.overlay0));
                let nl = if idx + 1 < total { "\n" } else { "" };
                sp.push(format!("{row}{nl}").fg(t.teal));
            }
        }
        self.chart_text.set_text(sp);

        let ep = if tw < 96 {
            s.settings.clone_url.trim_start_matches("http://").trim_start_matches("https://").split('/').next().unwrap_or(&s.settings.clone_url)
        } else {
            &s.settings.clone_url
        };
        self.cfg_text.set_text(vec![
            "Tier      ".fg(t.overlay1), format!("{preset_lbl}\n").fg(t.accent).bold(),
            "LoRA      ".fg(t.overlay1), format!("r={} · seq={} · bs={}\n", s.settings.clone_tune.rank, s.settings.clone_tune.max_seq_length, s.settings.clone_tune.batch_size).fg(t.text),
            "Throttle  ".fg(t.overlay1), format!("{}ms cooldown · {} MB MLX cache\n", s.settings.clone_tune.step_cooldown_ms, s.settings.clone_tune.mlx_cache_mb).fg(t.subtext1),
            "Endpoint  ".fg(t.overlay1), ep.to_string().fg(t.overlay0),
        ]);

        let rd = {
            let mut cache = self.readiness_cache.borrow_mut();
            match cache.as_ref() {
                Some((ts, r)) if ts.elapsed() < Duration::from_secs(5) => r.clone(),
                _ => {
                    let r = check_readiness(&s.config_path, &s.data_dir, &s.settings);
                    *cache = Some((Instant::now(), r.clone()));
                    r
                }
            }
        };
        let dec = s.settings.decider_model.rsplit('/').next().unwrap_or(&s.settings.decider_model);
        self.health_text.set_text(vec![
            "Embedder       ".fg(t.overlay1),
            (if rd.embedding_model_installed { "● Ready\n" } else { "○ Missing\n" }).fg(if rd.embedding_model_installed { t.green } else { t.yellow }),
            "Clone Runtime  ".fg(t.overlay1),
            (if rd.clone_runtime_synced { "● Ready\n" } else { "○ Missing\n" }).fg(if rd.clone_runtime_synced { t.green } else { t.yellow }),
            "Decider        ".fg(t.overlay1),
            format!("{dec} · {:?}", s.settings.decider_kind).fg(t.blue),
        ]);
    }
}

type ExtRowsCache = RefCell<Option<(Instant, u64, Vec<[String; 5]>)>>;

/// Spacious Settings view: pure typographic left sidebar (`mantle`) + inline interactive detail canvas (`base`).
/// Mounts the exact same `ConfigPaneWidget` as Setup Wizard — zero detouring into the Wizard!
pub struct SettingsView {
    app: App,
    pub root: View,
    rail_box: View,
    rail_inner: View,
    rail_title: Text,
    pub sidebar_rows: [View; 8],
    sidebar_labels: [Text; 8],
    detail_wrap: View,
    pub config_pane: ConfigPaneWidget,
    appearance_wrap: View,
    appearance_title: Text,
    appearance_sub: Text,
    swatch_card: SwatchCard,
    pub theme_rows: [OptionRow; 4],
    appearance_foot: Text,
    persona_wrap: View,
    persona_hdr: Text,
    persona_guide_box: View,
    persona_guide_inner: View,
    persona_guide_text: Text,
    persona_editor_box: View,
    pub persona_editor: Textarea,
    ext_wrap: View,
    ext_hdr: Text,
    ext_sub: Text,
    ext_card: View,
    ext_card_inner: View,
    pub ext_table: Table,
    ext_empty: Text,
    ext_rows_cache: ExtRowsCache,
}

impl SettingsView {
    pub fn new(app: &App, t: &Theme) -> Self {
        let rail_title = Text::new(app, "Settings").fg(t.text).bold().shrink(0.0);
        let mut sidebar_rows_v = Vec::with_capacity(8);
        let mut sidebar_labels_v = Vec::with_capacity(8);
        let mut rail_list = View::new(app).gap(0).margin_edge(Edge::Top, 1).grow(1.0);
        for name in SETTINGS_SECTIONS {
            let lbl = Text::new(app, name).fg(t.subtext0).wrap(WrapMode::None);
            let row = View::new(app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.mantle)
                .bg(t.mantle)
                .padding_x(2)
                .height(1)
                .shrink(0.0)
                .child(&lbl);
            rail_list = rail_list.child(&row);
            sidebar_rows_v.push(row);
            sidebar_labels_v.push(lbl);
        }
        let sidebar_rows: [View; 8] = sidebar_rows_v.try_into().ok().unwrap();
        let sidebar_labels: [Text; 8] = sidebar_labels_v.try_into().ok().unwrap();
        let rail_inner = View::new(app)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .gap(0)
            .grow(1.0)
            .child(&rail_title)
            .child(&rail_list);
        let rail_box = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.base)
            .width(26)
            .shrink(0.0)
            .child(&rail_inner);

        // Shared inline ConfigPaneWidget (Providers, Profiles, Web Search, Local Clone, Runtime)
        let config_pane = ConfigPaneWidget::new(app, t);

        // Appearance (Visual Catppuccin Swatches + 4 Live Interactive Flavors)
        let appearance_title = Text::new(app, "Appearance").fg(t.text).bold().shrink(0.0);
        let appearance_sub = Text::new(app, "Switch Catppuccin flavors live or customize tokens in theme.json.")
            .fg(t.subtext0)
            .wrap(WrapMode::Word)
            .shrink(0.0);
        let app_hdr = View::new(app)
            .gap(0)
            .margin_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .child(&appearance_title)
            .child(&appearance_sub);
        let swatch_card = SwatchCard::new(app, t);
        let theme_rows = std::array::from_fn(|_| OptionRow::new(app, t));
        let mut theme_list = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
        for r in &theme_rows {
            theme_list = theme_list.child(&r.row);
        }
        let appearance_foot = Text::new(app, "").fg(t.overlay0).margin_edge(Edge::Top, 1).shrink(0.0);
        let appearance_wrap = View::new(app)
            .gap(0)
            .grow(1.0)
            .visible(false)
            .child(&app_hdr)
            .child(&swatch_card.root)
            .child(&theme_list)
            .child(&appearance_foot);

        // Persona (Clean Human Guide Callout + Rounded Editor)
        let persona_hdr = Text::new(app, "").shrink(0.0);
        let persona_guide_text = Text::new(app, PERSONA_WRITING_GUIDE).fg(t.subtext0).wrap(WrapMode::Word);
        let persona_guide_inner = View::new(app)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .child(&persona_guide_text);
        let persona_guide_box = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.base)
            .margin_edge(Edge::Top, 1)
            .shrink(0.0)
            .child(&persona_guide_inner);
        let persona_editor = Textarea::new(app)
            .placeholder("Write standing preferences for Mochi…")
            .wrap(WrapMode::Word)
            .bind("ctrl+v", EditorAction::Paste)
            .grow(1.0);
        let persona_editor_box = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.base)
            .padding_x(2)
            .padding_y(1)
            .margin_edge(Edge::Top, 1)
            .grow(1.0)
            .child(&persona_editor);
        let persona_wrap = View::new(app)
            .gap(0)
            .grow(1.0)
            .visible(false)
            .child(&persona_hdr)
            .child(&persona_guide_box)
            .child(&persona_editor_box);

        // Extensions
        let ext_hdr = Text::new(app, "").shrink(0.0);
        let ext_sub = Text::new(app, "Toggle plugins, skills, and trusted MCP servers inline.")
            .fg(t.subtext0)
            .margin_edge(Edge::Bottom, 1)
            .shrink(0.0);
        let ext_table = Table::new(app)
            .set_columns([
                Column::new("Kind").width(ColumnWidth::Cells(8)),
                Column::new("State").width(ColumnWidth::Cells(7)),
                Column::new("Name").width(ColumnWidth::Cells(22)),
                Column::new("Agents").width(ColumnWidth::Cells(20)),
                Column::new("Source"),
            ])
            .striped(true)
            .grow(1.0);
        let ext_empty = Text::new(app, "No plugins, skills, or MCP servers installed yet.\nAdd them anytime via `mochi plugin`, `mochi skill`, or `mochi mcp`.")
            .fg(t.overlay1)
            .wrap(WrapMode::Word)
            .visible(false);
        let ext_card_inner = View::new(app)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .grow(1.0)
            .child(&ext_table)
            .child(&ext_empty);
        let ext_card = View::new(app)
            .border(BorderStyle::Rounded)
            .border_color(t.surface1)
            .bg(t.base)
            .grow(1.0)
            .child(&ext_card_inner);
        let ext_wrap = View::new(app)
            .gap(0)
            .grow(1.0)
            .visible(false)
            .child(&ext_hdr)
            .child(&ext_sub)
            .child(&ext_card);

        let detail_scroll = ScrollBox::new(app)
            .scroll_acceleration(MacOsScroll::default())
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .grow(1.0);
        detail_scroll
            .add(&config_pane.root)
            .add(&appearance_wrap)
            .add(&persona_wrap)
            .add(&ext_wrap);

        let detail_wrap = View::new(app)
            .bg(t.base)
            .padding_x(3)
            .padding_y(1)
            .grow(1.0)
            .child(&detail_scroll);

        let root = View::new(app)
            .row()
            .gap(2)
            .padding_x(2)
            .grow(1.0)
            .visible(false)
            .child(&rail_box)
            .child(&detail_wrap);

        Self {
            app: app.clone(),
            root,
            rail_box,
            rail_inner,
            rail_title,
            sidebar_rows,
            sidebar_labels,
            detail_wrap,
            config_pane,
            appearance_wrap,
            appearance_title,
            appearance_sub,
            swatch_card,
            theme_rows,
            appearance_foot,
            persona_wrap,
            persona_hdr,
            persona_guide_box,
            persona_guide_inner,
            persona_guide_text,
            persona_editor_box,
            persona_editor,
            ext_wrap,
            ext_hdr,
            ext_sub,
            ext_card,
            ext_card_inner,
            ext_table,
            ext_empty,
            ext_rows_cache: RefCell::new(None),
        }
    }

    pub fn theme_row_views(&self) -> Vec<View> {
        self.theme_rows.iter().map(|r| r.row.clone()).collect()
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let (tw, th) = self.app.size();
        let roomy = tw >= 100 && th >= 30;
        let rail_w = if tw < 92 { 22 } else { 26 };
        let sidebar_focused = s.settings_focus == SettingsFocus::Sidebar;
        let detail_focused = s.settings_focus == SettingsFocus::Detail;

        self.rail_box
            .width(rail_w)
            .bg(t.base)
            .border_color(if sidebar_focused { t.surface2 } else { t.surface1 });
        self.rail_inner
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(if roomy { 2 } else { 1 });
        self.rail_title.fg(t.text);

        for (i, name) in SETTINGS_SECTIONS.iter().enumerate() {
            let sel = s.settings_section == i;
            let (bg, border, fg) = if sel && sidebar_focused {
                (t.surface0, t.accent, t.accent)
            } else if sel {
                (t.surface0, t.surface2, t.text)
            } else {
                (t.mantle, t.mantle, t.subtext0)
            };
            self.sidebar_rows[i].bg(bg).border_color(border);
            if sel && sidebar_focused {
                self.sidebar_labels[i].set_text((*name).fg(fg).bold());
            } else {
                self.sidebar_labels[i].set_text((*name).fg(fg));
            }
        }

        let detail_px = if roomy { 3 } else { 2 };
        let detail_py = if roomy { 2 } else { 1 };
        self.detail_wrap.bg(t.base).padding_x(detail_px).padding_y(detail_py);

        let avail_w = (tw as usize).saturating_sub(rail_w as usize + detail_px as usize * 2 + 8).max(40);
        let avail_h = th.saturating_sub(4);

        let pane_kind = s.settings_inline_pane_kind();
        self.config_pane.root.visible(pane_kind.is_some());
        self.appearance_wrap.visible(s.settings_section == 4);
        self.persona_wrap.visible(s.settings_section == 5);
        self.ext_wrap.visible(s.settings_section == 6);

        if let Some(kind) = pane_kind {
            let budget_s = s.turn_budget_label();
            let auth_path = UserSettings::auth_file_path_for(&s.config_path);
            let auth_disp = shorten_path_for_foot(&auth_path);
            let auth_foot = format!("Auth store: {auth_disp} (0600)");
            let extras = match kind {
                ConfigPaneKind::Providers => InlineExtras { footnote: Some(&auth_foot), ..Default::default() },
                ConfigPaneKind::Profiles => InlineExtras { turn_budget_label: Some(&budget_s), ..Default::default() },
                ConfigPaneKind::Clone => InlineExtras { clone_paused: Some(s.settings.clone_tune.paused), ..Default::default() },
                _ => InlineExtras::default(),
            };
            self.config_pane.sync(kind, &s.wizard, t, detail_focused, avail_w, avail_h, extras);
        } else if s.settings_section == 4 {
            self.sync_appearance(s, t, detail_focused, avail_w, avail_h);
        } else if s.settings_section == 5 {
            self.sync_persona(s, t, detail_focused);
        } else if s.settings_section == 6 {
            self.sync_extensions(s, t);
        }
    }

    fn sync_appearance(&self, s: &AppState, t: &Theme, focused: bool, avail_w: usize, avail_h: u16) {
        self.appearance_title.fg(t.text);
        self.appearance_sub.fg(t.subtext0);
        self.swatch_card.sync(t, &s.theme_palette);
        let pad_x = if avail_w < 68 { 1 } else { 2 };
        let show_desc = avail_h >= 26;
        let presets = ThemePalette::presets();
        for (i, (pal, desc)) in presets.iter().enumerate() {
            let is_active = s.theme_palette.name.eq_ignore_ascii_case(&pal.name);
            let badge = if is_active {
                RowBadge::Pill("Active", t.green)
            } else {
                RowBadge::Muted(pal.base.as_str())
            };
            self.theme_rows[i].set(t, s.theme_cursor == i, focused, pad_x, show_desc, false, pal.name.clone(), badge, *desc);
        }
        self.appearance_foot.set_text(format!("Custom theme file: {}", s.theme_path.display()).fg(t.overlay0));
    }

    fn sync_persona(&self, s: &AppState, t: &Theme, focused: bool) {
        let mut hdr = vec!["Persona  ".fg(t.text).bold()];
        if s.editing_persona {
            hdr.extend(t.pill_spans("Editing · Esc to save", t.crust, t.accent, t.base));
        } else {
            hdr.extend(t.pill_spans("Saved", t.crust, t.green, t.base));
        }
        self.persona_hdr.set_text(hdr);
        self.persona_guide_box.bg(t.base).border_color(t.surface1);
        self.persona_guide_inner.bg(t.mantle);
        self.persona_guide_text.fg(t.subtext0);
        self.persona_editor_box
            .bg(t.base)
            .border_color(if s.editing_persona || focused { t.accent } else { t.surface1 });
        if self.persona_editor.text() != s.persona_text {
            self.persona_editor.set_text(&s.persona_text);
        }
    }

    fn sync_extensions(&self, s: &AppState, t: &Theme) {
        let rows = {
            let mut cache = self.ext_rows_cache.borrow_mut();
            match cache.as_ref() {
                Some((ts, rev, cached)) if *rev == s.ext_rev && ts.elapsed() < Duration::from_secs(3) => cached.clone(),
                _ => {
                    let cfg_dir = s.config_path.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
                    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&cfg_dir));
                    let trusted = SessionStore::new(s.data_dir.clone())
                        .ensure_project(&s.workspace_dir)
                        .map(|p| p.trusted_mcp_servers)
                        .unwrap_or_default();
                    let skills = discover_skills(&s.workspace_dir, &s.data_dir, &store);
                    let mcps = discover_mcp_servers(&s.workspace_dir, &cfg_dir, &s.data_dir, &store, &trusted);
                    let mut rows: Vec<[String; 5]> = store
                        .plugins
                        .values()
                        .map(|p| [
                            "PLUGIN".into(),
                            if p.enabled { "ON".into() } else { "OFF".into() },
                            p.name.clone(),
                            format!("{}sk/{}mcp", p.skills.len(), p.mcps.len()),
                            p.version.clone(),
                        ])
                        .collect();
                    for sk in &skills {
                        let r = store.skills.get(&sk.name);
                        rows.push([
                            "SKILL".into(),
                            if r.map(|x| x.enabled).unwrap_or(true) { "ON".into() } else { "OFF".into() },
                            sk.name.clone(),
                            r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()),
                            sk.source.clone(),
                        ]);
                    }
                    for m in &mcps {
                        let r = store.mcps.get(&m.name);
                        let on = m.trusted && r.map(|x| x.enabled).unwrap_or(true);
                        rows.push([
                            "MCP".into(),
                            if on { "ON".into() } else { "OFF".into() },
                            m.name.clone(),
                            r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()),
                            if m.trusted { m.source.clone() } else { "UNTRUSTED · mochi mcp trust".into() },
                        ]);
                    }
                    *cache = Some((Instant::now(), s.ext_rev, rows.clone()));
                    rows
                }
            }
        };
        let total = rows.len();
        let mut hdr = vec!["Extensions  ".fg(t.text).bold()];
        hdr.extend(t.pill_spans(format!("{total} installed"), t.crust, t.teal, t.base));
        self.ext_hdr.set_text(hdr);
        self.ext_sub.fg(t.subtext0);
        self.ext_card.bg(t.base).border_color(t.surface1);
        self.ext_card_inner.bg(t.mantle);
        if total > 0 {
            self.ext_table.set_rows(rows).select(Some(s.ext_cursor.min(total - 1))).visible(true);
            self.ext_empty.visible(false);
        } else {
            self.ext_table.visible(false);
            self.ext_empty.fg(t.overlay1).visible(true);
        }
    }
}

fn shorten_path_for_foot(p: &std::path::Path) -> String {
    let s = p.display().to_string();
    if let Some(base) = directories::BaseDirs::new() {
        let home = base.home_dir().display().to_string();
        if let Some(rest) = s.strip_prefix(&home) {
            return format!("~{rest}");
        }
    }
    if s.chars().count() > 56
        && let Some(name) = p.file_name().and_then(|n| n.to_str())
    {
        return format!("…/{name}");
    }
    s
}
