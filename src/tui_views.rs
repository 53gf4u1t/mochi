use crate::banner::ASCII_LINES;
use crate::ledger::RequirementStatus;
use crate::theme::Theme;
use crate::tui_components::KpiCard;
use crate::tui_dock::{ChatDock, PermissionCard};
use crate::tui_modals::ModalsLayer;
use crate::tui_progress_rail::ProgressRail;
use crate::tui_state::{
    ActiveView, AppState, ChatFocus, CompanionPhase, PipelinePhase, SettingsFocus,
    ThreadDisplayEntry, ThreadTarget,
};
use crate::tui_toast::{ToastHost, ToastItem};
use crate::tui_views_extra::{CloneView, SettingsView};
use crate::tui_workspace_tree::WorkspaceTreeRail;
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::{Cell, RefCell};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

struct ProbeRowWidget {
    row: View,
    left: Text,
    right: Text,
}

type ProbeClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

/// Retained OpenTUI widget tree for Mochi — rounded Catppuccin bubble ("mochi") aesthetic,
/// modeless UX, and strict 5-layer elevation (`crust` → `mantle` → `base` → `surface0` → `surface1`).
pub struct MochiUi {
    app: App,
    header: View,
    pub brand: Text,
    pub nav_tabs: [Text; 4],
    pub perm_chip: Text,
    pub esc_chip: Text,
    pub header_folder: Text,
    chat_page: View,
    pub workspace_rail: WorkspaceTreeRail,
    pub progress_rail: ProgressRail,
    chat_col: View,
    zoom_bar: View,
    zoom_left: Text,
    pub zoom_back_btn: Text,
    home_hero: View,
    home_logo: View,
    home_logo_text: Text,
    home_tagline: Text,
    home_compact: Text,
    chat_stream_wrap: View,
    pub chat_scroll: ScrollBox,
    pub jump_latest: Text,
    rendered_chat: Cell<usize>,
    rendered_chat_epoch: Cell<u64>,
    rendered_zoom_mode: Cell<bool>,
    rendered_zoom_epoch: Cell<u64>,
    streaming_card: View,
    streaming_hdr: Text,
    streaming_md: Markdown,
    rendered_stream_len: Cell<usize>,
    pub dock: ChatDock,
    pub ans_box: View,
    pub ans_input: Textarea,
    composer_meta_left: Text,
    pub composer_profile_pill: Text,
    composer_meta_right: Text,
    probes_page: View,
    probe_kpis: [KpiCard; 4],
    probe_scroll: ScrollBox,
    probe_rows: RefCell<Vec<ProbeRowWidget>>,
    probe_on_click: ProbeClickCb,
    probe_empty: Text,
    pub probe_table_box: View,
    probe_table_title: Text,
    probe_detail: Text,
    pub feed_scroll: ScrollBox,
    pub feed_box: View,
    feed_title: Text,
    rendered_feed_seq: Cell<u64>,
    rendered_feed_len: Cell<usize>,
    pub clone_view: CloneView,
    pub settings_view: SettingsView,
    pub global_perm_wrap: View,
    pub global_perm: PermissionCard,
    footer: View,
    footer_left: Text,
    footer_right: Text,
    pub footer_help: Text,
    pub modals: ModalsLayer,
    pub toasts: ToastHost,
    last_err_shown: Cell<u64>,
    last_theme: RefCell<String>,
}

impl MochiUi {
    pub fn build(app: &App, t: &Theme) -> Self {
        // Seamless base-canvas top bar: brand pill + unified segmented view bubble + quiet folder pill on right
        let brand = Text::new(app, t.pill_spans("MOCHI", t.crust, t.accent, t.base)).shrink(0.0);
        let nav_tabs = std::array::from_fn(|i| {
            Text::new(app, ActiveView::ALL[i].label())
                .fg(t.subtext1)
                .shrink(0.0)
        });
        let mut tabs_row = View::new(app).row().gap(0).align_items(Align::Center).shrink(0.0);
        for tab in &nav_tabs {
            tabs_row = tabs_row.child(tab);
        }
        let perm_chip = Text::new(app, t.pill_spans("Permission", t.crust, t.red, t.base))
            .shrink(0.0)
            .visible(false);
        let esc_chip = Text::new(app, t.pill_spans("Escalation", t.crust, t.peach, t.base))
            .shrink(0.0)
            .visible(false);
        let header_left = View::new(app)
            .row()
            .gap(3)
            .align_items(Align::Center)
            .child(&brand)
            .child(&tabs_row)
            .child(&perm_chip)
            .child(&esc_chip);
        let header_folder = Text::new(app, "").fg(t.overlay1).shrink(0.0);
        let header = View::new(app)
            .row()
            .bg(t.base)
            .padding_x(3)
            .height(1)
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .child(&header_left)
            .child(&header_folder);

        // Centered Home Hero (shown on fresh empty conversation; collapses cleanly on Turn #0)
        let home_logo_text = Text::new(
            app,
            format!("{}\n{}\n{}", ASCII_LINES[0], ASCII_LINES[1], ASCII_LINES[2]),
        )
        .fg(t.accent)
        .bold();
        let home_tagline = Text::new(app, "Done right, not just done.").fg(t.subtext0);
        let home_logo = View::new(app)
            .align_items(Align::Center)
            .gap(0)
            .child(&home_logo_text)
            .child(&home_tagline);
        let home_compact = Text::new(
            app,
            vec!["MOCHI".fg(t.accent).bold(), "  Done right, not just done.".fg(t.subtext0)],
        )
        .visible(false);
        let home_hero = View::new(app)
            .align_items(Align::Center)
            .margin_edge(Edge::Bottom, 3)
            .child(&home_logo)
            .child(&home_compact);

        let chat_scroll = ScrollBox::new(app)
            .sticky(true)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .scroll_acceleration(MacOsScroll::default())
            .content_padding(1)
            .content_gap(1)
            .grow(1.0);
        let jump_latest = Text::new(app, t.pill_spans("↓ Jump to latest", t.crust, t.accent, t.base))
            .absolute()
            .position(Edge::Bottom, 1)
            .position(Edge::Right, 2)
            .z_index(20)
            .visible(false);
        let chat_stream_wrap = View::new(app)
            .grow(1.0)
            .child(&chat_scroll)
            .child(&jump_latest);

        // Inline Interactive Dock (Activity Strip + Permission / ProviderError / Escalation / Question + Slash Popover)
        let dock = ChatDock::new(app, t);

        // Two-Zone Rounded Composer: elevated rounded input box (`surface0`) + tucked bubble pill meta bar underneath
        let ans_input = Textarea::new(app)
            .placeholder("Ask Mochi anything…  (type / for commands)")
            .wrap(WrapMode::Word)
            .bind("enter", EditorAction::Submit)
            .bind("shift+enter", EditorAction::Newline)
            .bind("alt+enter", EditorAction::Newline)
            .bind("ctrl+j", EditorAction::Newline)
            .bind("linefeed", EditorAction::Newline)
            .bind("ctrl+v", EditorAction::Paste)
            .height(2);
        let ans_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.surface0)
            .padding_x(3)
            .padding_y(1)
            .shrink(0.0)
            .child(&ans_input);

        let composer_meta_left = Text::new(app, "").fg(t.subtext0).shrink(0.0);
        let composer_meta_right = Text::new(app, "").shrink(0.0);
        let composer_profile_pill = Text::new(app, "").shrink(0.0);
        let composer_right_group = View::new(app)
            .row()
            .gap(2)
            .align_items(Align::Center)
            .shrink(0.0)
            .child(&composer_meta_right)
            .child(&composer_profile_pill);
        let composer_meta = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .margin_edge(Edge::Top, 1)
            .padding_x(0)
            .height(1)
            .gap(2)
            .shrink(0.0)
            .child(&composer_meta_left)
            .child(&composer_right_group);

        let composer_unit = View::new(app)
            .gap(0)
            .shrink(0.0)
            .child(&ans_box)
            .child(&composer_meta);

        let streaming_hdr = Text::new(app, "").shrink(0.0);
        let streaming_md = Markdown::new(app).colors(t.markdown_colors());
        let streaming_card = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.teal)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .gap(1)
            .shrink(0.0)
            .visible(false)
            .child(&streaming_hdr)
            .child(&streaming_md);

        let workspace_rail = WorkspaceTreeRail::new(app, t);
        let progress_rail = ProgressRail::new(app, t);

        let zoom_left = Text::new(app, "").shrink(0.0);
        let zoom_back_btn = Text::new(app, t.pill_spans("← Companion (esc)", t.subtext1, t.surface0, t.mantle)).shrink(0.0);
        let zoom_bar = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(2)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.lavender)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .margin_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .visible(false)
            .child(&zoom_left)
            .child(&zoom_back_btn);

        let composer_stack = View::new(app)
            .gap(1)
            .shrink(0.0)
            .child(&streaming_card)
            .child(&dock.root)
            .child(&composer_unit);
        let chat_col = View::new(app)
            .grow(1.0)
            .shrink(1.0)
            .max_width(96)
            .padding_x(2)
            .child(&zoom_bar)
            .child(&home_hero)
            .child(&chat_stream_wrap)
            .child(&composer_stack);
        let chat_page = View::new(app)
            .row()
            .gap(2)
            .justify(Justify::Center)
            .align_items(Align::Stretch)
            .padding_x(2)
            .padding_y(1)
            .grow(1.0)
            .child(&workspace_rail.root)
            .child(&chat_col)
            .child(&progress_rail.root);

        // Probes view: 4 rounded KPI cards + LivingLedger Table + colorized Executor Feed
        let probe_kpis = [
            KpiCard::new(app, "Probes Passed", t),
            KpiCard::new(app, "Pipeline Stage", t),
            KpiCard::new(app, "Circuit Breaker", t),
            KpiCard::new(app, "Resource Meter", t),
        ];
        let probe_kpi_row = View::new(app)
            .row()
            .gap(2)
            .child(&probe_kpis[0].card)
            .child(&probe_kpis[1].card)
            .child(&probe_kpis[2].card)
            .child(&probe_kpis[3].card);

        let probe_table_title = Text::new(app, "LivingLedger & Compiled Rust Probes")
            .fg(t.text)
            .bold()
            .shrink(0.0);
        let probe_scroll = ScrollBox::new(app)
            .scroll_acceleration(MacOsScroll::default())
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.mantle)
            .content_gap(1)
            .grow(1.0);
        let probe_empty = Text::new(
            app,
            "No probes compiled yet — describe what you want to build in Chat to watch Specifier, hardening, and parallel worktrees live.",
        )
        .fg(t.overlay1)
        .wrap(WrapMode::Word)
        .visible(false);
        let probe_detail = Text::new(app, "")
            .fg(t.subtext0)
            .wrap(WrapMode::Word)
            .shrink(0.0);
        let probe_table_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(1)
            .grow(1.3)
            .child(&probe_table_title)
            .child(&probe_scroll)
            .child(&probe_empty)
            .child(&probe_detail);

        let feed_title = Text::new(app, "Executor & Specifier Feed")
            .fg(t.subtext0)
            .bold()
            .shrink(0.0);
        let feed_scroll = ScrollBox::new(app)
            .sticky(true)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.mantle)
            .scroll_acceleration(MacOsScroll::default())
            .content_gap(1)
            .grow(1.0);
        let feed_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface2)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(1)
            .height(9)
            .child(&feed_title)
            .child(&feed_scroll);

        let probes_page = View::new(app)
            .gap(1)
            .padding_x(2)
            .padding_y(1)
            .grow(1.0)
            .visible(false)
            .child(&probe_kpi_row)
            .child(&probe_table_box)
            .child(&feed_box);

        let (clone_view, settings_view) = (CloneView::new(app, t), SettingsView::new(app, t));
        let body = View::new(app)
            .grow(1.0)
            .child(&chat_page)
            .child(&probes_page)
            .child(&clone_view.root)
            .child(&settings_view.root);

        // Cross-view Inline Permission Dock
        let global_perm = PermissionCard::new(app, t);
        let global_perm_wrap = View::new(app)
            .padding_x(2)
            .padding_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .visible(false)
            .child(&global_perm.root);

        let footer_left = Text::new(app, "").fg(t.overlay1);
        let footer_right = Text::new(app, "").fg(t.overlay1).shrink(0.0);
        let footer_help = Text::new(app, "").shrink(0.0);
        let footer_right_group = View::new(app)
            .row()
            .gap(3)
            .align_items(Align::Center)
            .shrink(0.0)
            .child(&footer_right)
            .child(&footer_help);
        let footer = View::new(app)
            .row()
            .bg(t.base)
            .padding_x(3)
            .height(1)
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .child(&footer_left)
            .child(&footer_right_group);

        let modals = ModalsLayer::new(app, t);
        let toasts = ToastHost::new(app, t);
        let root = app.root();
        root.bg(t.base)
            .add(&header)
            .add(&body)
            .add(&global_perm_wrap)
            .add(&footer);
        modals.attach_to(&root);
        root.add(&toasts.container);

        Self {
            app: app.clone(),
            header,
            brand,
            nav_tabs,
            perm_chip,
            esc_chip,
            header_folder,
            chat_page,
            workspace_rail,
            progress_rail,
            chat_col,
            zoom_bar,
            zoom_left,
            zoom_back_btn,
            home_hero,
            home_logo,
            home_logo_text,
            home_tagline,
            home_compact,
            chat_stream_wrap,
            chat_scroll,
            jump_latest,
            rendered_chat: Cell::new(0),
            rendered_chat_epoch: Cell::new(u64::MAX),
            rendered_zoom_mode: Cell::new(false),
            rendered_zoom_epoch: Cell::new(u64::MAX),
            streaming_card,
            streaming_hdr,
            streaming_md,
            rendered_stream_len: Cell::new(0),
            dock,
            ans_box,
            ans_input,
            composer_meta_left,
            composer_profile_pill,
            composer_meta_right,
            probes_page,
            probe_kpis,
            probe_scroll,
            probe_rows: RefCell::new(Vec::new()),
            probe_on_click: Rc::new(RefCell::new(None)),
            probe_empty,
            probe_table_box,
            probe_table_title,
            probe_detail,
            feed_scroll,
            feed_box,
            feed_title,
            rendered_feed_seq: Cell::new(0),
            rendered_feed_len: Cell::new(0),
            clone_view,
            settings_view,
            global_perm_wrap,
            global_perm,
            footer,
            footer_left,
            footer_right,
            footer_help,
            modals,
            toasts,
            last_err_shown: Cell::new(0),
            last_theme: RefCell::new(t.name.clone()),
        }
    }

    pub fn on_probe_click(&self, f: impl Fn(usize) + 'static) {
        *self.probe_on_click.borrow_mut() = Some(Box::new(f));
    }

    pub fn sync(&self, s: &AppState) {
        let t = &s.theme;
        if *self.last_theme.borrow() != t.name {
            *self.last_theme.borrow_mut() = t.name.clone();
            self.app.set_theme(t.to_opentui_theme());
            self.toasts.set_theme(t);
        }
        let (tw, th) = self.app.size();
        self.app.root().bg(t.base);
        self.sync_header(s, t, tw);

        let (px, py) = (
            if tw < 92 { 1 } else if tw >= 150 { 3 } else { 2 },
            if th < 26 { 0 } else { 1 },
        );
        self.chat_page.padding_y(py);
        self.probes_page.padding_x(px).padding_y(py);
        self.clone_view.root.padding_x(px).padding_y(py);
        self.settings_view.root.padding_x(px).padding_y(py);
        self.chat_page.visible(s.view == ActiveView::Chat);
        self.probes_page.visible(s.view == ActiveView::Probes);
        self.clone_view.root.visible(s.view == ActiveView::Clone);
        self.settings_view.root.visible(s.view == ActiveView::Settings);

        match s.view {
            ActiveView::Chat => self.sync_chat(s, t, tw, th),
            ActiveView::Probes => self.sync_probes(s, t, tw, th),
            ActiveView::Clone => self.clone_view.sync(s, t),
            ActiveView::Settings => self.settings_view.sync(s, t),
        }

        let show_global_perm = s.view != ActiveView::Chat && s.pending_permission.is_some();
        self.global_perm_wrap.visible(show_global_perm).padding_x(px);
        self.global_perm.sync(s, t, tw, show_global_perm);
        self.sync_footer(s, t, tw);
        self.modals.sync(s, t);

        if let Some(err) = &s.active_error {
            let mut h = DefaultHasher::new();
            (&err.badge, &err.title, &err.detail, &err.hint).hash(&mut h);
            let sig = h.finish().max(1);
            if self.last_err_shown.get() != sig {
                self.last_err_shown.set(sig);
                self.toasts.show(ToastItem::error(
                    format!("[{}] {}", err.badge, err.title),
                    format!("{}\n{}", err.detail, err.hint),
                ));
            }
        } else if self.last_err_shown.get() != 0 {
            self.last_err_shown.set(0);
            self.toasts.dismiss();
        }
    }

    fn sync_header(&self, s: &AppState, t: &Theme, tw: u16) {
        self.header.bg(t.base).padding_x(if tw < 90 { 1 } else { 3 });
        self.brand.set_text(t.pill_spans("MOCHI", t.crust, t.accent, t.base));
        let total = ActiveView::ALL.len();
        for (i, view) in ActiveView::ALL.iter().enumerate() {
            self.nav_tabs[i].set_text(t.segmented_tab_spans(
                view.label(),
                i,
                total,
                s.view == *view,
                t.crust,
                t.accent,
                t.subtext1,
                t.surface0,
                t.base,
            ));
        }
        self.perm_chip
            .set_text(t.pill_spans("Permission", t.crust, t.red, t.base))
            .visible(s.pending_permission.is_some() && s.view != ActiveView::Chat);
        self.esc_chip
            .set_text(t.pill_spans("Escalation", t.crust, t.peach, t.base))
            .visible(s.pending_escalation.is_some() && s.esc_deferred);
        // Quiet, clickable folder pill on far right — zero Probes 2/2 or chat title clutter!
        if tw >= 76 {
            self.header_folder
                .set_text(t.pill_spans(&s.project_label, t.subtext1, t.surface0, t.base))
                .visible(true);
        } else {
            self.header_folder.visible(false);
        }
    }

    fn sync_chat(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let show_left = s.should_show_left_rail(tw);
        let show_right = s.should_show_right_rail(tw);
        self.workspace_rail.root.visible(show_left);
        self.progress_rail.root.visible(show_right);
        self.chat_page
            .padding_x(if show_left || show_right { 2 } else { 0 })
            .justify(if show_left || show_right {
                Justify::Start
            } else {
                Justify::Center
            });

        if show_left {
            let spec_active = matches!(
                s.pipeline_phase,
                PipelinePhase::PlanningProbes | PipelinePhase::HardeningProbes { .. }
            );
            let exec_active = matches!(
                s.pipeline_phase,
                PipelinePhase::FastPathExecuting { .. }
                    | PipelinePhase::FastPathReviewing { .. }
                    | PipelinePhase::ExecutingWorktrees { .. }
            );
            let comp_active = s.companion_phase != CompanionPhase::Idle;
            self.workspace_rail.sync(
                &s.workspace_tree,
                s.conv_id.as_deref(),
                &s.active_thread,
                spec_active,
                exec_active,
                comp_active,
                s.spinner_tick,
                s.chat_focus == ChatFocus::WorkspaceTree && !s.has_blocking_modal(),
                t,
            );
        }
        if show_right {
            let elapsed = s.phase_started_at.map(|st| st.elapsed().as_secs());
            self.progress_rail.sync(
                &s.ledger,
                &s.probe_stages,
                &s.pipeline_phase,
                elapsed,
                s.spinner_tick,
                s.progress_cursor,
                s.chat_focus == ChatFocus::ProgressRail && !s.has_blocking_modal(),
                t,
            );
        }

        let zoomed = s.is_zoomed_thread();
        self.zoom_bar.visible(zoomed);
        if zoomed {
            let badge_col = s.active_thread.badge_color(t);
            self.zoom_bar.bg(t.mantle).border_color(badge_col);
            let mut zl = t.pill_spans(s.active_thread.label(), t.crust, badge_col, t.mantle);
            zl.push(format!("  {} › {}", s.project_label, s.conv_label).fg(t.subtext0));
            self.zoom_left.set_text(zl);
            self.zoom_back_btn.set_text(t.pill_spans(
                "← Companion (esc)",
                t.subtext1,
                t.surface0,
                t.mantle,
            ));

            if !self.rendered_zoom_mode.get() || self.rendered_zoom_epoch.get() != s.zoomed_epoch {
                self.chat_scroll.clear();
                self.rendered_zoom_mode.set(true);
                self.rendered_zoom_epoch.set(s.zoomed_epoch);
                if s.zoomed_entries.is_empty() {
                    self.chat_scroll.add(
                        &Text::new(
                            &self.app,
                            format!(
                                "  No messages in {} yet — type below to send a direct message.",
                                s.active_thread.label()
                            ),
                        )
                        .fg(t.overlay1)
                        .wrap(WrapMode::Word),
                    );
                } else {
                    for entry in &s.zoomed_entries {
                        self.push_zoomed_entry(entry, &s.active_thread, t);
                    }
                }
            }
        } else {
            let target_len = s.chat_history.len();
            if self.rendered_zoom_mode.get()
                || s.chat_epoch != self.rendered_chat_epoch.get()
                || target_len < self.rendered_chat.get()
            {
                self.chat_scroll.clear();
                self.rendered_zoom_mode.set(false);
                self.rendered_chat.set(0);
                self.rendered_chat_epoch.set(s.chat_epoch);
            }
            for idx in self.rendered_chat.get()..target_len {
                let line = &s.chat_history[idx];
                let ts = s.chat_timestamps.get(idx).and_then(|o| o.as_deref());
                self.push_chat_message(line, ts, t);
            }
            self.rendered_chat.set(target_len);
        }

        if s.streaming_reply.is_empty() {
            if self.rendered_stream_len.get() != 0 {
                self.streaming_card.visible(false);
                self.rendered_stream_len.set(0);
            }
        } else {
            let spin = SPINNER[s.spinner_tick % SPINNER.len()];
            let mut hdr = vec!["Mochi  ".fg(t.accent).bold()];
            hdr.extend(t.pill_spans(format!("{spin} streaming"), t.crust, t.teal, t.mantle));
            self.streaming_hdr.set_text(hdr);
            self.streaming_card.bg(t.mantle).border_color(t.teal).visible(true);
            if s.streaming_reply.len() != self.rendered_stream_len.get() {
                self.streaming_md.set_markdown(&s.streaming_reply);
                self.rendered_stream_len.set(s.streaming_reply.len());
            }
        }

        let is_home = s.is_home_screen();
        self.home_hero.visible(is_home);
        if is_home {
            let full_logo = th >= 26;
            self.home_logo_text.fg(t.accent);
            self.home_tagline.fg(t.subtext0);
            self.home_logo.visible(full_logo);
            self.home_compact.visible(!full_logo);
            self.home_hero.margin_edge(Edge::Bottom, if th >= 36 { 3 } else if th >= 26 { 2 } else { 1 });
        }
        self.chat_stream_wrap.visible(!is_home);
        self.chat_col
            .justify(if is_home { Justify::Center } else { Justify::Start })
            .max_width(if is_home { 86 } else { 96 });

        self.dock.sync(s, t, tw, th);

        // Two-zone rounded bubble Composer (elevated surface0 input box + tucked Catppuccin pill bar below)
        let comp_focused = s.chat_focus == ChatFocus::Composer && !s.has_blocking_modal();
        let compact_comp = th < 24 || s.active_question_expanded() || s.has_inline_urgent_dock();
        let draft_lines = s.input.split('\n').count().clamp(1, 6) as u32;
        let input_h = if compact_comp {
            draft_lines.min(3)
        } else {
            draft_lines.max(2)
        };
        let comp_bg = if comp_focused { t.surface0 } else { t.mantle };
        self.ans_input
            .colors(t.text, comp_bg)
            .focused_colors(t.text, comp_bg)
            .height(input_h)
            .placeholder(if s.active_question_expanded() {
                "Press Esc to minimize question & message Mochi…".to_string()
            } else if zoomed && !s.active_thread.is_direct_steerable() {
                format!(
                    "Read-only {} thread — press Esc to return to Companion…",
                    s.active_thread.label()
                )
            } else if zoomed {
                format!(
                    "Send direct message to {}…  (esc back to Companion)",
                    s.active_thread.label()
                )
            } else if s.pending_question.is_some() && s.question_minimized {
                "Message Mochi or steer the build…  (↑ resume question · / commands)".to_string()
            } else if is_home {
                "Ask Mochi anything…  (type / for commands)".to_string()
            } else {
                "Message Mochi or steer the build…  (/ for commands)".to_string()
            });
        self.ans_box
            .bg(comp_bg)
            .border_color(if comp_focused {
                if zoomed { s.active_thread.badge_color(t) } else { t.accent }
            } else {
                t.surface1
            })
            .padding_x(if tw < 96 { 2 } else { 3 })
            .padding_y(u32::from(!compact_comp));
        if self.ans_input.text() != s.input {
            self.ans_input.set_text(&s.input);
        }

        // Left group: 2 distinct pills — [Model Name (accent)] [Provider (surface0)] (or Steer badge when zoomed)
        let (comp_prov, _) = crate::config::parse_model_ref(&s.settings.companion_model, s.settings.active_provider());
        let prov_lbl = crate::config::UserSettings::provider_label_for(comp_prov);
        let model_name = s.wizard.display_name_for_model(&s.settings.companion_model);
        let (clean_model, effective_prov) = if let Some((base, rest)) = model_name.rsplit_once(" (")
            && let Some(tag) = rest.strip_suffix(')')
        {
            (base.to_string(), tag.to_string())
        } else {
            (model_name, prov_lbl.to_string())
        };
        let left_spans = if zoomed {
            let lbl = if s.active_thread.is_direct_steerable() {
                format!("Steer: {}", s.active_thread.label())
            } else {
                "Read-only".into()
            };
            let bg = if s.active_thread.is_direct_steerable() {
                s.active_thread.badge_color(t)
            } else {
                t.surface1
            };
            let fg = if s.active_thread.is_direct_steerable() {
                t.crust
            } else {
                t.subtext1
            };
            let mut sp = t.pill_spans(lbl, fg, bg, t.base);
            sp.push(" ".into());
            sp.extend(t.pill_spans(clean_model, t.subtext1, t.surface0, t.base));
            sp
        } else {
            let mut sp = t.pill_spans(clean_model, t.crust, t.accent, t.base);
            sp.push(" ".into());
            sp.extend(t.pill_spans(effective_prov, t.subtext1, t.surface0, t.base));
            sp
        };
        self.composer_meta_left.set_text(left_spans);

        // Right group: [optional spinner-only or urgent alert pill] + clickable teal profile pill
        let prof = s.settings.active_profile_name();
        self.composer_profile_pill
            .set_text(t.pill_spans(prof, t.crust, t.teal, t.base));

        let spin = SPINNER[s.spinner_tick % SPINNER.len()];
        if s.pending_permission.is_some() {
            self.composer_meta_right
                .set_text(t.pill_spans("Permission", t.crust, t.red, t.base))
                .visible(true);
        } else if s.pending_escalation.is_some() {
            self.composer_meta_right
                .set_text(t.pill_spans("Escalation", t.crust, t.peach, t.base))
                .visible(true);
        } else if s.active_error.is_some() {
            self.composer_meta_right
                .set_text(t.pill_spans("Error", t.crust, t.red, t.base))
                .visible(true);
        } else if !s.streaming_reply.is_empty() {
            self.composer_meta_right
                .set_text(spin.fg(t.teal).bold())
                .visible(true);
        } else if s.is_busy() {
            self.composer_meta_right
                .set_text(spin.fg(t.accent).bold())
                .visible(true);
        } else {
            self.composer_meta_right.set_text("").visible(false);
        }
    }

    fn push_chat_message(&self, line: &str, ts: Option<&str>, t: &Theme) {
        if let Some(rest) = line.strip_prefix("Milestone: ") {
            let row = Text::new(&self.app, format!("  ── {rest}"))
                .fg(t.overlay1)
                .wrap(WrapMode::Word);
            self.chat_scroll.add(&row);
        } else if let Some(rest) = line.strip_prefix("User: ") {
            let (clean_rest, footer) = crate::llm::split_message_meta_footer(rest);
            let ts_label = ts
                .map(str::to_string)
                .or_else(|| crate::llm::format_bubble_timestamp(None, footer.as_ref()));
            let mut body_sp: Vec<Span<'static>> = Vec::new();
            if let Some((ans, note)) = clean_rest.split_once(" [Note: ") {
                body_sp.push(ans.to_string().fg(t.text));
                body_sp.push(format!("\nNote: {}", note.trim_end_matches(']')).fg(t.overlay1));
            } else {
                body_sp.push(clean_rest.to_string().fg(t.text));
            }
            let mut hdr_sp = t.pill_spans("You", t.crust, t.blue, t.mantle);
            if let Some(label) = ts_label {
                hdr_sp.push(format!("  {label}").fg(t.overlay0));
            }
            let card = View::new(&self.app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.blue)
                .bg(t.mantle)
                .padding_x(2)
                .padding_y(1)
                .gap(1)
                .child(&Text::new(&self.app, hdr_sp))
                .child(&Text::new(&self.app, body_sp).wrap(WrapMode::Word).selectable(true));
            self.chat_scroll.add(&card);
        } else if let Some(rest) = line
            .strip_prefix("Comp: ")
            .or_else(|| line.strip_prefix("Companion: "))
            .or_else(|| line.strip_prefix("Orch: "))
        {
            let mut hdr_sp = t.pill_spans("Mochi", t.crust, t.accent, t.base);
            if let Some(label) = ts {
                hdr_sp.push(format!("  {label}").fg(t.overlay0));
            }
            let card = View::new(&self.app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.accent)
                .padding_x(2)
                .padding_y(1)
                .gap(1)
                .child(&Text::new(&self.app, hdr_sp))
                .child(
                    &Markdown::new(&self.app)
                        .colors(t.markdown_colors())
                        .set_markdown(rest),
                );
            self.chat_scroll.add(&card);
        } else {
            self.chat_scroll.add(
                &Text::new(&self.app, format!("  {line}"))
                    .fg(t.overlay1)
                    .wrap(WrapMode::Word),
            );
        }
    }

    fn push_zoomed_entry(&self, entry: &ThreadDisplayEntry, target: &ThreadTarget, t: &Theme) {
        match entry {
            ThreadDisplayEntry::User { text, timestamp } => {
                let mut hdr_sp =
                    t.pill_spans(format!("You → {}", target.label()), t.crust, t.blue, t.mantle);
                if let Some(label) = timestamp {
                    hdr_sp.push(format!("  {label}").fg(t.overlay0));
                }
                let card = View::new(&self.app)
                    .border(BorderStyle::Single)
                    .border_sides(Sides::LEFT)
                    .border_color(t.blue)
                    .bg(t.mantle)
                    .padding_x(2)
                    .padding_y(1)
                    .gap(1)
                    .child(&Text::new(&self.app, hdr_sp))
                    .child(&Text::new(&self.app, text.clone()).fg(t.text).wrap(WrapMode::Word).selectable(true));
                self.chat_scroll.add(&card);
            }
            ThreadDisplayEntry::Assistant {
                role_label,
                text,
                timestamp,
            } => {
                let col = target.badge_color(t);
                let mut hdr_sp = t.pill_spans(role_label.as_str(), t.crust, col, t.base);
                if let Some(label) = timestamp {
                    hdr_sp.push(format!("  {label}").fg(t.overlay0));
                }
                let card = View::new(&self.app)
                    .border(BorderStyle::Single)
                    .border_sides(Sides::LEFT)
                    .border_color(col)
                    .padding_x(2)
                    .padding_y(1)
                    .gap(1)
                    .child(&Text::new(&self.app, hdr_sp))
                    .child(
                        &Markdown::new(&self.app)
                            .colors(t.markdown_colors())
                            .set_markdown(text),
                    );
                self.chat_scroll.add(&card);
            }
            ThreadDisplayEntry::ToolChip { tool, summary, ok } => {
                let status_col = if *ok { t.green } else { t.red };
                let mut sp = vec!["  ▸ ".fg(t.overlay1)];
                sp.extend(t.pill_spans(tool.as_str(), t.crust, status_col, t.base));
                sp.push(format!("  {summary}").fg(t.subtext0));
                self.chat_scroll.add(
                    &Text::new(&self.app, sp)
                        .wrap(WrapMode::Word),
                );
            }
        }
    }

    fn sync_probes(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let box_px = if tw < 96 { 2 } else { 3 };
        let kpi_px = if tw < 96 { 2 } else { 3 };
        let pass = s.ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count();
        let total = s.ledger.requirements.len();
        let (pass_col, pass_border) = if total > 0 && pass == total {
            (t.green, t.green)
        } else if total > 0 {
            (t.blue, t.blue)
        } else {
            (t.overlay1, t.surface2)
        };
        self.probe_kpis[0].sync(t, pass_border, format!("{pass} / {total}"), pass_col, kpi_px);
        let stage_lbl = s.pipeline_phase.short_label();
        self.probe_kpis[1].sync(
            t,
            if s.pipeline_phase.is_active() { t.accent } else { t.lavender },
            stage_lbl,
            if s.pipeline_phase.is_active() { t.accent } else { t.subtext1 },
            kpi_px,
        );
        self.probe_kpis[2].sync(t, t.peach, format!("{} consecutive", s.settings.circuit_breaker_threshold), t.peach, kpi_px);
        self.probe_kpis[3].sync(t, t.teal, compact_meter(&s.meter_line), t.teal, kpi_px);

        let perm_docked = s.pending_permission.is_some();
        self.probe_table_title.fg(t.text);
        self.probe_table_box
            .bg(t.mantle)
            .padding_x(box_px)
            .padding_y(u32::from(!perm_docked))
            .gap(u32::from(!perm_docked))
            .border_color(if !s.probes_focus_feed { t.accent } else { t.surface1 });

        let feed_h = if perm_docked { 5 } else if th < 28 { 6 } else if th >= 45 { 11 } else { 9 };
        self.feed_title.fg(t.subtext0);
        self.feed_box
            .visible(!perm_docked || th >= 42)
            .bg(t.mantle)
            .padding_x(box_px)
            .height(feed_h)
            .border_color(if s.probes_focus_feed { t.accent } else { t.surface1 });

        if s.ledger.requirements.is_empty() {
            self.probe_scroll.visible(false);
            self.probe_empty.fg(t.overlay1).visible(true);
            self.probe_detail.visible(false);
        } else {
            self.probe_empty.visible(false);
            self.probe_scroll.visible(true).scrollbar_colors(t.surface2, t.mantle);
            let len = s.ledger.requirements.len();
            let cur = s.probe_cursor.min(len.saturating_sub(1));

            let mut pool = self.probe_rows.borrow_mut();
            if pool.len() != len {
                self.probe_scroll.clear();
                pool.clear();
                for idx in 0..len {
                    let left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                    let right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                    let row = View::new(&self.app)
                        .row()
                        .justify(Justify::SpaceBetween)
                        .align_items(Align::Center)
                        .gap(2)
                        .border(BorderStyle::Single)
                        .border_sides(Sides::LEFT)
                        .border_color(t.mantle)
                        .bg(t.mantle)
                        .padding_x(2)
                        .height(1)
                        .shrink(0.0)
                        .child(&left)
                        .child(&right);
                    let cb = Rc::clone(&self.probe_on_click);
                    row.on_mouse(move |_cx, ev| {
                        if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left))
                            && let Some(f) = cb.borrow().as_ref()
                        {
                            f(idx);
                        }
                    });
                    self.probe_scroll.add(&row);
                    pool.push(ProbeRowWidget { row, left, right });
                }
            }

            let sum_max = (tw as usize).saturating_sub(54).clamp(18, 64);
            for (i, (r, w)) in s.ledger.requirements.iter().zip(pool.iter()).enumerate() {
                let sel = i == cur;
                let fill = if sel { t.surface0 } else { t.mantle };
                let border = if sel && !s.probes_focus_feed {
                    t.accent
                } else if sel {
                    t.surface2
                } else {
                    t.mantle
                };
                w.row.bg(fill).border_color(border);

                let p_name = r.probe_name.as_deref().unwrap_or("-");
                let stage = s
                    .probe_stages
                    .get(p_name)
                    .map(String::as_str)
                    .unwrap_or_else(|| r.status.badge());
                let st_col = match r.status {
                    RequirementStatus::Pass => t.green,
                    RequirementStatus::Fail => t.red,
                    RequirementStatus::Appeal | RequirementStatus::Escalated => t.peach,
                    RequirementStatus::Pending => match stage {
                        "COMPILED" => t.blue,
                        "HARDENING" => t.accent,
                        _ => t.yellow,
                    },
                };
                let mut lsp = t.pill_spans(stage, t.crust, st_col, fill);
                lsp.push("  ".into());
                if sel {
                    lsp.push(p_name.to_string().fg(t.text).bold());
                } else {
                    lsp.push(p_name.to_string().fg(t.subtext1));
                }
                lsp.push(" · ".fg(t.surface2));
                lsp.push(format!("@{}", r.id).fg(t.lavender));
                lsp.push("  ".into());
                let mut sum: String = r.summary.chars().take(sum_max).collect();
                if r.summary.chars().count() > sum_max {
                    sum.push('…');
                }
                lsp.push(sum.fg(if sel { t.subtext1 } else { t.subtext0 }));
                w.left.set_text(lsp);

                let stake_col = if r.stake >= 8 {
                    t.peach
                } else if r.stake >= 5 {
                    t.blue
                } else {
                    t.surface1
                };
                let stake_fg = if r.stake >= 5 { t.crust } else { t.overlay1 };
                w.right.set_text(t.pill_spans(format!("{}/10", r.stake), stake_fg, stake_col, fill));
            }
            if let Some(sel_w) = pool.get(cur) {
                self.probe_scroll.scroll_into_view(&sel_w.row);
            }

            if let Some(sel) = s.ledger.requirements.get(cur) {
                let pn = sel.probe_name.as_deref().unwrap_or("-");
                let st_col = match sel.status {
                    RequirementStatus::Pass => t.green,
                    RequirementStatus::Fail => t.red,
                    RequirementStatus::Appeal | RequirementStatus::Escalated => t.peach,
                    RequirementStatus::Pending => t.yellow,
                };
                let mut sp = vec![format!("{pn} · @{}  ", sel.id).fg(t.accent).bold()];
                sp.extend(t.pill_spans(sel.status.badge(), t.crust, st_col, t.mantle));
                sp.push(format!("  stake {}/10  ·  {}", sel.stake, sel.summary).fg(t.subtext1));
                self.probe_detail.set_text(sp).visible(true);
            }
        }

        // Feed header with live event pill when active
        let real_events = s
            .executor_feed
            .iter()
            .filter(|e| !e.starts_with("Idle ") && !e.starts_with("Idle —"))
            .count();
        if real_events > 0 {
            let mut fh = vec!["Executor & Specifier Feed  ".fg(t.text).bold()];
            fh.extend(t.pill_spans(format!("{real_events} events"), t.crust, t.teal, t.mantle));
            self.feed_title.set_text(fh);
        } else {
            self.feed_title.set_text("Executor & Specifier Feed".fg(t.subtext0).bold());
        }

        if s.feed_seq != self.rendered_feed_seq.get() {
            let prev_seq = self.rendered_feed_seq.get();
            let delta = s.feed_seq.saturating_sub(prev_seq) as usize;
            let len = s.executor_feed.len();
            let cur_len = self.rendered_feed_len.get();
            let push_ev = |ev: &str| {
                if real_events > 0 && (ev.starts_with("Idle ") || ev.starts_with("Idle —")) {
                    return;
                }
                let spans = format_feed_line_spans(ev, t);
                self.feed_scroll.add(&Text::new(&self.app, spans).wrap(WrapMode::Word));
            };
            if prev_seq == 0 || delta == 0 || cur_len + delta > 200 || len < cur_len {
                self.feed_scroll.clear();
                for ev in &s.executor_feed {
                    push_ev(ev);
                }
            } else {
                let start = len.saturating_sub(delta);
                for ev in &s.executor_feed[start..] {
                    push_ev(ev);
                }
            }
            self.rendered_feed_seq.set(s.feed_seq);
            self.rendered_feed_len.set(len);
        }
    }

    fn sync_footer(&self, s: &AppState, t: &Theme, tw: u16) {
        self.footer.bg(t.base).padding_x(if tw < 90 { 1 } else { 3 });
        let left: &[(&str, &str)] = if s.pending_permission.is_some() {
            &[("↑/↓", "choose"), ("y/c/p/n", "decide"), ("enter", "confirm")]
        } else if s.quick_picker_open {
            if s.quick_picker.locked_role.is_some() {
                &[("type", "filter"), ("↑/↓", "move"), ("enter", "assign & retry"), ("esc", "cancel")]
            } else {
                &[("type", "filter"), ("tab", "role"), ("↑/↓", "move"), ("enter", "assign"), ("esc", "done")]
            }
        } else if s.profile_modal_open {
            &[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")]
        } else if s.pending_provider_error.is_some() {
            &[("↑/↓", "choose"), ("m", "change model"), ("p", "profile"), ("r", "retry"), ("esc", "stop")]
        } else if s.palette_open {
            &[("↑/↓", "move"), ("enter", "run"), ("esc", "close")]
        } else if s.sessions.open {
            if s.sessions.filtering {
                &[("type", "filter"), ("enter", "apply"), ("esc", "clear")]
            } else {
                &[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")]
            }
        } else if s.view == ActiveView::Chat && s.pending_escalation.is_some() && !s.esc_deferred {
            &[("tab", "field"), ("enter", "submit"), ("esc", "defer")]
        } else {
            match s.view {
                ActiveView::Chat if s.slash_popover_open() => &[("↑/↓", "select"), ("tab", "complete"), ("enter", "run"), ("esc", "close")],
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionOptions => {
                    if s.pending_question.as_ref().is_some_and(|q| q.multi_select) {
                        &[("↑/↓", "move"), ("space", "toggle"), ("tab", "note"), ("enter", "submit"), ("esc", "minimize")]
                    } else {
                        &[("↑/↓", "choose"), ("tab", "note"), ("enter", "submit"), ("esc", "minimize")]
                    }
                }
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionCustom => &[("tab", "note"), ("enter", "submit"), ("esc", "options")],
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionNote => &[("tab", "options"), ("enter", "submit"), ("esc", "options")],
                ActiveView::Chat if s.chat_focus == ChatFocus::WorkspaceTree => &[("↑/↓", "move"), ("←/→", "fold"), ("enter", "open"), ("n", "new"), ("tab", "chat"), ("esc", "composer")],
                ActiveView::Chat if s.chat_focus == ChatFocus::ProgressRail => &[("↑/↓", "select"), ("enter", "inspect in Probes"), ("tab", "chat"), ("esc", "composer")],
                ActiveView::Chat if s.is_zoomed_thread() => &[("enter", "steer"), ("esc", "back to Companion"), ("tab", "panes")],
                ActiveView::Chat if s.is_busy() && tw < 96 => &[("esc", "stop"), ("enter", "send")],
                ActiveView::Chat if s.is_busy() => &[("esc", "stop"), ("enter", "send"), ("tab", "panes")],
                ActiveView::Chat if tw < 96 => &[("enter", "send"), ("/", "commands")],
                ActiveView::Chat if tw >= 140 => &[("enter", "send"), ("tab", "panes"), ("ctrl+s", "sessions")],
                ActiveView::Chat => &[("enter", "send"), ("shift+enter", "newline"), ("/", "commands"), ("ctrl+s", "sessions")],
                ActiveView::Probes if s.is_busy() => &[("esc", "stop"), ("tab", if s.probes_focus_feed { "table" } else { "feed" }), ("↑/↓", "move")],
                ActiveView::Probes if s.probes_focus_feed => &[("tab", "table"), ("↑/↓", "scroll"), ("ctrl+s", "sessions")],
                ActiveView::Probes => &[("tab", "feed"), ("↑/↓", "select"), ("ctrl+s", "sessions")],
                ActiveView::Clone => &[("enter", "pause / resume"), ("c", "cycle tier"), ("ctrl+s", "sessions")],
                ActiveView::Settings if s.editing_persona => &[("esc", "save persona")],
                ActiveView::Settings if s.settings_is_editing_text() => &[("enter", "save"), ("esc", "back")],
                ActiveView::Settings if s.settings_is_filtering_models() => {
                    if s.wizard.picker.search.is_empty() {
                        &[("type", "filter"), ("tab", "role"), ("↑/↓", "move"), ("enter", "assign"), ("esc", "back")]
                    } else {
                        &[("type", "filter"), ("tab", "role"), ("↑/↓", "move"), ("enter", "assign"), ("esc", "clear")]
                    }
                }
                ActiveView::Settings if s.settings_focus == SettingsFocus::Detail && s.settings_section == crate::tui_views_extra::SEC_EXTENSIONS => {
                    &[("↑/↓", "move"), ("enter", "toggle"), ("←/→", "view"), ("s", "sync"), ("tab", "sidebar")]
                }
                ActiveView::Settings if s.settings_focus == SettingsFocus::Detail => &[("↑/↓", "move"), ("enter", "select"), ("tab", "sidebar"), ("esc", "back")],
                ActiveView::Settings => &[("↑/↓", "section"), ("enter", "configure"), ("ctrl+p", "palette")],
            }
        };
        self.footer_left.set_text(t.keycap_spans(left));

        let right: &[(&str, &str)] = if tw < 96 {
            &[("ctrl+t", "tabs"), ("ctrl+q", "quit")]
        } else {
            &[("ctrl+t", "tabs"), ("ctrl+p", "palette"), ("ctrl+q", "quit")]
        };
        self.footer_right.set_text(t.keycap_spans(right));
        self.footer_help.set_text(t.keycap_spans(&[("ctrl+/", "help")]));
    }
}

fn format_feed_line_spans(ev: &str, t: &Theme) -> Vec<Span<'static>> {
    if ev.starts_with("Idle ") || ev.starts_with("Idle —") {
        return vec![ev.to_string().fg(t.overlay1)];
    }
    let (badge, badge_col, body, body_col) = if let Some(rest) = ev.strip_prefix("Specifier<-Comp:") {
        ("Specifier", t.accent, rest.trim(), t.subtext1)
    } else if let Some(rest) = ev.strip_prefix("Specifier:") {
        ("Specifier", t.accent, rest.trim(), t.subtext1)
    } else if ev.eq_ignore_ascii_case("Stopped by user") || ev.contains("Stopped by user") {
        ("Stopped", t.yellow, ev.trim(), t.subtext0)
    } else if ev.starts_with('✓') || ev.contains("passed") {
        ("Passed", t.green, ev.trim_start_matches('✓').trim(), t.text)
    } else if ev.starts_with('✗') || ev.contains("FAIL") || ev.contains("Error") {
        ("Error", t.red, ev.trim_start_matches('✗').trim(), t.text)
    } else if ev.starts_with('⚠') || ev.contains("retry") || ev.contains("Appeal") {
        ("Notice", t.peach, ev.trim_start_matches('⚠').trim(), t.subtext1)
    } else if ev.starts_with('▸') || ev.starts_with('→') {
        ("Executor", t.teal, ev.trim_start_matches(['▸', '→']).trim(), t.subtext1)
    } else {
        ("Pipeline", t.blue, ev.trim(), t.subtext1)
    };
    let mut sp = t.pill_spans(badge, t.crust, badge_col, t.mantle);
    sp.push("  ".into());
    sp.push(body.to_string().fg(body_col));
    sp
}

fn compact_meter(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
    let turn = trimmed.split('|').next().unwrap_or("Turn 0").trim();
    let pct = trimmed.split('(').nth(1).and_then(|s| s.split(')').next()).unwrap_or("0%");
    format!("{turn} · {pct} ctx")
}
