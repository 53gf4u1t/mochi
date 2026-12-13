use crate::banner::ASCII_LINES;
use crate::ledger::RequirementStatus;
use crate::theme::Theme;
use crate::tui_dock::{ChatDock, PermissionCard};
use crate::tui_modals::ModalsLayer;
use crate::tui_state::{ActiveView, AppState, ChatFocus};
use crate::tui_toast::{ToastHost, ToastItem};
use crate::tui_views_extra::{CloneView, SettingsView};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::Cell;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Retained OpenTUI widget tree for Mochi (OpenCode × Codex × Claude Code tonal Catppuccin Mocha UI).
pub struct MochiUi {
    app: App,
    pub brand: Text,
    pub tabs: TabSelect,
    pub perm_chip: Text,
    pub esc_chip: Text,
    pub header_session: Text,
    pub header_probes: Text,
    chat_page: View,
    chat_col: View,
    home_hero: View,
    home_logo: View,
    home_compact: Text,
    chat_stream_wrap: View,
    pub chat_scroll: ScrollBox,
    pub jump_latest: Text,
    rendered_chat: Cell<usize>,
    rendered_chat_epoch: Cell<u64>,
    streaming_card: View,
    streaming_md: Markdown,
    rendered_stream_len: Cell<usize>,
    pub dock: ChatDock,
    pub ans_box: View,
    pub ans_input: Textarea,
    composer_meta_left: Text,
    composer_meta_right: Text,
    probes_page: View,
    probe_kpi_cards: [View; 4],
    probe_kpis: [Text; 4],
    pub probe_table: Table,
    pub probe_table_box: View,
    probe_detail: Text,
    pub feed_scroll: ScrollBox,
    pub feed_box: View,
    rendered_feed_seq: Cell<u64>,
    rendered_feed_len: Cell<usize>,
    pub clone_view: CloneView,
    pub settings_view: SettingsView,
    pub global_perm_wrap: View,
    pub global_perm: PermissionCard,
    footer_left: Text,
    footer_right: Text,
    pub modals: ModalsLayer,
    pub toasts: ToastHost,
    last_err_shown: Cell<u64>,
}

impl MochiUi {
    pub fn build(app: &App, t: &Theme) -> Self {
        // Sleek 1-row OpenCode-style top bar: clickable brand + borderless view tabs + urgent chips + clickable right session/probes
        let brand = Text::new(app, "◆ MOCHI").fg(t.accent).bold().shrink(0.0);
        let tabs = TabSelect::new(app)
            .options(["Chat", "Probes", "Clone", "Settings"])
            .tab_width(10)
            .width(40)
            .shrink(0.0)
            .show_description(false)
            .show_underline(false)
            .height(1)
            .colors(t.overlay0, t.mantle)
            .focused_colors(t.text, t.mantle)
            .selected_colors(t.accent, t.surface0);
        let perm_chip = Text::new(app, "● Permission")
            .fg(t.red)
            .bold()
            .shrink(0.0)
            .visible(false);
        let esc_chip = Text::new(app, "● Escalation")
            .fg(t.peach)
            .bold()
            .shrink(0.0)
            .visible(false);
        let header_left = View::new(app)
            .row()
            .gap(3)
            .align_items(Align::Center)
            .child(&brand)
            .child(&tabs)
            .child(&perm_chip)
            .child(&esc_chip);
        let header_session = Text::new(app, "").fg(t.overlay0).shrink(0.0);
        let header_probes = Text::new(app, "").fg(t.blue).shrink(0.0).visible(false);
        let header_right = View::new(app)
            .row()
            .gap(3)
            .align_items(Align::Center)
            .shrink(0.0)
            .child(&header_session)
            .child(&header_probes);
        let header = View::new(app)
            .row()
            .bg(t.mantle)
            .padding_x(2)
            .height(1)
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .child(&header_left)
            .child(&header_right);

        // OpenCode-style centered Home Hero (shown on fresh empty conversation; collapses cleanly on Turn #0)
        let logo = Text::new(
            app,
            format!("{}\n{}\n{}", ASCII_LINES[0], ASCII_LINES[1], ASCII_LINES[2]),
        )
        .fg(t.accent)
        .bold();
        let tagline = Text::new(app, "Done right, not just done.").fg(t.subtext0);
        let home_logo = View::new(app)
            .align_items(Align::Center)
            .gap(0)
            .child(&logo)
            .child(&tagline);
        let home_compact = Text::new(
            app,
            vec![
                "◆ MOCHI".fg(t.accent).bold(),
                "  Done right, not just done.".fg(t.subtext0),
            ],
        )
        .visible(false);
        let home_hero = View::new(app)
            .align_items(Align::Center)
            .margin_edge(Edge::Bottom, 2)
            .child(&home_logo)
            .child(&home_compact);

        let chat_scroll = ScrollBox::new(app)
            .sticky(true)
            .scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle)
            .scroll_acceleration(MacOsScroll::default())
            .content_padding(1)
            .content_gap(1)
            .grow(1.0);
        let jump_latest = Text::new(app, " ↓ Jump to latest ")
            .fg(t.crust)
            .bg(t.accent)
            .bold()
            .absolute()
            .position(Edge::Bottom, 1)
            .position(Edge::Right, 2)
            .z_index(20)
            .visible(false);
        let chat_stream_wrap = View::new(app)
            .grow(1.0)
            .child(&chat_scroll)
            .child(&jump_latest);

        // Inline Interactive Dock (Activity Strip + Permission / Escalation / Question Card + Inline `/` Slash Popover)
        let dock = ChatDock::new(app, t);

        // Permanent Bottom Chat Composer (always anchored at bottom, seamless mantle bg + integrated model/status bar)
        let ans_input = Textarea::new(app)
            .placeholder("Ask Mochi anything…")
            .wrap(WrapMode::Word)
            .bind("enter", EditorAction::Submit)
            .bind("shift+enter", EditorAction::Newline)
            .bind("ctrl+v", EditorAction::Paste)
            .height(2);
        let composer_meta_left = Text::new(app, "").fg(t.subtext0);
        let composer_meta_right = Text::new(app, "").fg(t.overlay0).shrink(0.0);
        let composer_meta = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(2)
            .margin_edge(Edge::Top, 1)
            .child(&composer_meta_left)
            .child(&composer_meta_right);
        let ans_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(0)
            .shrink(0.0)
            .child(&ans_input)
            .child(&composer_meta);

        let streaming_hdr = Text::new(
            app,
            vec!["Mochi".fg(t.accent).bold(), "  ● streaming".fg(t.overlay0)],
        )
        .shrink(0.0);
        let streaming_md = Markdown::new(app).colors(t.markdown_colors());
        let streaming_card = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .padding_x(2)
            .shrink(0.0)
            .visible(false)
            .child(&streaming_hdr)
            .child(&streaming_md);

        let composer_stack = View::new(app)
            .gap(1)
            .shrink(0.0)
            .child(&streaming_card)
            .child(&dock.root)
            .child(&ans_box);
        let chat_col = View::new(app)
            .width(Length::percent(100.0))
            .max_width(92)
            .align_self(Align::Center)
            .grow(1.0)
            .padding_x(2)
            .child(&home_hero)
            .child(&chat_stream_wrap)
            .child(&composer_stack);
        let chat_page = View::new(app).padding_y(1).grow(1.0).child(&chat_col);

        // 2 Probes view: 4 non-wrapping KPI cards + LivingLedger Table with Selected Detail + focusable Executor Feed
        let (pk0, pk1, pk2, pk3) = (
            Text::new(app, "").wrap(WrapMode::None),
            Text::new(app, "").wrap(WrapMode::None),
            Text::new(app, "").wrap(WrapMode::None),
            Text::new(app, "").wrap(WrapMode::None),
        );
        let kpi = |lbl: &str, v: &Text| {
            View::new(app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.surface1)
                .bg(t.mantle)
                .padding_x(3)
                .padding_y(1)
                .grow(1.0)
                .child(&Text::new(app, lbl).fg(t.overlay0).wrap(WrapMode::None))
                .child(v)
        };
        let (kc0, kc1, kc2, kc3) = (
            kpi("Probes Passed", &pk0),
            kpi("Pipeline Stage", &pk1),
            kpi("Circuit Breaker", &pk2),
            kpi("Resource Meter", &pk3),
        );
        let probe_kpi_row = View::new(app)
            .row()
            .gap(2)
            .child(&kc0)
            .child(&kc1)
            .child(&kc2)
            .child(&kc3);
        let probe_table = Table::new(app)
            .set_columns([
                Column::new("Probe").width(ColumnWidth::Cells(18)),
                Column::new("@id").width(ColumnWidth::Cells(14)),
                Column::new("Stake").width(ColumnWidth::Cells(6)),
                Column::new("Stage").width(ColumnWidth::Cells(11)),
                Column::new("Summary"),
            ])
            .striped(true)
            .grow(1.0);
        let probe_detail = Text::new(app, "")
            .fg(t.subtext0)
            .wrap(WrapMode::None)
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
            .child(
                &Text::new(app, "LivingLedger & Compiled Rust Probes")
                    .fg(t.text)
                    .bold()
                    .shrink(0.0),
            )
            .child(&probe_table)
            .child(&probe_detail);
        let feed_scroll = ScrollBox::new(app)
            .sticky(true)
            .scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle)
            .scroll_acceleration(MacOsScroll::default())
            .grow(1.0);
        let feed_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(1)
            .height(8)
            .child(
                &Text::new(app, "Executor & Specifier Feed")
                    .fg(t.subtext0)
                    .bold()
                    .shrink(0.0),
            )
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

        // Cross-view Inline Permission Dock (shown right above footer when on Probes/Clone/Settings and a permission fires)
        let global_perm = PermissionCard::new(app, t);
        let global_perm_wrap = View::new(app)
            .padding_x(2)
            .padding_edge(Edge::Bottom, 1)
            .shrink(0.0)
            .visible(false)
            .child(&global_perm.root);

        let (footer_left, footer_right) = (
            Text::new(app, "").fg(t.subtext0),
            Text::new(app, "").fg(t.subtext0),
        );
        let footer = View::new(app)
            .row()
            .bg(t.mantle)
            .padding_x(2)
            .height(1)
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .child(&footer_left)
            .child(&footer_right);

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
            brand,
            tabs,
            perm_chip,
            esc_chip,
            header_session,
            header_probes,
            chat_page,
            chat_col,
            home_hero,
            home_logo,
            home_compact,
            chat_stream_wrap,
            chat_scroll,
            jump_latest,
            rendered_chat: Cell::new(0),
            rendered_chat_epoch: Cell::new(u64::MAX),
            streaming_card,
            streaming_md,
            rendered_stream_len: Cell::new(0),
            dock,
            ans_box,
            ans_input,
            composer_meta_left,
            composer_meta_right,
            probes_page,
            probe_kpi_cards: [kc0, kc1, kc2, kc3],
            probe_kpis: [pk0, pk1, pk2, pk3],
            probe_table,
            probe_table_box,
            probe_detail,
            feed_scroll,
            feed_box,
            rendered_feed_seq: Cell::new(0),
            rendered_feed_len: Cell::new(0),
            clone_view,
            settings_view,
            global_perm_wrap,
            global_perm,
            footer_left,
            footer_right,
            modals,
            toasts,
            last_err_shown: Cell::new(0),
        }
    }

    pub fn sync(&self, s: &AppState) {
        let t = &s.theme;
        let (tw, th) = self.app.size();
        self.sync_header(s, t, tw);
        self.tabs.select(s.view as usize);
        self.perm_chip.visible(s.pending_permission.is_some());
        self.esc_chip
            .visible(s.pending_escalation.is_some() && s.esc_deferred);
        let (px, py) = (
            if tw < 92 {
                1
            } else if tw >= 150 {
                3
            } else {
                2
            },
            if th < 26 { 0 } else { 1 },
        );
        self.chat_page.padding_y(py);
        self.probes_page.padding_x(px).padding_y(py);
        self.clone_view.root.padding_x(px).padding_y(py);
        self.settings_view.root.padding_x(px).padding_y(py);
        self.chat_page.visible(s.view == ActiveView::Chat);
        self.probes_page.visible(s.view == ActiveView::Probes);
        self.clone_view.root.visible(s.view == ActiveView::Clone);
        self.settings_view
            .root
            .visible(s.view == ActiveView::Settings);
        match s.view {
            ActiveView::Chat => self.sync_chat(s, t, tw, th),
            ActiveView::Probes => self.sync_probes(s, t, tw, th),
            ActiveView::Clone => self.clone_view.sync(s, t),
            ActiveView::Settings => self.settings_view.sync(s, t),
        }
        let show_global_perm = s.view != ActiveView::Chat && s.pending_permission.is_some();
        self.global_perm_wrap
            .visible(show_global_perm)
            .padding_x(px);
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
        let pass = s
            .ledger
            .requirements
            .iter()
            .filter(|r| r.status == RequirementStatus::Pass)
            .count();
        let total = s.ledger.requirements.len();
        if tw >= 92 {
            self.header_session
                .set_text(format!("{} · {}", s.project_label, s.conv_label).fg(t.overlay0))
                .visible(true);
        } else {
            self.header_session.visible(false);
        }
        if total > 0 {
            let p_fg = if pass == total { t.green } else { t.blue };
            self.header_probes
                .set_text(format!("Probes {pass}/{total}").fg(p_fg))
                .visible(true);
        } else {
            self.header_probes.visible(false);
        }
    }

    fn sync_chat(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let target_len = s.chat_history.len();
        if s.chat_epoch != self.rendered_chat_epoch.get() || target_len < self.rendered_chat.get() {
            self.chat_scroll.clear();
            self.rendered_chat.set(0);
            self.rendered_chat_epoch.set(s.chat_epoch);
        }
        for line in &s.chat_history[self.rendered_chat.get()..target_len] {
            self.push_chat_message(line, t);
        }
        self.rendered_chat.set(target_len);

        if s.streaming_reply.is_empty() {
            if self.rendered_stream_len.get() != 0 {
                self.streaming_card.visible(false);
                self.rendered_stream_len.set(0);
            }
        } else {
            self.streaming_card.visible(true);
            if s.streaming_reply.len() != self.rendered_stream_len.get() {
                self.streaming_md.set_markdown(&s.streaming_reply);
                self.rendered_stream_len.set(s.streaming_reply.len());
            }
        }

        let is_home = s.is_home_screen();
        self.home_hero.visible(is_home);
        if is_home {
            let full_logo = th >= 26;
            self.home_logo.visible(full_logo);
            self.home_compact.visible(!full_logo);
            self.home_hero
                .margin_edge(Edge::Bottom, if th >= 32 { 2 } else { 1 });
        }
        self.chat_stream_wrap.visible(!is_home);
        self.chat_col
            .justify(if is_home {
                Justify::Center
            } else {
                Justify::Start
            })
            .max_width(if is_home { 86 } else { 96 });

        self.dock.sync(s, t, tw, th);

        // Permanent Bottom Composer (never hijacked by Question/Permission/Escalation!)
        let comp_focused = s.chat_focus == ChatFocus::Composer && !s.has_blocking_modal();
        let compact_comp = th < 24 || s.active_question_expanded() || s.has_inline_urgent_dock();
        let input_h = if compact_comp {
            1
        } else if is_home && th >= 30 {
            3
        } else {
            2
        };
        self.ans_input.height(input_h).placeholder(if is_home {
            "Ask Mochi anything…  (or / for commands)"
        } else {
            "Message Mochi or steer the build…  (/ for commands)"
        });
        self.ans_box
            .border_color(if comp_focused { t.accent } else { t.surface1 })
            .padding_x(if tw < 96 { 2 } else { 3 })
            .padding_y(if th < 24 || s.has_inline_urgent_dock() {
                0
            } else {
                1
            });
        if self.ans_input.text() != s.input {
            self.ans_input.set_text(&s.input);
        }

        // Integrated model + provider + profile + live status bar inside Bottom Composer
        let (comp_prov, _) = crate::config::parse_model_ref(
            &s.settings.companion_model,
            s.settings.active_provider(),
        );
        let prov_lbl = crate::config::UserSettings::provider_label_for(comp_prov);
        let model_name = s.wizard.display_name_for_model(&s.settings.companion_model);
        let (clean_model, effective_prov) = if let Some((base, rest)) = model_name.rsplit_once(" (")
            && let Some(tag) = rest.strip_suffix(')')
        {
            (base.to_string(), tag.to_string())
        } else {
            (model_name, prov_lbl.to_string())
        };
        let mut meta_spans = vec![
            "Companion".fg(t.accent).bold(),
            "  ".into(),
            clean_model.fg(t.subtext1),
            format!("  ·  {effective_prov}").fg(t.overlay0),
        ];
        if let Some(prof) = s.settings.active_profile.as_deref() {
            meta_spans.push(format!("  ·  {prof}").fg(t.subtext0));
        }
        self.composer_meta_left.set_text(meta_spans);
        let (st_dot, st_lbl, st_col) = if s.pending_permission.is_some() {
            ("● ", "Permission", t.red)
        } else if s.pending_escalation.is_some() {
            ("● ", "Escalation", t.peach)
        } else if s.active_error.is_some() {
            ("● ", "Error", t.red)
        } else if s.is_busy() {
            ("● ", "Working", t.yellow)
        } else {
            ("● ", "Ready", t.green)
        };
        self.composer_meta_right.set_text(vec![
            st_dot.fg(st_col),
            st_lbl.fg(
                if s.is_busy() || s.active_error.is_some() || s.pending_permission.is_some() {
                    st_col
                } else {
                    t.overlay0
                },
            ),
        ]);
    }

    fn push_chat_message(&self, line: &str, t: &Theme) {
        if let Some(rest) = line.strip_prefix("Milestone: ") {
            let row = Text::new(&self.app, format!("  ── {rest}"))
                .fg(t.overlay0)
                .wrap(WrapMode::Word);
            self.chat_scroll.add(&row);
        } else if let Some(rest) = line.strip_prefix("User: ") {
            let mut sp: Vec<Span<'static>> = vec!["You  ".fg(t.blue).bold()];
            if let Some((ans, note)) = rest.split_once(" [Note: ") {
                sp.push(ans.to_string().fg(t.text));
                sp.push(format!("\n     Note: {}", note.trim_end_matches(']')).fg(t.overlay0));
            } else {
                sp.push(rest.to_string().fg(t.text));
            }
            let card = View::new(&self.app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.blue)
                .padding_x(2)
                .child(
                    &Text::new(&self.app, sp)
                        .wrap(WrapMode::Word)
                        .selectable(true),
                );
            self.chat_scroll.add(&card);
        } else if let Some(rest) = line
            .strip_prefix("Comp: ")
            .or_else(|| line.strip_prefix("Companion: "))
            .or_else(|| line.strip_prefix("Orch: "))
        {
            let card = View::new(&self.app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.accent)
                .padding_x(2)
                .child(&Text::new(&self.app, "Mochi").fg(t.accent).bold())
                .child(
                    &Markdown::new(&self.app)
                        .colors(t.markdown_colors())
                        .set_markdown(rest),
                );
            self.chat_scroll.add(&card);
        } else {
            self.chat_scroll.add(
                &Text::new(&self.app, format!("  {line}"))
                    .fg(t.overlay0)
                    .wrap(WrapMode::Word),
            );
        }
    }

    fn sync_probes(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let kpi_py = u32::from(th >= 30);
        let box_px = if tw < 96 { 2 } else { 3 };
        for card in &self.probe_kpi_cards {
            card.padding_x(if tw < 96 { 1 } else { box_px })
                .padding_y(kpi_py);
        }
        let pass = s
            .ledger
            .requirements
            .iter()
            .filter(|r| r.status == RequirementStatus::Pass)
            .count();
        let total = s.ledger.requirements.len();
        self.probe_kpis[0].set_text(
            format!("{pass} / {total}")
                .fg(if total > 0 && pass == total {
                    t.green
                } else {
                    t.blue
                })
                .bold(),
        );
        let stage_lbl = s.pipeline_phase.short_label();
        self.probe_kpis[1].set_text(
            stage_lbl
                .fg(if s.pipeline_phase.is_active() {
                    t.accent
                } else {
                    t.subtext1
                })
                .bold(),
        );
        self.probe_kpis[2].set_text(
            format!("{} consecutive", s.settings.circuit_breaker_threshold)
                .fg(t.accent)
                .bold(),
        );
        self.probe_kpis[3].set_text(compact_meter(&s.meter_line).fg(t.text).bold());
        self.probe_table_box
            .padding_x(box_px)
            .border_color(if !s.probes_focus_feed {
                t.accent
            } else {
                t.surface0
            });
        let feed_h = if s.pending_permission.is_some() {
            4
        } else if th < 28 {
            5
        } else if th >= 45 {
            11
        } else {
            8
        };
        self.feed_box
            .padding_x(box_px)
            .height(feed_h)
            .border_color(if s.probes_focus_feed {
                t.accent
            } else {
                t.surface0
            });
        if s.ledger.requirements.is_empty() {
            self.probe_table
                .set_rows([[
                    "-",
                    "-",
                    "-",
                    "IDLE",
                    "No probes compiled yet — start chatting in Chat",
                ]])
                .select(None);
            self.probe_detail.set_text("Tip: Start a task in Chat to watch Specifier, Exploiter hardening, and worktrees live.".fg(t.overlay0));
        } else {
            let rows: Vec<[String; 5]> = s
                .ledger
                .requirements
                .iter()
                .map(|r| {
                    let p_name = r.probe_name.clone().unwrap_or_else(|| "-".into());
                    let stage = s
                        .probe_stages
                        .get(&p_name)
                        .cloned()
                        .unwrap_or_else(|| r.status.badge().into());
                    [
                        p_name,
                        r.id.clone(),
                        format!("{}/10", r.stake),
                        stage,
                        r.summary.clone(),
                    ]
                })
                .collect();
            let len = rows.len();
            let cur = s.probe_cursor.min(len.saturating_sub(1));
            self.probe_table.set_rows(rows).select(Some(cur));
            if let Some(sel) = s.ledger.requirements.get(cur) {
                let pn = sel.probe_name.as_deref().unwrap_or("-");
                self.probe_detail.set_text(vec![
                    format!("{pn} · @{}  ", sel.id).fg(t.accent).bold(),
                    sel.summary.clone().fg(t.subtext1),
                ]);
            }
        }
        if s.feed_seq != self.rendered_feed_seq.get() {
            let prev_seq = self.rendered_feed_seq.get();
            let delta = s.feed_seq.saturating_sub(prev_seq) as usize;
            let len = s.executor_feed.len();
            let cur_len = self.rendered_feed_len.get();
            if prev_seq == 0 || delta == 0 || cur_len + delta > 200 || len < cur_len {
                self.feed_scroll.clear();
                for ev in &s.executor_feed {
                    self.feed_scroll.add(
                        &Text::new(&self.app, ev.as_str())
                            .fg(t.subtext1)
                            .wrap(WrapMode::Word),
                    );
                }
            } else {
                let start = len.saturating_sub(delta);
                for ev in &s.executor_feed[start..] {
                    self.feed_scroll.add(
                        &Text::new(&self.app, ev.as_str())
                            .fg(t.subtext1)
                            .wrap(WrapMode::Word),
                    );
                }
            }
            self.rendered_feed_seq.set(s.feed_seq);
            self.rendered_feed_len.set(len);
        }
    }

    fn sync_footer(&self, s: &AppState, t: &Theme, tw: u16) {
        if s.quit_armed {
            self.footer_left.set_text(vec![
                " q ".fg(t.red).bold(),
                " Press q again to quit · any other key cancels".fg(t.red),
            ]);
            self.footer_right.set_text("");
            return;
        }
        let in_text_input = s.view == ActiveView::Chat
            && !s.has_blocking_modal()
            && s.pending_permission.is_none()
            && matches!(
                s.chat_focus,
                ChatFocus::Composer
                    | ChatFocus::QuestionCustom
                    | ChatFocus::QuestionNote
                    | ChatFocus::EscalationVerdict
                    | ChatFocus::EscalationNote
            );
        let left: &[(&str, &str)] = if s.pending_permission.is_some() {
            &[
                ("↑/↓", "choose"),
                ("y/c/p/n", "decide"),
                ("enter", "confirm"),
            ]
        } else if s.quick_picker_open {
            if s.quick_picker.locked_role.is_some() {
                &[
                    ("type", "filter"),
                    ("↑/↓", "move"),
                    ("enter", "assign & retry"),
                    ("esc", "cancel"),
                ]
            } else {
                &[
                    ("type", "filter"),
                    ("tab", "role"),
                    ("↑/↓", "move"),
                    ("enter", "assign"),
                    ("esc", "done"),
                ]
            }
        } else if s.profile_modal_open {
            &[
                ("↑/↓", "move"),
                ("enter", "apply profile"),
                ("esc", "close"),
            ]
        } else if s.pending_provider_error.is_some() {
            &[
                ("↑/↓", "choose"),
                ("m", "change model"),
                ("p", "profile"),
                ("r", "retry"),
                ("esc", "stop"),
            ]
        } else if s.palette_open {
            &[("↑/↓", "move"), ("enter", "run"), ("esc", "close")]
        } else if s.sessions.open {
            if s.sessions.filtering {
                &[("type", "filter"), ("enter", "apply"), ("esc", "clear")]
            } else {
                &[
                    ("↑/↓", "move"),
                    ("enter", "open"),
                    ("n", "new"),
                    ("/", "filter"),
                    ("esc", "close"),
                ]
            }
        } else if s.view == ActiveView::Chat && s.pending_escalation.is_some() && !s.esc_deferred {
            &[("tab", "field"), ("enter", "submit"), ("esc", "defer")]
        } else {
            match s.view {
                ActiveView::Chat if s.slash_popover_open() => &[
                    ("↑/↓", "select"),
                    ("tab", "complete"),
                    ("enter", "run"),
                    ("esc", "close"),
                ],
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionOptions => {
                    if s.pending_question.as_ref().is_some_and(|q| q.multi_select) {
                        &[
                            ("↑/↓", "move"),
                            ("space", "toggle"),
                            ("tab", "note"),
                            ("enter", "submit"),
                            ("esc", "chat"),
                        ]
                    } else {
                        &[
                            ("↑/↓", "choose"),
                            ("tab", "note"),
                            ("enter", "submit"),
                            ("esc", "chat"),
                        ]
                    }
                }
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionCustom => {
                    &[("tab", "note"), ("enter", "submit"), ("esc", "options")]
                }
                ActiveView::Chat if s.chat_focus == ChatFocus::QuestionNote => {
                    &[("tab", "options"), ("enter", "submit"), ("esc", "options")]
                }
                ActiveView::Chat
                    if s.chat_focus == ChatFocus::Composer && s.input.is_empty() && tw < 96 =>
                {
                    &[("enter", "send"), ("tab", "view"), ("ctrl+p", "menu")]
                }
                ActiveView::Chat if s.chat_focus == ChatFocus::Composer && s.input.is_empty() => &[
                    ("enter", "send"),
                    ("/", "commands"),
                    ("tab", "next view"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Chat if s.chat_focus == ChatFocus::Composer && tw < 96 => {
                    &[("enter", "send"), ("ctrl+p", "menu")]
                }
                ActiveView::Chat if s.chat_focus == ChatFocus::Composer => &[
                    ("enter", "send"),
                    ("shift+enter", "newline"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Chat => &[("enter", "type"), ("s", "sessions"), ("ctrl+p", "palette")],
                ActiveView::Probes if s.probes_focus_feed => &[
                    ("tab", "table"),
                    ("↑/↓", "scroll"),
                    ("s", "sessions"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Probes => &[
                    ("tab", "feed"),
                    ("↑/↓", "select"),
                    ("s", "sessions"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Clone => &[
                    ("p", "pause"),
                    ("c", "cycle tier"),
                    ("s", "sessions"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Settings if s.editing_persona => &[("esc", "save persona")],
                ActiveView::Settings if s.settings_section == 7 && s.settings_focus_ext => &[
                    ("tab", "sections"),
                    ("↑/↓", "item"),
                    ("enter", "toggle"),
                    ("ctrl+p", "palette"),
                ],
                ActiveView::Settings => match s.settings_section {
                    0 => &[
                        ("↑/↓", "section"),
                        ("enter", "manage providers"),
                        ("s", "sessions"),
                        ("ctrl+p", "palette"),
                    ],
                    1 => &[
                        ("↑/↓", "section"),
                        ("enter", "models"),
                        ("p", "profiles"),
                        ("d", "decider"),
                        ("t", "turns"),
                    ],
                    2 => &[
                        ("↑/↓", "section"),
                        ("enter", "clone tier"),
                        ("space", "cycle"),
                        ("ctrl+p", "palette"),
                    ],
                    4 => &[
                        ("↑/↓", "section"),
                        ("enter", "edit persona"),
                        ("s", "sessions"),
                        ("ctrl+p", "palette"),
                    ],
                    6 => &[
                        ("↑/↓", "section"),
                        ("enter", "configure search"),
                        ("s", "sessions"),
                        ("ctrl+p", "palette"),
                    ],
                    7 => &[
                        ("↑/↓", "section"),
                        ("tab", "items"),
                        ("enter", "toggle"),
                        ("ctrl+p", "palette"),
                    ],
                    _ => &[("↑/↓", "section"), ("s", "sessions"), ("ctrl+p", "palette")],
                },
            }
        };
        self.footer_left.set_text(t.keycap_spans(left));
        let right: &[(&str, &str)] = if in_text_input {
            &[("esc", "nav"), ("ctrl+c", "quit")]
        } else if s.view == ActiveView::Chat && matches!(s.chat_focus, ChatFocus::QuestionOptions) {
            &[("ctrl+p", "palette"), ("ctrl+c", "quit")]
        } else if tw < 90 {
            &[("1-4", "views"), ("q×2", "quit")]
        } else {
            &[("1-4", "views"), ("?", "help"), ("q×2", "quit")]
        };
        self.footer_right.set_text(t.keycap_spans(right));
    }
}

fn compact_meter(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
    let turn = trimmed.split('|').next().unwrap_or("Turn 0").trim();
    let pct = trimmed
        .split('(')
        .nth(1)
        .and_then(|s| s.split(')').next())
        .unwrap_or("0%");
    format!("{turn} · {pct} ctx")
}
