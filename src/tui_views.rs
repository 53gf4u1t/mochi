use crate::ledger::RequirementStatus;
use crate::theme::Theme;
use crate::tui_modals::ModalsLayer;
use crate::tui_state::{ActiveView, AppState, ChatFocus};
use crate::tui_toast::{ToastHost, ToastItem};
use crate::tui_views_extra::{CloneView, SettingsView};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::Cell;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Retained OpenTUI widget tree for Mochi (OpenCode-grade tonal Catppuccin Mocha UI).
pub struct MochiUi {
    app: App,
    header_left: Text, header_right: Text, pub tabs: TabSelect, esc_chip: Text,
    chat_page: View, pub chat_scroll: ScrollBox, pub jump_latest: Text, rendered_chat: Cell<usize>,
    q_box: View, q_title: Text, q_guess: Text, pub q_select: Select,
    ans_box: View, pub ans_input: Textarea, note_box: View, pub note_input: Input, whisper: Text,
    probes_page: View, probe_kpi_cards: [View; 4], probe_kpis: [Text; 4], pub probe_table: Table, probe_table_box: View,
    pub feed_scroll: ScrollBox, feed_box: View, rendered_feed: Cell<usize>,
    pub clone_view: CloneView, pub settings_view: SettingsView,
    footer_left: Text, footer_right: Text, pub modals: ModalsLayer, pub toasts: ToastHost, last_err_shown: Cell<u64>,
}

impl MochiUi {
    pub fn build(app: &App, t: &Theme) -> Self {
        let (header_left, header_right) = (Text::new(app, "").fg(t.text), Text::new(app, "").fg(t.subtext0));
        let header = View::new(app).row().bg(t.mantle).padding_x(2).height(1)
            .justify(Justify::SpaceBetween).align_items(Align::Center).child(&header_left).child(&header_right);

        let tabs = TabSelect::new(app).options(["1 Chat", "2 Probes", "3 Clone", "4 Settings"])
            .tab_width(13).show_description(false).show_underline(false).grow(1.0)
            .colors(t.overlay0, t.base).focused_colors(t.text, t.base).selected_colors(t.accent, t.surface0);
        let esc_chip = Text::new(app, "● Escalation [e]").fg(t.red).bold().visible(false);
        let tab_row = View::new(app).row().bg(t.base).padding_x(2).gap(2).height(1).align_items(Align::Center).child(&tabs).child(&esc_chip);

        let chat_scroll = ScrollBox::new(app).sticky(true).scrollbars(true)
            .scrollbar_colors(t.surface1, t.mantle).scroll_acceleration(MacOsScroll::default())
            .content_padding(1).content_gap(1).grow(1.0);
        let jump_latest = Text::new(app, " ↓ Jump to latest ").fg(t.crust).bg(t.accent).bold()
            .absolute().position(Edge::Bottom, 1).position(Edge::Right, 2).z_index(20).visible(false);
        let chat_stream_wrap = View::new(app).grow(1.0).child(&chat_scroll).child(&jump_latest);

        let q_title = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word);
        let q_guess = Text::new(app, "").fg(t.overlay0).visible(false);
        let q_select = Select::new(app).show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.text, t.surface0).margin_edge(Edge::Top, 1).max_height(6);
        let q_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(0).visible(false).child(&q_title).child(&q_guess).child(&q_select);

        let ans_input = Textarea::new(app)
            .placeholder("Message Mochi…")
            .wrap(WrapMode::Word).bind("enter", EditorAction::Submit).bind("shift+enter", EditorAction::Newline)
            .bind("ctrl+v", EditorAction::Paste).height(2);
        let ans_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle)
            .padding_x(2).padding_y(1).child(&ans_input);

        let note_input = Input::new(app).placeholder("Optional reasoning — why does this feel better?").bind("ctrl+v", EditorAction::Paste);
        let note_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
            .padding_x(2).visible(false).child(&note_input);

        let whisper = Text::new(app, "").fg(t.subtext0);
        let composer = View::new(app).gap(1).padding_edge(Edge::Top, 1).child(&q_box).child(&ans_box).child(&note_box).child(&whisper);
        let chat_col = View::new(app).width(Length::percent(100.0)).max_width(106).align_self(Align::Center).grow(1.0).padding_x(2)
            .child(&chat_stream_wrap).child(&composer);
        let chat_page = View::new(app).padding_y(1).grow(1.0).child(&chat_col);

        let (pk0, pk1, pk2, pk3) = (Text::new(app, ""), Text::new(app, ""), Text::new(app, ""), Text::new(app, ""));
        let kpi = |lbl: &str, v: &Text| View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
            .padding_x(3).padding_y(1).grow(1.0).child(&Text::new(app, lbl).fg(t.overlay0)).child(v);
        let (kc0, kc1, kc2, kc3) = (
            kpi("Probes Passed", &pk0), kpi("Compiled Probes", &pk1),
            kpi("Circuit Breaker", &pk2), kpi("Resource Meter", &pk3),
        );
        let probe_kpi_row = View::new(app).row().gap(2).child(&kc0).child(&kc1).child(&kc2).child(&kc3);
        let probe_table = Table::new(app).set_columns([
            Column::new("Probe").width(ColumnWidth::Cells(18)), Column::new("@id").width(ColumnWidth::Cells(14)),
            Column::new("Stake").width(ColumnWidth::Cells(6)), Column::new("Status").width(ColumnWidth::Cells(10)), Column::new("Summary"),
        ]).striped(true).grow(1.0);
        let probe_table_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(1).grow(1.2)
            .child(&Text::new(app, "LivingLedger & Compiled Rust Probes").fg(t.text).bold()).child(&probe_table);
        let feed_scroll = ScrollBox::new(app).sticky(true).scrollbars(true).scrollbar_colors(t.surface1, t.mantle)
            .scroll_acceleration(MacOsScroll::default()).grow(1.0);
        let feed_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(1).height(8)
            .child(&Text::new(app, "Executor Feed").fg(t.subtext0).bold()).child(&feed_scroll);
        let probes_page = View::new(app).gap(1).padding_x(2).padding_y(1).grow(1.0).visible(false).child(&probe_kpi_row).child(&probe_table_box).child(&feed_box);

        let (clone_view, settings_view) = (CloneView::new(app, t), SettingsView::new(app, t));
        let body = View::new(app).grow(1.0).child(&chat_page).child(&probes_page).child(&clone_view.root).child(&settings_view.root);
        let (footer_left, footer_right) = (Text::new(app, "").fg(t.subtext0), Text::new(app, "").fg(t.subtext0));
        let footer = View::new(app).row().bg(t.mantle).padding_x(2).height(1)
            .justify(Justify::SpaceBetween).align_items(Align::Center).child(&footer_left).child(&footer_right);

        let modals = ModalsLayer::new(app, t);
        let toasts = ToastHost::new(app, t);
        let root = app.root();
        root.bg(t.base).add(&header).add(&tab_row).add(&body).add(&footer);
        modals.attach_to(&root);
        root.add(&toasts.container);

        Self {
            app: app.clone(), header_left, header_right, tabs, esc_chip,
            chat_page, chat_scroll, jump_latest, rendered_chat: Cell::new(0), q_box, q_title, q_guess, q_select,
            ans_box, ans_input, note_box, note_input, whisper,
            probes_page, probe_kpi_cards: [kc0, kc1, kc2, kc3], probe_kpis: [pk0, pk1, pk2, pk3], probe_table, probe_table_box, feed_scroll, feed_box, rendered_feed: Cell::new(0),
            clone_view, settings_view, footer_left, footer_right, modals, toasts, last_err_shown: Cell::new(0),
        }
    }

    pub fn sync(&self, s: &AppState) {
        let t = &s.theme;
        self.sync_header(s, t);
        self.tabs.select(s.view as usize);
        self.esc_chip.visible(s.pending_escalation.is_some() && s.esc_deferred);
        let (tw, th) = self.app.size();
        let (px, py) = (if tw < 92 { 1 } else if tw >= 150 { 3 } else { 2 }, if th < 28 { 0 } else { 1 });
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
        self.sync_footer(s, t, tw);
        self.modals.sync(s, t);
        if let Some(err) = &s.active_error {
            let mut h = DefaultHasher::new();
            (&err.badge, &err.title, &err.detail, &err.hint).hash(&mut h);
            let sig = h.finish().max(1);
            if self.last_err_shown.get() != sig {
                self.last_err_shown.set(sig);
                self.toasts.show(ToastItem::error(format!("[{}] {}", err.badge, err.title), format!("{}\n{}", err.detail, err.hint)));
            }
        } else if self.last_err_shown.get() != 0 {
            self.last_err_shown.set(0);
            self.toasts.dismiss();
        }
    }

    fn sync_header(&self, s: &AppState, t: &Theme) {
        let pass = s.ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count();
        let total = s.ledger.requirements.len();
        let (st_lbl, st_fg) = if s.pending_escalation.is_some() { ("● ESCALATION", t.red) }
            else if s.active_error.is_some() { ("● ERROR", t.red) }
            else if s.busy { ("● WORKING", t.yellow) } else { ("● READY", t.green) };
        let clone_chip = s.clone_metrics.ema_loss.map(|l| format!("Clone {l:.2}")).unwrap_or_else(|| format!("Clone {}", s.clone_metrics.preset));
        self.header_left.set_text(vec![
            "◆ MOCHI".fg(t.accent).bold(), "   ".into(),
            st_lbl.fg(st_fg).bold(), "   ".into(),
            format!("{} · {}", s.project_label, s.conv_label).fg(t.subtext0),
        ]);
        let p_fg = if pass == total && total > 0 { t.green } else { t.blue };
        self.header_right.set_text(vec![format!("Probes {pass}/{total}").fg(p_fg).bold(), "   ".into(), clone_chip.fg(t.subtext0)]);
    }

    fn sync_chat(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let pq_text = s.pending_question.as_ref().map(|q| q.question.as_str());
        let mut target_len = s.chat_history.len();
        if let (Some(pq), Some(last)) = (pq_text, s.chat_history.last())
            && (last.strip_prefix("Comp: ") == Some(pq) || last.strip_prefix("Companion: ") == Some(pq) || last.strip_prefix("Orch: ") == Some(pq))
        { target_len = target_len.saturating_sub(1); }

        if target_len < self.rendered_chat.get() { self.chat_scroll.clear(); self.rendered_chat.set(0); }
        for line in &s.chat_history[self.rendered_chat.get()..target_len] { self.push_chat_message(line, t); }
        self.rendered_chat.set(target_len);

        if let Some(q) = &s.pending_question {
            self.q_box.visible(true).padding_x(if tw < 96 { 2 } else { 3 });
            self.q_title.set_text(q.question.clone().fg(t.text).bold());
            if let Some(pred) = &q.clone_prediction { self.q_guess.set_text(format!("  Clone guess (unconfirmed): {}", pred.lines().next().unwrap_or(""))).visible(true); }
            else { self.q_guess.visible(false); }
            let mut opts: Vec<String> = q.options.iter().enumerate().map(|(i, o)| format!("[{}] {o}", i + 1)).collect();
            opts.push("Custom answer (type below)".into());
            let len = opts.len();
            let h = len.clamp(1, 6) as u32;
            self.q_select.height(h).options(opts).select(s.option_cursor.min(len.saturating_sub(1)));
        } else { self.q_box.visible(false); }

        let (ans_f, note_f) = (s.chat_focus == ChatFocus::Answer, s.chat_focus == ChatFocus::Note);
        self.ans_input.height(if th < 28 { 1 } else { 2 })
            .placeholder(if s.pending_question.is_some() { "Type a custom answer…" } else { "Message Mochi…" });
        self.ans_box.border_color(if ans_f { t.accent } else { t.surface1 }).padding_x(if tw < 96 { 2 } else { 3 }).padding_y(if th < 28 { 0 } else { 1 });
        if self.ans_input.text() != s.input { self.ans_input.set_text(&s.input); }
        let show_note = s.pending_question.is_some() || note_f || !s.note_input.is_empty();
        self.note_box.visible(show_note);
        if show_note {
            let note_ph = s.pending_question.as_ref().map(|q| q.note_prompt.as_str()).unwrap_or("Why does this feel better for you?");
            self.note_box.border_color(if note_f { t.accent } else { t.surface1 }).padding_x(if tw < 96 { 2 } else { 3 });
            self.note_input.placeholder(format!("Reasoning: {note_ph}"));
            if self.note_input.value() != s.note_input { self.note_input.set_value(&s.note_input); }
        }
        self.whisper.set_text(vec!["● ".fg(t.green), s.status_whisper.clone().fg(t.subtext0)]);
    }

    fn push_chat_message(&self, line: &str, t: &Theme) {
        if let Some(rest) = line.strip_prefix("User: ") {
            let mut sp: Vec<Span<'static>> = vec!["You  ".fg(t.blue).bold()];
            if let Some((ans, note)) = rest.split_once(" [Note: ") { sp.push(ans.to_string().fg(t.text)); sp.push(format!("  [Note: {note}").fg(t.overlay0)); }
            else { sp.push(rest.to_string().fg(t.text)); }
            let card = View::new(&self.app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.blue).padding_x(2)
                .child(&Text::new(&self.app, sp).wrap(WrapMode::Word).selectable(true));
            self.chat_scroll.add(&card);
        } else if let Some(rest) = line.strip_prefix("Comp: ").or_else(|| line.strip_prefix("Companion: ")).or_else(|| line.strip_prefix("Orch: ")) {
            let card = View::new(&self.app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).padding_x(2)
                .child(&Text::new(&self.app, "Mochi").fg(t.accent).bold())
                .child(&Markdown::new(&self.app).colors(t.markdown_colors()).set_markdown(rest));
            self.chat_scroll.add(&card);
        } else {
            self.chat_scroll.add(&Text::new(&self.app, format!("  {line}")).fg(t.overlay0).wrap(WrapMode::Word));
        }
    }

    fn sync_probes(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let kpi_py = u32::from(th >= 30);
        let box_px = if tw < 96 { 2 } else { 3 };
        for card in &self.probe_kpi_cards { card.padding_x(box_px).padding_y(kpi_py); }
        let pass = s.ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count();
        let total = s.ledger.requirements.len();
        self.probe_kpis[0].set_text(format!("{pass} / {total}").fg(t.green).bold());
        self.probe_kpis[1].set_text(format!("{} active", s.probes.len().max(total)).fg(t.blue).bold());
        self.probe_kpis[2].set_text(format!("{} consecutive", s.settings.circuit_breaker_threshold).fg(t.accent).bold());
        self.probe_kpis[3].set_text(compact_meter(&s.meter_line).fg(t.text).bold());
        self.probe_table_box.padding_x(box_px).border_color(if !s.probes_focus_feed { t.accent } else { t.surface0 });
        self.feed_box.padding_x(box_px).height(if th < 28 { 5 } else if th >= 45 { 11 } else { 8 }).border_color(if s.probes_focus_feed { t.accent } else { t.surface0 });
        if s.ledger.requirements.is_empty() {
            self.probe_table.set_rows([["-", "-", "-", "IDLE", "No probes compiled yet — keep chatting in 1 Chat"]]).select(None);
        } else {
            let rows: Vec<[String; 5]> = s.ledger.requirements.iter().map(|r| [
                r.probe_name.clone().unwrap_or_else(|| "-".into()), r.id.clone(), format!("{}/10", r.stake), r.status.badge().into(), r.summary.clone(),
            ]).collect();
            let len = rows.len();
            self.probe_table.set_rows(rows).select(Some(s.probe_cursor.min(len.saturating_sub(1))));
        }
        if s.executor_feed.len() < self.rendered_feed.get() { self.feed_scroll.clear(); self.rendered_feed.set(0); }
        for ev in &s.executor_feed[self.rendered_feed.get()..] { self.feed_scroll.add(&Text::new(&self.app, ev.as_str()).fg(t.subtext1).wrap(WrapMode::Word)); }
        self.rendered_feed.set(s.executor_feed.len());
    }

    fn sync_footer(&self, s: &AppState, t: &Theme, tw: u16) {
        if s.quit_armed {
            self.footer_left.set_text(vec![" q ".fg(t.red).bold(), " Press q again to quit · any other key cancels".fg(t.red)]);
            self.footer_right.set_text("");
            return;
        }
        let left: &[(&str, &str)] = if s.pending_permission.is_some() { &[("y", "once"), ("c", "conv"), ("p", "project"), ("n/esc", "deny")] }
            else if s.palette_open { &[("↑/↓", "move"), ("enter", "run"), ("esc", "close")] }
            else if s.sessions.open { if s.sessions.filtering { &[("type", "filter"), ("enter", "apply"), ("esc", "clear")] } else { &[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")] } }
            else if s.pending_escalation.is_some() && !s.esc_deferred { &[("tab", "field"), ("enter", "submit"), ("esc", "defer")] }
            else { match s.view {
                ActiveView::Chat if s.chat_focus != ChatFocus::Nav => &[("↑/↓", "option"), ("tab", "note"), ("enter", "send"), ("esc", "nav")],
                ActiveView::Chat => &[("enter", "type"), ("s", "sessions"), ("/", "palette")],
                ActiveView::Probes if s.probes_focus_feed => &[("tab", "table"), ("↑/↓", "scroll"), ("s", "sessions"), ("/", "palette")],
                ActiveView::Probes => &[("tab", "feed"), ("↑/↓", "select"), ("s", "sessions"), ("/", "palette")],
                ActiveView::Clone => &[("p", "pause"), ("c", "cycle tier"), ("s", "sessions"), ("/", "palette")],
                ActiveView::Settings if s.editing_persona => &[("esc", "save persona")],
                ActiveView::Settings if s.settings_section == 7 && s.settings_focus_ext => &[("tab", "sections"), ("↑/↓", "item"), ("enter", "toggle"), ("/", "palette")],
                ActiveView::Settings => match s.settings_section {
                    0 => &[("↑/↓", "section"), ("enter", "manage providers"), ("s", "sessions"), ("/", "palette")],
                    1 => &[("↑/↓", "section"), ("enter", "models"), ("d", "decider"), ("t", "turns")],
                    2 => &[("↑/↓", "section"), ("enter", "clone tier"), ("space", "cycle"), ("/", "palette")],
                    4 => &[("↑/↓", "section"), ("enter", "edit persona"), ("s", "sessions"), ("/", "palette")],
                    6 => &[("↑/↓", "section"), ("enter", "runtime setup"), ("s", "sessions"), ("/", "palette")],
                    7 => &[("↑/↓", "section"), ("tab", "items"), ("enter", "toggle"), ("/", "palette")],
                    _ => &[("↑/↓", "section"), ("s", "sessions"), ("/", "palette")],
                },
            }};
        self.footer_left.set_text(t.keycap_spans(left));
        let right: &[(&str, &str)] = if tw < 90 { &[("1-4", "views"), ("q×2", "quit")] } else { &[("1-4", "views"), ("?", "help"), ("q×2", "quit")] };
        self.footer_right.set_text(t.keycap_spans(right));
    }
}

fn compact_meter(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
    let turn = trimmed.split('|').next().unwrap_or("Turn 0").trim();
    let pct = trimmed.split('(').nth(1).and_then(|s| s.split(')').next()).unwrap_or("0%");
    format!("{turn} · {pct} ctx")
}
