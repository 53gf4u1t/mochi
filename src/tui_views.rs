use crate::ledger::RequirementStatus;
use crate::theme::Theme;
use crate::tui_modals::{render_error_card, render_escalation_modal, render_help_modal, render_palette_modal, render_permission_modal, render_setup_wizard};
use crate::tui_sessions::render_sessions_modal;
use crate::tui_state::{ActiveView, AppState, ChatFocus};
use crate::tui_views_extra::{render_clone_lab, render_settings_view};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Padding, Paragraph, Wrap};

pub fn render_ui(frame: &mut Frame<'_>, state: &AppState) {
    let t = &state.theme;
    frame.render_widget(Block::default().style(t.base_bg()), frame.area());
    let rows = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Min(10), Constraint::Length(1)]).split(frame.area());
    render_top_strip(frame, rows[0], state, t);
    render_tab_bar(frame, rows[1], state, t);
    match state.view {
        ActiveView::Chat => render_chat_zen(frame, rows[2], state, t),
        ActiveView::Probes => render_probes_view(frame, rows[2], state, t),
        ActiveView::Clone => render_clone_lab(frame, rows[2], state, t),
        ActiveView::Settings => render_settings_view(frame, rows[2], state, t),
    }
    render_keycap_footer(frame, rows[3], state, t);

    if let Some(perm) = &state.pending_permission { render_permission_modal(frame, perm, t); }
    else if state.wizard.active { render_setup_wizard(frame, &state.wizard); }
    else if state.help_open { render_help_modal(frame, t); }
    else if state.palette_open { render_palette_modal(frame, state, t); }
    else if state.sessions.open { render_sessions_modal(frame, &state.sessions, t); }
    else if let Some(esc) = &state.pending_escalation && !state.esc_deferred { render_escalation_modal(frame, esc, state, t); }
    else if let Some(err) = &state.active_error { render_error_card(frame, err, t); }
}

fn render_top_strip(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let pass = s.ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count();
    let total = s.ledger.requirements.len();
    let (status_lbl, status_st) = if s.pending_escalation.is_some() { (" ESCALATION ", t.pill_red()) }
        else if s.active_error.is_some() { (" ERROR ", t.pill_red()) }
        else if s.busy { (" WORKING ", t.pill_yellow()) } else { (" READY ", t.pill_green()) };
    let clone_chip = match s.clone_metrics.ema_loss {
        Some(l) => format!(" Clone {:.2} ", l),
        None => format!(" Clone {} ", s.clone_metrics.preset),
    };
    let line = Line::from(vec![
        Span::raw(" "), Span::styled(" MOCHI ", t.pill_accent()), Span::raw(" "),
        Span::styled(status_lbl, status_st), Span::raw("  "),
        Span::styled(format!("{} · {}", s.project_label, s.conv_label), Style::default().fg(t.subtext0)),
        Span::raw("   "),
        Span::styled(format!(" Probes {pass}/{total} "), if pass == total && total > 0 { t.pill_green() } else { t.pill_blue() }),
        Span::raw(" "), Span::styled(clone_chip, t.pill_blue()),
    ]);
    frame.render_widget(Paragraph::new(line).style(t.base_bg()), area);
}

fn render_tab_bar(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let mut spans = vec![Span::raw(" ")];
    for v in ActiveView::ALL {
        let st = if s.view == v { t.pill_accent() } else { Style::default().fg(t.subtext0) };
        spans.push(Span::styled(format!(" {} ", v.label()), st));
        spans.push(Span::raw("  "));
    }
    if s.pending_escalation.is_some() && s.esc_deferred {
        spans.push(Span::styled(" ● Pending Escalation [e] ", t.pill_red()));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)).style(t.base_bg()), area);
}

/// C1 · Zen Chat Stream (minimal chrome, centered measure, inline AskQuestion + Note box).
fn render_chat_zen(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let margin = area.width.saturating_sub(106) / 2;
    let col = Rect { x: area.x + margin, y: area.y, width: area.width.saturating_sub(margin * 2), height: area.height };
    let q_height = s.pending_question.as_ref().map(|q| (q.options.len() as u16 + 5).min(11)).unwrap_or(0);
    let chunks = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(q_height), Constraint::Length(3), Constraint::Length(3), Constraint::Length(1)]).split(col);

    let pending_q_text = s.pending_question.as_ref().map(|q| q.question.as_str());
    let mut visible: Vec<&String> = s.chat_history.iter().collect();
    if let (Some(pq), Some(last)) = (pending_q_text, visible.last())
        && (last.strip_prefix("Orch: ") == Some(pq) || last.strip_prefix("Orchestrator: ") == Some(pq)) {
        visible.pop();
    }
    let start = visible.len().saturating_sub(chunks[0].height as usize);
    let mut msgs: Vec<Line<'_>> = vec![Line::from("")];
    for l in &visible[start..] {
        if let Some(rest) = l.strip_prefix("User: ") {
            if let Some((ans, note)) = rest.split_once(" [Note: ") {
                msgs.push(Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(t.blue)), Span::styled("You  ", Style::default().fg(t.blue).add_modifier(Modifier::BOLD)),
                    Span::styled(ans, Style::default().fg(t.text)), Span::styled(format!("  [Note: {note}"), Style::default().fg(t.overlay0)),
                ]));
            } else {
                msgs.push(Line::from(vec![Span::styled("▎ ", Style::default().fg(t.blue)), Span::styled("You  ", Style::default().fg(t.blue).add_modifier(Modifier::BOLD)), Span::styled(rest, Style::default().fg(t.text))]));
            }
        } else if let Some(rest) = l.strip_prefix("Orch: ").or_else(|| l.strip_prefix("Orchestrator: ")) {
            msgs.push(Line::from(vec![Span::styled("▎ ", Style::default().fg(t.accent)), Span::styled("Mochi  ", Style::default().fg(t.accent).add_modifier(Modifier::BOLD)), Span::styled(rest, Style::default().fg(t.text))]));
        } else {
            msgs.push(Line::from(Span::styled(format!("  {l}"), Style::default().fg(t.subtext0))));
        }
        msgs.push(Line::from(""));
    }
    frame.render_widget(Paragraph::new(msgs).wrap(Wrap { trim: false }).style(t.base_bg()), chunks[0]);

    if let Some(q) = &s.pending_question {
        let rule = "─".repeat(col.width.saturating_sub(2) as usize);
        let mut qlines = vec![
            Line::from(Span::styled(rule, Style::default().fg(t.surface0))),
            Line::from(vec![Span::styled("▎ ", Style::default().fg(t.accent)), Span::styled(&q.question, Style::default().fg(t.text).add_modifier(Modifier::BOLD))]),
        ];
        if let Some(pred) = &q.clone_prediction {
            qlines.push(Line::from(Span::styled(format!("  Clone guess (unconfirmed): {}", pred.lines().next().unwrap_or("")), Style::default().fg(t.overlay0))));
        }
        for (i, opt) in q.options.iter().enumerate() {
            let sel = i == s.option_cursor;
            let st = if sel { t.row_selected() } else { Style::default().fg(t.subtext1) };
            qlines.push(Line::from(Span::styled(format!("  {} [{}] {opt} ", if sel { "▸" } else { " " }, i + 1), st)));
        }
        let custom_sel = s.option_cursor >= q.options.len();
        qlines.push(Line::from(Span::styled(format!("  {} Custom answer (type below) ", if custom_sel { "▸" } else { " " }), if custom_sel { t.row_selected() } else { Style::default().fg(t.overlay0) })));
        frame.render_widget(Paragraph::new(qlines).wrap(Wrap { trim: false }).style(t.base_bg()), chunks[1]);
    }

    let ans_focus = s.chat_focus == ChatFocus::Answer;
    let ans_title = if ans_focus { " › Answer (typing · Esc: nav) " } else { " Answer (i: type) " };
    let ans_body = if ans_focus { format!("{}_", s.input) } else { s.input.clone() };
    frame.render_widget(Paragraph::new(ans_body).style(t.mantle_bg())
        .block(Block::default().title(ans_title).borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(ans_focus))), chunks[2]);

    let note_focus = s.chat_focus == ChatFocus::Note;
    let note_ph = s.pending_question.as_ref().map(|q| q.note_prompt.as_str()).unwrap_or("Why does this feel better for you? (optional <think>)");
    let note_title = format!(" Reasoning Note [Tab] · {} ", clip_text(note_ph, col.width.saturating_sub(30) as usize));
    let note_body = if s.note_input.is_empty() && !note_focus { note_ph.to_string() } else if note_focus { format!("{}_", s.note_input) } else { s.note_input.clone() };
    let note_style = if s.note_input.is_empty() && !note_focus { Style::default().fg(t.overlay0).bg(t.mantle) } else { t.mantle_bg() };
    frame.render_widget(Paragraph::new(note_body).style(note_style)
        .block(Block::default().title(note_title).borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(note_focus))), chunks[3]);

    let whisper = Line::from(vec![Span::styled("● ", Style::default().fg(t.green)), Span::styled(&s.status_whisper, Style::default().fg(t.subtext0))]);
    frame.render_widget(Paragraph::new(whisper).style(t.base_bg()), chunks[4]);
}

/// A2 · Probes & Parallel Worktrees (KPI row + LivingLedger table + Executor feed).
fn render_probes_view(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let chunks = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Percentage(52), Constraint::Min(6)]).split(area);
    let kpis = Layout::default().direction(Direction::Horizontal).constraints([Constraint::Ratio(1, 4); 4]).split(chunks[0]);
    let pass = s.ledger.requirements.iter().filter(|r| r.status == RequirementStatus::Pass).count();
    let total = s.ledger.requirements.len();
    for (i, (k, v, col)) in [
        ("Probes Passed", format!("{pass} / {total}"), t.green),
        ("Compiled Probes", format!("{} active", s.probes.len().max(total)), t.blue),
        ("Circuit Breaker", format!("{} consecutive", s.settings.circuit_breaker_threshold), t.accent),
        ("Resource Meter", compact_meter(&s.meter_line), t.text),
    ].into_iter().enumerate() {
        frame.render_widget(Paragraph::new(Line::from(Span::styled(format!(" {v}"), Style::default().fg(col).add_modifier(Modifier::BOLD))))
            .style(t.base_bg()).block(Block::default().title(format!(" {k} ")).borders(Borders::ALL).border_style(t.border(false))), kpis[i]);
    }

    let sum_w = (chunks[1].width as usize).saturating_sub(56).max(16);
    let mut rows = vec![Line::from(Span::styled(format!(" {:<18} {:<14} {:<6} {:<10} {}", "Probe", "@id", "Stake", "Status", "Summary"), Style::default().fg(t.subtext0)))];
    if s.ledger.requirements.is_empty() {
        rows.push(Line::from(Span::styled("  (No probes compiled yet — keep chatting in 1 Chat)", Style::default().fg(t.overlay0))));
    }
    for (idx, r) in s.ledger.requirements.iter().enumerate() {
        let sel = idx == s.probe_cursor && !s.probes_focus_feed;
        let st_col = match r.status { RequirementStatus::Pass => t.green, RequirementStatus::Fail | RequirementStatus::Escalated => t.red, RequirementStatus::Appeal => t.yellow, RequirementStatus::Pending => t.subtext0 };
        let base_st = if sel { t.row_selected() } else { Style::default().fg(t.text) };
        rows.push(Line::from(vec![
            Span::styled(format!(" {:<18} {:<14} {:<6} ", clip_text(r.probe_name.as_deref().unwrap_or("-"), 18), clip_text(&r.id, 14), format!("{}/10", r.stake)), base_st),
            Span::styled(format!("{:<10} ", r.status.badge()), Style::default().fg(st_col).add_modifier(Modifier::BOLD)),
            Span::styled(clip_text(&r.summary, sum_w), base_st),
        ]));
    }
    frame.render_widget(Paragraph::new(rows).style(t.base_bg())
        .block(Block::default().title(" LivingLedger & Compiled Rust Probes ").borders(Borders::ALL).border_style(t.border(!s.probes_focus_feed))), chunks[1]);

    let max_ev = chunks[2].height.saturating_sub(2) as usize;
    let start = s.executor_feed.len().saturating_sub(max_ev);
    let evs: Vec<Line<'_>> = s.executor_feed[start..].iter().map(|e| Line::from(Span::styled(format!(" {e}"), Style::default().fg(t.subtext1)))).collect();
    frame.render_widget(Paragraph::new(evs).wrap(Wrap { trim: false }).style(t.base_bg())
        .block(Block::default().title(" Executor Feed ").borders(Borders::ALL).border_style(t.border(s.probes_focus_feed))), chunks[2]);
}

/// Signature Catppuccin Mocha bottom keyboard shortcut keycap bar (zero F-keys, zero Ctrl shortcuts).
fn render_keycap_footer(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    if s.quit_armed {
        frame.render_widget(Paragraph::new(Line::from(vec![Span::raw(" "), Span::styled(" q ", t.pill_red()), Span::styled(" Press q again to quit · any other key cancels", Style::default().fg(t.red))])).style(t.mantle_bg()), area);
        return;
    }
    let left: &[(&str, &str)] = if s.pending_permission.is_some() {
        &[("y", "Once"), ("c", "Conv"), ("p", "Project"), ("n/Esc", "Deny")]
    } else if s.palette_open {
        &[("↑/↓", "Move"), ("Enter", "Run"), ("Esc", "Close")]
    } else if s.sessions.open {
        if s.sessions.filtering { &[("Type", "Filter"), ("Enter", "Apply"), ("Esc", "Clear")] }
        else { &[("↑/↓", "Move"), ("Enter", "Open"), ("n", "New"), ("/", "Filter"), ("Esc", "Close")] }
    } else if s.pending_escalation.is_some() && !s.esc_deferred {
        &[("Tab", "Field"), ("Enter", "Submit"), ("Esc", "Defer")]
    } else {
        match s.view {
            ActiveView::Chat if s.chat_focus != ChatFocus::Nav => &[("↑/↓", "Option"), ("Tab", "Note"), ("Enter", "Send"), ("Esc", "Nav")],
            ActiveView::Chat => &[("i", "Type"), ("s", "Sessions"), ("/", "Palette")],
            ActiveView::Probes => &[("Tab", "Pane"), ("j/k", "Select"), ("s", "Sessions"), ("/", "Palette")],
            ActiveView::Clone => &[("p", "Pause"), ("f", "Feather"), ("b", "Balanced"), ("s", "Sessions")],
            ActiveView::Settings => &[("j/k", "Section"), ("Enter", "Edit/Toggle"), ("s", "Sessions")],
        }
    };
    let right: &[(&str, &str)] = &[("1-4", "Views"), ("?", "Help"), ("q×2", "Quit")];
    let fmt = |items: &[(&str, &str)]| -> Vec<Span<'_>> {
        let mut out = Vec::new();
        for (k, l) in items { out.push(Span::styled(format!(" {k} "), t.keycap())); out.push(Span::styled(format!(" {l}  "), t.key_label())); }
        out
    };
    let (ls, rs) = (fmt(left), fmt(right));
    let lw: usize = ls.iter().map(|sp| sp.content.chars().count()).sum();
    let rw: usize = rs.iter().map(|sp| sp.content.chars().count()).sum();
    let gap = (area.width as usize).saturating_sub(lw + rw + 2);
    let mut all = vec![Span::raw(" ")];
    all.extend(ls); all.push(Span::raw(" ".repeat(gap))); all.extend(rs);
    frame.render_widget(Paragraph::new(Line::from(all)).style(t.mantle_bg()), area);
}

fn compact_meter(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
    let turn = trimmed.split('|').next().unwrap_or("Turn 0").trim();
    let pct = trimmed.split('(').nth(1).and_then(|s| s.split(')').next()).unwrap_or("0%");
    format!("{turn} · {pct} ctx")
}

fn clip_text(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max || max < 2 { return s.chars().take(max).collect(); }
    format!("{}…", s.chars().take(max - 1).collect::<String>())
}
