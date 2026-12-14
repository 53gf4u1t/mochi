use crate::theme::Theme;
use crate::tui_state::{AppState, ChatFocus, PendingEscalation};
use opentui::prelude::*;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
pub const MAX_Q_OPTS: usize = 7; // up to 6 model options + 1 "Other" row
pub const MAX_SLASH_ROWS: usize = 6;

pub const PERM_CHOICES: [(&str, &str); 4] = [
    ("1. Yes, allow once", "y"),
    ("2. Yes, allow for this conversation", "c"),
    ("3. Yes, allow for this project", "p"),
    ("4. No, deny", "n / esc"),
];

/// Compact 1-line Claude-Code-style live Activity Strip (0 height when both Companion & Pipeline are idle).
pub struct ActivityStrip {
    pub root: View,
    text: Text,
    hint: Text,
}

impl ActivityStrip {
    pub fn new(app: &App, t: &Theme) -> Self {
        let text = Text::new(app, "").fg(t.subtext1).wrap(WrapMode::None);
        let hint = Text::new(app, "Probes ↗").fg(t.overlay0).shrink(0.0);
        let root = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center)
            .padding_x(2).height(1).gap(2).shrink(0.0).visible(false).child(&text).child(&hint);
        Self { root, text, hint }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        if let Some(line) = s.activity_line() {
            let spin = SPINNER[s.spinner_tick % SPINNER.len()];
            self.text.set_text(vec![format!("{spin} ").fg(t.accent).bold(), line.fg(t.subtext1)]);
            self.hint.visible(s.pipeline_phase.is_active() && tw >= 88);
            self.root.visible(true);
        } else {
            self.root.visible(false);
        }
    }
}

/// Self-contained Codex-style Inline Question Card (options + multi-select + inline Other input + inline Note box).
pub struct QuestionCard {
    pub root: View,
    pub mini_bar: View,
    mini_text: Text,
    pub mini_dismiss: Text,
    pub card: View,
    hdr_title: Text,
    pub hdr_minimize: Text,
    q_title: Text,
    q_guess: Text,
    pub opt_rows: Vec<View>,
    opt_texts: Vec<Text>,
    pub other_row: View,
    other_label: Text,
    pub custom_input: Input,
    note_label: Text,
    pub note_box: View,
    pub note_input: Input,
    footer_hint: Text,
    pub submit_btn: Text,
}

impl QuestionCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let mini_text = Text::new(app, "").fg(t.subtext1).wrap(WrapMode::None);
        let mini_dismiss = Text::new(app, "× dismiss").fg(t.overlay0).shrink(0.0);
        let mini_bar = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2)
            .border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle)
            .padding_x(2).height(1).shrink(0.0).visible(false).child(&mini_text).child(&mini_dismiss);

        let hdr_title = Text::new(app, t.pill_spans("Question", t.crust, t.accent, t.mantle)).shrink(0.0);
        let hdr_minimize = Text::new(app, "esc minimize").fg(t.overlay0).shrink(0.0);
        let hdr = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2)
            .margin_edge(Edge::Bottom, 1).shrink(0.0).child(&hdr_title).child(&hdr_minimize);

        let q_title = Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word).shrink(0.0);
        let q_guess = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0).visible(false);

        let mut opt_rows = Vec::with_capacity(MAX_Q_OPTS - 1);
        let mut opt_texts = Vec::with_capacity(MAX_Q_OPTS - 1);
        let mut opts_box = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
        for _ in 0..(MAX_Q_OPTS - 1) {
            let txt = Text::new(app, "").fg(t.subtext1).wrap(WrapMode::Word);
            let row = View::new(app)
                .border(BorderStyle::Single)
                .border_sides(Sides::LEFT)
                .border_color(t.mantle)
                .bg(t.mantle)
                .padding_x(2)
                .shrink(0.0)
                .visible(false)
                .child(&txt);
            opts_box = opts_box.child(&row);
            opt_rows.push(row);
            opt_texts.push(txt);
        }

        // Unified "Other" option block: merges the numbered Other label + inline custom input cleanly
        // with bottom padding when active — zero duplicate gray bars.
        let other_label = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0);
        let custom_input = Input::new(app)
            .placeholder("Type your custom answer…")
            .bind("ctrl+v", EditorAction::Paste)
            .margin_edge(Edge::Left, 4)
            .visible(false);
        let other_row = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.mantle)
            .bg(t.mantle)
            .padding_x(2)
            .gap(0)
            .shrink(0.0)
            .child(&other_label)
            .child(&custom_input);
        opts_box = opts_box.child(&other_row);

        let note_label = Text::new(app, "Note (optional)").fg(t.overlay1).margin_edge(Edge::Top, 1).shrink(0.0);
        let note_input = Input::new(app).placeholder("Why does this feel better?").bind("ctrl+v", EditorAction::Paste);
        let note_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1)
            .bg(t.mantle).padding_x(2).padding_y(1).shrink(0.0).child(&note_input);

        let footer_hint = Text::new(app, "").fg(t.overlay1);
        let submit_btn = Text::new(app, t.pill_spans("Submit", t.crust, t.accent, t.mantle)).shrink(0.0);
        let footer = View::new(app).row().justify(Justify::End).align_items(Align::Center).gap(2)
            .margin_edge(Edge::Top, 1).shrink(0.0).child(&footer_hint).child(&submit_btn);

        let card = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent)
            .bg(t.mantle).padding_x(4).padding_y(1).gap(0).shrink(0.0).visible(false)
            .child(&hdr).child(&q_title).child(&q_guess).child(&opts_box).child(&note_label).child(&note_box).child(&footer);

        let root = View::new(app).gap(0).shrink(0.0).visible(false).child(&mini_bar).child(&card);
        Self { root, mini_bar, mini_text, mini_dismiss, card, hdr_title, hdr_minimize, q_title, q_guess, opt_rows, opt_texts, other_row, other_label, custom_input, note_label, note_box, note_input, footer_hint, submit_btn }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let Some(q) = &s.pending_question else {
            self.root.visible(false);
            return;
        };
        if s.has_inline_urgent_dock() {
            self.root.visible(false);
            return;
        }
        self.root.visible(true);
        let px = if tw < 96 { 2 } else { 3 };
        if s.question_minimized {
            self.card.visible(false);
            self.mini_bar.visible(true).bg(t.mantle).border_color(t.accent).padding_x(px);
            let max_c = (tw as usize).min(90).saturating_sub(44).max(16);
            let mut preview: String = q.question.chars().take(max_c).collect();
            if q.question.chars().count() > max_c { preview.push('…'); }
            self.mini_text.set_text(vec![
                "▸ Question: ".fg(t.accent).bold(),
                preview.fg(t.text),
                "  (↑ expand)".fg(t.overlay0),
            ]);
            return;
        }
        self.mini_bar.visible(false);
        let focused = matches!(s.chat_focus, ChatFocus::QuestionOptions | ChatFocus::QuestionCustom | ChatFocus::QuestionNote);
        self.card.visible(true).bg(t.mantle).padding_x(if tw < 96 { 2 } else { 4 }).padding_y(u32::from(th >= 26))
            .border_color(if focused { t.accent } else { t.surface1 });
        self.hdr_title.set_text(t.pill_spans(
            if q.multi_select { "Question · Multi" } else { "Question" },
            t.crust,
            t.accent,
            t.mantle,
        ));
        self.hdr_minimize.visible(tw >= 80);
        self.q_title.set_text(q.question.clone().fg(t.text).bold());
        if let Some(pred) = &q.clone_prediction {
            self.q_guess.set_text(format!("Clone leans toward: {}", pred.lines().next().unwrap_or("")).fg(t.overlay0)).visible(true);
        } else {
            self.q_guess.visible(false);
        }

        let opt_count = q.options.len().min(MAX_Q_OPTS - 1);
        let other_idx = opt_count;
        let cur = s.option_cursor.min(other_idx);
        let opts_focused = s.chat_focus == ChatFocus::QuestionOptions;
        let custom_focused = s.chat_focus == ChatFocus::QuestionCustom;
        let note_focused = s.chat_focus == ChatFocus::QuestionNote;

        for i in 0..(MAX_Q_OPTS - 1) {
            if i < opt_count {
                let is_cur = cur == i;
                let highlight = is_cur && opts_focused;
                let checked = s.question_selected.contains(&i);
                let marker = if q.multi_select {
                    if checked { "[✓] " } else { "[ ] " }
                } else { "" };
                let prefix = format!("{marker}{}.  ", i + 1);
                self.opt_rows[i]
                    .visible(true)
                    .bg(if highlight { t.surface0 } else { t.mantle })
                    .border_color(if highlight { t.accent } else { t.mantle });
                self.opt_texts[i].set_text(vec![
                    prefix.fg(if is_cur || checked { t.accent } else { t.overlay1 }).bold(),
                    q.options[i].clone().fg(if is_cur { t.text } else { t.subtext1 }),
                ]);
            } else {
                self.opt_rows[i].visible(false);
            }
        }

        // Single unified "Other" block: only highlighted when Other/Custom is the single active focus,
        // with inline input + bottom padding merged cleanly inside.
        let other_active = (cur == other_idx && opts_focused) || custom_focused;
        let show_custom_input = other_active || !s.question_custom.is_empty();
        let other_bg = if other_active { t.surface0 } else { t.mantle };
        self.other_row
            .visible(true)
            .bg(other_bg)
            .border_color(if other_active { t.accent } else { t.mantle })
            .padding_edge(Edge::Bottom, u32::from(show_custom_input));
        self.other_label.set_text(vec![
            format!("{}.  ", other_idx + 1)
                .fg(if cur == other_idx || custom_focused { t.accent } else { t.overlay1 })
                .bold(),
            if show_custom_input {
                "Other".fg(if other_active { t.text } else { t.subtext1 })
            } else {
                "Other — type a custom answer".fg(t.overlay0)
            },
        ]);
        self.custom_input
            .colors(t.text, other_bg)
            .focused_colors(t.text, other_bg)
            .visible(show_custom_input);
        if self.custom_input.value() != s.question_custom {
            self.custom_input.set_value(&s.question_custom);
        }

        let note_ph = if q.note_prompt.trim().is_empty() { "Why does this feel better?".into() }
            else { q.note_prompt.clone() };
        let note_bg = if note_focused { t.surface0 } else { t.mantle };
        self.note_label.set_text("Note (optional):".fg(if note_focused { t.accent } else { t.overlay1 }));
        self.note_input
            .colors(t.text, note_bg)
            .focused_colors(t.text, note_bg)
            .placeholder(note_ph);
        self.note_box
            .bg(note_bg)
            .border_color(if note_focused { t.accent } else { t.surface1 })
            .padding_y(u32::from(th >= 28));
        if self.note_input.value() != s.note_input { self.note_input.set_value(&s.note_input); }

        self.footer_hint.visible(false);
        self.submit_btn.set_text(t.pill_spans("Submit", t.crust, t.accent, t.mantle)).visible(tw >= 76);
    }
}

/// Inline Codex/Claude-Code Permission Approval Card (docks above Chat composer OR above footer on other views).
pub struct PermissionCard {
    pub root: View,
    meta: Text,
    pub choice_rows: [View; 4],
    choice_left: [Text; 4],
    choice_right: [Text; 4],
}

impl PermissionCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, "Permission Required · Sandbox").fg(t.red).bold().shrink(0.0);
        let meta = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).shrink(0.0);
        let mut choice_rows = Vec::with_capacity(4);
        let mut choice_left = Vec::with_capacity(4);
        let mut choice_right = Vec::with_capacity(4);
        let mut list = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
        for (lbl, key) in PERM_CHOICES {
            let l = Text::new(app, lbl).fg(t.subtext1);
            let r = Text::new(app, key).fg(t.overlay0).shrink(0.0);
            let row = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center)
                .bg(t.mantle).padding_x(2).shrink(0.0).child(&l).child(&r);
            list = list.child(&row);
            choice_rows.push(row);
            choice_left.push(l);
            choice_right.push(r);
        }
        let root = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.red)
            .bg(t.mantle).padding_x(3).padding_y(1).gap(0).shrink(0.0).visible(false)
            .child(&title).child(&meta).child(&list);
        Self {
            root, meta,
            choice_rows: choice_rows.try_into().ok().unwrap(),
            choice_left: choice_left.try_into().ok().unwrap(),
            choice_right: choice_right.try_into().ok().unwrap(),
        }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, show: bool) {
        let Some(p) = &s.pending_permission else { self.root.visible(false); return; };
        if !show { self.root.visible(false); return; }
        self.root.visible(true).padding_x(if tw < 96 { 2 } else { 3 });
        let paths = p.paths.iter().map(|x| x.display().to_string()).collect::<Vec<_>>().join(", ");
        let scope_label = if paths.is_empty() { "Scope    " } else { "Outside  " };
        let scope_val = if paths.is_empty() { "Outbound network (IP)".to_string() } else { paths };
        self.meta.set_text(vec![
            "Command  ".fg(t.overlay0), format!("{}\n", p.command).fg(t.text).bold(),
            scope_label.fg(t.overlay0), format!("{scope_val}\n").fg(t.peach),
            "Reason   ".fg(t.overlay0), p.reason.clone().fg(t.subtext0),
        ]);
        let cur = s.perm_cursor.min(3);
        for i in 0..4 {
            let sel = cur == i;
            let (lbl, key) = PERM_CHOICES[i];
            let prefix = if sel { "▸ " } else { "  " };
            self.choice_rows[i].bg(if sel { t.surface0 } else { t.mantle });
            self.choice_left[i].set_text(vec![
                prefix.fg(if sel { if i == 3 { t.red } else { t.green } } else { t.overlay0 }).bold(),
                lbl.fg(if sel { t.text } else { t.subtext1 }),
            ]);
            self.choice_right[i].set_text(key.fg(if sel { t.accent } else { t.overlay0 }));
        }
    }
}

/// Inline Judge / Contradiction Escalation Card (Verdict + Reasoning inputs inside the card, Esc defers to top bar).
pub struct EscalationCard {
    pub root: View,
    hdr_title: Text,
    pub defer_btn: Text,
    body: Text,
    pub verdict_box: View,
    pub verdict_input: Input,
    pub note_box: View,
    pub note_input: Input,
    hint: Text,
    pub submit_btn: Text,
}

impl EscalationCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let hdr_title = Text::new(app, "Escalation").fg(t.accent).bold().shrink(0.0);
        let defer_btn = Text::new(app, "esc defer").fg(t.overlay0).shrink(0.0);
        let hdr = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(2)
            .shrink(0.0).child(&hdr_title).child(&defer_btn);
        let body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).shrink(0.0);

        let verdict_input = Input::new(app).placeholder("Verdict (e.g. approve, reject, or guidance)…").bind("ctrl+v", EditorAction::Paste);
        let verdict_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent)
            .bg(t.surface0).padding_x(2).margin_edge(Edge::Top, 1).height(1).shrink(0.0).child(&verdict_input);

        let note_input = Input::new(app).placeholder("Reasoning (optional — why does this feel right?)").bind("ctrl+v", EditorAction::Paste);
        let note_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface2)
            .bg(t.surface0).padding_x(2).margin_edge(Edge::Top, 1).height(1).shrink(0.0).child(&note_input);

        let hint = Text::new(app, "").visible(false);
        let submit_btn = Text::new(app, t.pill_spans("Submit", t.crust, t.accent, t.mantle)).shrink(0.0);
        let footer = View::new(app).row().justify(Justify::End).align_items(Align::Center).gap(2)
            .margin_edge(Edge::Top, 1).shrink(0.0).child(&hint).child(&submit_btn);

        let root = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.peach)
            .bg(t.mantle).padding_x(3).padding_y(1).gap(0).shrink(0.0).visible(false)
            .child(&hdr).child(&body).child(&verdict_box).child(&note_box).child(&footer);
        Self { root, hdr_title, defer_btn, body, verdict_box, verdict_input, note_box, note_input, hint, submit_btn }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        let Some(esc) = &s.pending_escalation else { self.root.visible(false); return; };
        if s.esc_deferred || s.pending_permission.is_some() { self.root.visible(false); return; }
        self.root.visible(true).padding_x(if tw < 96 { 2 } else { 3 });
        let tag = if esc.kind == "judge" { "Judge Escalation" } else { "Contradiction" };
        self.hdr_title.set_text(format!("{tag} · {}/{}", esc.probe_name, esc.request_id).fg(t.accent).bold());
        self.body.set_text(escalation_body_spans(esc, s, t));
        let v_bg = if !s.esc_focus_note { t.surface0 } else { t.mantle };
        let n_bg = if s.esc_focus_note { t.surface0 } else { t.mantle };
        self.verdict_input.colors(t.text, v_bg).focused_colors(t.text, v_bg);
        self.note_input.colors(t.text, n_bg).focused_colors(t.text, n_bg);
        self.verdict_box
            .bg(v_bg)
            .border_color(if !s.esc_focus_note { t.accent } else { t.surface1 });
        self.note_box
            .bg(n_bg)
            .border_color(if s.esc_focus_note { t.accent } else { t.surface1 });
        if self.verdict_input.value() != s.esc_verdict { self.verdict_input.set_value(&s.esc_verdict); }
        if self.note_input.value() != s.esc_note { self.note_input.set_value(&s.esc_note); }
        self.hint.visible(false);
        self.submit_btn.set_text(t.pill_spans("Submit", t.crust, t.accent, t.mantle)).visible(tw >= 76);
    }
}

fn escalation_body_spans(esc: &PendingEscalation, s: &AppState, t: &Theme) -> Vec<Span<'static>> {
    let short_decider = crate::config::bare_model_id(&s.settings.decider_model);
    let mut sp = vec![
        format!("{}\n", esc.question).fg(t.text).bold(),
        "Context   ".fg(t.overlay0), format!("{}\n", esc.contradiction).fg(t.peach),
        "Decider   ".fg(t.overlay0), format!("{short_decider} · {:?}", s.settings.decider_kind).fg(t.blue),
    ];
    if !esc.media_paths.is_empty() {
        sp.push("\nMedia     ".fg(t.overlay0));
        sp.push(esc.media_paths.join(", ").fg(t.subtext0));
    }
    sp
}

/// Inline `/` Slash Command Autocomplete Popover docked directly above the bottom Chat Composer.
pub struct SlashPopover {
    pub root: View,
    pub rows: Vec<View>,
    row_cmds: Vec<Text>,
    row_descs: Vec<Text>,
}

impl SlashPopover {
    pub fn new(app: &App, t: &Theme) -> Self {
        let mut rows = Vec::with_capacity(MAX_SLASH_ROWS);
        let mut row_cmds = Vec::with_capacity(MAX_SLASH_ROWS);
        let mut row_descs = Vec::with_capacity(MAX_SLASH_ROWS);
        let mut list = View::new(app).gap(0).shrink(0.0);
        for _ in 0..MAX_SLASH_ROWS {
            let cmd = Text::new(app, "").fg(t.accent).bold().width(13).shrink(0.0);
            let desc = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::None);
            let row = View::new(app).row().gap(2).bg(t.mantle).padding_x(2).shrink(0.0).visible(false).child(&cmd).child(&desc);
            list = list.child(&row);
            rows.push(row);
            row_cmds.push(cmd);
            row_descs.push(desc);
        }
        let root = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent)
            .bg(t.mantle).padding_x(1).padding_y(0).shrink(0.0).visible(false).child(&list);
        Self { root, rows, row_cmds, row_descs }
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        if !s.slash_popover_open() { self.root.visible(false); return; }
        let matches = s.slash_matches();
        if matches.is_empty() { self.root.visible(false); return; }
        self.root.visible(true);
        let cur = s.slash_cursor.min(matches.len() - 1);
        let start = if cur >= MAX_SLASH_ROWS { cur + 1 - MAX_SLASH_ROWS } else { 0 };
        for i in 0..MAX_SLASH_ROWS {
            if let Some(entry) = matches.get(start + i) {
                let sel = start + i == cur;
                self.rows[i].visible(true).bg(if sel { t.surface0 } else { t.mantle });
                self.row_cmds[i].set_text(format!("{}{}", if sel { "▸ " } else { "  " }, entry.cmd).fg(if sel { t.accent } else { t.subtext1 }).bold());
                self.row_descs[i].set_text(entry.desc.fg(if sel { t.text } else { t.overlay0 }));
            } else {
                self.rows[i].visible(false);
            }
        }
    }
}

/// Inline Role-Aware Model Error Card showing the EXACT verbatim error and letting the user:
/// 1. Change just the failing role's model (via shared ModelPicker)
/// 2. Switch to another Profile (e.g. OpenRouter -> OpenCode preset)
/// 3. Retry the same model
/// 4. Stop
pub struct ProviderErrorCard {
    pub root: View,
    title: Text,
    body: Text,
    pub choice_rows: [View; 4],
    choice_left: [Text; 4],
    choice_right: [Text; 4],
}

impl ProviderErrorCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, "Model Error").fg(t.red).bold().shrink(0.0);
        let body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).margin_edge(Edge::Top, 1).shrink(0.0);
        let mut choice_rows = Vec::with_capacity(4);
        let mut choice_left = Vec::with_capacity(4);
        let mut choice_right = Vec::with_capacity(4);
        let mut list = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
        for _ in 0..4 {
            let l = Text::new(app, "").fg(t.subtext1);
            let r = Text::new(app, "").fg(t.overlay0).shrink(0.0);
            let row = View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center)
                .bg(t.mantle).padding_x(2).shrink(0.0).child(&l).child(&r);
            list = list.child(&row);
            choice_rows.push(row);
            choice_left.push(l);
            choice_right.push(r);
        }
        let root = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.red)
            .bg(t.mantle).padding_x(3).padding_y(1).gap(0).shrink(0.0).visible(false)
            .child(&title).child(&body).child(&list);
        Self {
            root, title, body,
            choice_rows: choice_rows.try_into().ok().unwrap(),
            choice_left: choice_left.try_into().ok().unwrap(),
            choice_right: choice_right.try_into().ok().unwrap(),
        }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        let Some(err) = &s.pending_provider_error else { self.root.visible(false); return; };
        if s.pending_permission.is_some() { self.root.visible(false); return; }
        self.root.visible(true).padding_x(if tw < 96 { 2 } else { 3 });
        let model_disp = s.wizard.display_name_for_model(&err.model);
        self.title.set_text(format!("Model Error · {} · {model_disp}", err.role.label()).fg(t.red).bold());
        self.body.set_text(err.error.clone().fg(t.text));
        let other_profiles: Vec<String> = s.settings.available_profiles().into_iter()
            .map(|(k, _)| k)
            .filter(|k| s.settings.active_profile.as_deref().is_none_or(|ap| !ap.eq_ignore_ascii_case(k)))
            .collect();
        let prof_opt = match other_profiles.as_slice() {
            [only] => format!("2. Switch to '{only}' profile & retry"),
            [] => "2. Switch Profile".into(),
            _ => format!("2. Switch Profile ({} available) & retry", other_profiles.len()),
        };
        let opts = [
            (format!("1. Change {} model only", err.role.label()), "m", t.accent),
            (prof_opt, "p", t.green),
            (format!("3. Retry with {model_disp}"), "r", t.blue),
            ("4. Stop".into(), "esc", t.red),
        ];
        let cur = s.error_cursor.min(3);
        for (i, (lbl, key, col)) in opts.into_iter().enumerate() {
            let sel = cur == i;
            self.choice_rows[i].bg(if sel { t.surface0 } else { t.mantle });
            self.choice_left[i].set_text(vec![
                (if sel { "▸ " } else { "  " }).fg(if sel { col } else { t.overlay0 }).bold(),
                lbl.fg(if sel { t.text } else { t.subtext1 }),
            ]);
            self.choice_right[i].set_text(key.fg(if sel { t.accent } else { t.overlay0 }));
        }
    }
}

/// Complete Chat Interactive Dock (Activity Strip + Permission/ProviderError/Escalation/Question + Inline Slash Popover).
pub struct ChatDock {
    pub root: View,
    pub activity: ActivityStrip,
    pub permission: PermissionCard,
    pub provider_error: ProviderErrorCard,
    pub escalation: EscalationCard,
    pub question: QuestionCard,
    pub slash: SlashPopover,
}

impl ChatDock {
    pub fn new(app: &App, t: &Theme) -> Self {
        let activity = ActivityStrip::new(app, t);
        let permission = PermissionCard::new(app, t);
        let provider_error = ProviderErrorCard::new(app, t);
        let escalation = EscalationCard::new(app, t);
        let question = QuestionCard::new(app, t);
        let slash = SlashPopover::new(app, t);
        let root = View::new(app).gap(1).shrink(0.0)
            .child(&activity.root).child(&permission.root).child(&provider_error.root).child(&escalation.root).child(&question.root).child(&slash.root);
        Self { root, activity, permission, provider_error, escalation, question, slash }
    }

    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        self.activity.sync(s, t, tw);
        self.permission.sync(s, t, tw, true);
        self.provider_error.sync(s, t, tw);
        self.escalation.sync(s, t, tw);
        self.question.sync(s, t, tw, th);
        self.slash.sync(s, t);
    }
}
