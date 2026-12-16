use crate::theme::Theme;
use crate::tui_components::{SPINNER, card_input, left_card, pill_text, space_row};
use crate::tui_state::{AppState, ChatFocus};
use opentui::prelude::*;

pub const MAX_Q_OPTS: usize = 7; // up to 6 model options + 1 "Other" row
pub const MAX_SLASH_ROWS: usize = 6;
pub const PERM_CHOICES: [(&str, &str); 4] = [
    ("1. Yes, allow once", "y"), ("2. Yes, allow for this conversation", "c"),
    ("3. Yes, allow for this project", "p"), ("4. No, deny", "n / esc"),
];

fn style_dock_input(bx: &View, inp: &Input, val: &str, active: bool, t: &Theme) {
    let bg = if active { t.surface0 } else { t.mantle };
    inp.colors(t.text, bg).focused_colors(t.text, bg);
    bx.bg(bg).border_color(if active { t.accent } else { t.surface1 });
    if inp.value() != val { inp.set_value(val); }
}

fn submit_footer(app: &App, t: &Theme) -> (View, Text) {
    let btn = pill_text(app, t, "Submit", t.crust, t.accent, t.mantle);
    (View::new(app).row().justify(Justify::End).align_items(Align::Center).gap(2).margin_edge(Edge::Top, 1).shrink(0.0).child(&btn), btn)
}

fn show_dock<'a, T>(root: &View, opt: &'a Option<T>, cond: bool, tw: u16) -> Option<&'a T> {
    let v = opt.as_ref().filter(|_| cond);
    root.visible(v.is_some());
    if v.is_some() { root.padding_x(if tw < 96 { 2 } else { 3 }); }
    v
}

fn choice_card(app: &App, t: &Theme, title_str: &str, body_mt: u32, init: [(&str, &str); 4]) -> (View, Text, Text, [View; 4], [Text; 4], [Text; 4]) {
    let title = Text::new(app, title_str).fg(t.red).bold().shrink(0.0);
    let body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).margin_edge(Edge::Top, body_mt).shrink(0.0);
    let (left, right) = (std::array::from_fn(|i| Text::new(app, init[i].0).fg(t.subtext1)), std::array::from_fn(|i| Text::new(app, init[i].1).fg(t.overlay0).shrink(0.0)));
    let rows = std::array::from_fn(|i| space_row(app, 0).bg(t.mantle).padding_x(2).shrink(0.0).child(&left[i]).child(&right[i]));
    let list = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
    for r in &rows { list.add(r); }
    (left_card(app, t.red, Some(t.mantle), 3, 1).gap(0).shrink(0.0).visible(false).child(&title).child(&body).child(&list), title, body, rows, left, right)
}

fn sync_choices(rows: &[View; 4], left: &[Text; 4], right: &[Text; 4], cur: usize, items: [(String, &str, Color); 4], t: &Theme) {
    for (i, (lbl, key, col)) in items.into_iter().enumerate() {
        let sel = cur == i;
        rows[i].bg(if sel { t.surface0 } else { t.mantle });
        left[i].set_text(vec![(if sel { "▸ " } else { "  " }).fg(if sel { col } else { t.overlay0 }).bold(), lbl.fg(if sel { t.text } else { t.subtext1 })]);
        right[i].set_text(key.fg(if sel { t.accent } else { t.overlay0 }));
    }
}

pub struct ActivityStrip { pub root: View, text: Text, hint: Text }
impl ActivityStrip {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (text, hint) = (Text::new(app, "").fg(t.subtext1).wrap(WrapMode::None), Text::new(app, "Probes ↗").fg(t.overlay0).shrink(0.0));
        Self { root: space_row(app, 2).padding_x(2).height(1).shrink(0.0).visible(false).child(&text).child(&hint), text, hint }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        if let Some(line) = s.activity_line() {
            self.text.set_text(vec![format!("{} ", SPINNER[s.spinner_tick % SPINNER.len()]).fg(t.accent).bold(), line.fg(t.subtext1)]);
            self.hint.visible(s.pipeline_phase.is_active() && tw >= 88); self.root.visible(true);
        } else { self.root.visible(false); }
    }
}

pub struct QuestionCard {
    pub root: View, pub mini_bar: View, mini_text: Text, pub mini_dismiss: Text,
    pub card: View, hdr_title: Text, pub hdr_minimize: Text, q_title: Text, q_guess: Text,
    pub opt_rows: Vec<View>, opt_texts: Vec<Text>,
    pub other_row: View, other_label: Text, pub custom_input: Input,
    note_label: Text, pub note_box: View, pub note_input: Input, pub submit_btn: Text,
}
impl QuestionCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (mini_text, mini_dismiss) = (Text::new(app, "").fg(t.subtext1).wrap(WrapMode::None), Text::new(app, "× dismiss").fg(t.overlay0).shrink(0.0));
        let mini_bar = left_card(app, t.accent, Some(t.mantle), 2, 0).row().justify(Justify::SpaceBetween)
            .align_items(Align::Center).gap(2).height(1).shrink(0.0).visible(false).child(&mini_text).child(&mini_dismiss);
        let (hdr_title, hdr_minimize) = (pill_text(app, t, "Question", t.crust, t.accent, t.mantle), Text::new(app, "esc minimize").fg(t.overlay0).shrink(0.0));
        let hdr = space_row(app, 2).margin_edge(Edge::Bottom, 1).shrink(0.0).child(&hdr_title).child(&hdr_minimize);
        let (q_title, q_guess) = (Text::new(app, "").fg(t.text).bold().wrap(WrapMode::Word).shrink(0.0), Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0).visible(false));
        let opts_box = View::new(app).gap(0).margin_edge(Edge::Top, 1).shrink(0.0);
        let (opt_rows, opt_texts): (Vec<_>, Vec<_>) = (0..(MAX_Q_OPTS - 1)).map(|_| {
            let txt = Text::new(app, "").fg(t.subtext1).wrap(WrapMode::Word);
            let row = left_card(app, t.mantle, Some(t.mantle), 2, 0).shrink(0.0).visible(false).child(&txt);
            opts_box.add(&row); (row, txt)
        }).unzip();
        let (other_label, custom_input) = (Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0), card_input(app, "Type your custom answer…").margin_edge(Edge::Left, 4).visible(false));
        let other_row = left_card(app, t.mantle, Some(t.mantle), 2, 0).gap(0).shrink(0.0).child(&other_label).child(&custom_input);
        opts_box.add(&other_row);
        let (note_label, note_input) = (Text::new(app, "Note (optional)").fg(t.overlay1).margin_edge(Edge::Top, 1).shrink(0.0), card_input(app, "Why does this feel better?"));
        let note_box = left_card(app, t.surface1, Some(t.mantle), 2, 1).shrink(0.0).child(&note_input);
        let (footer, submit_btn) = submit_footer(app, t);
        let card = left_card(app, t.accent, Some(t.mantle), 4, 1).gap(0).shrink(0.0).visible(false)
            .child(&hdr).child(&q_title).child(&q_guess).child(&opts_box).child(&note_label).child(&note_box).child(&footer);
        let root = View::new(app).gap(0).shrink(0.0).visible(false).child(&mini_bar).child(&card);
        Self { root, mini_bar, mini_text, mini_dismiss, card, hdr_title, hdr_minimize, q_title, q_guess, opt_rows, opt_texts, other_row, other_label, custom_input, note_label, note_box, note_input, submit_btn }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        let Some(q) = &s.pending_question else { self.root.visible(false); return; };
        if s.has_inline_urgent_dock() { self.root.visible(false); return; }
        self.root.visible(true);
        if s.question_minimized {
            self.card.visible(false);
            self.mini_bar.visible(true).bg(t.mantle).border_color(t.accent).padding_x(if tw < 96 { 2 } else { 3 });
            let max_c = (tw as usize).min(90).saturating_sub(44).max(16);
            let mut preview: String = q.question.chars().take(max_c).collect();
            if q.question.chars().count() > max_c { preview.push('…'); }
            self.mini_text.set_text(vec!["▸ Question: ".fg(t.accent).bold(), preview.fg(t.text), "  (↑ expand)".fg(t.overlay0)]);
            return;
        }
        self.mini_bar.visible(false);
        let (opts_f, custom_f, note_f) = (s.chat_focus == ChatFocus::QuestionOptions, s.chat_focus == ChatFocus::QuestionCustom, s.chat_focus == ChatFocus::QuestionNote);
        self.card.visible(true).bg(t.mantle).padding_x(if tw < 96 { 2 } else { 4 }).padding_y(u32::from(th >= 26)).border_color(if opts_f || custom_f || note_f { t.accent } else { t.surface1 });
        self.hdr_title.set_text(t.pill_spans(if q.multi_select { "Question · Multi" } else { "Question" }, t.crust, t.accent, t.mantle));
        self.hdr_minimize.visible(tw >= 80);
        self.q_title.set_text(q.question.clone().fg(t.text).bold());
        if let Some(pred) = &q.clone_prediction { self.q_guess.set_text(format!("Clone leans toward: {}", pred.lines().next().unwrap_or("")).fg(t.overlay0)).visible(true); }
        else { self.q_guess.visible(false); }
        let opt_count = q.options.len().min(MAX_Q_OPTS - 1);
        let cur = s.option_cursor.min(opt_count);
        for i in 0..(MAX_Q_OPTS - 1) {
            if i >= opt_count { self.opt_rows[i].visible(false); continue; }
            let (is_cur, checked) = (cur == i, s.question_selected.contains(&i));
            let (hl, marker) = (is_cur && opts_f, if !q.multi_select { "" } else if checked { "[✓] " } else { "[ ] " });
            self.opt_rows[i].visible(true).bg(if hl { t.surface0 } else { t.mantle }).border_color(if hl { t.accent } else { t.mantle });
            self.opt_texts[i].set_text(vec![format!("{marker}{}.  ", i + 1).fg(if is_cur || checked { t.accent } else { t.overlay1 }).bold(), q.options[i].clone().fg(if is_cur { t.text } else { t.subtext1 })]);
        }
        let other_active = (cur == opt_count && opts_f) || custom_f;
        let show_custom = other_active || !s.question_custom.is_empty();
        let other_bg = if other_active { t.surface0 } else { t.mantle };
        self.other_row.visible(true).bg(other_bg).border_color(if other_active { t.accent } else { t.mantle }).padding_edge(Edge::Bottom, u32::from(show_custom));
        self.other_label.set_text(vec![
            format!("{}.  ", opt_count + 1).fg(if cur == opt_count || custom_f { t.accent } else { t.overlay1 }).bold(),
            if show_custom { "Other".fg(if other_active { t.text } else { t.subtext1 }) } else { "Other — type a custom answer".fg(t.overlay0) },
        ]);
        self.custom_input.colors(t.text, other_bg).focused_colors(t.text, other_bg).visible(show_custom);
        if self.custom_input.value() != s.question_custom { self.custom_input.set_value(&s.question_custom); }
        self.note_label.set_text("Note (optional):".fg(if note_f { t.accent } else { t.overlay1 }));
        style_dock_input(&self.note_box, &self.note_input, &s.note_input, note_f, t);
        self.note_input.placeholder(if q.note_prompt.trim().is_empty() { "Why does this feel better?".into() } else { q.note_prompt.clone() });
        self.note_box.padding_y(u32::from(th >= 28));
        self.submit_btn.set_text(t.pill_spans("Submit", t.crust, t.accent, t.mantle)).visible(tw >= 76);
    }
}

pub struct PermissionCard { pub root: View, meta: Text, pub choice_rows: [View; 4], choice_left: [Text; 4], choice_right: [Text; 4] }
impl PermissionCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (root, _, meta, choice_rows, choice_left, choice_right) = choice_card(app, t, "Permission Required · Sandbox", 0, PERM_CHOICES);
        Self { root, meta, choice_rows, choice_left, choice_right }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, show: bool) {
        let Some(p) = show_dock(&self.root, &s.pending_permission, show, tw) else { return; };
        let paths = p.paths.iter().map(|x| x.display().to_string()).collect::<Vec<_>>().join(", ");
        let (sl, sv) = if paths.is_empty() { ("Scope    ", "Outbound network (IP)".into()) } else { ("Outside  ", paths) };
        self.meta.set_text(vec!["Command  ".fg(t.overlay0), format!("{}\n", p.command).fg(t.text).bold(), sl.fg(t.overlay0), format!("{sv}\n").fg(t.peach), "Reason   ".fg(t.overlay0), p.reason.clone().fg(t.subtext0)]);
        sync_choices(&self.choice_rows, &self.choice_left, &self.choice_right, s.perm_cursor.min(3),
            std::array::from_fn(|i| (PERM_CHOICES[i].0.to_string(), PERM_CHOICES[i].1, if i == 3 { t.red } else { t.green })), t);
    }
}

pub struct EscalationCard {
    pub root: View, hdr_title: Text, pub defer_btn: Text, body: Text,
    pub verdict_box: View, pub verdict_input: Input, pub note_box: View, pub note_input: Input, pub submit_btn: Text,
}
impl EscalationCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (hdr_title, defer_btn) = (Text::new(app, "Escalation").fg(t.accent).bold().shrink(0.0), Text::new(app, "esc defer").fg(t.overlay0).shrink(0.0));
        let (hdr, body) = (space_row(app, 2).shrink(0.0).child(&hdr_title).child(&defer_btn), Text::new(app, "").fg(t.text).wrap(WrapMode::Word).shrink(0.0));
        let mk = |border, ph| { let i = card_input(app, ph); (left_card(app, border, Some(t.surface0), 2, 0).margin_edge(Edge::Top, 1).height(1).shrink(0.0).child(&i), i) };
        let ((verdict_box, verdict_input), (note_box, note_input), (footer, submit_btn)) = (
            mk(t.accent, "Verdict (e.g. approve, reject, or guidance)…"), mk(t.surface2, "Reasoning (optional — why does this feel right?)"), submit_footer(app, t),
        );
        let root = left_card(app, t.peach, Some(t.mantle), 3, 1).gap(0).shrink(0.0).visible(false).child(&hdr).child(&body).child(&verdict_box).child(&note_box).child(&footer);
        Self { root, hdr_title, defer_btn, body, verdict_box, verdict_input, note_box, note_input, submit_btn }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        let Some(esc) = show_dock(&self.root, &s.pending_escalation, !s.esc_deferred && s.pending_permission.is_none(), tw) else { return; };
        self.hdr_title.set_text(format!("{} · {}/{}", if esc.kind == "judge" { "Judge Escalation" } else { "Contradiction" }, esc.probe_name, esc.request_id).fg(t.accent).bold());
        let mut sp = vec![
            format!("{}\n", esc.question).fg(t.text).bold(), "Context   ".fg(t.overlay0), format!("{}\n", esc.contradiction).fg(t.peach),
            "Decider   ".fg(t.overlay0), format!("{} · {:?}", crate::config::bare_model_id(&s.settings.decider_model), s.settings.decider_kind).fg(t.blue),
        ];
        if !esc.media_paths.is_empty() { sp.push("\nMedia     ".fg(t.overlay0)); sp.push(esc.media_paths.join(", ").fg(t.subtext0)); }
        self.body.set_text(sp);
        style_dock_input(&self.verdict_box, &self.verdict_input, &s.esc_verdict, !s.esc_focus_note, t);
        style_dock_input(&self.note_box, &self.note_input, &s.esc_note, s.esc_focus_note, t);
        self.submit_btn.set_text(t.pill_spans("Submit", t.crust, t.accent, t.mantle)).visible(tw >= 76);
    }
}

pub struct SlashPopover { pub root: View, pub rows: Vec<View>, row_cmds: Vec<Text>, row_descs: Vec<Text> }
impl SlashPopover {
    pub fn new(app: &App, t: &Theme) -> Self {
        let list = View::new(app).gap(0).shrink(0.0);
        let (mut rows, mut row_cmds, mut row_descs) = (Vec::with_capacity(MAX_SLASH_ROWS), Vec::with_capacity(MAX_SLASH_ROWS), Vec::with_capacity(MAX_SLASH_ROWS));
        for _ in 0..MAX_SLASH_ROWS {
            let (cmd, desc) = (Text::new(app, "").fg(t.accent).bold().width(13).shrink(0.0), Text::new(app, "").fg(t.subtext0).wrap(WrapMode::None));
            let row = View::new(app).row().gap(2).bg(t.mantle).padding_x(2).shrink(0.0).visible(false).child(&cmd).child(&desc);
            list.add(&row); rows.push(row); row_cmds.push(cmd); row_descs.push(desc);
        }
        Self { root: left_card(app, t.accent, Some(t.mantle), 1, 0).shrink(0.0).visible(false).child(&list), rows, row_cmds, row_descs }
    }
    pub fn sync(&self, s: &AppState, t: &Theme) {
        let matches = if s.slash_popover_open() { s.slash_matches() } else { Vec::new() };
        if matches.is_empty() { self.root.visible(false); return; }
        self.root.visible(true);
        let cur = s.slash_cursor.min(matches.len() - 1);
        let start = cur.saturating_sub(MAX_SLASH_ROWS - 1);
        for i in 0..MAX_SLASH_ROWS {
            let Some(entry) = matches.get(start + i) else { self.rows[i].visible(false); continue; };
            let sel = start + i == cur;
            self.rows[i].visible(true).bg(if sel { t.surface0 } else { t.mantle });
            self.row_cmds[i].set_text(format!("{}{}", if sel { "▸ " } else { "  " }, entry.cmd).fg(if sel { t.accent } else { t.subtext1 }).bold());
            self.row_descs[i].set_text(entry.desc.fg(if sel { t.text } else { t.overlay0 }));
        }
    }
}

pub struct ProviderErrorCard { pub root: View, title: Text, body: Text, pub choice_rows: [View; 4], choice_left: [Text; 4], choice_right: [Text; 4] }
impl ProviderErrorCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (root, title, body, choice_rows, choice_left, choice_right) = choice_card(app, t, "Model Error", 1, [("", ""); 4]);
        Self { root, title, body, choice_rows, choice_left, choice_right }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16) {
        let Some(err) = show_dock(&self.root, &s.pending_provider_error, s.pending_permission.is_none(), tw) else { return; };
        let model_disp = s.wizard.display_name_for_model(&err.model);
        self.title.set_text(format!("Model Error · {} · {model_disp}", err.role.label()).fg(t.red).bold());
        self.body.set_text(err.error.clone().fg(t.text));
        let other: Vec<String> = s.settings.available_profiles().into_iter().map(|(k, _)| k)
            .filter(|k| s.settings.active_profile.as_deref().is_none_or(|ap| !ap.eq_ignore_ascii_case(k))).collect();
        let prof_opt = match other.as_slice() { [only] => format!("2. Switch to '{only}' profile & retry"), [] => "2. Switch Profile".into(), _ => format!("2. Switch Profile ({} available) & retry", other.len()) };
        sync_choices(&self.choice_rows, &self.choice_left, &self.choice_right, s.error_cursor.min(3), [
            (format!("1. Change {} model only", err.role.label()), "m", t.accent), (prof_opt, "p", t.green),
            (format!("3. Retry with {model_disp}"), "r", t.blue), ("4. Stop".into(), "esc", t.red),
        ], t);
    }
}

pub struct ChatDock {
    pub root: View, pub activity: ActivityStrip, pub permission: PermissionCard,
    pub provider_error: ProviderErrorCard, pub escalation: EscalationCard, pub question: QuestionCard, pub slash: SlashPopover,
}
impl ChatDock {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (activity, permission, provider_error, escalation, question, slash) = (
            ActivityStrip::new(app, t), PermissionCard::new(app, t), ProviderErrorCard::new(app, t),
            EscalationCard::new(app, t), QuestionCard::new(app, t), SlashPopover::new(app, t),
        );
        let root = View::new(app).gap(1).shrink(0.0).child(&activity.root).child(&permission.root)
            .child(&provider_error.root).child(&escalation.root).child(&question.root).child(&slash.root);
        Self { root, activity, permission, provider_error, escalation, question, slash }
    }
    pub fn sync(&self, s: &AppState, t: &Theme, tw: u16, th: u16) {
        self.activity.sync(s, t, tw); self.permission.sync(s, t, tw, true); self.provider_error.sync(s, t, tw);
        self.escalation.sync(s, t, tw); self.question.sync(s, t, tw, th); self.slash.sync(s, t);
    }
}
