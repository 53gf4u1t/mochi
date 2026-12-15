use crate::session::SessionStore;
use crate::theme::Theme;
use crate::tui_state::{ChatUiAction, UiCommand};
use opentui::prelude::*;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SessionItem {
    pub project_id: String,
    pub project_name: String,
    pub workspace_short: String,
    pub conv_id: String,
    pub title: String,
    pub updated_at_ms: u64,
    pub is_active: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SessionsModalState {
    pub open: bool,
    pub items: Vec<SessionItem>,
    pub cursor: usize,
    pub filter: String,
    pub filtering: bool,
}

impl SessionsModalState {
    pub fn open_and_refresh(&mut self, data_dir: &Path, active_proj: Option<&str>, active_conv: Option<&str>) {
        self.items = load_all_sessions(data_dir, active_proj, active_conv);
        self.filter.clear();
        self.filtering = false;
        self.cursor = self.items.iter().position(|it| it.is_active).unwrap_or(0);
        self.open = true;
    }

    pub fn filtered_items(&self) -> Vec<&SessionItem> {
        let q = self.filter.trim();
        if q.is_empty() { return self.items.iter().collect(); }
        let mut scored: Vec<(f32, usize, &SessionItem)> = self
            .items
            .iter()
            .enumerate()
            .filter_map(|(idx, it)| {
                let score = crate::fuzzy::score_fields_all(
                    q,
                    &[
                        (&it.title, 4.0),
                        (&it.project_name, 3.0),
                        (&it.workspace_short, 1.5),
                        (&it.conv_id, 1.0),
                    ],
                )?;
                Some((score, idx, it))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, _, it)| it).collect()
    }
}

pub fn load_all_sessions(data_dir: &Path, active_proj: Option<&str>, active_conv: Option<&str>) -> Vec<SessionItem> {
    let store = SessionStore::new(data_dir.to_path_buf());
    let Ok(projects) = store.list_projects() else { return Vec::new(); };
    let mut grouped: Vec<(u64, Vec<SessionItem>)> = Vec::new();
    for proj in projects {
        let Ok(convs) = store.list_conversations(&proj.id) else { continue; };
        if convs.is_empty() { continue; }
        let newest = convs.iter().map(|c| c.updated_at).max().unwrap_or(proj.updated_at);
        let ws_short = shorten_home(&proj.root_path);
        let group = convs.into_iter().map(|c| {
            let is_active = active_proj == Some(proj.id.as_str()) && active_conv == Some(c.id.as_str());
            SessionItem {
                project_id: proj.id.clone(), project_name: proj.name.clone(), workspace_short: ws_short.clone(),
                conv_id: c.id, title: c.title, updated_at_ms: c.updated_at, is_active,
            }
        }).collect();
        grouped.push((newest, group));
    }
    grouped.sort_by_key(|a| std::cmp::Reverse(a.0));
    grouped.into_iter().flat_map(|(_, g)| g).collect()
}

pub fn handle_sessions_key(state: &mut SessionsModalState, code: KeyCode, fallback_proj: Option<&str>) -> Option<UiCommand> {
    if state.filtering {
        match code {
            KeyCode::Escape => { state.filtering = false; state.filter.clear(); state.cursor = 0; }
            KeyCode::Enter => { state.filtering = false; }
            KeyCode::Backspace => { state.filter.pop(); state.cursor = 0; }
            KeyCode::Char(c) => { state.filter.push(c); state.cursor = 0; }
            _ => {}
        }
        return None;
    }
    let count = state.filtered_items().len();
    state.cursor = if count > 0 { state.cursor.min(count - 1) } else { 0 };
    match code {
        KeyCode::Escape | KeyCode::Char('s') => { state.open = false; None }
        KeyCode::Up | KeyCode::Char('k') => { state.cursor = state.cursor.saturating_sub(1); None }
        KeyCode::Down | KeyCode::Char('j') => { if count > 0 { state.cursor = (state.cursor + 1).min(count - 1); } None }
        KeyCode::Char('/') => { state.filtering = true; None }
        KeyCode::Enter => {
            let (pid, cid) = {
                let matches = state.filtered_items();
                let sel = matches.get(state.cursor)?;
                (sel.project_id.clone(), sel.conv_id.clone())
            };
            state.open = false;
            Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv { project_id: pid, conv_id: cid }))
        }
        KeyCode::Char('n') => {
            let pid = state.filtered_items().get(state.cursor).map(|s| s.project_id.clone())
                .or_else(|| fallback_proj.map(str::to_string));
            state.open = false;
            Some(UiCommand::ManageChat(match pid {
                Some(project_id) => ChatUiAction::NewInProject { project_id },
                None => ChatUiAction::New(None),
            }))
        }
        _ => None,
    }
}

struct SessionRowView {
    card: View,
    top_left: Text,
    top_right: Text,
    bot_left: Text,
    bot_right: Text,
}

type SessionClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

/// Prebuilt OpenTUI Sessions switcher modal (playful Catppuccin rounded-pill cards inside `ScrollBox`).
pub struct SessionsModal {
    app: App,
    pub backdrop: View,
    card: View,
    title: Text,
    counts: Text,
    filter_box: View,
    pub filter_input: Input,
    scroll: ScrollBox,
    rows: RefCell<Vec<SessionRowView>>,
    on_click: SessionClickCb,
    empty_hint: Text,
    hint: Text,
}

impl SessionsModal {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, t.pill_spans("Projects & Conversations", t.crust, t.accent, t.base)).shrink(0.0);
        let counts = Text::new(app, "").shrink(0.0);
        let hdr = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(2)
            .padding_edge(Edge::Bottom, 1)
            .child(&title)
            .child(&counts);

        let filter_input = Input::new(app)
            .placeholder("Filter projects or conversations…")
            .colors(t.text, t.surface0)
            .focused_colors(t.text, t.surface0)
            .bind("ctrl+v", EditorAction::Paste);
        let filter_box = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.surface0)
            .padding_x(3)
            .padding_y(1)
            .shrink(0.0)
            .visible(false)
            .child(&filter_input);

        let scroll = ScrollBox::new(app)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .content_gap(1)
            .height(12)
            .shrink(0.0);
        let empty_hint = Text::new(app, "  No matching conversations — press n to start one.")
            .fg(t.overlay1)
            .visible(false);
        let hint = Text::new(
            app,
            t.keycap_spans(&[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")]),
        )
        .margin_edge(Edge::Top, 1);

        let card = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.base)
            .padding_x(4)
            .padding_y(2)
            .gap(1)
            .width(Length::percent(82.0))
            .max_width(96)
            .child(&hdr)
            .child(&filter_box)
            .child(&scroll)
            .child(&empty_hint)
            .child(&hint);
        card.on_mouse(|cx, _| cx.stop_propagation());

        let backdrop = View::new(app)
            .absolute()
            .position(Edge::All, 0)
            .bg(t.backdrop())
            .justify(Justify::Center)
            .align_items(Align::Center)
            .z_index(120)
            .visible(false)
            .child(&card);

        Self {
            app: app.clone(),
            backdrop,
            card,
            title,
            counts,
            filter_box,
            filter_input,
            scroll,
            rows: RefCell::new(Vec::new()),
            on_click: Rc::new(RefCell::new(None)),
            empty_hint,
            hint,
        }
    }

    pub fn on_item_click(&self, f: impl Fn(usize) + 'static) {
        *self.on_click.borrow_mut() = Some(Box::new(f));
    }

    pub fn sync(&self, state: &SessionsModalState, t: &Theme) {
        self.backdrop.visible(state.open).bg(t.backdrop());
        if !state.open { return; }
        self.card.bg(t.base).border_color(t.accent);
        let matches = state.filtered_items();
        let mut proj_count = 0usize;
        let mut last_pid = "";
        for it in &matches {
            if it.project_id != last_pid {
                proj_count += 1;
                last_pid = &it.project_id;
            }
        }
        self.title.set_text(t.pill_spans("Projects & Conversations", t.crust, t.accent, t.base));
        let proj_lbl = if proj_count == 1 { "1 project".into() } else { format!("{proj_count} projects") };
        let chat_lbl = if matches.len() == 1 { "1 chat".into() } else { format!("{} chats", matches.len()) };
        let mut count_sp = t.pill_spans(proj_lbl, t.crust, t.blue, t.base);
        count_sp.push(" ".into());
        count_sp.extend(t.pill_spans(chat_lbl, t.subtext1, t.surface0, t.base));
        self.counts.set_text(count_sp);

        self.hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")]));

        let show_f = state.filtering || !state.filter.is_empty();
        let fbg = if state.filtering { t.surface0 } else { t.mantle };
        self.filter_box
            .visible(show_f)
            .bg(fbg)
            .border_color(if state.filtering { t.accent } else { t.surface1 });
        self.filter_input.colors(t.text, fbg).focused_colors(t.text, fbg);
        if self.filter_input.value() != state.filter {
            self.filter_input.set_value(&state.filter);
        }

        let now_ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
        if matches.is_empty() {
            self.scroll.visible(false);
            self.empty_hint
                .visible(true)
                .set_text("  No matching conversations — press n to start one.".fg(t.overlay1));
            return;
        }
        self.empty_hint.visible(false);
        self.scroll.visible(true).scrollbar_colors(t.surface2, t.base);

        let len = matches.len();
        let sel = state.cursor.min(len.saturating_sub(1));
        let list_h = (len * 6 - 1).clamp(5, 17) as u32;
        self.scroll.height(list_h);

        let mut pool = self.rows.borrow_mut();
        if pool.len() != len {
            self.scroll.clear();
            pool.clear();
            for idx in 0..len {
                let top_left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let top_right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let top = View::new(&self.app)
                    .row()
                    .justify(Justify::SpaceBetween)
                    .align_items(Align::Center)
                    .gap(2)
                    .child(&top_left)
                    .child(&top_right);
                let bot_left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let bot_right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let bot = View::new(&self.app)
                    .row()
                    .justify(Justify::SpaceBetween)
                    .align_items(Align::Center)
                    .gap(2)
                    .child(&bot_left)
                    .child(&bot_right);
                let card = View::new(&self.app)
                    .border(BorderStyle::Single)
                    .border_sides(Sides::LEFT)
                    .border_color(t.surface1)
                    .bg(t.mantle)
                    .padding_x(3)
                    .padding_y(1)
                    .gap(1)
                    .shrink(0.0)
                    .child(&top)
                    .child(&bot);
                let cb = Rc::clone(&self.on_click);
                card.on_click(move |_, _| {
                    if let Some(f) = cb.borrow().as_ref() {
                        f(idx);
                    }
                });
                self.scroll.add(&card);
                pool.push(SessionRowView { card, top_left, top_right, bot_left, bot_right });
            }
        }

        let proj_palette = [t.blue, t.lavender, t.peach, t.teal, t.accent];
        let mut proj_idx = 0usize;
        let mut prev_pid = "";
        for (idx, (row, it)) in pool.iter().zip(matches.iter()).enumerate() {
            if it.project_id != prev_pid {
                if !prev_pid.is_empty() {
                    proj_idx += 1;
                }
                prev_pid = &it.project_id;
            }
            let selected = idx == sel && !state.filtering;
            let row_bg = if selected { t.surface0 } else { t.mantle };
            let accent = if selected {
                t.accent
            } else if it.is_active {
                t.green
            } else {
                t.surface1
            };
            row.card.bg(row_bg).border_color(accent);

            let dot = if it.is_active { "● ".fg(t.green) } else { "○ ".fg(t.overlay1) };
            let title_span = if selected {
                it.title.clone().fg(t.text).bold()
            } else {
                it.title.clone().fg(t.subtext1)
            };
            row.top_left.set_text(vec![dot, title_span]);

            let mut tr = if it.is_active {
                t.pill_spans("Active", t.crust, t.green, row_bg)
            } else {
                t.pill_spans("Idle", t.subtext1, t.surface1, row_bg)
            };
            if it.updated_at_ms > 0 {
                let age = format_relative_age(it.updated_at_ms, now_ms);
                tr.push(format!("  {age}").fg(t.overlay1));
            }
            row.top_right.set_text(tr);

            let proj_col = proj_palette[proj_idx % proj_palette.len()];
            let mut bl = vec!["  ".into()];
            bl.extend(t.pill_spans(&it.project_name, t.crust, proj_col, row_bg));
            bl.push(format!("  {}", it.workspace_short).fg(t.overlay1));
            row.bot_left.set_text(bl);

            if selected {
                row.bot_right.set_text("enter →".fg(t.accent).bold());
            } else {
                row.bot_right.set_text("");
            }
        }
        let target_y = (sel * 6).saturating_sub(6) as f64;
        self.scroll.scroll_to(0.0, target_y);
    }
}

pub fn format_relative_age(updated_ms: u64, now_ms: u64) -> String {
    let secs = now_ms.saturating_sub(updated_ms) / 1000;
    if secs < 60 { "just now".into() }
    else if secs < 3600 { format!("{}m ago", secs / 60) }
    else if secs < 86_400 { format!("{}h ago", secs / 3600) }
    else { format!("{}d ago", secs / 86_400) }
}

fn shorten_home(p: &Path) -> String {
    let s = p.display().to_string();
    if let Some(base) = directories::BaseDirs::new() {
        let home = base.home_dir().display().to_string();
        if let Some(rest) = s.strip_prefix(&home) { return format!("~{rest}"); }
    }
    s
}
