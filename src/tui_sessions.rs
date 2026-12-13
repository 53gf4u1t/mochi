use crate::session::SessionStore;
use crate::theme::Theme;
use crate::tui_state::{ChatUiAction, UiCommand};
use opentui::prelude::*;
use std::path::Path;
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
        let q = self.filter.trim().to_ascii_lowercase();
        if q.is_empty() { return self.items.iter().collect(); }
        self.items.iter().filter(|it| {
            it.project_name.to_ascii_lowercase().contains(&q)
                || it.title.to_ascii_lowercase().contains(&q)
                || it.conv_id.to_ascii_lowercase().contains(&q)
        }).collect()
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

/// Prebuilt OpenTUI Sessions switcher modal (rounded Catppuccin card + built-in `Input` & `Select`).
pub struct SessionsModal {
    pub backdrop: View,
    card: View,
    title: Text,
    subtitle: Text,
    filter_box: View,
    pub filter_input: Input,
    pub list: Select,
    empty_hint: Text,
    hint: Text,
}

impl SessionsModal {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, "Projects & Conversations").fg(t.text).bold();
        let subtitle = Text::new(app, "").fg(t.subtext0);
        let hdr = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&title).child(&subtitle);
        let filter_input = Input::new(app).placeholder("Filter projects or conversations…").bind("ctrl+v", EditorAction::Paste);
        let filter_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.surface0).padding_x(3).padding_y(1).shrink(0.0).visible(false).child(&filter_input);
        let list = Select::new(app)
            .show_description(true).show_scroll_indicator(true)
            .colors(t.subtext1, t.base).selected_colors(t.text, t.surface0).height(8);
        let empty_hint = Text::new(app, "  No matching conversations.").fg(t.subtext0).visible(false);
        let hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let card = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.base)
            .padding_x(4).padding_y(2).gap(1)
            .width(Length::percent(82.0)).max_width(96)
            .child(&hdr).child(&filter_box).child(&list).child(&empty_hint).child(&hint);
        card.on_mouse(|cx, _| cx.stop_propagation());
        let backdrop = View::new(app)
            .absolute().position(Edge::All, 0).bg(t.backdrop())
            .justify(Justify::Center).align_items(Align::Center).z_index(120)
            .visible(false).child(&card);
        Self { backdrop, card, title, subtitle, filter_box, filter_input, list, empty_hint, hint }
    }

    pub fn sync(&self, state: &SessionsModalState, t: &Theme) {
        self.backdrop.visible(state.open).bg(t.backdrop());
        if !state.open { return; }
        self.card.bg(t.base).border_color(t.accent);
        let matches = state.filtered_items();
        let mut proj_count = 0usize;
        let mut last_pid = "";
        for it in &matches { if it.project_id != last_pid { proj_count += 1; last_pid = &it.project_id; } }
        self.title.set_text("Projects & Conversations".fg(t.text).bold());
        self.subtitle.set_text(format!("{proj_count} project(s) · {} conversation(s)", matches.len()).fg(t.subtext0));
        self.hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "open"), ("n", "new"), ("/", "filter"), ("esc", "close")]));
        let show_f = state.filtering || !state.filter.is_empty();
        self.filter_box.visible(show_f).bg(t.surface0).border_color(if state.filtering { t.accent } else { t.surface1 });
        if self.filter_input.value() != state.filter { self.filter_input.set_value(&state.filter); }
        let now_ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
        if matches.is_empty() {
            self.list.visible(false);
            self.empty_hint.visible(true).set_text("  No matching conversations.".fg(t.subtext0));
        } else {
            self.empty_hint.visible(false);
            self.list.visible(true).colors(t.subtext1, t.base).selected_colors(t.text, t.surface0);
            let opts: Vec<SelectOption> = matches.iter().map(|it| {
                let dot = if it.is_active { "●" } else { "○" };
                let tag = if it.is_active { "Active" } else { "Idle" };
                let age = format_relative_age(it.updated_at_ms, now_ms);
                SelectOption::new(
                    format!("{dot} {}   {tag} · {age}", it.title),
                    format!("{} · {}", it.project_name, it.workspace_short),
                )
            }).collect();
            let list_h = (opts.len() * 2).clamp(4, 14) as u32;
            let sel = state.cursor.min(opts.len().saturating_sub(1));
            self.list.height(list_h).options(opts).select(sel);
        }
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
