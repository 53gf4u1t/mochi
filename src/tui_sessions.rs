use crate::session::SessionStore;
use crate::theme::Theme;
use crate::tui_state::{ChatUiAction, UiCommand};
use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Padding, Paragraph};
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
        let mut group = Vec::with_capacity(convs.len());
        for c in convs {
            let is_active = active_proj == Some(proj.id.as_str()) && active_conv == Some(c.id.as_str());
            group.push(SessionItem {
                project_id: proj.id.clone(),
                project_name: proj.name.clone(),
                workspace_short: ws_short.clone(),
                conv_id: c.id,
                title: c.title,
                updated_at_ms: c.updated_at,
                is_active,
            });
        }
        grouped.push((newest, group));
    }
    grouped.sort_by_key(|a| std::cmp::Reverse(a.0));
    grouped.into_iter().flat_map(|(_, g)| g).collect()
}

pub fn handle_sessions_key(state: &mut SessionsModalState, code: KeyCode, fallback_proj: Option<&str>) -> Option<UiCommand> {
    if state.filtering {
        match code {
            KeyCode::Esc => { state.filtering = false; state.filter.clear(); state.cursor = 0; }
            KeyCode::Enter => { state.filtering = false; }
            KeyCode::Backspace => { state.filter.pop(); state.cursor = 0; }
            KeyCode::Char(c) => { state.filter.push(c); state.cursor = 0; }
            _ => {}
        }
        return None;
    }
    let count = state.filtered_items().len();
    if count > 0 { state.cursor = state.cursor.min(count - 1); } else { state.cursor = 0; }
    match code {
        KeyCode::Esc | KeyCode::Char('s') => { state.open = false; None }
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
            match pid {
                Some(project_id) => Some(UiCommand::ManageChat(ChatUiAction::NewInProject { project_id })),
                None => Some(UiCommand::ManageChat(ChatUiAction::New(None))),
            }
        }
        _ => None,
    }
}

pub fn render_sessions_modal(frame: &mut Frame<'_>, state: &SessionsModalState, t: &Theme) {
    let area = centered(84, 78, frame.area());
    frame.render_widget(Clear, area);
    let matches = state.filtered_items();
    let mut proj_count = 0usize;
    let mut last_pid = "";
    for it in &matches { if it.project_id != last_pid { proj_count += 1; last_pid = &it.project_id; } }
    let title = format!(" Projects & Conversations ({proj_count} projects · {} chats) ", matches.len());
    let outer = Block::default().title(title).borders(Borders::ALL)
        .border_style(Style::default().fg(t.accent)).padding(Padding::horizontal(1)).style(t.mantle_bg());
    let inner = outer.inner(area);
    frame.render_widget(outer, area);

    let show_filter = state.filtering || !state.filter.is_empty();
    let chunks = Layout::default().direction(Direction::Vertical).constraints([
        Constraint::Length(if show_filter { 1 } else { 0 }),
        Constraint::Length(2),
        Constraint::Min(3),
    ]).split(inner);

    if show_filter {
        let cur = if state.filtering { "█" } else { "" };
        frame.render_widget(Paragraph::new(Line::from(vec![
            Span::styled("Filter: ", Style::default().fg(t.accent).add_modifier(Modifier::BOLD)),
            Span::styled(format!("{}{cur}", state.filter), Style::default().fg(t.text)),
        ])), chunks[0]);
    }

    let w = inner.width as usize;
    let right_w = 17usize; // "Active  " (8) + " just now" (9)
    let left_w = w.saturating_sub(right_w + 1).max(16);
    let hdr = Line::from(vec![
        Span::styled(format!("    {:<lw$}", "Conversation", lw = left_w.saturating_sub(4)), Style::default().fg(t.overlay0)),
        Span::raw(" "),
        Span::styled(format!("{:<8}{:>9}", "State", "Updated"), Style::default().fg(t.overlay0)),
    ]);
    let rule = Line::from(Span::styled("─".repeat(w), Style::default().fg(t.surface1)));
    frame.render_widget(Paragraph::new(vec![hdr, rule]), chunks[1]);

    if matches.is_empty() {
        frame.render_widget(Paragraph::new(Line::from(Span::styled("  No matching conversations. Press n to start a new chat.", Style::default().fg(t.subtext0)))), chunks[2]);
        return;
    }

    let now_ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let sel_idx = state.cursor.min(matches.len().saturating_sub(1));
    let mut rows: Vec<(Option<usize>, Line<'_>)> = Vec::new();
    let mut cur_pid = "";
    let mut selected_row_line = 0usize;
    for (idx, it) in matches.iter().enumerate() {
        if it.project_id != cur_pid {
            if !cur_pid.is_empty() { rows.push((None, Line::from(""))); }
            let count = matches.iter().filter(|m| m.project_id == it.project_id).count();
            let head_l = format!("{}  ({count})", it.project_name);
            let head_r = clip_path_head(&it.workspace_short, w.saturating_sub(head_l.chars().count() + 4));
            let gap = w.saturating_sub(head_l.chars().count() + head_r.chars().count());
            rows.push((None, Line::from(vec![
                Span::styled(it.project_name.clone(), Style::default().fg(t.lavender).add_modifier(Modifier::BOLD)),
                Span::styled(format!("  ({count})"), Style::default().fg(t.overlay0)),
                Span::raw(" ".repeat(gap)),
                Span::styled(head_r, Style::default().fg(t.overlay0)),
            ])));
            cur_pid = &it.project_id;
        }
        let is_sel = idx == sel_idx;
        if is_sel { selected_row_line = rows.len(); }
        let row_bg = if is_sel { Style::default().bg(t.surface0) } else { Style::default() };
        let marker = if is_sel { Span::styled("▸ ", row_bg.fg(t.accent).add_modifier(Modifier::BOLD)) } else { Span::styled("  ", row_bg) };
        let dot = if it.is_active { Span::styled("● ", row_bg.fg(t.green)) } else { Span::styled("○ ", row_bg.fg(t.overlay0)) };
        let title_w = left_w.saturating_sub(4).max(10);
        let title_txt = format!("{:<tw$}", clip(&it.title, title_w), tw = title_w);
        let title_st = if is_sel { row_bg.fg(t.text).add_modifier(Modifier::BOLD) } else if it.is_active { row_bg.fg(t.text) } else { row_bg.fg(t.subtext1) };
        let (st_lbl, st_fg) = if it.is_active { ("Active  ", t.green) } else { ("Idle    ", t.overlay0) };
        let age = format!("{:>9}", format_relative_age(it.updated_at_ms, now_ms));
        rows.push((Some(idx), Line::from(vec![
            marker, dot, Span::styled(title_txt, title_st), Span::styled(" ", row_bg),
            Span::styled(st_lbl, row_bg.fg(st_fg)), Span::styled(age, row_bg.fg(t.subtext0)),
        ])));
    }

    let vh = chunks[2].height as usize;
    let start = if rows.len() <= vh { 0 } else { selected_row_line.saturating_sub(vh / 2).min(rows.len() - vh) };
    let visible: Vec<Line<'_>> = rows.into_iter().skip(start).take(vh).map(|(_, l)| l).collect();
    frame.render_widget(Paragraph::new(visible), chunks[2]);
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
    if let Ok(home) = std::env::var("HOME") && let Some(rest) = s.strip_prefix(&home) {
        return format!("~{rest}");
    }
    s
}

fn clip(s: &str, max: usize) -> String {
    if max < 2 || s.chars().count() <= max { return s.chars().take(max).collect(); }
    format!("{}…", s.chars().take(max - 1).collect::<String>())
}

fn clip_path_head(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if max < 2 || chars.len() <= max { return s.to_string(); }
    let tail: String = chars[chars.len() - (max - 1)..].iter().collect();
    format!("…{tail}")
}

fn centered(px: u16, py: u16, r: Rect) -> Rect {
    let v = Layout::default().direction(Direction::Vertical).constraints([
        Constraint::Percentage((100 - py) / 2), Constraint::Percentage(py), Constraint::Percentage((100 - py) / 2),
    ]).split(r);
    Layout::default().direction(Direction::Horizontal).constraints([
        Constraint::Percentage((100 - px) / 2), Constraint::Percentage(px), Constraint::Percentage((100 - px) / 2),
    ]).split(v[1])[1]
}
