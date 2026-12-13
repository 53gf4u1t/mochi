use crate::llm::ResponseItem;
use crate::session::SessionStore;
use crate::theme::Theme;
use crate::tui_sessions::format_relative_age;
use opentui::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_THREAD_READ_BYTES: u64 = 256 * 1024;
const MAX_THREAD_DISPLAY_ITEMS: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkerRole {
    Specifier,
    Exploiter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum ThreadTarget {
    #[default]
    Companion,
    ProjectFact,
    Specifier,
    Executor {
        slug: String,
    },
    ProbeWorker {
        role: WorkerRole,
        probe_name: String,
    },
}

impl ThreadTarget {
    pub fn label(&self) -> String {
        match self {
            Self::Companion => "Companion".into(),
            Self::ProjectFact => "Fact Agent".into(),
            Self::Specifier => "Specifier".into(),
            Self::Executor { slug } => {
                if slug == "default" {
                    "Executor".into()
                } else {
                    format!("Exec: {slug}")
                }
            }
            Self::ProbeWorker { role, probe_name } => match role {
                WorkerRole::Specifier => format!("Spec: {probe_name}"),
                WorkerRole::Exploiter => format!("Exploit: {probe_name}"),
            },
        }
    }

    pub fn is_direct_steerable(&self) -> bool {
        matches!(
            self,
            Self::Companion | Self::ProjectFact | Self::Specifier | Self::Executor { .. }
        )
    }

    pub fn badge_color(&self, t: &Theme) -> Color {
        match self {
            Self::Companion => t.accent,
            Self::ProjectFact => t.blue,
            Self::Specifier => t.lavender,
            Self::Executor { .. } => t.teal,
            Self::ProbeWorker {
                role: WorkerRole::Specifier,
                ..
            } => t.lavender,
            Self::ProbeWorker {
                role: WorkerRole::Exploiter,
                ..
            } => t.peach,
        }
    }

    pub fn transcript_path(&self, store: &SessionStore, pid: &str, cid: &str) -> PathBuf {
        match self {
            Self::Companion => store.companion_transcript_path(pid, cid),
            Self::ProjectFact => store.project_dir(pid).join("project_fact.jsonl"),
            Self::Specifier => store.specifier_transcript_path(pid, cid),
            Self::Executor { slug } => store.executor_transcript_path(pid, cid, slug),
            Self::ProbeWorker { role, probe_name } => {
                let prefix = match role {
                    WorkerRole::Specifier => "specifier",
                    WorkerRole::Exploiter => "exploiter",
                };
                store
                    .conversation_dir(pid, cid)
                    .join("subconversations")
                    .join(format!("{prefix}_{probe_name}.jsonl"))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadActivity {
    Live,
    Warm,
    Idle,
    Done,
}

impl ThreadActivity {
    pub fn pill(&self, t: &Theme) -> (&'static str, Color, Color) {
        match self {
            Self::Live => ("live", t.crust, t.teal),
            Self::Warm => ("warm", t.crust, t.blue),
            Self::Idle => ("idle", t.subtext1, t.surface1),
            Self::Done => ("done", t.crust, t.green),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConvTreeItem {
    pub conv_id: String,
    pub title: String,
    pub updated_at_ms: u64,
    pub is_active: bool,
    pub core_threads: Vec<ThreadTarget>,
    pub probe_workers: Vec<ThreadTarget>,
}

#[derive(Debug, Clone)]
pub struct ProjectTreeItem {
    pub project_id: String,
    pub name: String,
    pub workspace_short: String,
    pub updated_at_ms: u64,
    pub has_project_fact: bool,
    pub conversations: Vec<ConvTreeItem>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeRowKind {
    Project {
        project_id: String,
        name: String,
        conv_count: usize,
        expanded: bool,
        color_idx: usize,
    },
    Conversation {
        project_id: String,
        conv_id: String,
        title: String,
        updated_at_ms: u64,
        is_active: bool,
        expanded: bool,
    },
    Thread {
        project_id: String,
        conv_id: String,
        target: ThreadTarget,
        is_last: bool,
    },
    ProbesGroup {
        project_id: String,
        conv_id: String,
        count: usize,
        expanded: bool,
    },
    ProbeThread {
        project_id: String,
        conv_id: String,
        target: ThreadTarget,
        is_last: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeActivate {
    Toggled,
    SwitchConv {
        project_id: String,
        conv_id: String,
    },
    ZoomThread {
        project_id: String,
        conv_id: String,
        target: ThreadTarget,
    },
}

#[derive(Debug, Clone, Default)]
pub struct WorkspaceTreeState {
    pub projects: Vec<ProjectTreeItem>,
    pub expanded_projects: BTreeSet<String>,
    pub expanded_convs: BTreeSet<String>,
    pub expanded_probes: BTreeSet<String>,
    pub cursor: usize,
}

impl WorkspaceTreeState {
    pub fn refresh(&mut self, data_dir: &Path, active_proj: Option<&str>, active_conv: Option<&str>) {
        self.projects = load_workspace_tree(data_dir, active_proj, active_conv);
        if let Some(pid) = active_proj {
            self.expanded_projects.insert(pid.to_string());
        } else if self.expanded_projects.is_empty()
            && let Some(first) = self.projects.first()
        {
            self.expanded_projects.insert(first.project_id.clone());
        }
        if let Some(cid) = active_conv {
            self.expanded_convs.insert(cid.to_string());
        }
        let len = self.visible_rows().len();
        self.cursor = if len > 0 { self.cursor.min(len - 1) } else { 0 };
    }

    pub fn visible_rows(&self) -> Vec<TreeRowKind> {
        let mut out = Vec::new();
        for (pidx, proj) in self.projects.iter().enumerate() {
            let p_exp = self.expanded_projects.contains(&proj.project_id);
            out.push(TreeRowKind::Project {
                project_id: proj.project_id.clone(),
                name: proj.name.clone(),
                conv_count: proj.conversations.len(),
                expanded: p_exp,
                color_idx: pidx,
            });
            if !p_exp {
                continue;
            }
            for conv in &proj.conversations {
                let c_exp = self.expanded_convs.contains(&conv.conv_id);
                out.push(TreeRowKind::Conversation {
                    project_id: proj.project_id.clone(),
                    conv_id: conv.conv_id.clone(),
                    title: conv.title.clone(),
                    updated_at_ms: conv.updated_at_ms,
                    is_active: conv.is_active,
                    expanded: c_exp,
                });
                if !c_exp {
                    continue;
                }
                let has_probes = !conv.probe_workers.is_empty();
                let total_core = conv.core_threads.len();
                for (tidx, tgt) in conv.core_threads.iter().enumerate() {
                    out.push(TreeRowKind::Thread {
                        project_id: proj.project_id.clone(),
                        conv_id: conv.conv_id.clone(),
                        target: tgt.clone(),
                        is_last: !has_probes && tidx + 1 == total_core,
                    });
                }
                if has_probes {
                    let g_exp = self.expanded_probes.contains(&conv.conv_id);
                    out.push(TreeRowKind::ProbesGroup {
                        project_id: proj.project_id.clone(),
                        conv_id: conv.conv_id.clone(),
                        count: conv.probe_workers.len(),
                        expanded: g_exp,
                    });
                    if g_exp {
                        let pw_len = conv.probe_workers.len();
                        for (widx, w) in conv.probe_workers.iter().enumerate() {
                            out.push(TreeRowKind::ProbeThread {
                                project_id: proj.project_id.clone(),
                                conv_id: conv.conv_id.clone(),
                                target: w.clone(),
                                is_last: widx + 1 == pw_len,
                            });
                        }
                    }
                }
            }
        }
        out
    }

    pub fn move_cursor(&mut self, delta: isize) {
        let len = self.visible_rows().len();
        if len == 0 {
            self.cursor = 0;
            return;
        }
        let next = (self.cursor as isize + delta).clamp(0, len as isize - 1) as usize;
        self.cursor = next;
    }

    pub fn set_expanded(&mut self, expand: bool) {
        let rows = self.visible_rows();
        let Some(row) = rows.get(self.cursor) else {
            return;
        };
        match row {
            TreeRowKind::Project { project_id, .. } => {
                if expand {
                    self.expanded_projects.insert(project_id.clone());
                } else {
                    self.expanded_projects.remove(project_id);
                }
            }
            TreeRowKind::Conversation { conv_id, .. } => {
                if expand {
                    self.expanded_convs.insert(conv_id.clone());
                } else {
                    self.expanded_convs.remove(conv_id);
                }
            }
            TreeRowKind::ProbesGroup { conv_id, .. } => {
                if expand {
                    self.expanded_probes.insert(conv_id.clone());
                } else {
                    self.expanded_probes.remove(conv_id);
                }
            }
            _ => {}
        }
    }

    pub fn activate_index(&mut self, idx: usize, active_conv: Option<&str>) -> Option<TreeActivate> {
        let rows = self.visible_rows();
        let row = rows.get(idx)?.clone();
        self.cursor = idx;
        match row {
            TreeRowKind::Project {
                project_id,
                expanded,
                ..
            } => {
                if expanded {
                    self.expanded_projects.remove(&project_id);
                } else {
                    self.expanded_projects.insert(project_id);
                }
                Some(TreeActivate::Toggled)
            }
            TreeRowKind::Conversation {
                project_id,
                conv_id,
                expanded,
                ..
            } => {
                if active_conv == Some(conv_id.as_str()) {
                    if expanded {
                        self.expanded_convs.remove(&conv_id);
                    } else {
                        self.expanded_convs.insert(conv_id);
                    }
                    Some(TreeActivate::Toggled)
                } else {
                    self.expanded_convs.insert(conv_id.clone());
                    Some(TreeActivate::SwitchConv {
                        project_id,
                        conv_id,
                    })
                }
            }
            TreeRowKind::ProbesGroup {
                conv_id, expanded, ..
            } => {
                if expanded {
                    self.expanded_probes.remove(&conv_id);
                } else {
                    self.expanded_probes.insert(conv_id);
                }
                Some(TreeActivate::Toggled)
            }
            TreeRowKind::Thread {
                project_id,
                conv_id,
                target,
                ..
            }
            | TreeRowKind::ProbeThread {
                project_id,
                conv_id,
                target,
                ..
            } => Some(TreeActivate::ZoomThread {
                project_id,
                conv_id,
                target,
            }),
        }
    }

    pub fn selected_project_id(&self) -> Option<String> {
        let rows = self.visible_rows();
        match rows.get(self.cursor)? {
            TreeRowKind::Project { project_id, .. }
            | TreeRowKind::Conversation { project_id, .. }
            | TreeRowKind::Thread { project_id, .. }
            | TreeRowKind::ProbesGroup { project_id, .. }
            | TreeRowKind::ProbeThread { project_id, .. } => Some(project_id.clone()),
        }
    }
}

pub fn load_workspace_tree(
    data_dir: &Path,
    active_proj: Option<&str>,
    active_conv: Option<&str>,
) -> Vec<ProjectTreeItem> {
    let store = SessionStore::new(data_dir.to_path_buf());
    let Ok(projects) = store.list_projects() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for proj in projects {
        let Ok(convs) = store.list_conversations(&proj.id) else {
            continue;
        };
        if convs.is_empty() {
            continue;
        }
        let has_fact = store.project_dir(&proj.id).join("project_fact.jsonl").exists();
        let newest = convs
            .iter()
            .map(|c| c.updated_at)
            .max()
            .unwrap_or(proj.updated_at);
        let ws_short = shorten_home_path(&proj.root_path);
        let conv_items = convs
            .into_iter()
            .map(|c| {
                let is_active =
                    active_proj == Some(proj.id.as_str()) && active_conv == Some(c.id.as_str());
                let (core_threads, probe_workers) =
                    discover_conv_threads(&store, &proj.id, &c.id, has_fact || is_active);
                ConvTreeItem {
                    conv_id: c.id,
                    title: c.title,
                    updated_at_ms: c.updated_at,
                    is_active,
                    core_threads,
                    probe_workers,
                }
            })
            .collect();
        out.push(ProjectTreeItem {
            project_id: proj.id,
            name: proj.name,
            workspace_short: ws_short,
            updated_at_ms: newest,
            has_project_fact: has_fact,
            conversations: conv_items,
        });
    }
    out.sort_by_key(|p| std::cmp::Reverse(p.updated_at_ms));
    out
}

fn discover_conv_threads(
    store: &SessionStore,
    pid: &str,
    cid: &str,
    include_fact: bool,
) -> (Vec<ThreadTarget>, Vec<ThreadTarget>) {
    let mut core = vec![ThreadTarget::Companion];
    if include_fact {
        core.push(ThreadTarget::ProjectFact);
    }
    let sub_dir = store.conversation_dir(pid, cid).join("subconversations");
    if sub_dir.join("specifier.jsonl").exists() {
        core.push(ThreadTarget::Specifier);
    }
    let exec_dir = sub_dir.join("executors");
    if let Ok(rd) = fs::read_dir(&exec_dir) {
        let mut slugs: Vec<String> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                    p.file_stem().and_then(|s| s.to_str()).map(str::to_string)
                } else {
                    None
                }
            })
            .collect();
        slugs.sort();
        for slug in slugs {
            core.push(ThreadTarget::Executor { slug });
        }
    }
    let mut workers = Vec::new();
    if let Ok(rd) = fs::read_dir(&sub_dir) {
        let mut raw_workers: Vec<(String, WorkerRole)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let stem = name.strip_suffix(".jsonl")?;
                if let Some(p) = stem.strip_prefix("specifier_") {
                    Some((p.to_string(), WorkerRole::Specifier))
                } else {
                    stem.strip_prefix("exploiter_")
                        .map(|p| (p.to_string(), WorkerRole::Exploiter))
                }
            })
            .collect();
        raw_workers.sort_by(|a, b| a.0.cmp(&b.0));
        for (probe_name, role) in raw_workers {
            workers.push(ThreadTarget::ProbeWorker { role, probe_name });
        }
    }
    (core, workers)
}

fn shorten_home_path(p: &Path) -> String {
    let s = p.display().to_string();
    if let Some(base) = directories::BaseDirs::new() {
        let home = base.home_dir().display().to_string();
        if let Some(rest) = s.strip_prefix(&home) {
            return format!("~{rest}");
        }
    }
    s
}

/// Bounded display entry for zoomed sub-thread transcripts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThreadDisplayEntry {
    User { text: String },
    Assistant { role_label: String, text: String },
    ToolChip { tool: String, summary: String, ok: bool },
}

/// Stream-capped reader for the tail of a `.jsonl` sub-thread transcript (never loads unbounded logs).
pub fn load_thread_preview(path: &Path, role_label: &str) -> Vec<ThreadDisplayEntry> {
    let Ok(mut f) = File::open(path) else {
        return Vec::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    let start = len.saturating_sub(MAX_THREAD_READ_BYTES);
    if start > 0 && f.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity((len - start) as usize);
    if f.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.lines();
    if start > 0 {
        let _ = lines.next(); // drop partial first line after seek
    }

    let mut pending_calls: std::collections::HashMap<String, (String, String)> =
        std::collections::HashMap::new();
    let mut entries = Vec::new();
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(item) = serde_json::from_str::<ResponseItem>(trimmed) else {
            continue;
        };
        match item {
            ResponseItem::Message { role, content } => {
                let body = content.trim().to_string();
                if body.is_empty() {
                    continue;
                }
                match role {
                    crate::llm::MessageRole::User => entries.push(ThreadDisplayEntry::User { text: body }),
                    crate::llm::MessageRole::Assistant => entries.push(ThreadDisplayEntry::Assistant {
                        role_label: role_label.to_string(),
                        text: body,
                    }),
                    crate::llm::MessageRole::Developer => {}
                }
            }
            ResponseItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let brief = summarize_tool_args(&name, &arguments);
                pending_calls.insert(call_id, (name, brief));
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                let (tool, brief) = pending_calls
                    .remove(&call_id)
                    .unwrap_or_else(|| ("tool".into(), String::new()));
                let first_line = output.lines().next().unwrap_or("").trim();
                let ok = !output.contains("exit=")
                    || output.contains("exit=0")
                    || first_line.starts_with("OK:");
                let summary = if brief.is_empty() {
                    truncate_chars(first_line, 64)
                } else if first_line.is_empty() {
                    brief
                } else {
                    format!("{brief}  ·  {}", truncate_chars(first_line, 36))
                };
                entries.push(ThreadDisplayEntry::ToolChip { tool, summary, ok });
            }
            ResponseItem::Reasoning { .. } => {}
        }
    }
    if entries.len() > MAX_THREAD_DISPLAY_ITEMS {
        entries.drain(0..(entries.len() - MAX_THREAD_DISPLAY_ITEMS));
    }
    entries
}

fn summarize_tool_args(name: &str, args: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(args) {
        if let Some(cmd) = v.get("command").and_then(|x| x.as_str()) {
            return truncate_chars(cmd.lines().next().unwrap_or(cmd).trim(), 48);
        }
        if let Some(s) = v.get("summary").and_then(|x| x.as_str()) {
            return truncate_chars(s.trim(), 48);
        }
        if let Some(q) = v.get("plan").or_else(|| v.get("question")).and_then(|x| x.as_str()) {
            return truncate_chars(q.trim(), 48);
        }
    }
    truncate_chars(name, 32)
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i + 1 >= max_chars && s.chars().count() > max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

struct TreeRowWidget {
    row: View,
    left: Text,
    right: Text,
}

type TreeRowClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;
type NewChatClickCb = Rc<RefCell<Option<Box<dyn Fn()>>>>;

/// Left Workspace Navigation Tree rail (`Projects → Conversations → Threads`).
pub struct WorkspaceTreeRail {
    app: App,
    pub root: View,
    hdr_pill: Text,
    new_pill: Text,
    scroll: ScrollBox,
    rows: RefCell<Vec<TreeRowWidget>>,
    empty_hint: Text,
    footer: Text,
    on_row_click: TreeRowClickCb,
    on_new_click: NewChatClickCb,
}

impl WorkspaceTreeRail {
    pub fn new(app: &App, t: &Theme) -> Self {
        let hdr_pill = Text::new(app, t.pill_spans("Workspace", t.crust, t.accent, t.mantle)).shrink(0.0);
        let new_pill = Text::new(app, t.pill_spans("+", t.crust, t.teal, t.mantle)).shrink(0.0);
        let on_new_click: NewChatClickCb = Rc::new(RefCell::new(None));
        let new_cb = Rc::clone(&on_new_click);
        new_pill.on_click(move |_, _| {
            if let Some(f) = new_cb.borrow().as_ref() {
                f();
            }
        });
        let hdr = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(1)
            .shrink(0.0)
            .child(&hdr_pill)
            .child(&new_pill);

        let scroll = ScrollBox::new(app)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.mantle)
            .content_gap(0)
            .grow(1.0);
        let empty_hint = Text::new(app, "No conversations yet.\nPress + to start one.")
            .fg(t.overlay1)
            .wrap(WrapMode::Word)
            .visible(false);
        let footer = Text::new(app, "ctrl+b hide · ctrl+s all")
            .fg(t.overlay1)
            .shrink(0.0);

        let root = View::new(app)
            .width(34)
            .shrink(0.0)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .gap(1)
            .child(&hdr)
            .child(&scroll)
            .child(&empty_hint)
            .child(&footer);

        Self {
            app: app.clone(),
            root,
            hdr_pill,
            new_pill,
            scroll,
            rows: RefCell::new(Vec::new()),
            empty_hint,
            footer,
            on_row_click: Rc::new(RefCell::new(None)),
            on_new_click,
        }
    }

    pub fn on_row_click(&self, f: impl Fn(usize) + 'static) {
        *self.on_row_click.borrow_mut() = Some(Box::new(f));
    }

    pub fn on_new_click(&self, f: impl Fn() + 'static) {
        *self.on_new_click.borrow_mut() = Some(Box::new(f));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        &self,
        tree: &WorkspaceTreeState,
        active_conv: Option<&str>,
        active_thread: &ThreadTarget,
        spec_active: bool,
        exec_active: bool,
        comp_active: bool,
        focused: bool,
        t: &Theme,
    ) {
        self.root
            .bg(t.mantle)
            .border_color(if focused { t.accent } else { t.surface1 });
        self.hdr_pill
            .set_text(t.pill_spans("Workspace", t.crust, if focused { t.accent } else { t.blue }, t.mantle));
        self.new_pill
            .set_text(t.pill_spans("+", t.crust, t.teal, t.mantle));
        self.footer.fg(t.overlay1);

        let visible = tree.visible_rows();
        if visible.is_empty() {
            self.scroll.visible(false);
            self.empty_hint.visible(true).fg(t.overlay1);
            return;
        }
        self.empty_hint.visible(false);
        self.scroll.visible(true).scrollbar_colors(t.surface2, t.mantle);

        let mut pool = self.rows.borrow_mut();
        if pool.len() != visible.len() {
            self.scroll.clear();
            pool.clear();
            for idx in 0..visible.len() {
                let left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let row = View::new(&self.app)
                    .row()
                    .justify(Justify::SpaceBetween)
                    .align_items(Align::Center)
                    .gap(1)
                    .padding_x(1)
                    .height(1)
                    .shrink(0.0)
                    .child(&left)
                    .child(&right);
                let cb = Rc::clone(&self.on_row_click);
                row.on_click(move |_, _| {
                    if let Some(f) = cb.borrow().as_ref() {
                        f(idx);
                    }
                });
                self.scroll.add(&row);
                pool.push(TreeRowWidget { row, left, right });
            }
        }

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let proj_palette = [t.blue, t.lavender, t.peach, t.teal, t.accent];
        let sel = tree.cursor.min(visible.len().saturating_sub(1));

        for (idx, (w, item)) in pool.iter().zip(visible.iter()).enumerate() {
            let is_sel = focused && idx == sel;
            let row_bg = if is_sel { t.surface0 } else { t.mantle };
            w.row.bg(row_bg);

            match item {
                TreeRowKind::Project {
                    name,
                    conv_count,
                    expanded,
                    color_idx,
                    ..
                } => {
                    let chev = if *expanded { "▾ " } else { "▸ " };
                    let pcol = proj_palette[*color_idx % proj_palette.len()];
                    let mut ls = vec![chev.fg(t.overlay1)];
                    ls.extend(t.pill_spans(truncate_chars(name, 14), t.crust, pcol, row_bg));
                    w.left.set_text(ls);
                    let cnt = if *conv_count == 1 {
                        "1".into()
                    } else {
                        format!("{conv_count}")
                    };
                    w.right.set_text(cnt.fg(t.overlay1));
                }
                TreeRowKind::Conversation {
                    title,
                    updated_at_ms,
                    is_active,
                    expanded,
                    ..
                } => {
                    let chev = if *expanded { "▾ " } else { "▸ " };
                    let dot = if *is_active { "● ".fg(t.green) } else { "○ ".fg(t.overlay1) };
                    let ttl = truncate_chars(title, 14);
                    let ttl_sp = if *is_active || is_sel {
                        ttl.fg(t.text).bold()
                    } else {
                        ttl.fg(t.subtext1)
                    };
                    w.left.set_text(vec![" ".into(), chev.fg(t.overlay1), dot, ttl_sp]);
                    let age = format_relative_age(*updated_at_ms, now_ms)
                        .replace("just now", "now")
                        .replace(" ago", "");
                    w.right.set_text(age.fg(t.overlay1));
                }
                TreeRowKind::Thread {
                    conv_id,
                    target,
                    is_last,
                    ..
                } => {
                    let on_this_conv = active_conv == Some(conv_id.as_str());
                    let is_viewed = on_this_conv && active_thread == target;
                    let branch = if *is_last { "   └ " } else { "   ├ " };
                    let act = if !on_this_conv {
                        ThreadActivity::Idle
                    } else {
                        match target {
                            ThreadTarget::Companion if comp_active => ThreadActivity::Live,
                            ThreadTarget::Companion => ThreadActivity::Warm,
                            ThreadTarget::ProjectFact => ThreadActivity::Warm,
                            ThreadTarget::Specifier if spec_active => ThreadActivity::Live,
                            ThreadTarget::Executor { .. } if exec_active => ThreadActivity::Live,
                            _ => ThreadActivity::Idle,
                        }
                    };
                    let dot_col = if is_viewed {
                        t.accent
                    } else if act == ThreadActivity::Live {
                        t.teal
                    } else {
                        target.badge_color(t)
                    };
                    let lbl = truncate_chars(&target.label(), 11);
                    let lbl_sp = if is_viewed || is_sel {
                        lbl.fg(t.text).bold()
                    } else {
                        lbl.fg(t.subtext1)
                    };
                    w.left
                        .set_text(vec![branch.fg(t.surface2), "● ".fg(dot_col), lbl_sp]);
                    let (ptxt, pfg, pbg) = if is_viewed {
                        ("view", t.crust, t.accent)
                    } else {
                        act.pill(t)
                    };
                    w.right.set_text(t.pill_spans(ptxt, pfg, pbg, row_bg));
                }
                TreeRowKind::ProbesGroup {
                    count, expanded, ..
                } => {
                    let chev = if *expanded { "▾ " } else { "▸ " };
                    w.left.set_text(vec![
                        "   └ ".fg(t.surface2),
                        chev.fg(t.overlay1),
                        format!("Probes ({count})").fg(t.subtext0),
                    ]);
                    w.right.set_text("");
                }
                TreeRowKind::ProbeThread {
                    conv_id,
                    target,
                    is_last,
                    ..
                } => {
                    let on_this_conv = active_conv == Some(conv_id.as_str());
                    let is_viewed = on_this_conv && active_thread == target;
                    let branch = if *is_last { "     └ " } else { "     ├ " };
                    let lbl = truncate_chars(&target.label(), 13);
                    let lbl_sp = if is_viewed || is_sel {
                        lbl.fg(t.text).bold()
                    } else {
                        lbl.fg(t.subtext0)
                    };
                    w.left.set_text(vec![
                        branch.fg(t.surface2),
                        "· ".fg(target.badge_color(t)),
                        lbl_sp,
                    ]);
                    if is_viewed {
                        w.right.set_text(t.pill_spans("view", t.crust, t.accent, row_bg));
                    } else {
                        w.right.set_text("");
                    }
                }
            }
        }
        if focused {
            let target_y = sel.saturating_sub(3) as f64;
            self.scroll.scroll_to(0.0, target_y);
        }
    }
}
