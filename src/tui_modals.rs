use crate::config::{MochiConfig, UserSettings, mask_api_key};
use crate::llm::{MessageRole, ResponseItem};
use crate::orchestrator::{CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, load_history_file};
use crate::prompts::extract_json_value;
use crate::research::FACT_TOOL_PREFIX;
pub use crate::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key};
pub use crate::setup_wizard_ui::render_setup_wizard;
use crate::theme::Theme;
use crate::tui_state::{AppState, PendingEscalation};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Padding, Paragraph, Wrap};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct PendingPermissionView { pub paths: Vec<PathBuf>, pub command: String, pub reason: String }

#[derive(Debug, Clone, Copy)]
pub struct PaletteEntry { pub id: &'static str, pub label: &'static str, pub badge: &'static str }

const ALL_PALETTE: &[PaletteEntry] = &[
    PaletteEntry { id: "view_chat", label: "1 Chat — Orchestrator Zen Stream", badge: "VIEW" },
    PaletteEntry { id: "view_probes", label: "2 Probes — LivingLedger & Worktrees", badge: "VIEW" },
    PaletteEntry { id: "view_clone", label: "3 Clone — QLoRA Loss & RAG Telemetry", badge: "VIEW" },
    PaletteEntry { id: "view_settings", label: "4 Settings — Theme, Models & PERSONA", badge: "VIEW" },
    PaletteEntry { id: "setup", label: "Setup Wizard — API Key, Models & Runtime", badge: "SETUP" },
    PaletteEntry { id: "persona", label: "Edit PERSONA.md — Standing Preferences", badge: "EDIT" },
    PaletteEntry { id: "web_search", label: "Web Search — RustXNG & Research Model", badge: "WEB" },
    PaletteEntry { id: "extensions", label: "Extensions — Plugins, Skills & MCP Servers", badge: "EXT" },
    PaletteEntry { id: "toggle_decider", label: "Toggle Judge Decider (Decision API / LLM)", badge: "CONFIG" },
    PaletteEntry { id: "toggle_pause", label: "Pause / Resume Continuous Clone Trainer", badge: "CLONE" },
    PaletteEntry { id: "preset_feather", label: "Clone Preset: Feather (ultra-light default)", badge: "CLONE" },
    PaletteEntry { id: "preset_balanced", label: "Clone Preset: Balanced (medium GPU)", badge: "CLONE" },
    PaletteEntry { id: "preset_fast", label: "Clone Preset: Fast (max throughput)", badge: "CLONE" },
    PaletteEntry { id: "chat_new", label: "New Isolated Conversation", badge: "CHAT" },
    PaletteEntry { id: "sessions", label: "Sessions — Projects & Conversations", badge: "CHAT" },
    PaletteEntry { id: "escalation", label: "Open Pending Escalation Verdict Modal", badge: "JUDGE" },
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    ALL_PALETTE.iter().copied().filter(|e| e.label.to_ascii_lowercase().contains(&q) || e.badge.to_ascii_lowercase().contains(&q)).collect()
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    let key_status = settings.resolve_api_key().map(|k| format!("{} ready ({})", settings.provider_label(), mask_api_key(&k)))
        .unwrap_or_else(|| "API key unset — press / then choose Setup Wizard".into());
    let mut lines = vec![
        format!("Project={} · Conv={} · {key_status}", config.project_name, config.conversation_title),
    ];
    let items = load_history_file(&config.orchestrator_transcript_path());
    for (i, item) in items.iter().enumerate() {
        match item {
            ResponseItem::Reasoning { .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) || output.starts_with(FACT_TOOL_PREFIX) => continue,
            ResponseItem::FunctionCall { name, .. } if name == "ask_project_fact" => continue,
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))) => continue,
            ResponseItem::Message { role: MessageRole::User, content } => lines.push(format!("User: {content}")),
            ResponseItem::Message { role: MessageRole::Assistant, content } => lines.push(format!("Orch: {content}")),
            ResponseItem::Message { role: MessageRole::Developer, content } => lines.push(format!("Sys: {content}")),
            ResponseItem::FunctionCallOutput { output, .. } => lines.push(format!("User: {}", output.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(output))),
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments).ok().and_then(|v| v.get("question").and_then(|q| q.as_str()).map(str::to_string)).unwrap_or_else(|| arguments.clone());
                lines.push(format!("Orch: {q}"));
            }
        }
    }
    lines
}

pub fn centered_rect(px: u16, py: u16, r: Rect) -> Rect {
    let v = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage((100 - py) / 2), Constraint::Percentage(py), Constraint::Percentage((100 - py) / 2)]).split(r);
    Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage((100 - px) / 2), Constraint::Percentage(px), Constraint::Percentage((100 - px) / 2)]).split(v[1])[1]
}

fn centered_box(width: u16, height: u16, r: Rect) -> Rect {
    let w = width.min(r.width.saturating_sub(4));
    let h = height.min(r.height.saturating_sub(4));
    Rect { x: r.x + r.width.saturating_sub(w) / 2, y: r.y + r.height.saturating_sub(h) / 2, width: w, height: h }
}

/// B2 · High-Stake Judge / Contradiction Escalation Modal (tight centered card).
pub fn render_escalation_modal(frame: &mut Frame<'_>, esc: &PendingEscalation, s: &AppState, t: &Theme) {
    let area = centered_box(92, 13, frame.area());
    frame.render_widget(Clear, area);
    let title = format!(" {} Escalation · {}/{} ", if esc.kind == "judge" { "Judge" } else { "Contradiction" }, esc.probe_name, esc.request_id);
    let v_line = if !s.esc_focus_note { format!("{}_", s.esc_verdict) } else { s.esc_verdict.clone() };
    let n_line = if s.esc_focus_note { format!("{}_", s.esc_note) } else { s.esc_note.clone() };
    let rule = "─".repeat(area.width.saturating_sub(4) as usize);
    let lines = vec![
        Line::from(vec![Span::styled("Question  : ", Style::default().fg(t.subtext0)), Span::styled(&esc.question, Style::default().fg(t.text).add_modifier(Modifier::BOLD))]),
        Line::from(vec![Span::styled("Context   : ", Style::default().fg(t.subtext0)), Span::styled(&esc.contradiction, Style::default().fg(t.subtext1))]),
        Line::from(vec![Span::styled("Decider   : ", Style::default().fg(t.subtext0)), Span::styled(format!("{} ({:?})", s.settings.decider_model, s.settings.decider_kind), Style::default().fg(t.blue))]),
        Line::from(Span::styled("On reply  : Logs to RAG + QLoRA, caches verdict, resumes WIP worktree directly.", Style::default().fg(t.overlay0))),
        Line::from(Span::styled(rule, Style::default().fg(t.surface1))),
        Line::from(vec![Span::styled("Verdict   › ", Style::default().fg(if !s.esc_focus_note { t.accent } else { t.subtext0 }).add_modifier(Modifier::BOLD)), Span::styled(v_line, Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("Reasoning › ", Style::default().fg(if s.esc_focus_note { t.accent } else { t.subtext0 }).add_modifier(Modifier::BOLD)), Span::styled(n_line, Style::default().fg(t.text))]),
        Line::from(""),
        Line::from(vec![Span::styled(" Tab ", t.keycap()), Span::styled(" Field  ", t.key_label()), Span::styled(" Enter ", t.keycap()), Span::styled(" Submit  ", t.key_label()), Span::styled(" Esc ", t.keycap()), Span::styled(" Defer", t.key_label())]),
    ];
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).style(t.mantle_bg())
        .block(Block::default().title(title).borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(true))), area);
}

/// C3 · Floating `/` Command & Action Palette (tight content-fitted height).
pub fn render_palette_modal(frame: &mut Frame<'_>, s: &AppState, t: &Theme) {
    let matches = palette_entries(&s.palette_query);
    let shown = matches.len().clamp(1, 10);
    let area = centered_box(76, (shown + 6) as u16, frame.area());
    frame.render_widget(Clear, area);
    let rule = "─".repeat(area.width.saturating_sub(4) as usize);
    let mut lines = vec![
        Line::from(vec![Span::styled("/ ", Style::default().fg(t.accent).add_modifier(Modifier::BOLD)), Span::styled(format!("{}_", s.palette_query), Style::default().fg(t.text)), Span::styled(format!("   ({} matches · or type /new, /chats, /attach)", matches.len()), Style::default().fg(t.overlay0))]),
        Line::from(Span::styled(rule, Style::default().fg(t.surface1))),
    ];
    for (idx, item) in matches.iter().take(10).enumerate() {
        let sel = idx == s.palette_cursor;
        let st = if sel { t.row_selected() } else { Style::default().fg(t.text) };
        lines.push(Line::from(vec![
            Span::styled(format!("{} {:<54} ", if sel { "▸" } else { " " }, item.label), st),
            Span::styled(format!(" {:<6}", item.badge), t.pill_blue()),
        ]));
    }
    if matches.is_empty() {
        lines.push(Line::from(Span::styled("  Press Enter to execute slash command directly", Style::default().fg(t.subtext0))));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(vec![Span::styled(" ↑/↓ ", t.keycap()), Span::styled(" Move  ", t.key_label()), Span::styled(" Enter ", t.keycap()), Span::styled(" Run  ", t.key_label()), Span::styled(" Esc ", t.keycap()), Span::styled(" Close", t.key_label())]));
    frame.render_widget(Paragraph::new(lines).style(t.mantle_bg())
        .block(Block::default().title(" / Command Palette ").borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(true))), area);
}

pub fn render_permission_modal(frame: &mut Frame<'_>, perm: &PendingPermissionView, t: &Theme) {
    let area = centered_box(84, (perm.paths.len() as u16 + 8).clamp(9, 16), frame.area());
    frame.render_widget(Clear, area);
    let mut lines = vec![
        Line::from(Span::styled("Sandbox blocked access outside Project / App Data / tmp", Style::default().fg(t.red).add_modifier(Modifier::BOLD))),
        Line::from(format!("Reason: {} | Cmd: {}", perm.reason, perm.command)),
    ];
    for p in &perm.paths { lines.push(Line::from(format!("  - {}", p.display()))); }
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(" y ", t.keycap()), Span::styled(" Once  ", t.key_label()), Span::styled(" c ", t.keycap()), Span::styled(" Conv  ", t.key_label()),
        Span::styled(" p ", t.keycap()), Span::styled(" Project  ", t.key_label()), Span::styled(" n/Esc ", t.keycap()), Span::styled(" Deny", t.key_label()),
    ]));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).style(t.mantle_bg())
        .block(Block::default().title(" Sandbox Allowance Prompt ").borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(Style::default().fg(t.red))), area);
}

pub fn render_help_modal(frame: &mut Frame<'_>, t: &Theme) {
    let area = centered_box(70, 13, frame.area());
    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Mochi Keyboard Guide (Zero F-Keys · Safe Quit)", Style::default().fg(t.accent).add_modifier(Modifier::BOLD))), Line::from(""),
        Line::from("  1 / 2 / 3 / 4  Switch views (Chat · Probes · Clone · Settings)"),
        Line::from("  s              Open Projects & Conversations switcher"),
        Line::from("  Esc / i        Toggle between typing and quick navigation in Chat"),
        Line::from("  Tab            Switch Answer ↔ Reasoning Note (or pane focus)"),
        Line::from("  ↑ / ↓          Pick AskQuestion options or navigate lists"),
        Line::from("  /              Open floating Command & Action Palette"),
        Line::from("  q twice (q×2)  Safe quit (prevents accidental misclicks)"),
        Line::from(""),
        Line::from(vec![Span::styled(" Esc / ? ", t.keycap()), Span::styled(" Close Help", t.key_label())]),
    ];
    frame.render_widget(Paragraph::new(lines).style(t.mantle_bg())
        .block(Block::default().title(" Help ").borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(true))), area);
}

/// Sleek centered Catppuccin Mocha Error Notification Card (never dumps raw JSON into chat).
pub fn render_error_card(frame: &mut Frame<'_>, err: &crate::http_retry::UiError, t: &Theme) {
    let area = centered_box(76, 9, frame.area());
    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(vec![
            Span::styled(format!(" {} ", err.badge), t.pill_red()),
            Span::raw("  "),
            Span::styled(&err.title, Style::default().fg(t.text).add_modifier(Modifier::BOLD)),
        ]),
        Line::from(""),
        Line::from(Span::styled(&err.detail, Style::default().fg(t.subtext0))),
        Line::from(Span::styled(&err.hint, Style::default().fg(t.blue))),
        Line::from(""),
        Line::from(vec![Span::styled(" Esc ", t.keycap()), Span::styled(" Dismiss", t.key_label())]),
    ];
    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }).style(t.mantle_bg()).block(
            Block::default().title(Span::styled(" Notice ", Style::default().fg(t.red).add_modifier(Modifier::BOLD)))
                .borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(Style::default().fg(t.red)),
        ),
        area,
    );
}
