use crate::config::{MochiConfig, PERSONA_WRITING_GUIDE, UserSettings, mask_api_key, save_persona};
use crate::llm::{MessageRole, ResponseItem};
use crate::orchestrator::{CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, load_history_file};
use crate::prompts::extract_json_value;
use crate::setup::{SetupReadiness, check_readiness, resources_dir};
use crossterm::event::{KeyCode, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct SetupWizardState {
    pub active: bool, pub api_key_input: String, pub status_msg: String,
    pub config_path: PathBuf, pub data_dir: PathBuf,
    pub orchestrator_model: String, pub executor_model: String,
    pub readiness: SetupReadiness, pub bootstrapping: bool,
}

#[derive(Debug, Clone)]
pub struct PersonaEditorState {
    pub active: bool, pub text: String, pub status_msg: String, pub persona_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct PendingPermissionView {
    pub paths: Vec<PathBuf>, pub command: String, pub reason: String,
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    let key_status = settings.resolve_api_key().map(|k| format!("OpenRouter ready ({})", mask_api_key(&k)))
        .unwrap_or_else(|| "No API key set — press F2 or type /setup".into());
    let mut lines = vec![
        "Mochi | Ctrl+N: Reasoning Note | /chats /new /switch /rename /delete /attach /allow | F2: setup | F3: persona".into(),
        format!("Project={} | Conv={} | Models: Orch={} | Exec={} | Clone={}",
            config.project_name, config.conversation_title, config.orchestrator_model, config.executor_model, config.clone_model),
        key_status,
    ];
    let items = load_history_file(&config.orchestrator_transcript_path());
    for (i, item) in items.iter().enumerate() {
        match item {
            ResponseItem::Reasoning { .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) => continue,
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))) => continue,
            ResponseItem::Message { role: MessageRole::User, content } => lines.push(format!("User: {content}")),
            ResponseItem::Message { role: MessageRole::Assistant, content } => lines.push(format!("Orch: {content}")),
            ResponseItem::Message { role: MessageRole::Developer, content } => lines.push(format!("Sys: {content}")),
            ResponseItem::FunctionCallOutput { output, .. } => {
                lines.push(format!("User: {}", output.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(output)));
            }
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments).ok()
                    .and_then(|v| v.get("question").and_then(|q| q.as_str()).map(str::to_string))
                    .unwrap_or_else(|| arguments.clone());
                lines.push(format!("Orch: {q}"));
            }
        }
    }
    lines
}

pub fn handle_wizard_key(wizard: &mut SetupWizardState, chat_history: &mut Vec<String>, code: KeyCode) -> bool {
    if wizard.bootstrapping {
        if code == KeyCode::Esc { wizard.active = false; }
        return false;
    }
    match code {
        KeyCode::Esc => wizard.active = false,
        KeyCode::Backspace => { wizard.api_key_input.pop(); }
        KeyCode::Char(c) => wizard.api_key_input.push(c),
        KeyCode::Enter => {
            let mut settings = UserSettings::load_from(&wizard.config_path).unwrap_or_default();
            let typed = wizard.api_key_input.trim().to_string();
            if !typed.is_empty() {
                settings.openrouter_api_key = Some(typed.clone());
                match settings.save_to(&wizard.config_path) {
                    Ok(()) => {
                        chat_history.push(format!("Saved OpenRouter config ({}) 0600.", mask_api_key(&typed)));
                        wizard.api_key_input.clear();
                    }
                    Err(e) => { wizard.status_msg = format!("Save failed: {e}"); return false; }
                }
            } else if !wizard.config_path.is_file() && settings.resolve_api_key().is_some() {
                let _ = settings.save_to(&wizard.config_path);
            }
            wizard.readiness = check_readiness(&wizard.config_path, &wizard.data_dir, &settings);
            if !wizard.readiness.api_key_set {
                wizard.status_msg = "OpenRouter API key required (type key + Enter, or Esc for offline)".into();
                return false;
            }
            if wizard.readiness.is_complete() {
                wizard.active = false;
                return false;
            }
            wizard.bootstrapping = true;
            wizard.status_msg = "Bootstrapping Clone runtime & RAG embedding model into resources/...".into();
            return true;
        }
        _ => {}
    }
    false
}

pub fn handle_persona_key(editor: &mut PersonaEditorState, chat_history: &mut Vec<String>, code: KeyCode, modifiers: KeyModifiers) {
    if code == KeyCode::Char('s') && modifiers.contains(KeyModifiers::CONTROL) {
        match save_persona(&editor.persona_path, &editor.text) {
            Ok(()) => { chat_history.push("Updated PERSONA.md.".into()); editor.active = false; }
            Err(e) => editor.status_msg = format!("Save failed: {e}"),
        }
        return;
    }
    match code {
        KeyCode::Esc => editor.active = false,
        KeyCode::Enter => editor.text.push('\n'),
        KeyCode::Backspace => { editor.text.pop(); }
        KeyCode::Char(c) => editor.text.push(c),
        _ => {}
    }
}

pub fn centered_rect(px: u16, py: u16, r: Rect) -> Rect {
    let v = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Percentage((100 - py) / 2), Constraint::Percentage(py), Constraint::Percentage((100 - py) / 2)]).split(r);
    Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Percentage((100 - px) / 2), Constraint::Percentage(px), Constraint::Percentage((100 - px) / 2)]).split(v[1])[1]
}

pub fn render_setup_wizard(frame: &mut Frame<'_>, wizard: &SetupWizardState) {
    let area = centered_rect(76, 62, frame.area());
    frame.render_widget(Clear, area);
    let masked = "*".repeat(wizard.api_key_input.len());
    let mut text = vec![
        Line::from(Span::styled("Mochi Setup — Mandatory Readiness Checklist", Style::default().add_modifier(Modifier::BOLD))),
        Line::from(format!("Config:    {}", wizard.config_path.display())),
        Line::from(format!("Resources: {}", resources_dir(&wizard.data_dir).display())),
        Line::from(format!("Models:    Orch={} | Exec={}", wizard.orchestrator_model, wizard.executor_model)),
        Line::from(""),
    ];
    for item in wizard.readiness.checklist_lines() {
        let color = if item.starts_with("[x]") { Color::Green } else { Color::Yellow };
        text.push(Line::from(Span::styled(format!("  {item}"), Style::default().fg(color))));
    }
    text.push(Line::from(""));
    text.push(Line::from(format!("OpenRouter API Key (leave empty to keep existing): {masked}_")));
    text.push(Line::from(""));
    text.push(Line::from(Span::styled(wizard.status_msg.as_str(), Style::default().fg(Color::Yellow))));
    text.push(Line::from("Enter: save & install missing resources | Esc: skip (offline mode)"));
    frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: false })
        .block(Block::default().title(" Mochi Setup Wizard ").borders(Borders::ALL).border_style(Style::default().fg(Color::Cyan))), area);
}

pub fn render_persona_editor(frame: &mut Frame<'_>, editor: &PersonaEditorState) {
    let area = centered_rect(78, 72, frame.area());
    frame.render_widget(Clear, area);
    let mut lines: Vec<Line<'_>> = PERSONA_WRITING_GUIDE.lines().map(|l| Line::from(Span::styled(l, Style::default().fg(Color::DarkGray)))).collect();
    lines.push(Line::from(format!("File: {}", editor.persona_path.display())));
    lines.push(Line::from("----------------------------------------"));
    lines.extend(editor.text.lines().map(|l| Line::from(l.to_string())));
    if editor.text.ends_with('\n') || editor.text.is_empty() { lines.push(Line::from("_")); }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(editor.status_msg.as_str(), Style::default().fg(Color::Yellow))));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false })
        .block(Block::default().title(" Mochi Guided Persona Editor (F3) ").borders(Borders::ALL).border_style(Style::default().fg(Color::Green))), area);
}

pub fn render_permission_modal(frame: &mut Frame<'_>, perm: &PendingPermissionView) {
    let area = centered_rect(78, 52, frame.area());
    frame.render_widget(Clear, area);
    let mut lines = vec![
        Line::from(Span::styled("Sandbox blocked access outside Project / App Data / tmp", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD))),
        Line::from(format!("Reason: {}", perm.reason)),
        Line::from(format!("Cmd:    {}", perm.command)),
        Line::from(""), Line::from("Requested outside path(s):"),
    ];
    for p in &perm.paths { lines.push(Line::from(format!("  - {}", p.display()))); }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("[y] Allow once | [c] Allow conversation | [p] Allow project | [n/Esc] Deny", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false })
        .block(Block::default().title(" Sandbox Allowance Prompt ").borders(Borders::ALL).border_style(Style::default().fg(Color::Red))), area);
}
