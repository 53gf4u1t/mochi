use crate::clone_trainer::CloneTunePreset;
use crate::config::{DeciderKind, UserSettings, mask_api_key};
use crate::setup::resources_dir;
use crate::setup_wizard::{SetupWizardState, WizardStep};
use crate::tui_modals::centered_rect;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn render_setup_wizard(frame: &mut Frame<'_>, w: &SetupWizardState) {
    let area = centered_rect(88, 82, frame.area());
    frame.render_widget(Clear, area);
    draw_wizard_in(frame, area, w);
}

pub fn render_standalone_wizard(frame: &mut Frame<'_>, w: &SetupWizardState) {
    let area = centered_rect(94, 92, frame.area());
    draw_wizard_in(frame, area, w);
}

fn draw_wizard_in(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let outer = Block::default()
        .title(Span::styled(" ◆ MOCHI SETUP ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan));
    let inner = outer.inner(area);
    frame.render_widget(outer, area);

    let rows = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(10), Constraint::Length(2)]).split(inner);
    render_banner(frame, rows[0], w);

    let body = Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Length(26), Constraint::Min(36)]).split(rows[1]);
    render_timeline(frame, body[0], w);
    render_step_panel(frame, body[1], w);
    render_footer(frame, rows[2], w);
}

fn render_banner(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let step_badge = format!("Step {} of 5 — {}", w.step.index() + 1, w.step.title());
    let lines = vec![
        Line::from(vec![
            Span::styled("  ◆  M O C H I  ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::styled("│  Done right, not just done.", Style::default().fg(Color::White)),
        ]),
        Line::from(vec![
            Span::styled(format!("     {step_badge}"), Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::styled(format!("   ({})", w.config_path.display()), Style::default().fg(Color::DarkGray)),
        ]),
        Line::from(Span::styled("  ────────────────────────────────────────────────────────────────────────", Style::default().fg(Color::DarkGray))),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_timeline(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let cur = w.step.index();
    let mut lines = vec![Line::from("")];
    for (idx, step) in WizardStep::ALL.iter().enumerate() {
        let (dot, style) = if idx < cur {
            ("✓", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD))
        } else if idx == cur {
            ("●", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
        } else {
            ("○", Style::default().fg(Color::DarkGray))
        };
        lines.push(Line::from(vec![Span::styled(format!("  {dot} "), style), Span::styled(format!("{}. {}", idx + 1, step.title()), style)]));
        if idx + 1 < WizardStep::ALL.len() {
            let rail = if idx < cur { Color::Green } else { Color::DarkGray };
            lines.push(Line::from(Span::styled("  │", Style::default().fg(rail))));
        }
    }
    frame.render_widget(Paragraph::new(lines).block(Block::default().title(" Steps ").borders(Borders::RIGHT).border_style(Style::default().fg(Color::DarkGray))), area);
}

fn render_step_panel(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let lines = match w.step {
        WizardStep::ProviderKey => build_provider_lines(w),
        WizardStep::Models => build_models_lines(w, area.height.saturating_sub(11) as usize),
        WizardStep::CloneTune => build_clone_lines(w),
        WizardStep::Install => build_install_lines(w),
        WizardStep::Summary => build_summary_lines(w),
    };
    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }).block(Block::default().borders(Borders::NONE)),
        Rect { x: area.x + 2, y: area.y, width: area.width.saturating_sub(3), height: area.height },
    );
}

fn build_provider_lines(w: &SetupWizardState) -> Vec<Line<'static>> {
    let saved = UserSettings::load_from(&w.config_path).ok().and_then(|s| s.resolve_api_key());
    let key_badge = match &saved {
        Some(k) => Span::styled(format!("✓ Configured ({})", mask_api_key(k)), Style::default().fg(Color::Green)),
        None => Span::styled("● Required", Style::default().fg(Color::Yellow)),
    };
    let masked_input = if w.api_key_input.is_empty() {
        Span::styled("(leave blank to keep current, or paste sk-or-v1-...)", Style::default().fg(Color::DarkGray))
    } else {
        Span::styled(format!("{}_", "*".repeat(w.api_key_input.len())), Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
    };
    vec![
        Line::from(Span::styled("Provider & Credentials", Style::default().fg(Color::White).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(vec![Span::raw("  Provider : "), Span::styled("OpenRouter (Responses API)", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))]),
        Line::from(vec![Span::raw("  Key state: "), key_badge]),
        Line::from(vec![Span::raw("  Storage  : "), Span::styled("0600 local config.json (never committed)", Style::default().fg(Color::DarkGray))]),
        Line::from(""),
        Line::from(Span::styled("  OpenRouter API Key:", Style::default().fg(Color::Yellow))),
        Line::from(vec![Span::raw("  ▸ "), masked_input]),
        Line::from(""),
        Line::from(Span::styled(format!("  {}", w.status_msg), Style::default().fg(Color::Yellow))),
    ]
}

fn build_models_lines(w: &SetupWizardState, max_rows: usize) -> Vec<Line<'static>> {
    let roles = [("Orch", &w.orchestrator_model), ("Spec", &w.specifier_model), ("Exec", &w.executor_model), ("Decider", &w.decider_model)];
    let mut tabs = vec![Span::raw("  ")];
    for (i, (label, _)) in roles.iter().enumerate() {
        let st = if i == w.role_idx { Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD) } else { Style::default().fg(Color::Gray) };
        tabs.push(Span::styled(format!(" {label} "), st));
        tabs.push(Span::raw(" "));
    }
    let filtered = w.filtered_models();
    let catalog_tag = if w.catalog_live { format!("{} live", w.catalog.len()) } else { "curated (fetching live...)".into() };
    let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
    let mut lines = vec![
        Line::from(Span::styled(format!("Searchable Model Picker (Tab: role • F5: Decider={d_mode})"), Style::default().fg(Color::White).add_modifier(Modifier::BOLD))),
        Line::from(tabs),
        Line::from(vec![Span::raw("  Active: "), Span::styled(w.current_role_model().to_string(), Style::default().fg(Color::Green))]),
        Line::from(vec![
            Span::styled("  Search: ", Style::default().fg(Color::Yellow)),
            Span::styled(format!("{}_", w.model_search), Style::default().fg(Color::Cyan)),
            Span::styled(format!("   ({} matches • {catalog_tag})", filtered.len()), Style::default().fg(Color::DarkGray)),
        ]),
        Line::from(""),
    ];
    let rows = max_rows.clamp(4, 12);
    let start = w.model_cursor.saturating_sub(rows / 2);
    for (idx, m) in filtered.iter().enumerate().skip(start).take(rows) {
        let sel = idx == w.model_cursor;
        let ptr = if sel { "▸" } else { " " };
        let badge = if m.free { "[FREE]" } else { "[PAID]" };
        let row_st = if sel { Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD) } else { Style::default().fg(Color::White) };
        let b_col = if m.free { Color::Green } else { Color::Magenta };
        lines.push(Line::from(vec![
            Span::styled(format!("  {ptr} {:<42} ", m.id), row_st),
            Span::styled(format!("{badge} "), Style::default().fg(b_col)),
            Span::styled(format!("{:<4} {}", m.context_label, m.tag), Style::default().fg(Color::DarkGray)),
        ]));
    }
    lines
}

fn build_clone_lines(w: &SetupWizardState) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::from(Span::styled("Local User Clone & Continuous Fine-Tuning", Style::default().fg(Color::White).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(vec![Span::raw("  Base Model : "), Span::styled(w.clone_model.clone(), Style::default().fg(Color::Cyan))]),
        Line::from(vec![Span::raw("  Endpoint   : "), Span::styled(w.clone_url.clone(), Style::default().fg(Color::DarkGray))]),
        Line::from(""),
        Line::from(Span::styled("  Select background QLoRA preset (changeable anytime via F4):", Style::default().fg(Color::Yellow))),
    ];
    for (idx, p) in [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom].iter().enumerate() {
        let chosen = *p == w.clone_preset;
        let ptr = if chosen { "▸ ●" } else { "  ○" };
        let st = if chosen { Style::default().fg(Color::Green).add_modifier(Modifier::BOLD) } else { Style::default().fg(Color::Gray) };
        lines.push(Line::from(Span::styled(format!("  {ptr} ({}) {}", idx + 1, p.description()), st)));
    }
    lines
}

fn build_install_lines(w: &SetupWizardState) -> Vec<Line<'static>> {
    let spin = SPINNER[w.spinner_tick % SPINNER.len()];
    let mut lines = vec![
        Line::from(Span::styled("Install & Verify Local Runtime", Style::default().fg(Color::White).add_modifier(Modifier::BOLD))),
        Line::from(vec![Span::raw("  Resources: "), Span::styled(resources_dir(&w.data_dir).display().to_string(), Style::default().fg(Color::DarkGray))]),
        Line::from(""),
    ];
    for item in w.readiness.checklist_lines() {
        let ok = item.starts_with("[x]");
        let sym = if ok { "✓" } else if w.bootstrapping { spin } else { "○" };
        let col = if ok { Color::Green } else if w.bootstrapping { Color::Cyan } else { Color::Yellow };
        lines.push(Line::from(Span::styled(format!("  {sym} {}", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")), Style::default().fg(col))));
    }
    if !w.bootstrap_log.is_empty() {
        lines.push(Line::from(""));
        for l in &w.bootstrap_log { lines.push(Line::from(Span::styled(format!("  › {l}"), Style::default().fg(Color::DarkGray)))); }
    }
    lines.push(Line::from(""));
    let prompt = if w.bootstrapping { format!("  {spin} Installing local dependencies & RAG model...") }
        else if w.readiness.is_complete() { "  ✓ Everything is installed! Press Enter to review summary.".into() }
        else { "  Press Enter to install missing components, or [S] to skip for now.".into() };
    lines.push(Line::from(Span::styled(prompt, Style::default().fg(Color::Yellow))));
    lines
}

fn build_summary_lines(w: &SetupWizardState) -> Vec<Line<'static>> {
    let key = UserSettings::load_from(&w.config_path).ok().and_then(|s| s.resolve_api_key()).map(|k| mask_api_key(&k)).unwrap_or_else(|| "(unset)".into());
    let ready = if w.readiness.is_complete() { ("✓ Ready — all components verified", Color::Green) } else { ("● Partial — some local items skipped", Color::Yellow) };
    vec![
        Line::from(Span::styled(ready.0, Style::default().fg(ready.1).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(format!("  API Key      : {key}")),
        Line::from(format!("  Orchestrator : {}", w.orchestrator_model)),
        Line::from(format!("  Specifier    : {}", w.specifier_model)),
        Line::from(format!("  Executor     : {}", w.executor_model)),
        Line::from(format!("  Decider      : {} ({:?})", w.decider_model, w.decider_kind)),
        Line::from(format!("  Clone Preset : {} ({})", w.clone_preset.label(), w.clone_model)),
        Line::from(format!("  Config Path  : {}", w.config_path.display())),
        Line::from(""),
        Line::from(Span::styled("  Press Enter to launch Mochi!", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))),
    ]
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let hint = match w.step {
        WizardStep::ProviderKey => "Type/Paste Key • Enter: Save & Next • Esc: Exit",
        WizardStep::Models => "Type to Search • ↑/↓: Pick • Tab: Switch Role • Enter: Assign/Next • Shift+Tab: Back",
        WizardStep::CloneTune => "↑/↓ or 1-4: Preset • Enter: Next • Shift+Tab: Back • Esc: Exit",
        WizardStep::Install => "Enter: Install/Continue • S: Skip Downloads • Shift+Tab: Back • Esc: Exit",
        WizardStep::Summary => "Enter: Finish & Launch • Shift+Tab: Review Back • Esc: Exit",
    };
    frame.render_widget(Paragraph::new(Line::from(vec![Span::styled(format!("  {hint}"), Style::default().fg(Color::DarkGray))])), area);
}
