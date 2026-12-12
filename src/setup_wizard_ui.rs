use crate::{
    banner::ASCII_LINES, clone_trainer::CloneTunePreset, config::{DeciderKind, UserSettings, mask_api_key},
    setup::resources_dir, setup_wizard::{SetupWizardState, WizardStep}, theme::Theme, tui_modals::centered_rect,
};
use ratatui::{Frame, layout::{Constraint, Direction, Layout, Rect}, style::{Modifier, Style}, text::{Line, Span}, widgets::{Block, Borders, Clear, Paragraph, Wrap}};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn render_setup_wizard(frame: &mut Frame<'_>, w: &SetupWizardState) {
    let area = centered_rect(88, 84, frame.area());
    frame.render_widget(Clear, area);
    draw_wizard_in(frame, area, w);
}

pub fn render_standalone_wizard(frame: &mut Frame<'_>, w: &SetupWizardState) {
    let t = Theme::load_global();
    frame.render_widget(Block::default().style(t.base_bg()), frame.area());
    let area = centered_rect(94, 92, frame.area());
    draw_wizard_in(frame, area, w);
}

fn draw_wizard_in(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState) {
    let t = Theme::load_global();
    frame.render_widget(Block::default().style(t.mantle_bg()), area);
    let outer = Block::default()
        .title(Span::styled(" ◆ MOCHI SETUP ", Style::default().fg(t.accent).add_modifier(Modifier::BOLD)))
        .borders(Borders::ALL)
        .border_style(t.border(true));
    let inner = outer.inner(area);
    frame.render_widget(outer, area);

    let rows = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(10), Constraint::Length(1)]).split(inner);
    render_banner(frame, rows[0], w, &t);

    let body = Layout::default().direction(Direction::Horizontal)
        .constraints([Constraint::Length(28), Constraint::Min(36)]).split(rows[1]);
    render_timeline(frame, body[0], w, &t);
    render_step_panel(frame, body[1], w, &t);
    render_footer(frame, rows[2], w, &t);
}

fn render_banner(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState, t: &Theme) {
    let step_badge = format!("Step {} of 5 — {}", w.step.index() + 1, w.step.title());
    let rule = "─".repeat(area.width.saturating_sub(4) as usize);
    let raw_path = w.config_path.display().to_string();
    let max_p = (area.width as usize).saturating_sub(step_badge.len() + 14).max(16);
    let cfg_disp = if raw_path.chars().count() > max_p {
        let tail: String = raw_path.chars().rev().take(max_p - 1).collect::<Vec<_>>().into_iter().rev().collect();
        format!("…{tail}")
    } else { raw_path };
    let lines = vec![
        Line::from(vec![
            Span::styled(format!("  {}  ", ASCII_LINES[0]), Style::default().fg(t.accent).add_modifier(Modifier::BOLD)),
            Span::styled("Done right, not just done.", Style::default().fg(t.text).add_modifier(Modifier::BOLD)),
        ]),
        Line::from(vec![
            Span::styled(format!("  {}  ", ASCII_LINES[1]), Style::default().fg(t.accent).add_modifier(Modifier::BOLD)),
            Span::styled(step_badge, Style::default().fg(t.yellow).add_modifier(Modifier::BOLD)),
        ]),
        Line::from(vec![
            Span::styled(format!("  {}  ", ASCII_LINES[2]), Style::default().fg(t.accent).add_modifier(Modifier::BOLD)),
            Span::styled(cfg_disp, Style::default().fg(t.overlay0)),
        ]),
        Line::from(Span::styled(format!("  {rule}"), Style::default().fg(t.surface1))),
    ];
    frame.render_widget(Paragraph::new(lines).style(t.mantle_bg()), area);
}

fn render_timeline(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState, t: &Theme) {
    let cur = w.step.index();
    let mut lines = vec![Line::from("")];
    for (idx, step) in WizardStep::ALL.iter().enumerate() {
        let (dot, style) = if idx < cur {
            ("✓", Style::default().fg(t.green).add_modifier(Modifier::BOLD))
        } else if idx == cur {
            ("●", Style::default().fg(t.accent).add_modifier(Modifier::BOLD))
        } else {
            ("○", Style::default().fg(t.overlay0))
        };
        lines.push(Line::from(vec![Span::styled(format!("  {dot} "), style), Span::styled(format!("{}. {}", idx + 1, step.title()), style)]));
        if idx + 1 < WizardStep::ALL.len() {
            let rail = if idx < cur { t.green } else { t.surface1 };
            lines.push(Line::from(Span::styled("  │", Style::default().fg(rail))));
        }
    }
    frame.render_widget(
        Paragraph::new(lines).style(t.mantle_bg())
            .block(Block::default().title(Span::styled(" Steps ", Style::default().fg(t.subtext0))).borders(Borders::RIGHT).border_style(t.border(false))),
        area,
    );
}

fn render_step_panel(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState, t: &Theme) {
    let lines = match w.step {
        WizardStep::ProviderKey => build_provider_lines(w, t),
        WizardStep::Models => build_models_lines(w, area.height.saturating_sub(7) as usize, t),
        WizardStep::CloneTune => build_clone_lines(w, t),
        WizardStep::Install => build_install_lines(w, t),
        WizardStep::Summary => build_summary_lines(w, t),
    };
    frame.render_widget(
        Paragraph::new(lines).style(t.mantle_bg()).wrap(Wrap { trim: false }).block(Block::default().borders(Borders::NONE)),
        Rect { x: area.x + 2, y: area.y, width: area.width.saturating_sub(3), height: area.height },
    );
}

fn build_provider_lines(w: &SetupWizardState, t: &Theme) -> Vec<Line<'static>> {
    let is_oc = w.provider == "opencode";
    let loaded = UserSettings::load_from(&w.config_path).unwrap_or_default();
    let chain = w.provider_priority.iter().enumerate().map(|(i, p)| {
        let st = if w.is_provider_enabled(p) { "ON" } else { "OFF" };
        let k = loaded.resolve_api_key_for(p).map(|k| mask_api_key(&k)).unwrap_or_else(|| "unset".into());
        format!("{}. {} [{st}, {k}]", i + 1, UserSettings::provider_label_for(p))
    }).collect::<Vec<_>>().join("  →  ");
    let ph = if is_oc { "(blank keeps current, or paste OpenCode Console API key)" } else { "(blank keeps current, or paste sk-or-v1-...)" };
    let masked_input = if w.api_key_input.is_empty() { Span::styled(ph, Style::default().fg(t.overlay0)) }
        else { Span::styled(format!("{}_", "*".repeat(w.api_key_input.len())), Style::default().fg(t.accent).add_modifier(Modifier::BOLD)) };
    let (or_st, oc_st) = if is_oc { (Style::default().fg(t.subtext0).bg(t.surface0), t.pill_accent()) } else { (t.pill_accent(), Style::default().fg(t.subtext0).bg(t.surface0)) };
    let mut lines = vec![
        Line::from(Span::styled("Providers, Priority & API Keys", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
        Line::from(vec![Span::styled("  Editing  : ", Style::default().fg(t.subtext0)), Span::styled(" OpenCode ", oc_st), Span::raw(" "), Span::styled(" OpenRouter ", or_st), Span::styled("  (Tab/←/→)", Style::default().fg(t.overlay0))]),
        Line::from(vec![Span::styled("  Fallback : ", Style::default().fg(t.subtext0)), Span::styled(chain, Style::default().fg(t.green))]),
        Line::from(vec![Span::styled("  Controls : ", Style::default().fg(t.subtext0)), Span::styled("↑ promote #1 · ↓ toggle ON/OFF · 0600 config.json", Style::default().fg(t.overlay0))]),
        Line::from(""),
        Line::from(Span::styled(if is_oc { "  OpenCode API Key (OPENCODE_API_KEY):" } else { "  OpenRouter API Key (OPENROUTER_API_KEY):" }, Style::default().fg(t.yellow))),
        Line::from(vec![Span::styled("  ▸ ", Style::default().fg(t.accent)), masked_input]),
        Line::from(""),
        Line::from(Span::styled(format!("  {}", w.status_msg), Style::default().fg(t.yellow))),
    ];
    if is_oc { lines.push(Line::from(Span::styled("  Note: OpenCode Console API -> Settings/API -> Create API key.", Style::default().fg(t.overlay0)))); }
    lines
}

fn build_models_lines(w: &SetupWizardState, max_rows: usize, t: &Theme) -> Vec<Line<'static>> {
    let roles = [("Orch", &w.orchestrator_model), ("Spec", &w.specifier_model), ("Exec", &w.executor_model), ("Decider", &w.decider_model), ("Research", &w.research_model)];
    let mut tabs = vec![Span::raw("  ")];
    for (i, (label, _)) in roles.iter().enumerate() {
        let st = if i == w.role_idx { t.pill_accent() } else { Style::default().fg(t.subtext0).bg(t.surface0) };
        tabs.push(Span::styled(format!(" {label} "), st));
        tabs.push(Span::raw(" "));
    }
    let filtered = w.filtered_models();
    let catalog_tag = if w.catalog_live { format!("{} live", w.catalog.len()) } else { "curated (fetching live...)".into() };
    let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
    let mut lines = vec![
        Line::from(Span::styled(format!("Searchable Model Picker (Tab: role · → on Decider: {d_mode})"), Style::default().fg(t.text).add_modifier(Modifier::BOLD))),
        Line::from(tabs),
        Line::from(vec![Span::styled("  Active: ", Style::default().fg(t.subtext0)), Span::styled(w.current_role_model().to_string(), Style::default().fg(t.green))]),
        Line::from(vec![
            Span::styled("  Search: ", Style::default().fg(t.yellow)),
            Span::styled(format!("{}_", w.model_search), Style::default().fg(t.accent)),
            Span::styled(format!("   ({} matches · {catalog_tag})", filtered.len()), Style::default().fg(t.overlay0)),
        ]),
        Line::from(""),
    ];
    let rows = max_rows.clamp(4, 12);
    let start = w.model_cursor.saturating_sub(rows / 2);
    for (idx, m) in filtered.iter().enumerate().skip(start).take(rows) {
        let sel = idx == w.model_cursor;
        let ptr = if sel { "▸" } else { " " };
        let badge = if m.free { "[FREE]" } else { "[PAID]" };
        let row_st = if sel { Style::default().fg(t.yellow).add_modifier(Modifier::BOLD) } else { Style::default().fg(t.text) };
        let b_col = if m.free { t.green } else { t.accent };
        lines.push(Line::from(vec![
            Span::styled(format!("  {ptr} {:<40} ", m.id), row_st),
            Span::styled(format!("{badge} "), Style::default().fg(b_col)),
            Span::styled(format!("{:<4} {}", m.context_label, m.tag), Style::default().fg(t.overlay0)),
        ]));
    }
    lines
}

fn build_clone_lines(w: &SetupWizardState, t: &Theme) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::from(Span::styled("Local User Clone & Continuous Fine-Tuning", Style::default().fg(t.text).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(vec![Span::styled("  Base Model : ", Style::default().fg(t.subtext0)), Span::styled(w.clone_model.clone(), Style::default().fg(t.accent))]),
        Line::from(vec![Span::styled("  Endpoint   : ", Style::default().fg(t.subtext0)), Span::styled(w.clone_url.clone(), Style::default().fg(t.overlay0))]),
        Line::from(""),
        Line::from(Span::styled("  Select background QLoRA preset (changeable anytime in 4 Settings):", Style::default().fg(t.yellow))),
    ];
    for (idx, p) in [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom].iter().enumerate() {
        let chosen = *p == w.clone_preset;
        let ptr = if chosen { "▸ ●" } else { "  ○" };
        let st = if chosen { Style::default().fg(t.green).add_modifier(Modifier::BOLD) } else { Style::default().fg(t.subtext0) };
        lines.push(Line::from(Span::styled(format!("  {ptr} ({}) {}", idx + 1, p.description()), st)));
    }
    lines
}

fn build_install_lines(w: &SetupWizardState, t: &Theme) -> Vec<Line<'static>> {
    let spin = SPINNER[w.spinner_tick % SPINNER.len()];
    let mut lines = vec![
        Line::from(Span::styled("Install & Verify Local Runtime", Style::default().fg(t.text).add_modifier(Modifier::BOLD))),
        Line::from(vec![Span::styled("  Resources: ", Style::default().fg(t.subtext0)), Span::styled(resources_dir(&w.data_dir).display().to_string(), Style::default().fg(t.overlay0))]),
        Line::from(""),
    ];
    for item in w.readiness.checklist_lines() {
        let ok = item.starts_with("[x]");
        let sym = if ok { "✓" } else if w.bootstrapping { spin } else { "○" };
        let col = if ok { t.green } else if w.bootstrapping { t.accent } else { t.yellow };
        lines.push(Line::from(Span::styled(format!("  {sym} {}", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")), Style::default().fg(col))));
    }
    if !w.bootstrap_log.is_empty() {
        lines.push(Line::from(""));
        for l in &w.bootstrap_log { lines.push(Line::from(Span::styled(format!("  › {l}"), Style::default().fg(t.overlay0)))); }
    }
    lines.push(Line::from(""));
    let prompt = if w.bootstrapping { format!("  {spin} Installing local dependencies & RAG model...") }
        else if w.readiness.is_complete() { "  ✓ Everything is installed! Press Enter to review summary.".into() }
        else { "  Press Enter to install missing components, or [S] to skip for now.".into() };
    lines.push(Line::from(Span::styled(prompt, Style::default().fg(t.yellow))));
    lines
}

fn build_summary_lines(w: &SetupWizardState, t: &Theme) -> Vec<Line<'static>> {
    let key = UserSettings::load_from(&w.config_path).ok().and_then(|s| s.resolve_api_key_for(&w.provider)).map(|k| mask_api_key(&k)).unwrap_or_else(|| "(unset)".into());
    let ready = if w.readiness.is_complete() { ("✓ Ready — all components verified", t.green) } else { ("● Partial — some local items skipped", t.yellow) };
    vec![
        Line::from(Span::styled(ready.0, Style::default().fg(ready.1).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(vec![Span::styled("  Provider     : ", Style::default().fg(t.subtext0)), Span::styled(format!("{} ({key})", w.provider), Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("  Orchestrator : ", Style::default().fg(t.subtext0)), Span::styled(w.orchestrator_model.clone(), Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("  Specifier    : ", Style::default().fg(t.subtext0)), Span::styled(w.specifier_model.clone(), Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("  Executor     : ", Style::default().fg(t.subtext0)), Span::styled(w.executor_model.clone(), Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("  Decider      : ", Style::default().fg(t.subtext0)), Span::styled(format!("{} ({:?})", w.decider_model, w.decider_kind), Style::default().fg(t.blue))]),
        Line::from(vec![Span::styled("  Web Research : ", Style::default().fg(t.subtext0)), Span::styled(w.research_model.clone(), Style::default().fg(t.text))]),
        Line::from(vec![Span::styled("  Clone Preset : ", Style::default().fg(t.subtext0)), Span::styled(format!("{} ({})", w.clone_preset.label(), w.clone_model), Style::default().fg(t.accent))]),
        Line::from(vec![Span::styled("  Config Path  : ", Style::default().fg(t.subtext0)), Span::styled(w.config_path.display().to_string(), Style::default().fg(t.overlay0))]),
        Line::from(""),
        Line::from(Span::styled("  Press Enter to launch Mochi!", Style::default().fg(t.accent).add_modifier(Modifier::BOLD))),
    ]
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, w: &SetupWizardState, t: &Theme) {
    let pairs: &[(&str, &str)] = match w.step {
        WizardStep::ProviderKey => &[("Tab/←/→", "Provider"), ("↑", "#1 Priority"), ("↓", "ON/OFF"), ("Enter", "Save & Next"), ("Esc", "Exit")],
        WizardStep::Models => &[("Type", "Search"), ("↑/↓", "Pick"), ("Tab", "Role"), ("→", "Decider API"), ("Enter", "Assign/Next"), ("Shift+Tab", "Back")],
        WizardStep::CloneTune => &[("↑/↓", "Preset"), ("1-4", "Pick"), ("Enter", "Next"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
        WizardStep::Install => &[("Enter", "Install/Next"), ("S", "Skip"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
        WizardStep::Summary => &[("Enter", "Launch Mochi"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
    };
    let mut spans = vec![Span::raw(" ")];
    for (k, lbl) in pairs {
        spans.push(Span::styled(format!(" {k} "), t.keycap()));
        spans.push(Span::styled(format!(" {lbl}  "), Style::default().fg(t.subtext0)));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)).style(t.mantle_bg()), area);
}
