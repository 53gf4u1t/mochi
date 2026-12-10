use crate::config::{PERSONA_WRITING_GUIDE, mask_api_key};
use crate::setup::{check_readiness, resources_dir};
use crate::theme::{Theme, ThemePalette, render_braille_chart};
use crate::tui_state::AppState;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Padding, Paragraph, Wrap};

/// B3 · Clone Lab & Telemetry (4 KPI cards + Y-axis Braille loss sparkline + health).
pub fn render_clone_lab(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let chunks = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(9), Constraint::Length(7)]).split(area);
    let kpis = Layout::default().direction(Direction::Horizontal).constraints([Constraint::Ratio(1, 4); 4]).split(chunks[0]);
    let loss_s = s.clone_metrics.ema_loss.map(|l| format!("{l:.4}")).unwrap_or_else(|| "warming".into());
    for (i, (k, v, col)) in [
        ("Clone Base", s.settings.clone_model.rsplit('/').next().unwrap_or("Qwen3.5-2B").to_string(), t.accent),
        ("Preset / State", format!("{} · {}", s.clone_metrics.preset, s.clone_metrics.state), t.green),
        ("EMA Loss", loss_s, t.blue),
        ("Steps / RAM", format!("{} st · {} MB", s.clone_metrics.total_trained_steps, s.clone_metrics.mem_mb.unwrap_or(0)), t.text),
    ].into_iter().enumerate() {
        frame.render_widget(Paragraph::new(Line::from(Span::styled(format!(" {v}"), Style::default().fg(col).add_modifier(Modifier::BOLD))))
            .style(t.base_bg()).block(Block::default().title(format!(" {k} ")).borders(Borders::ALL).border_style(t.border(false))), kpis[i]);
    }

    let chart_w = chunks[1].width.saturating_sub(12).max(16) as usize;
    let chart_h = chunks[1].height.saturating_sub(4).clamp(4, 18) as usize;
    let (lo, hi) = s.loss_history.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.70, 1.50) };
    let mut blines = vec![Line::from(Span::styled(
        format!(" {} · {} examples · {:.2} st/s", s.clone_metrics.message, s.clone_metrics.examples, s.clone_metrics.ema_steps_per_sec.unwrap_or(0.0)),
        Style::default().fg(t.subtext0),
    ))];
    let chart_rows = render_braille_chart(&s.loss_history, chart_w, chart_h);
    let total_rows = chart_rows.len().max(1);
    for (idx, row) in chart_rows.into_iter().enumerate() {
        let axis = if idx == 0 { format!(" {hi:>4.2} ┤ ") }
            else if idx + 1 == total_rows { format!(" {lo:>4.2} ┤ ") }
            else if idx == total_rows / 2 { format!(" {:>4.2} ┤ ", (lo + hi) * 0.5) }
            else { "      │ ".into() };
        blines.push(Line::from(vec![Span::styled(axis, Style::default().fg(t.overlay0)), Span::styled(row, Style::default().fg(t.blue))]));
    }
    frame.render_widget(Paragraph::new(blines).style(t.base_bg())
        .block(Block::default().title(" Continuous QLoRA EMA Loss (Apple Silicon MLX) ").borders(Borders::ALL).border_style(t.border(true))), chunks[1]);

    let bot = Layout::default().direction(Direction::Horizontal).constraints([Constraint::Percentage(55), Constraint::Percentage(45)]).split(chunks[2]);
    let cfg_info = vec![
        Line::from(format!(" Endpoint : {}", s.settings.clone_url)),
        Line::from(format!(" LoRA     : r={} · seq={} · bs={}", s.settings.clone_tune.rank, s.settings.clone_tune.max_seq_length, s.settings.clone_tune.batch_size)),
        Line::from(format!(" Cooldown : {}ms · MLX cache {}MB", s.settings.clone_tune.step_cooldown_ms, s.settings.clone_tune.mlx_cache_mb)),
        Line::from(Span::styled(" Keys: [p] Pause/Resume · [f] Feather · [b] Balanced", Style::default().fg(t.subtext0))),
    ];
    frame.render_widget(Paragraph::new(cfg_info).style(t.base_bg()).block(Block::default().title(" Trainer Config ").borders(Borders::ALL).border_style(t.border(false))), bot[0]);
    let rd = check_readiness(&s.config_path, &s.data_dir, &s.settings);
    let dec_short = s.settings.decider_model.rsplit('/').next().unwrap_or(&s.settings.decider_model);
    let health = vec![
        Line::from(vec![Span::raw(" Embedder   "), Span::styled(if rd.embedding_model_installed { "Ready" } else { "Missing" }, Style::default().fg(if rd.embedding_model_installed { t.green } else { t.yellow }))]),
        Line::from(vec![Span::raw(" Clone Venv "), Span::styled(if rd.clone_runtime_synced { "Ready" } else { "Missing" }, Style::default().fg(if rd.clone_runtime_synced { t.green } else { t.yellow }))]),
        Line::from(vec![Span::raw(" Decider    "), Span::styled(format!("{dec_short} · {:?}", s.settings.decider_kind), Style::default().fg(t.blue))]),
    ];
    frame.render_widget(Paragraph::new(health).style(t.base_bg()).block(Block::default().title(" Runtime Health ").borders(Borders::ALL).border_style(t.border(false))), bot[1]);
}

/// B4 · Sidebar Settings & Theme (2-column rail + swatches + inline PERSONA.md).
pub fn render_settings_view(frame: &mut Frame<'_>, area: Rect, s: &AppState, t: &Theme) {
    let cols = Layout::default().direction(Direction::Horizontal).constraints([Constraint::Length(24), Constraint::Min(40)]).split(area);
    let sections = ["1. Provider & Key", "2. Models & Decider", "3. Clone Fine-Tune", "4. Theme & Colors", "5. PERSONA.md", "6. Cold Archives"];
    let rail: Vec<Line<'_>> = sections.iter().enumerate().map(|(i, lbl)| {
        Line::from(Span::styled(format!(" {lbl:<20}"), if i == s.settings_section { t.pill_accent() } else { Style::default().fg(t.subtext0) }))
    }).collect();
    frame.render_widget(Paragraph::new(rail).style(t.base_bg()).block(Block::default().title(" Sections ").borders(Borders::ALL).border_style(t.border(!s.editing_persona))), cols[0]);

    let key = s.settings.resolve_api_key().map(|k| mask_api_key(&k)).unwrap_or_else(|| "(unset)".into());
    let pal = ThemePalette::load_or_default(&ThemePalette::file_path());
    let detail: Vec<Line<'_>> = match s.settings_section {
        0 => vec![
            Line::from(Span::styled("Provider & Credentials", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
            Line::from(format!("Provider : {}", s.settings.provider)), Line::from(format!("API Key  : {key}")),
            Line::from(format!("Config   : {}", s.config_path.display())), Line::from(""),
            Line::from(Span::styled("Press Enter to launch the 5-step Setup Wizard.", Style::default().fg(t.accent))),
        ],
        1 => vec![
            Line::from(Span::styled("Models & Judge Decider", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
            Line::from(format!("Orchestrator : {}", s.settings.orchestrator_model)),
            Line::from(format!("Specifier    : {}", s.settings.specifier_model)),
            Line::from(format!("Executor     : {}", s.settings.executor_model)),
            Line::from(format!("Decider      : {} ({:?})", s.settings.decider_model, s.settings.decider_kind)),
            Line::from(""), Line::from(Span::styled("Press Space/Enter to toggle Decider mode (Decision API / LLM).", Style::default().fg(t.accent))),
        ],
        2 => vec![
            Line::from(Span::styled("Continuous Background Clone Fine-Tuning", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
            Line::from(format!("Active Preset : {}", s.settings.clone_tune.preset.description())),
            Line::from(format!("Status        : {}", if s.settings.clone_tune.paused { "Paused" } else { "Running" })),
            Line::from(""), Line::from(Span::styled("Press Space/Enter to cycle Feather / Balanced / Fast.", Style::default().fg(t.accent))),
        ],
        3 => vec![
            Line::from(Span::styled("Theme & Custom Palette", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
            Line::from(vec![Span::raw("Active Preset : "), Span::styled(format!(" {} ", t.name), t.pill_accent()), Span::styled("  (default)", Style::default().fg(t.subtext0))]),
            Line::from(format!("Override File : {}", ThemePalette::file_path().display())), Line::from(""),
            Line::from(vec![
                Span::styled(format!("■ Accent {}  ", pal.accent), Style::default().fg(t.accent)),
                Span::styled(format!("■ Pass {}  ", pal.green), Style::default().fg(t.green)),
                Span::styled(format!("■ Info {}  ", pal.blue), Style::default().fg(t.blue)),
                Span::styled(format!("■ Warn {}  ", pal.peach), Style::default().fg(t.peach)),
                Span::styled(format!("■ Fail {}", pal.red), Style::default().fg(t.red)),
            ]),
            Line::from(""), Line::from(Span::styled("Customize any hex token in theme.json, or run `mochi theme reset`.", Style::default().fg(t.overlay0))),
        ],
        4 => {
            let mut ls = vec![Line::from(Span::styled(format!("PERSONA.md ({}) — {}", s.persona_path.display(), if s.editing_persona { "EDITING · Esc saves" } else { "Enter to edit" }), Style::default().fg(t.accent).add_modifier(Modifier::BOLD)))];
            for g in PERSONA_WRITING_GUIDE.lines().take(3) { ls.push(Line::from(Span::styled(g, Style::default().fg(t.overlay0)))); }
            ls.push(Line::from(""));
            for pl in s.persona_text.lines() { ls.push(Line::from(pl.to_string())); }
            if s.editing_persona { ls.push(Line::from(Span::styled("_", Style::default().fg(t.accent)))); }
            ls
        }
        _ => vec![
            Line::from(Span::styled("Cold Conversation Auto-Archive", Style::default().fg(t.text).add_modifier(Modifier::BOLD))), Line::from(""),
            Line::from("Policy    : Compress conversations untouched >7 days into .tar.zst (zstd-19)"),
            Line::from("Recovery  : Transparently decompressed on demand when resumed or switched"),
            Line::from(format!("Resources : {}", resources_dir(&s.data_dir).display())),
        ],
    };
    frame.render_widget(Paragraph::new(detail).wrap(Wrap { trim: false }).style(t.base_bg())
        .block(Block::default().title(" Details ").borders(Borders::ALL).padding(Padding::horizontal(1)).border_style(t.border(s.editing_persona))), cols[1]);
}
