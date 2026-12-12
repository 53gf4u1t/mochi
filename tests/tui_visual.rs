use anyhow::Result;
use crossterm::event::{KeyCode, KeyModifiers};
use mochi::config::{MochiConfig, UserSettings};
use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::orchestrator::{ClarifyingQuestion, Orchestrator};
use mochi::theme::{ThemePalette, render_braille_chart};
use mochi::tui::render_ui;
use mochi::tui_state::{ActiveView, AppState, PendingEscalation, UiUpdate};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::style::Color;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

fn buffer_text(buf: &ratatui::buffer::Buffer) -> String {
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn tui_renders_all_views_catppuccin_mocha_zero_fkeys_and_braille_chart() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let settings = UserSettings { openrouter_api_key: Some("sk-or-v1-test1234567890".into()), ..Default::default() };
    let cfg_path = dir.path().join("config.json");
    settings.save_to(&cfg_path)?;

    let mut state = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, dir.path().join("data"));
    state.wizard.active = false;
    state.chat_history.push("User: Make a super clean habit tracker like Linear".into());
    state.apply_update(UiUpdate::QuestionReady(ClarifyingQuestion {
        question: "Which daily layout feels clearest to you?".into(),
        options: vec!["Single-screen daily grid".into(), "Split list + weekly analytics".into()],
        multi_select: false,
        note_prompt: "Why does that layout feel better for you?".into(),
        clone_prediction: Some("Single-screen grid".into()),
    }));
    let mut ledger = LivingLedger::new();
    ledger.upsert(Requirement {
        id: "linear-grid".into(), summary: "Single-screen crisp daily habit grid".into(),
        rationale: "Zero Notion clutter".into(), context: "Main screen".into(),
        stake: 9, status: RequirementStatus::Pass, probe_name: Some("layout_probe".into()),
    });
    state.ledger = ledger;
    state.loss_history = vec![1.8, 1.4, 1.1, 0.82, 0.61, 0.44, 0.39];

    let mut term = Terminal::new(TestBackend::new(120, 36))?;

    // Check every primary view (1 Chat, 2 Probes, 3 Clone, 4 Settings) + Escalation Modal + Palette!
    for (view, expected_marker) in [
        (ActiveView::Chat, "Which daily layout feels clearest to you?"),
        (ActiveView::Probes, "LivingLedger & Compiled Rust Probes"),
        (ActiveView::Clone, "Continuous QLoRA EMA Loss"),
        (ActiveView::Settings, "Theme & Custom Palette"),
    ] {
        state.view = view;
        if view == ActiveView::Settings { state.settings_section = 3; }
        term.draw(|f| render_ui(f, &state))?;
        let buf = term.backend().buffer();
        let text = buffer_text(buf);
        assert!(text.contains("MOCHI"), "missing brand pill in {view:?}");
        assert!(text.contains(expected_marker), "missing '{expected_marker}' in {view:?}:\n{text}");
        assert!(text.contains("q×2"), "missing safe double-q quit hint in {view:?}");
        for forbidden in ["F2", "F3", "F4", "F5", "Ctrl+N", "Ctrl+S"] {
            assert!(!text.contains(forbidden), "forbidden shortcut '{forbidden}' leaked into {view:?}");
        }
        // Verify exact Catppuccin Mocha Base background (#1e1e2e = Rgb(30, 30, 46))
        assert_eq!(buf[(0, 0)].bg, Color::Rgb(30, 30, 46), "expected Catppuccin Mocha Base bg");
    }

    // Floating `/` Command Palette (C3) — verify Web Search & Extensions entries exist
    state.view = ActiveView::Chat;
    state.handle_key(KeyCode::Char('/'), KeyModifiers::NONE);
    assert!(state.palette_open);
    term.draw(|f| render_ui(f, &state))?;
    let pal_txt = buffer_text(term.backend().buffer());
    assert!(pal_txt.contains("Command Palette"));
    assert!(pal_txt.contains("Web Search"));
    assert!(pal_txt.contains("Extensions"));
    state.handle_key(KeyCode::Esc, KeyModifiers::NONE);

    // Settings sections 7 (Web Search) & 8 (Extensions with live toggle)
    state.view = ActiveView::Settings;
    state.settings_section = 6;
    term.draw(|f| render_ui(f, &state))?;
    let web_txt = buffer_text(term.backend().buffer());
    assert!(web_txt.contains("Web Search (Bundled RustXNG)"));
    assert!(web_txt.contains("nemotron-3.5-lightning:free"));
    assert!(web_txt.contains("general, it, science, news"));

    let sk_dir = dir.path().join("data/skills/00-ux-review");
    fs::create_dir_all(&sk_dir)?;
    fs::write(sk_dir.join("SKILL.md"), "---\nname: 00-ux-review\ndescription: Clean UX interview checklist\n---\n# UX\n")?;
    let mut ext_store = mochi::ext_router::ExtensionsStore::default();
    ext_store.skills.insert("00-ux-review".into(), mochi::ext_router::ExtensionRoute {
        enabled: true,
        agents: vec![mochi::ext_router::AgentRole::Orchestrator, mochi::ext_router::AgentRole::Specifier],
        rationale: "test".into(), locked: false, source: "user".into(),
    });
    ext_store.save_to(&mochi::ext_router::ExtensionsStore::path_in(dir.path()))?;
    state.settings_section = 7;
    term.draw(|f| render_ui(f, &state))?;
    let ext_txt = buffer_text(term.backend().buffer());
    assert!(ext_txt.contains("Extensions — Plugins · Skills · MCP"), "missing header:\n{ext_txt}");
    assert!(ext_txt.contains("00-ux-review") && ext_txt.contains("[Orch][Spec]"), "missing skill row:\n{ext_txt}");
    // Toggle skill OFF with Space and verify pill flips to OFF
    state.handle_key(KeyCode::Char(' '), KeyModifiers::NONE);
    term.draw(|f| render_ui(f, &state))?;
    let ext_off = buffer_text(term.backend().buffer());
    assert!(ext_off.contains("OFF"), "expected OFF badge after Space toggle:\n{ext_off}");
    if std::env::var("MOCHI_PRINT_TUI").is_ok() {
        eprintln!("=== SETTINGS 7: WEB SEARCH ===\n{web_txt}\n=== SETTINGS 8: EXTENSIONS ===\n{ext_txt}");
    }

    // Floating Judge Escalation Modal (B2)
    state.apply_update(UiUpdate::EscalationNeeded(PendingEscalation {
        kind: "judge".into(), probe_name: "layout_probe".into(), request_id: "hero".into(),
        question: "Does the hero card feel airy?".into(), contradiction: "Linear minimalism".into(), cache_key: Some("k1".into()), media_paths: vec![],
    }));
    term.draw(|f| render_ui(f, &state))?;
    let esc_txt = buffer_text(term.backend().buffer());
    assert!(esc_txt.contains("Judge Escalation · layout_probe/hero"));
    assert!(esc_txt.contains("pplx-decider"));

    // Theme customization & Braille chart helpers
    let theme_path = dir.path().join("theme.json");
    let mut custom = ThemePalette::catppuccin_mocha();
    custom.accent = "#f5c2e7".into();
    custom.save_to(&theme_path)?;
    assert_eq!(ThemePalette::load_or_default(&theme_path).to_theme().accent, Color::Rgb(245, 194, 231));
    let braille = render_braille_chart(&[1.9, 1.2, 0.7, 0.4], 24, 4);
    assert_eq!(braille.len(), 4);
    assert!(braille.iter().any(|r| r.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))));

    // Compact ASCII banner + TUI exit summary receipt (Claude Code / OpenCode style)
    let usage = mochi::bench_metrics::TokenUsageTotals {
        llm_calls: 6, input_tokens: 18_400, cached_tokens: 15_088, output_tokens: 2_100, cost_usd: 0.0042, llm_wait_ms: 4200, ..Default::default()
    };
    let receipt = mochi::banner::format_exit_receipt(&mochi::banner::ExitReceipt {
        project_name: "habit-tracker", conv_title: "linear-habits", conv_id: Some("conv-1234-ab"),
        elapsed: std::time::Duration::from_secs(252), turns: 6, usage: &usage,
    }, false);
    assert!(receipt.contains("█▀▄▀█") && receipt.contains("habit-tracker") && receipt.contains("82% cached"));
    assert!(receipt.contains("mochi --resume conv-1234-ab") && !receipt.contains("Probes"));

    // Designed Catppuccin Mocha Error Notification Card (dismissible via Esc, never dumps raw JSON into chat)
    state.view = ActiveView::Chat;
    state.pending_escalation = None;
    state.apply_update(UiUpdate::WorkerError(
        r#"OpenRouter (test) failed after 6 attempts (HTTP 429: {"error":{"message":"Provider rate-limited upstream"}})"#.into()
    ));
    assert!(state.active_error.is_some());
    assert!(!state.chat_history.last().unwrap_or(&String::new()).contains("{\"error\""));
    term.draw(|f| render_ui(f, &state))?;
    let err_buf = buffer_text(term.backend().buffer());
    assert!(err_buf.contains("RATE LIMIT") && err_buf.contains("Provider rate limit reached") && err_buf.contains("Dismiss"), "error card missing:\n{err_buf}");
    if std::env::var("MOCHI_PRINT_TUI").is_ok() { eprintln!("=== ERROR NOTIFICATION CARD ===\n{err_buf}"); }
    state.handle_key(KeyCode::Esc, KeyModifiers::NONE);
    assert!(state.active_error.is_none());
    Ok(())
}

#[tokio::test]
async fn orchestrator_ask_project_fact_back_and_forth_jargon_stripping() -> Result<()> {
    let dir = tempdir()?;
    fs::write(dir.path().join("db.rs"), "// Uses local SQLite in WAL mode for instant offline persistence\n")?;
    let cfg = MochiConfig::for_workspace(dir.path());
    // Call sequence:
    // 1. Orchestrator asks ProjectFactAgent "What database are we using?"
    // 2. ProjectFactAgent calls read-only search_text("sqlite")
    // 3. ProjectFactAgent answers with jargon ("SQLite in WAL mode")
    // 4. Orchestrator pushes back via ask_project_fact("Drop the jargon — explain WAL mode plainly")
    // 5. ProjectFactAgent replies in plain human language
    // 6. Orchestrator weaves the plain explanation into its next ask_question!
    let llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("f1", "ask_project_fact", r#"{"question":"What database are we using?"}"#),
        ResponseItem::function_call("r1", "search_text", r#"{"pattern":"sqlite","dir":"."}"#),
        ResponseItem::assistant("We use SQLite in WAL mode (db.rs:1)."),
        ResponseItem::function_call("f2", "ask_project_fact", r#"{"question":"Drop the jargon — what does that mean for a regular user?"}"#),
        ResponseItem::assistant("Your habits are saved directly on your own computer in a fast local file, so it opens instantly offline and never loses data."),
        ResponseItem::function_call("q0", "ask_question", r#"{"question":"Your habits are saved locally on your device so it opens instantly offline. Would you also want optional cloud backup later?","options":["Local-only is great","Keep cloud backup easy later"],"multi_select":false,"note_prompt":"Why does that storage setup feel right?"}"#),
    ]));
    let mut orch = Orchestrator::new(cfg, Arc::clone(&llm) as Arc<dyn LlmClient>, None);
    let q = orch.draft_personalized_question("Wait, what database are you using?").await?;
    assert!(q.question.contains("saved locally on your device"));
    assert!(!q.question.contains("WAL"), "jargon must be stripped before reaching user");
    assert_eq!(llm.recorded_calls().len(), 6);
    Ok(())
}

fn color_hex(c: Color, fallback: &str) -> String {
    match c {
        Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
        _ => fallback.to_string(),
    }
}

fn dump_buffer_json(buf: &ratatui::buffer::Buffer) -> serde_json::Value {
    let mut rows = Vec::with_capacity(buf.area.height as usize);
    for y in 0..buf.area.height {
        let mut cells = Vec::with_capacity(buf.area.width as usize);
        for x in 0..buf.area.width {
            let c = &buf[(x, y)];
            let bold = c.modifier.contains(ratatui::style::Modifier::BOLD);
            cells.push(serde_json::json!([
                c.symbol(), color_hex(c.fg, "#cdd6f4"), color_hex(c.bg, "#1e1e2e"), bold
            ]));
        }
        rows.push(cells);
    }
    serde_json::json!({ "width": buf.area.width, "height": buf.area.height, "rows": rows })
}

#[test]
#[ignore = "exports real ratatui TestBackend buffers for visual inspection"]
fn export_all_tui_views_for_visual_audit() -> Result<()> {
    let out_dir = std::path::PathBuf::from(std::env::var("MOCHI_SNAPSHOT_DIR").unwrap_or_else(|_| "/tmp/mochi-tui-audit".into()));
    fs::create_dir_all(&out_dir)?;
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let settings = UserSettings { openrouter_api_key: Some("sk-or-v1-demo1234567890abcd".into()), ..Default::default() };
    let cfg_path = dir.path().join("config.json");
    settings.save_to(&cfg_path)?;

    let mut state = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, dir.path().join("data"));
    state.wizard.active = false;
    state.project_label = "habit-tracker".into();
    state.conv_label = "linear-habits".into();
    state.chat_history = vec![
        "User: Make me a habit tracker app. Keep it super clean and minimal, not ugly like the other ones.".into(),
        "Orchestrator: I remember you dislike Notion-style sidebar clutter. Want to start with how the daily check-in screen should feel?".into(),
        "User: Single-screen daily grid [Note: Zero nested menus; I want instant keyboard check-offs]".into(),
    ];
    state.apply_update(UiUpdate::QuestionReady(ClarifyingQuestion {
        question: "For the weekly streak view, what feels crispest without visual noise?".into(),
        options: vec![
            "Compact GitHub-style monochrome heatmap below today's list".into(),
            "Subtle inline 7-day dot strip beside each habit row".into(),
            "Hidden behind a single keyboard toggle so daily view stays zen".into(),
        ],
        multi_select: false,
        note_prompt: "Why does that visual rhythm feel right for this app?".into(),
        clone_prediction: Some("Subtle inline 7-day dot strip beside each habit".into()),
    }));
    state.note_input = "Keeps momentum visible without a noisy dashboard".into();
    state.status_whisper = "Specifier compiling layout_probe.rs · Executor 1/2 running · Clone EMA 0.39".into();

    let mut ledger = LivingLedger::new();
    for (id, sum, stake, status, probe) in [
        ("daily-grid", "Single-screen crisp daily habit grid with keyboard check-off", 9, RequirementStatus::Pass, "layout_probe"),
        ("sqlite-wal", "Offline-first local persistence surviving restarts cleanly", 8, RequirementStatus::Pass, "storage_probe"),
        ("streak-dots", "Inline 7-day monochrome streak strip beside each habit row", 7, RequirementStatus::Pending, "streak_probe"),
        ("hero-rhythm", "Subjective visual cleanliness & Linear-like breathing room", 9, RequirementStatus::Escalated, "aesthetics_probe"),
    ] {
        ledger.upsert(Requirement {
            id: id.into(), summary: sum.into(), rationale: "User preference".into(),
            context: "Main view".into(), stake, status, probe_name: Some(probe.into()),
        });
    }
    state.ledger = ledger;
    state.executor_feed = vec![
        "[layout_probe] worktree mochi/wt-layout created · compiling Rust Probe...".into(),
        "[layout_probe] Adapter adapters/layout_probe.py executed (42ms) -> PASS (blake3 cached)".into(),
        "[storage_probe] Adapter adapters/storage_probe.sh executed (18ms) -> PASS".into(),
        "[aesthetics_probe] High-stake (9/10) subjective Judge · RAG confidence 0.41 -> Escalated to User".into(),
    ];
    state.loss_history = vec![1.92, 1.68, 1.49, 1.31, 1.15, 0.98, 0.87, 0.76, 0.68, 0.61, 0.54, 0.49, 0.44, 0.41, 0.39];
    state.clone_metrics.state = "training".into();
    state.clone_metrics.examples = 47;
    state.clone_metrics.total_trained_steps = 184;
    state.clone_metrics.ema_loss = Some(0.3912);
    state.clone_metrics.ema_steps_per_sec = Some(1.42);
    state.clone_metrics.mem_mb = Some(1420);
    state.clone_metrics.message = "Feather QLoRA r=4 active (background)".into();
    state.persona_text = "# PERSONA.md\n\n- Prefers crisp, minimal interfaces inspired by Linear.\n- Dislikes bloated sidebars and redundant controls.\n- Wants trade-offs explained plainly without code jargon.\n".into();

    let mut term = Terminal::new(TestBackend::new(124, 36))?;
    let mut save = |name: &str, st: &AppState| -> Result<()> {
        term.draw(|f| render_ui(f, st))?;
        let j = dump_buffer_json(term.backend().buffer());
        fs::write(out_dir.join(format!("{name}.json")), serde_json::to_string(&j)?)?;
        fs::write(out_dir.join(format!("{name}.txt")), buffer_text(term.backend().buffer()))?;
        Ok(())
    };

    state.view = ActiveView::Chat;
    save("1_chat", &state)?;
    state.view = ActiveView::Probes;
    save("2_probes", &state)?;
    state.view = ActiveView::Clone;
    save("3_clone", &state)?;
    state.view = ActiveView::Settings;
    state.settings_section = 3;
    save("4_settings_theme", &state)?;
    state.settings_section = 4;
    save("5_settings_persona", &state)?;

    state.view = ActiveView::Chat;
    state.palette_open = true;
    state.palette_query = "clone".into();
    save("6_command_palette", &state)?;
    state.palette_open = false;

    state.apply_update(UiUpdate::EscalationNeeded(PendingEscalation {
        kind: "judge".into(), probe_name: "aesthetics_probe".into(), request_id: "hero_spacing".into(),
        question: "Does the daily habit list have clean, airy spacing without feeling cramped?".into(),
        contradiction: "Linear minimalism vs compact 7-day dot strip density".into(),
        cache_key: Some("blake3:9f4a21".into()), media_paths: vec![],
    }));
    state.esc_verdict = "PASS — spacing looks clean".into();
    state.esc_note = "Row height breathes nicely while keeping 8 habits visible".into();
    save("7_escalation_modal", &state)?;
    state.pending_escalation = None;

    state.wizard.active = true;
    state.wizard.step = mochi::setup_wizard::WizardStep::Models;
    state.wizard.model_search = "free".into();
    save("8_setup_wizard", &state)?;
    Ok(())
}

#[test]
fn tui_sessions_switcher_renders_cleanly_and_switches_archived() -> Result<()> {
    let dir = tempdir()?;
    let data_dir = dir.path().join("data");
    let ws1 = dir.path().join("habit-tracker");
    let ws2 = dir.path().join("mochi-cli");
    fs::create_dir_all(&ws1)?;
    fs::create_dir_all(&ws2)?;
    let store = mochi::session::SessionStore::new(data_dir.clone());
    let p1 = store.ensure_project(&ws1)?;
    let c1 = store.create_conversation(&p1.id, Some("Minimal habit grid"))?;
    let _c2 = store.create_conversation(&p1.id, Some("Streak heatmap polish"))?;
    let p2 = store.ensure_project(&ws2)?;
    let c3 = store.create_conversation(&p2.id, Some("Cold archive compression"))?;
    // Compress c3 into .tar.zst — UI must NOT leak "archived", and opening it must auto-decompress seamlessly.
    let arch = mochi::archive::conversation_archive_path(&store, &p2.id, &c3.id);
    mochi::archive::archive_conversation_dir(&store.conversation_dir(&p2.id, &c3.id), &arch, 3)?;
    assert!(mochi::archive::is_conversation_archived(&store, &p2.id, &c3.id));

    let settings = UserSettings::default();
    let cfg = MochiConfig::for_workspace(&ws1).with_settings(&settings).with_conversation(&store, &p1, &c1);
    let mut state = AppState::from_config_with_data_dir(&cfg, &settings, dir.path().join("config.json"), data_dir.clone());
    state.wizard.active = false;
    state.chat_focus = mochi::tui_state::ChatFocus::Nav;

    // Press `s` to open Sessions switcher
    state.handle_key(KeyCode::Char('s'), KeyModifiers::NONE);
    assert!(state.sessions.open);
    let mut term = Terminal::new(TestBackend::new(110, 26))?;
    term.draw(|f| render_ui(f, &state))?;
    let rendered = buffer_text(term.backend().buffer());
    println!("=== SESSIONS SWITCHER RENDER ===\n{rendered}");
    assert!(rendered.contains("Projects & Conversations"));
    assert!(rendered.contains("habit-tracker"));
    assert!(rendered.contains("mochi-cli"));
    assert!(rendered.contains("Minimal habit grid"));
    assert!(rendered.contains("Cold archive compression"));
    assert!(rendered.contains("Active") && rendered.contains("Idle"));
    assert!(!rendered.to_ascii_lowercase().contains("archived"), "must not show archived label in switcher UI");
    assert!(rendered.contains("Enter") && rendered.contains("Open") && rendered.contains("Filter"));

    // Filter down to the archived conversation in project 2, press Enter to switch across projects
    state.handle_key(KeyCode::Char('/'), KeyModifiers::NONE);
    for ch in "archive".chars() { state.handle_key(KeyCode::Char(ch), KeyModifiers::NONE); }
    state.handle_key(KeyCode::Enter, KeyModifiers::NONE); // apply filter
    let cmd = state.handle_key(KeyCode::Enter, KeyModifiers::NONE).expect("switch command");
    let mochi::tui_state::UiCommand::ManageChat(act) = cmd else { panic!("expected ManageChat"); };
    let upd = mochi::session_cli::handle_tui_chat_action(act, &cfg, &settings)?;
    state.apply_update(upd);
    assert_eq!(state.project_label, "mochi-cli");
    assert!(state.conv_label.contains("Cold archive compression"));
    assert!(!mochi::archive::is_conversation_archived(&store, &p2.id, &c3.id), "must transparently decompress on open");
    Ok(())
}
