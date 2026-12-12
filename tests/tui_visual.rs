use anyhow::Result;
use mochi::config::{MochiConfig, UserSettings};
use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::orchestrator::{ClarifyingQuestion, Orchestrator};
use mochi::theme::{ThemePalette, render_braille_chart};
use mochi::tui::{MochiUi, mount_mochi_ui};
use mochi::tui_state::{ActiveView, AppState, PendingEscalation, UiCommand, UiUpdate};
use opentui::input::{KeyCode, Modifiers};
use opentui::prelude::{AppOptions, Color};
use opentui::testing::TestApp;
use std::cell::RefCell;
use std::fs;
use std::rc::Rc;
use std::sync::Arc;
use tempfile::tempdir;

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

    let app = TestApp::with_options(120, 36, AppOptions::default().with_theme(state.theme.to_opentui_theme()));
    let ui = MochiUi::build(&app, &state.theme);

    for (view, expected_marker) in [
        (ActiveView::Chat, "Which daily layout feels clearest to you?"),
        (ActiveView::Probes, "LivingLedger & Compiled Rust Probes"),
        (ActiveView::Clone, "Continuous QLoRA EMA Loss"),
        (ActiveView::Settings, "Theme & Custom Palette"),
    ] {
        state.view = view;
        if view == ActiveView::Settings { state.settings_section = 3; }
        ui.sync(&state);
        let cap = app.render();
        let text = cap.text();
        if std::env::var("MOCHI_PRINT_TUI").is_ok() { eprintln!("=== VIEW {view:?} ===\n{text}"); }
        assert!(text.contains("MOCHI"), "missing brand pill in {view:?}");
        assert!(text.contains("1 Chat") && text.contains("2 Probes"), "missing TabSelect bar in {view:?}");
        if view == ActiveView::Chat {
            assert!(text.contains("[1] Single-screen daily grid"), "missing AskQuestion Select option:\n{text}");
        }
        assert!(text.contains(expected_marker), "missing '{expected_marker}' in {view:?}:\n{text}");
        assert!(text.contains("q×2"), "missing safe double-q quit hint in {view:?}");
        for forbidden in ["Alt+", "alt+", "F2", "F3", "F4", "F5", "Ctrl+P", "Ctrl+A", "Ctrl+U", "Ctrl+E", "Ctrl+D", "Ctrl+N", "Ctrl+S"] {
            assert!(!text.contains(forbidden), "forbidden shortcut '{forbidden}' leaked into {view:?}");
        }
        // Verify exact Catppuccin Mocha Base background (#1e1e2e = rgb(30, 30, 46)) on main canvas row
        assert_eq!(cap.cell(0, 1).unwrap().bg, Color::rgb(30, 30, 46), "expected Catppuccin Mocha Base bg");
    }

    // Floating `/` Command Palette — verify Web Search & Extensions entries exist
    state.view = ActiveView::Chat;
    state.handle_key(KeyCode::Char('/'), Modifiers::NONE);
    assert!(state.palette_open);
    ui.sync(&state);
    let pal_txt = app.render().text();
    assert!(pal_txt.contains("Command Palette"));
    assert!(pal_txt.contains("Web Search"));
    assert!(pal_txt.contains("Extensions"));
    state.handle_key(KeyCode::Escape, Modifiers::NONE);

    // Settings sections 7 (Web Search) & 8 (Extensions with live toggle)
    state.view = ActiveView::Settings;
    state.settings_section = 6;
    ui.sync(&state);
    let web_txt = app.render().text();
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
    ui.sync(&state);
    let ext_txt = app.render().text();
    assert!(ext_txt.contains("Extensions — Plugins · Skills · MCP"), "missing header:\n{ext_txt}");
    assert!(ext_txt.contains("00-ux-review") && ext_txt.contains("[Orch][Spec]"), "missing skill row:\n{ext_txt}");
    state.handle_key(KeyCode::Char(' '), Modifiers::NONE);
    ui.sync(&state);
    let ext_off = app.render().text();
    assert!(ext_off.contains("OFF"), "expected OFF badge after Space toggle:\n{ext_off}");

    // Floating Judge Escalation Modal
    state.apply_update(UiUpdate::EscalationNeeded(PendingEscalation {
        kind: "judge".into(), probe_name: "layout_probe".into(), request_id: "hero".into(),
        question: "Does the hero card feel airy?".into(), contradiction: "Linear minimalism".into(), cache_key: Some("k1".into()), media_paths: vec![],
    }));
    ui.sync(&state);
    let esc_txt = app.render().text();
    assert!(esc_txt.contains("Judge Escalation · layout_probe/hero"));
    assert!(esc_txt.contains("pplx-decider"));

    // Theme customization & Braille chart helpers
    let theme_path = dir.path().join("theme.json");
    let mut custom = ThemePalette::catppuccin_mocha();
    custom.accent = "#f5c2e7".into();
    custom.save_to(&theme_path)?;
    assert_eq!(ThemePalette::load_or_default(&theme_path).to_theme().accent, Color::rgb(245, 194, 231));
    let braille = render_braille_chart(&[1.9, 1.2, 0.7, 0.4], 24, 4);
    assert_eq!(braille.len(), 4);
    assert!(braille.iter().any(|r| r.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))));

    // Compact ASCII banner + TUI exit summary receipt
    let usage = mochi::bench_metrics::TokenUsageTotals {
        llm_calls: 6, input_tokens: 18_400, cached_tokens: 15_088, output_tokens: 2_100, cost_usd: 0.0042, llm_wait_ms: 4200, ..Default::default()
    };
    let receipt = mochi::banner::format_exit_receipt(&mochi::banner::ExitReceipt {
        project_name: "habit-tracker", conv_title: "linear-habits", conv_id: Some("conv-1234-ab"),
        elapsed: std::time::Duration::from_secs(252), turns: 6, usage: &usage,
    }, false);
    assert!(receipt.contains("█▀▄▀█") && receipt.contains("habit-tracker") && receipt.contains("82% cached"));
    assert!(receipt.contains("mochi --resume conv-1234-ab") && !receipt.contains("Probes"));

    // Non-blocking OpenCode-style top-right Error Toast (never hijacks screen or dumps raw JSON)
    state.view = ActiveView::Chat;
    state.pending_escalation = None;
    state.apply_update(UiUpdate::WorkerError(
        r#"OpenRouter (test) failed after 6 attempts (HTTP 429: {"error":{"message":"Provider rate-limited upstream"}})"#.into()
    ));
    assert!(state.active_error.is_some());
    assert!(!state.chat_history.last().unwrap_or(&String::new()).contains("{\"error\""));
    ui.sync(&state);
    let err_buf = app.render().text();
    assert!(err_buf.contains("RATE LIMIT") && err_buf.contains("Provider rate limit reached") && err_buf.contains("┃"), "error toast missing:\n{err_buf}");
    // Regression: two distinct errors with identical field lengths must NOT collide on error signature
    state.active_error = Some(mochi::http_retry::UiError {
        badge: "ERR1".into(), title: "Title Alpha".into(), detail: "Detail one.".into(), hint: "Hint A.".into(),
    });
    ui.sync(&state);
    state.active_error = Some(mochi::http_retry::UiError {
        badge: "ERR2".into(), title: "Title Bravo".into(), detail: "Detail two.".into(), hint: "Hint B.".into(),
    });
    ui.sync(&state);
    ui.toasts.dismiss(); // advances past RATE LIMIT -> Title Alpha
    assert!(app.render().text().contains("Title Alpha"), "first equal-length error missing");
    ui.toasts.dismiss(); // advances past Title Alpha -> Title Bravo
    assert!(app.render().text().contains("Title Bravo"), "second equal-length error dropped by hash collision");
    while ui.toasts.is_visible() { ui.toasts.dismiss(); }
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert!(state.active_error.is_none());
    ui.sync(&state);
    assert!(!ui.toasts.is_visible());

    // OpenCode-style "Copied to clipboard" toast + queue badge (+1 more) + sequential dismiss
    ui.toasts.show(mochi::tui_toast::ToastItem::info("Copied to clipboard"));
    ui.toasts.show(mochi::tui_toast::ToastItem::success("Saved PERSONA.md"));
    let queued_buf = app.render().text();
    assert!(queued_buf.contains("Copied to clipboard") && queued_buf.contains("+1 more"), "toast queue missing:\n{queued_buf}");
    ui.toasts.dismiss();
    let second_buf = app.render().text();
    assert!(second_buf.contains("Saved PERSONA.md"), "queued toast did not advance:\n{second_buf}");
    ui.toasts.dismiss();
    assert!(!ui.toasts.is_visible());

    // Settings Section 0: Provider & Credentials shows auth.json and `u` logout clears credential
    state.view = ActiveView::Settings;
    state.settings_section = 0;
    ui.sync(&state);
    let prov_buf = app.render().text();
    assert!(prov_buf.contains("auth.json") && prov_buf.contains("u: logout primary"), "settings auth info missing:\n{prov_buf}");
    state.handle_key(KeyCode::Char('u'), Modifiers::NONE);
    assert!(state.status_whisper.contains("logged out") || state.status_whisper.contains("unset"));
    Ok(())
}

#[test]
fn opentui_interactive_composer_and_tabs_emit_commands() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let settings = UserSettings::default();
    let mut st = AppState::from_config_with_data_dir(&cfg, &settings, dir.path().join("config.json"), dir.path().join("data"));
    st.wizard.active = false;
    let theme = st.theme.to_opentui_theme();
    let app = TestApp::with_options(110, 32, AppOptions::default().with_theme(theme));
    let state = Rc::new(RefCell::new(st));
    let cmds: Rc<RefCell<Vec<UiCommand>>> = Rc::new(RefCell::new(Vec::new()));
    let cmds_cb = Rc::clone(&cmds);
    let _ui = mount_mochi_ui(&app, Rc::clone(&state), Rc::new(RefCell::new(move |c| cmds_cb.borrow_mut().push(c))));

    app.type_text("Build a clean CLI");
    app.press("enter");
    assert!(matches!(cmds.borrow().as_slice(), [UiCommand::SendUserMessage { text }] if text == "Build a clean CLI"));
    assert!(app.render().text().contains("Build a clean CLI"));

    // Esc -> nav mode -> `/` opens Command Palette with real Input -> switch to Probes -> PgUp/PgDn in Chat -> q×2 quits
    app.press("escape");
    app.press("pageup");
    app.press("pagedown");
    app.press("end");
    app.press("/");
    assert!(state.borrow().palette_open);
    app.type_text("probes");
    app.press("enter");
    assert_eq!(state.borrow().view, ActiveView::Probes);
    assert!(!state.borrow().palette_open);
    // Switching back to Chat and pressing `/` on empty composer also opens Command Palette cleanly
    app.press("1");
    app.press("i");
    app.press("/");
    assert!(state.borrow().palette_open);
    app.press("escape");
    assert!(!state.borrow().palette_open);
    app.press("escape");
    app.press("q");
    assert!(!app.is_quitting());
    app.press("q");
    assert!(app.is_quitting());
    Ok(())
}

#[test]
fn opentui_setup_wizard_renders_all_steps_with_intuitive_shortcuts_and_zero_alt() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let mut settings = UserSettings::default();
    settings.set_api_key_for("openrouter", "sk-or-v1-visualtest123".into());
    let cfg_path = dir.path().join("config.json");
    settings.save_to(&cfg_path)?;
    let st = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, dir.path().join("data"));
    let theme = st.theme.to_opentui_theme();
    let app = TestApp::with_options(120, 36, AppOptions::default().with_theme(theme));
    let state = Rc::new(RefCell::new(st));
    state.borrow_mut().wizard.active = true;
    let _ui = mount_mochi_ui(&app, Rc::clone(&state), Rc::new(RefCell::new(|_| {})));

    for step in mochi::setup_wizard::WizardStep::ALL {
        state.borrow_mut().wizard.step = step;
        _ui.sync(&state.borrow());
        let txt = app.render().text();
        assert!(txt.contains("MOCHI SETUP"), "missing wizard header on {step:?}");
        for forbidden in ["Alt+", "alt+", "F2", "F3", "F4", "F5", "Ctrl+A", "Ctrl+P", "Ctrl+U", "Ctrl+E", "Ctrl+D"] {
            assert!(!txt.contains(forbidden), "forbidden shortcut '{forbidden}' leaked into wizard {step:?}:\n{txt}");
        }
    }

    // Interactive `k` focuses key Input, Esc returns to list; `/` on Models filters via real Input
    state.borrow_mut().wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    _ui.sync(&state.borrow());
    app.press("k");
    assert!(state.borrow().wizard.editing_key);
    app.press("escape");
    assert!(!state.borrow().wizard.editing_key);

    state.borrow_mut().wizard.step = mochi::setup_wizard::WizardStep::Models;
    _ui.sync(&state.borrow());
    app.press("/");
    assert!(state.borrow().wizard.editing_search);
    app.type_text("free");
    assert_eq!(state.borrow().wizard.model_search, "free");
    app.press("escape");
    assert!(!state.borrow().wizard.editing_search);
    assert!(state.borrow().wizard.model_search.is_empty());
    Ok(())
}

#[test]
fn agent_prompts_enforce_pragmatic_asd_ste100_without_constraining_think() {
    let orch = mochi::prompts::orchestrator_system_prompt("concise");
    let spec_orch = mochi::prompts::specifier_orchestrator_system_prompt("p", "/w", "/p", "/t", "/ps", "/cs", "/ca");
    let spec = mochi::prompts::specifier_system_prompt("p", "/w", "demo", "/p/demo.rs", "/ps", "/cs", "/ca");
    let exp = mochi::prompts::exploiter_system_prompt("/w", "demo", "/p/demo.rs", "/cs", "/ps");
    let exec = mochi::prompts::executor_system_prompt("p", "[]", "/t", "/ps", "/cs", "/ca", "/a", 5);

    assert!(orch.contains("ASD-STE100") && orch.contains("leave internal <think> reasoning unconstrained"));
    for (name, p) in [("spec_orch", spec_orch), ("spec", spec), ("exp", exp), ("exec", exec)] {
        assert!(p.contains("80% ASD-STE100"), "{name} missing 80% ASD-STE100 directive");
        assert!(p.contains("leave internal <think> reasoning unconstrained"), "{name} must not constrain <think>");
    }
}

#[tokio::test]
async fn orchestrator_ask_project_fact_back_and_forth_jargon_stripping() -> Result<()> {
    let dir = tempdir()?;
    fs::write(dir.path().join("db.rs"), "// Uses local SQLite in WAL mode for instant offline persistence\n")?;
    let cfg = MochiConfig::for_workspace(dir.path());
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
    let arch = mochi::archive::conversation_archive_path(&store, &p2.id, &c3.id);
    mochi::archive::archive_conversation_dir(&store.conversation_dir(&p2.id, &c3.id), &arch, 3)?;
    assert!(mochi::archive::is_conversation_archived(&store, &p2.id, &c3.id));

    let settings = UserSettings::default();
    let cfg = MochiConfig::for_workspace(&ws1).with_settings(&settings).with_conversation(&store, &p1, &c1);
    let mut state = AppState::from_config_with_data_dir(&cfg, &settings, dir.path().join("config.json"), data_dir.clone());
    state.wizard.active = false;
    state.chat_focus = mochi::tui_state::ChatFocus::Nav;

    state.handle_key(KeyCode::Char('s'), Modifiers::NONE);
    assert!(state.sessions.open);
    let app = TestApp::with_options(110, 26, AppOptions::default().with_theme(state.theme.to_opentui_theme()));
    let ui = MochiUi::build(&app, &state.theme);
    ui.sync(&state);
    let rendered = app.render().text();
    assert!(rendered.contains("Projects & Conversations"));
    assert!(rendered.contains("habit-tracker"));
    assert!(rendered.contains("mochi-cli"));
    assert!(rendered.contains("Minimal habit grid"));
    assert!(rendered.contains("Cold archive compression"));
    assert!(rendered.contains("Active") && rendered.contains("Idle"));
    assert!(!rendered.to_ascii_lowercase().contains("archived"), "must not show archived label in switcher UI");
    assert!(rendered.contains("Enter") && rendered.contains("Open") && rendered.contains("Filter"));

    state.handle_key(KeyCode::Char('/'), Modifiers::NONE);
    for ch in "archive".chars() { state.handle_key(KeyCode::Char(ch), Modifiers::NONE); }
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    let cmd = state.handle_key(KeyCode::Enter, Modifiers::NONE).expect("switch command");
    let UiCommand::ManageChat(act) = cmd else { panic!("expected ManageChat"); };
    let upd = mochi::session_cli::handle_tui_chat_action(act, &cfg, &settings)?;
    state.apply_update(upd);
    assert_eq!(state.project_label, "mochi-cli");
    assert!(state.conv_label.contains("Cold archive compression"));
    assert!(!mochi::archive::is_conversation_archived(&store, &p2.id, &c3.id), "must transparently decompress on open");
    Ok(())
}
