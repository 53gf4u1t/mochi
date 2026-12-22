use anyhow::Result;
use mochi::clone::JudgeEscalation;
use mochi::config::{MochiConfig, UserSettings};
use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
use mochi::llm::{LlmClient, MockLlmClient, MockReply, ResponseItem};
use mochi::specifier::{ClarifyingQuestion, Specifier, UserAnswer};
use mochi::theme::{ThemePalette, render_braille_chart};
use mochi::tui::{MochiUi, mount_mochi_ui};
use mochi::tui_state::{ActiveView, AppState, UiCommand, UiUpdate};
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
    let ws = dir.path().join("demo_app");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let mut settings = UserSettings::default();
    settings.set_api_key_for("openrouter", "sk-or-v1-test1234567890".into());
    let cfg_path = dir.path().join("config.json");
    settings.save_to(&cfg_path)?;

    let mut state = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, dir.path().join("data"));
    state.wizard.active = false;
    state.push_chat_line("User: Make a super clean habit tracker like Linear".into(), None);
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
        (ActiveView::Settings, "Appearance"),
    ] {
        state.view = view;
        if view == ActiveView::Settings { state.settings_section = mochi::tui_views_extra::SEC_APPEARANCE; }
        ui.sync(&state);
        let cap = app.render();
        let text = cap.text();
        if std::env::var("MOCHI_PRINT_TUI").is_ok() { eprintln!("=== VIEW {view:?} ===\n{text}"); }
        assert!(text.contains("MOCHI"), "missing brand pill in {view:?}");
        assert!(text.contains("Chat") && text.contains("Probes") && text.contains("Clone") && text.contains("Settings"), "missing view tabs in {view:?}");
        assert!(!text.contains("READY") && !text.contains("Clone feather") && !text.contains("Probes 1/2"), "noisy header spam must stay gone in {view:?}:\n{text}");
        if view == ActiveView::Chat {
            assert!(text.contains("Single-screen daily grid"), "missing Inline Question option:\n{text}");
            assert!(text.contains("Note (optional):"), "missing inline Note input inside Question Card:\n{text}");
        }
        assert!(text.contains(expected_marker), "missing '{expected_marker}' in {view:?}:\n{text}");
        assert!(!text.contains("q×2"), "legacy q×2 nav-mode quit must be gone in {view:?}");
        assert!(text.contains("ctrl+q"), "missing universal ctrl+q quit hint in {view:?}");
        for forbidden in ["Alt+", "alt+", "F2", "F3", "F4", "F5", "Ctrl+A", "Ctrl+U", "Ctrl+E", "Ctrl+N"] {
            assert!(!text.contains(forbidden), "forbidden shortcut '{forbidden}' leaked into {view:?}");
        }
        // Verify exact Catppuccin Mocha Base background (#1e1e2e = rgb(30, 30, 46)) on main canvas row
        assert_eq!(cap.cell(0, 1).unwrap().bg, Color::rgb(30, 30, 46), "expected Catppuccin Mocha Base bg");
    }

    // 1. Codex-style Inline Question Card: Tab -> Note inside card, Esc -> collapse to 1-line bar & focus Composer, ↑ re-expands
    state.view = ActiveView::Chat;
    assert_eq!(state.chat_focus, mochi::tui_state::ChatFocus::QuestionOptions);
    state.handle_key(KeyCode::Tab, Modifiers::NONE);
    assert_eq!(state.chat_focus, mochi::tui_state::ChatFocus::QuestionNote);
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert_eq!(state.chat_focus, mochi::tui_state::ChatFocus::QuestionOptions);
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert!(state.question_minimized, "Esc in QuestionOptions must collapse question to 1-line bar");
    assert_eq!(state.chat_focus, mochi::tui_state::ChatFocus::Composer);
    ui.sync(&state);
    assert!(app.render().text().contains("Question:"), "minimized question bar must stay visible above Composer");
    // Pressing ↑ on empty Composer re-expands Question Card
    state.handle_key(KeyCode::Up, Modifiers::NONE);
    assert!(!state.question_minimized && state.chat_focus == mochi::tui_state::ChatFocus::QuestionOptions);
    // Multi-select + Other custom input + mid-typing protection
    state.handle_key(KeyCode::Escape, Modifiers::NONE); // collapse
    for c in "Add dark mode".chars() { state.handle_key(KeyCode::Char(c), Modifiers::NONE); }
    state.apply_update(UiUpdate::QuestionReady(ClarifyingQuestion {
        question: "Which platforms?".into(),
        options: vec!["macOS".into(), "Linux".into()],
        multi_select: true,
        note_prompt: "Target priority?".into(),
        clone_prediction: None,
    }));
    assert_eq!(state.chat_focus, mochi::tui_state::ChatFocus::Composer, "incoming question must NEVER steal focus mid-typing");
    state.input.clear();
    state.expand_question();
    state.handle_key(KeyCode::Char(' '), Modifiers::NONE); // toggle macOS
    state.handle_key(KeyCode::Down, Modifiers::NONE);
    state.handle_key(KeyCode::Char(' '), Modifiers::NONE); // toggle Linux
    assert_eq!(state.question_selected.len(), 2);
    let Some(UiCommand::AnswerPendingQuestion { answer, .. }) = state.handle_key(KeyCode::Enter, Modifiers::NONE) else {
        panic!("expected multi-select AnswerPendingQuestion");
    };
    assert_eq!(answer.selected, vec!["macOS", "Linux"]);

    // 2. Inline `/` Slash Popover (NOT full-screen modal!) + Ctrl+P Command Palette from inside Composer
    state.view = ActiveView::Chat;
    state.pending_question = None;
    state.chat_focus = mochi::tui_state::ChatFocus::Composer;
    state.input.clear();
    state.handle_key(KeyCode::Char('p'), Modifiers::CTRL);
    assert!(state.palette_open, "Ctrl+P must open Command Palette from Chat composer");
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert!(!state.palette_open);
    for c in "/se".chars() { state.handle_key(KeyCode::Char(c), Modifiers::NONE); }
    assert!(state.slash_popover_open(), "typing /se must open inline slash popover");
    assert!(!state.palette_open, "typing /se must NOT open full-screen palette modal");
    ui.sync(&state);
    assert!(app.render().text().contains("/settings"), "inline slash popover must list /settings");
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(state.view, ActiveView::Settings, "Enter on /settings popover item must jump to Settings");

    // 3. Strictly intra-view Tab + universal Ctrl+1..4 view switching (Tab NEVER jumps top-level views!)
    state.view = ActiveView::Chat;
    state.chat_focus = mochi::tui_state::ChatFocus::Composer;
    state.input.clear();
    state.handle_key(KeyCode::Tab, Modifiers::NONE);
    assert_eq!(state.view, ActiveView::Chat, "Tab must NEVER jump top-level views");
    state.handle_key(KeyCode::Char('2'), Modifiers::CTRL);
    assert_eq!(state.view, ActiveView::Probes, "Ctrl+2 must switch to Probes");
    state.handle_key(KeyCode::Char('4'), Modifiers::CTRL);
    assert_eq!(state.view, ActiveView::Settings, "Ctrl+4 must switch to Settings");
    state.handle_key(KeyCode::Char('1'), Modifiers::CTRL);
    assert_eq!(state.view, ActiveView::Chat, "Ctrl+1 must switch to Chat");

    // 4. Direct slash commands & live phase progress + Inline Permission Card across views
    state.view = ActiveView::Probes;
    state.apply_update(UiUpdate::PipelinePhase(mochi::tui_state::PipelinePhase::ExecutingWorktrees {
        total: 3,
        completed: 2,
        active_detail: "Turn 2 · bash".into(),
    }));
    ui.sync(&state);
    assert!(app.render().text().contains("Worktrees 2/3"), "Probes KPI must show live Worktrees 2/3 stage");
    state.apply_update(UiUpdate::PermissionNeeded(mochi::tui_modals::PendingPermissionView {
        paths: vec!["/tmp/shared".into()], command: "cargo test".into(), reason: "Outside workspace".into(),
    }));
    ui.sync(&state);
    let probes_perm = app.render().text();
    assert!(probes_perm.contains("Permission Required") && probes_perm.contains("Permission"), "cross-view inline permission missing:\n{probes_perm}");
    assert!(matches!(state.handle_key(KeyCode::Char('y'), Modifiers::NONE), Some(UiCommand::ReplyPermission(mochi::sandbox::PermissionDecision::AllowOnce))));
    assert!(state.pending_permission.is_none());

    // 5. Empty Clone view must NOT draw a fake diagonal Braille curve
    state.view = ActiveView::Clone;
    let saved_loss = std::mem::take(&mut state.loss_history);
    ui.sync(&state);
    let clone_empty = app.render().text();
    assert!(clone_empty.contains("No training steps yet"), "empty Clone must show honest empty state:\n{clone_empty}");
    assert!(!clone_empty.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c)), "empty Clone must NOT render fake Braille line:\n{clone_empty}");
    state.loss_history = saved_loss;

    // Ctrl+P Command Palette — verify Web Search & Extensions entries exist
    state.view = ActiveView::Chat;
    state.handle_key(KeyCode::Char('p'), Modifiers::CTRL);
    assert!(state.palette_open);
    ui.sync(&state);
    let pal_txt = app.render().text();
    assert!(pal_txt.contains("Command Palette"));
    state.palette_query = "web".into();
    ui.sync(&state);
    assert!(app.render().text().contains("Web Search"));
    state.palette_query = "ext".into();
    ui.sync(&state);
    assert!(app.render().text().contains("Extensions"));
    state.palette_query.clear();
    state.handle_key(KeyCode::Escape, Modifiers::NONE);

    // Inline Settings: General (section 0), Web Search, Appearance live flavor switch, Local Clone, Extensions
    state.view = ActiveView::Settings;
    state.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    state.settings_section = mochi::tui_views_extra::SEC_GENERAL;
    ui.sync(&state);
    let gen_txt = app.render().text();
    assert!(
        gen_txt.contains("General")
            && gen_txt.contains("Turn budget")
            && gen_txt.contains("Judge / Decider mode")
            && !gen_txt.contains("Circuit breaker"),
        "missing General settings or stale Circuit breaker row:\n{gen_txt}"
    );

    state.settings_focus = mochi::tui_state::SettingsFocus::Sidebar;
    state.settings_section = mochi::tui_views_extra::SEC_SEARCH;
    ui.sync(&state);
    let web_txt = app.render().text();
    assert!(web_txt.contains("Web Search") && web_txt.contains("TinyFish") && web_txt.contains("Firecrawl") && web_txt.contains("Exa") && web_txt.contains("RustXNG"), "missing inline web search:\n{web_txt}");

    // Appearance: live flavor switch Mocha -> Latte -> Mocha persisted to theme.json
    state.settings_section = mochi::tui_views_extra::SEC_APPEARANCE;
    state.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    state.theme_cursor = 3; // Catppuccin Latte
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(state.theme.name, "Catppuccin Latte");
    ui.sync(&state);
    assert_eq!(app.render().cell(0, 1).unwrap().bg, Color::rgb(239, 241, 245), "expected live Catppuccin Latte bg");
    state.theme_cursor = 0; // Back to Catppuccin Mocha
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(state.theme.name, "Catppuccin Mocha");
    ui.sync(&state);

    // Local Clone: Enter selects tier, Space is strictly a NO-OP (zero Space/Enter duplication)
    state.settings_section = mochi::tui_views_extra::SEC_CLONE;
    state.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    state.wizard.clone_cursor = 2;
    let before_preset = state.settings.clone_tune.preset;
    state.handle_key(KeyCode::Char(' '), Modifiers::NONE);
    assert_eq!(state.settings.clone_tune.preset, before_preset, "Space must NOT duplicate Enter on Clone tier");

    let sk_dir = dir.path().join("data/extensions/skills/00-ux-review");
    fs::create_dir_all(&sk_dir)?;
    fs::write(sk_dir.join("SKILL.md"), "---\nname: 00-ux-review\ndescription: Clean UX interview checklist\n---\n# UX\n")?;
    let mut ext_store = mochi::ext_router::ExtensionsStore::default();
    ext_store.skills.insert("00-ux-review".into(), mochi::ext_router::ExtensionRoute {
        enabled: true,
        agents: vec![mochi::ext_router::AgentRole::Specifier, mochi::ext_router::AgentRole::Hardener],
        rationale: "test".into(), locked: false, source: "user".into(),
    });
    ext_store.save_to(&mochi::ext_router::ExtensionsStore::path_in(dir.path()))?;
    state.settings_section = mochi::tui_views_extra::SEC_EXTENSIONS;
    state.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    let (rows, commits) = mochi::tui_views_extra::load_ext_snapshot(&state.workspace_dir, &state.config_path, &state.data_dir);
    state.apply_update(UiUpdate::ExtDataLoaded { rev: state.ext_rev, rows, git_commits: commits });
    ui.sync(&state);
    let ext_txt = app.render().text();
    assert!(ext_txt.contains("Extensions") && ext_txt.contains("installed"), "missing header:\n{ext_txt}");
    assert!(ext_txt.contains("00-ux-review") && ext_txt.contains("Spec·Hard"), "missing skill row:\n{ext_txt}");
    let refresh_cmd = state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(refresh_cmd, Some(UiCommand::RefreshExtData { .. })), "Enter toggle must request off-thread ext refresh");
    let (rows2, commits2) = mochi::tui_views_extra::load_ext_snapshot(&state.workspace_dir, &state.config_path, &state.data_dir);
    state.apply_update(UiUpdate::ExtDataLoaded { rev: state.ext_rev, rows: rows2, git_commits: commits2 });
    ui.sync(&state);
    let ext_off = app.render().text();
    assert!(ext_off.contains("OFF"), "expected OFF badge after Enter toggle:\n{ext_off}");

    // Inline Judge Escalation Card in Chat (renders inline above permanent bottom Composer)
    state.view = ActiveView::Chat;
    state.apply_update(UiUpdate::EscalationNeeded(JudgeEscalation {
        probe_name: "layout_probe".into(), request_id: "hero".into(),
        question: "Does the hero card feel airy?".into(), rubric: "Linear minimalism".into(),
        cache_key: Some("k1".into()), media_paths: vec![],
    }));
    ui.sync(&state);
    let esc_txt = app.render().text();
    assert!(esc_txt.contains("Judge Escalation · layout_probe/hero"), "missing inline escalation card:\n{esc_txt}");
    assert!(esc_txt.contains("Rubric") && esc_txt.contains("pplx-decider"));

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
    let usage = mochi::system_log::TokenUsageTotals {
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
    assert!(!state.chat_history.last().map(|e| e.line.as_str()).unwrap_or("").contains("{\"error\""));
    ui.sync(&state);
    let err_buf = app.render().text();
    assert!(err_buf.contains("RATE LIMIT") && err_buf.contains("Provider rate limit reached") && err_buf.contains("┃"), "flush error toast missing:\n{err_buf}");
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

    // Info/Success toasts replace immediately (snappy rapid toggle); Warning/Error toasts queue (+1 more)
    ui.toasts.show(mochi::tui_toast::ToastItem::info("Copied to clipboard"));
    ui.toasts.show(mochi::tui_toast::ToastItem::success("Saved PERSONA.md"));
    assert!(app.render().text().contains("Saved PERSONA.md"), "latest success toast must replace prior info toast immediately");
    ui.toasts.dismiss();
    ui.toasts.show(mochi::tui_toast::ToastItem::warning("Heads up", "Check credentials"));
    ui.toasts.show(mochi::tui_toast::ToastItem::success("Saved PERSONA.md"));
    let queued_buf = app.render().text();
    assert!(queued_buf.contains("Heads up") && queued_buf.contains("+1 more"), "warning toast must queue follow-up:\n{queued_buf}");
    ui.toasts.dismiss();
    let second_buf = app.render().text();
    assert!(second_buf.contains("Saved PERSONA.md"), "queued toast did not advance:\n{second_buf}");
    ui.toasts.dismiss();
    assert!(!ui.toasts.is_visible());

    // Settings Providers works directly inline (NEVER kicks user out to Setup Wizard!)
    state.view = ActiveView::Settings;
    state.settings_section = mochi::tui_views_extra::SEC_PROVIDERS;
    state.settings_focus = mochi::tui_state::SettingsFocus::Sidebar;
    ui.sync(&state);
    let prov_buf = app.render().text();
    assert!(prov_buf.contains("auth.json") && prov_buf.contains("OpenCode") && prov_buf.contains("OpenRouter"), "inline providers missing:\n{prov_buf}");
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(state.settings_focus, mochi::tui_state::SettingsFocus::Detail);
    assert!(!state.wizard.active, "Settings must stay inline and NEVER kick user into Setup Wizard");
    state.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(state.wizard.provider_view, mochi::setup_wizard::ProviderSubView::Configure);
    assert!(!state.wizard.active);
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    state.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert_eq!(state.settings_focus, mochi::tui_state::SettingsFocus::Sidebar);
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

    // Chat Home idle screen must NOT render noisy "Ready" text
    let home_txt = app.render().text();
    assert!(!home_txt.contains("Ready"), "idle Chat Home must NOT show noisy Ready indicator:\n{home_txt}");

    app.type_text("Build a clean CLI");
    app.press("enter");
    assert!(matches!(cmds.borrow().as_slice(), [UiCommand::SendUserMessage { text, .. }] if text == "Build a clean CLI"));
    let busy_txt = app.render().text();
    assert!(busy_txt.contains("Build a clean CLI"));
    assert!(busy_txt.contains("esc stop"), "busy footer must advertise `esc stop`:\n{busy_txt}");
    assert!(!busy_txt.contains("Working"), "busy indicator must be spinner-only with no 'Working' label:\n{busy_txt}");
    // Pressing Esc while busy emits real UiCommand::CancelActiveWork and clears busy state
    app.press("escape");
    assert!(matches!(cmds.borrow().last(), Some(UiCommand::CancelActiveWork)), "Esc while busy must emit CancelActiveWork");
    assert!(!state.borrow().is_busy());

    // Modeless global shortcuts work straight from Composer: Ctrl+P palette -> Probes -> Ctrl+1 back to Chat
    app.press("pageup");
    app.press("pagedown");
    app.press("ctrl+p");
    assert!(state.borrow().palette_open, "ctrl+p must open Command Palette from Composer");
    app.type_text("probes");
    app.press("enter");
    assert_eq!(state.borrow().view, ActiveView::Probes);
    assert!(!state.borrow().palette_open);
    // Ctrl+1 returns to Chat with Composer immediately ready — `/` opens inline Slash Popover
    app.press("ctrl+1");
    assert_eq!(state.borrow().view, ActiveView::Chat);
    app.press("/");
    assert!(state.borrow().slash_popover_open(), "typing / in Composer must open inline slash popover");
    assert!(!state.borrow().palette_open, "typing / in Composer must NOT hijack screen with modal");
    app.press("escape");
    assert!(!state.borrow().slash_popover_open());
    // Ctrl+/ toggles 2-column Help modal, Esc closes it
    app.press("f1");
    assert!(state.borrow().help_open, "F1 must open Help modal");
    assert!(app.render().text().contains("Keyboard & Mouse Guide"));
    app.press("escape");
    assert!(!state.borrow().help_open);
    // Windows-safe Ctrl+C when idle does NOT kill app; Ctrl+Q quits cleanly
    app.press("ctrl+c");
    assert!(!app.is_quitting(), "idle Ctrl+C must not kill app");
    app.press("ctrl+q");
    assert!(app.is_quitting(), "Ctrl+Q must quit cleanly");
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

    let st_base = state.borrow().clone();
    for (w, h) in [(80u16, 24u16), (160, 22), (120, 36), (160, 44), (180, 48)] {
        let app_r = TestApp::with_options(w, h, AppOptions::default().with_theme(st_base.theme.to_opentui_theme()));
        let ui_r = MochiUi::build(&app_r, &st_base.theme);
        let mut st_r = st_base.clone();
        st_r.wizard.active = true;
        for step in mochi::setup_wizard::WizardStep::ALL {
            st_r.wizard.step = step;
            ui_r.sync(&st_r);
            let txt = app_r.render().text();
            assert!(txt.contains("Done right, not just done.") && txt.contains("Providers") && txt.contains("Runtime"), "missing hero/stepper on {step:?} at {w}x{h}:\n{txt}");
            assert!(!txt.contains("config.json"), "raw config path should not clutter wizard at {w}x{h}:\n{txt}");
            for forbidden in ["Alt+", "alt+", "F2", "F3", "F4", "F5", "Ctrl+A", "Ctrl+P", "Ctrl+U", "Ctrl+E", "Ctrl+D", "p #1", "u Logout", "k Key", "Provider & Aut", "Install & Veri"] {
                assert!(!txt.contains(forbidden), "forbidden/truncated text '{forbidden}' leaked into wizard {step:?} at {w}x{h}:\n{txt}");
            }
        }
    }

    // Interactive drill-down on Step 1: Enter on provider -> Configure menu -> Enter on EditKey -> Esc back
    state.borrow_mut().wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    state.borrow_mut().wizard.provider_cursor = 1; // OpenRouter
    _ui.sync(&state.borrow());
    app.press("enter");
    assert_eq!(state.borrow().wizard.provider_view, mochi::setup_wizard::ProviderSubView::Configure);
    if std::env::var("MOCHI_PRINT_WIZARD").is_ok() { eprintln!("=== WIZARD CONFIGURE ===\n{}", app.render().text()); }
    app.press("enter");
    assert!(state.borrow().wizard.is_editing_key());
    if std::env::var("MOCHI_PRINT_WIZARD").is_ok() { eprintln!("=== WIZARD EDITKEY ===\n{}", app.render().text()); }
    app.press("escape");
    assert_eq!(state.borrow().wizard.provider_view, mochi::setup_wizard::ProviderSubView::Configure);
    app.press("escape");
    assert_eq!(state.borrow().wizard.provider_view, mochi::setup_wizard::ProviderSubView::List);

    // Step 2 Profiles -> Configure -> Change models: direct typing filters live, Esc clears, second Esc returns to Configure
    state.borrow_mut().wizard.step = mochi::setup_wizard::WizardStep::Profiles;
    state.borrow_mut().wizard.profile_view = mochi::setup_wizard::ProfileSubView::List;
    _ui.sync(&state.borrow());
    let profiles_txt = app.render().text();
    assert!(profiles_txt.contains("Profiles") && profiles_txt.contains("default") && profiles_txt.contains("+ Create new profile"));

    // Drill into default -> Change models
    app.press("enter");
    assert_eq!(state.borrow().wizard.profile_view, mochi::setup_wizard::ProfileSubView::Configure);
    app.press("enter");
    assert_eq!(state.borrow().wizard.profile_view, mochi::setup_wizard::ProfileSubView::EditModels);
    _ui.sync(&state.borrow());
    _ui.modals.wizard_panel.focus_active(&state.borrow().wizard);
    let models_txt = app.render().text();
    assert!(models_txt.contains("Profiles") && models_txt.contains("default") && models_txt.contains("Models"));
    assert!(!models_txt.contains("Specifier:") && !models_txt.contains("Companion:"), "must not clutter header with redundant role model prefix");

    app.type_text("free");
    assert_eq!(state.borrow().wizard.picker.search, "free");
    app.press("escape");
    assert!(state.borrow().wizard.picker.search.is_empty());
    app.press("escape");
    assert_eq!(state.borrow().wizard.profile_view, mochi::setup_wizard::ProfileSubView::Configure);
    Ok(())
}

#[test]
fn agent_prompts_enforce_asd_ste100_without_constraining_think() {
    let spec = mochi::prompts::specifier_system_prompt("concise", "/w", "/p", "/cs", "/ps", "/ca", "/ext", "/eph", true, false, Some("/t/spec_full.jsonl"));
    let hard = mochi::prompts::hardener_system_prompt("/w", "/p", "/cs", "/ps", "/ext", "/eph", Some("/t/hard_full.jsonl"));
    let exec = mochi::prompts::executor_system_prompt("concise", "demo", "[]", "/cs", "/ps", "/ca", "/ext", "/eph", true, Some("/t/exec_full.jsonl"));
    let web = mochi::prompts::web_research_system_prompt();
    let enh = mochi::prompts::system_enhancer_system_prompt("concise", "/w", "/ext", "/eph", true, Some("/t/enh_full.jsonl"));

    for (name, p) in [("spec", spec), ("hard", hard), ("exec", exec), ("web", web), ("enh", enh)] {
        assert!(p.contains("ASD-STE100"), "{name} missing ASD-STE100 directive");
        assert!(!p.contains("<think>"), "{name} must leave <think> reasoning unconstrained");
        for stale in ["Companion", "Exploiter", "ProjectFactAgent", "submit_appeal", "ToolGuard"] {
            assert!(!p.contains(stale), "{name} leaked deleted symbol '{stale}'");
        }
    }
}

#[test]
#[ignore = "dumps full RGB cell buffers for visual PNG audit when MOCHI_DUMP_SCREENS_DIR is set"]
fn dump_all_tui_screens_for_visual_audit() -> Result<()> {
    let out_dir = std::path::PathBuf::from(std::env::var("MOCHI_DUMP_SCREENS_DIR")?);
    fs::create_dir_all(&out_dir)?;
    let save_cap = |name: &str, cap: &opentui::testing::Capture| -> Result<()> {
        let (w, h) = (cap.width, cap.height);
        let mut rows = Vec::with_capacity(h as usize);
        for y in 0..h {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                if let Some(c) = cap.cell(x, y) {
                    row.push(serde_json::json!({
                        "ch": c.symbol, "fg": [c.fg.r, c.fg.g, c.fg.b], "bg": [c.bg.r, c.bg.g, c.bg.b], "b": c.attributes.contains(opentui::style::Attributes::BOLD)
                    }));
                }
            }
            rows.push(row);
        }
        fs::write(out_dir.join(format!("{name}.json")), serde_json::to_string(&serde_json::json!({"w": w, "h": h, "rows": rows}))?)?;
        Ok(())
    };

    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let mut settings = UserSettings { provider: "opencode".into(), ..UserSettings::default() };
    settings.set_api_key_for("opencode", "oc_sk_8e13e176e1ec_aU_j".into());
    settings.set_api_key_for("openrouter", "sk-or-v1-test123456df18".into());
    let cfg_path = dir.path().join("config.json");
    settings.save_to(&cfg_path)?;

    let mut st = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, dir.path().join("data"));
    st.push_chat_line("User: Make a super clean habit tracker like Linear".into(), None);
    st.push_chat_line("Specifier: Builders are already scaffolding the project. Let's align on your daily view.".into(), None);
    st.apply_update(UiUpdate::QuestionReady(ClarifyingQuestion {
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
    ledger.upsert(Requirement {
        id: "offline-sqlite".into(), summary: "Instant offline local SQLite persistence".into(),
        rationale: "Zero latency".into(), context: "Storage".into(),
        stake: 8, status: RequirementStatus::Pending, probe_name: Some("storage_probe".into()),
    });
    st.ledger = ledger;
    st.executor_feed.push("✓ layout_probe compiled & passed (2/2 requests cached)".into());
    st.executor_feed.push("Hardener: storage_probe reviewing edge cases".into());
    st.loss_history = vec![1.8, 1.4, 1.1, 0.82, 0.61, 0.44, 0.39];

    let app = TestApp::with_options(132, 38, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui = MochiUi::build(&app, &st.theme);

    // 1. Setup Wizard screens (with OAuth env flag on so we see all 4 auth methods!)
    unsafe { std::env::set_var(mochi::auth::OPENCODE_OAUTH_ENV, "1"); }
    st.wizard.active = true;
    for (fname, step) in [
        ("01_wizard_providers", mochi::setup_wizard::WizardStep::ProviderKey),
        ("04_wizard_profiles", mochi::setup_wizard::WizardStep::Profiles),
        ("05_wizard_clone", mochi::setup_wizard::WizardStep::CloneTune),
        ("06_wizard_runtime", mochi::setup_wizard::WizardStep::Install),
        ("07_wizard_summary", mochi::setup_wizard::WizardStep::Summary),
    ] {
        st.wizard.step = step;
        st.wizard.provider_view = mochi::setup_wizard::ProviderSubView::List;
        ui.sync(&st);
        save_cap(fname, &app.render())?;
    }
    st.wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    st.wizard.open_provider_config("opencode");
    ui.sync(&st);
    save_cap("02_wizard_configure", &app.render())?;
    st.wizard.provider_view = mochi::setup_wizard::ProviderSubView::EditKey;
    ui.sync(&st);
    save_cap("03_wizard_editkey", &app.render())?;

    // 2. Main TUI views + Command Palette + Error Toast
    st.wizard.active = false;
    for (fname, view) in [
        ("08_tui_chat", ActiveView::Chat),
        ("09_tui_probes", ActiveView::Probes),
        ("10_tui_clone", ActiveView::Clone),
        ("11_tui_settings", ActiveView::Settings),
    ] {
        st.view = view;
        st.settings_section = 0;
        ui.sync(&st);
        save_cap(fname, &app.render())?;
    }
    st.view = ActiveView::Chat;
    st.palette_open = true;
    ui.sync(&st);
    save_cap("12_tui_palette", &app.render())?;
    st.palette_open = false;
    st.help_open = true;
    ui.sync(&st);
    save_cap("23_tui_help", &app.render())?;
    st.help_open = false;
    st.sessions.open = true;
    st.sessions.items = vec![
        mochi::tui_sessions::SessionItem { project_id: "p1".into(), project_name: "mochi".into(), workspace_short: "~/Dev/mochi".into(), conv_id: "c1".into(), title: "TUI Polish".into(), updated_at_ms: 0, is_active: true },
        mochi::tui_sessions::SessionItem { project_id: "p2".into(), project_name: "habit-tracker".into(), workspace_short: "~/Dev/habit".into(), conv_id: "c2".into(), title: "Daily Grid".into(), updated_at_ms: 0, is_active: false },
    ];
    ui.sync(&st);
    save_cap("24_tui_sessions", &app.render())?;
    st.sessions.open = false;
    st.pending_escalation = Some(JudgeEscalation {
        probe_name: "layout_probe".into(), request_id: "hero".into(),
        question: "Does the hero card feel airy enough?".into(), rubric: "Linear minimalism".into(),
        cache_key: Some("k1".into()), media_paths: vec![],
    });
    ui.sync(&st);
    save_cap("25_tui_escalation", &app.render())?;
    st.pending_escalation = None;
    st.pending_permission = Some(mochi::tui_modals::PendingPermissionView {
        paths: vec![std::path::PathBuf::from("/etc/hosts")], command: "cat /etc/hosts".into(), reason: "Read file outside project workspace".into(),
    });
    ui.sync(&st);
    save_cap("26_tui_permission", &app.render())?;
    st.pending_permission = None;
    st.apply_update(UiUpdate::WorkerError(r#"OpenRouter failed (HTTP 429: {"error":{"message":"Rate limited"}})"#.into()));
    ui.sync(&st);
    save_cap("13_tui_toast", &app.render())?;

    // 3. Responsive Split-Pane 160x22 + Compact 80x24 + Fullscreen 160x44 verification captures
    let app_split = TestApp::with_options(160, 22, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui_split = MochiUi::build(&app_split, &st.theme);
    st.active_error = None;
    st.wizard.active = true;
    st.wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    st.wizard.provider_view = mochi::setup_wizard::ProviderSubView::List;
    st.wizard.provider_cursor = 1;
    ui_split.sync(&st);
    save_cap("20_split160x22_wizard", &app_split.render())?;

    let app_full = TestApp::with_options(160, 44, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui_full = MochiUi::build(&app_full, &st.theme);
    ui_full.sync(&st);
    save_cap("21_full160x44_wizard", &app_full.render())?;
    st.wizard.open_provider_config("openrouter");
    st.wizard.action_cursor = 0;
    for item in st.drain_toasts() { ui_full.toasts.show(item); }
    ui_full.sync(&st);
    save_cap("22_full160x44_configure", &app_full.render())?;
    ui_full.toasts.dismiss();
    st.wizard.provider_view = mochi::setup_wizard::ProviderSubView::List;

    st.wizard.step = mochi::setup_wizard::WizardStep::Extensions;
    ui_full.sync(&st);
    save_cap("27_full160x44_wizard_extensions", &app_full.render())?;
    ui_split.sync(&st);
    save_cap("28_split160x22_wizard_extensions", &app_split.render())?;
    st.wizard.active = false;
    st.view = ActiveView::Settings;
    st.settings_section = mochi::tui_views_extra::SEC_EXTENSIONS;
    st.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    st.ext_subview = 0;
    ui_full.sync(&st);
    save_cap("29_full160x44_settings_ext_installed", &app_full.render())?;
    st.ext_subview = 1;
    ui_full.sync(&st);
    save_cap("30_full160x44_settings_ext_sources", &app_full.render())?;
    st.ext_subview = 0;
    st.wizard.active = true;

    let app_sm = TestApp::with_options(80, 24, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui_sm = MochiUi::build(&app_sm, &st.theme);
    st.active_error = None;
    st.wizard.active = true;
    st.wizard.step = mochi::setup_wizard::WizardStep::Extensions;
    ui_sm.sync(&st);
    save_cap("31_compact80x24_wizard_extensions", &app_sm.render())?;
    st.wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    st.wizard.provider_view = mochi::setup_wizard::ProviderSubView::List;
    ui_sm.sync(&st);
    save_cap("14_compact80x24_wizard_providers", &app_sm.render())?;
    st.wizard.step = mochi::setup_wizard::WizardStep::Profiles;
    st.wizard.profile_view = mochi::setup_wizard::ProfileSubView::EditModels;
    ui_sm.sync(&st);
    save_cap("15_compact80x24_wizard_models", &app_sm.render())?;
    st.wizard.active = false;
    st.pending_question = None;
    st.view = ActiveView::Chat;
    ui_sm.sync(&st);
    save_cap("16_compact80x24_chat", &app_sm.render())?;
    st.view = ActiveView::Clone;
    ui_sm.sync(&st);
    save_cap("17_compact80x24_clone", &app_sm.render())?;

    let app_wide = TestApp::with_options(180, 48, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui_wide = MochiUi::build(&app_wide, &st.theme);
    st.wizard.active = true;
    st.wizard.step = mochi::setup_wizard::WizardStep::ProviderKey;
    ui_wide.sync(&st);
    save_cap("18_wide180x48_wizard", &app_wide.render())?;
    st.wizard.active = false;
    st.view = ActiveView::Clone;
    ui_wide.sync(&st);
    save_cap("19_wide180x48_clone", &app_wide.render())?;

    // Fresh OpenCode-style Home Screen captures (fullscreen 160x44, tmux split 160x22, compact 80x24)
    let mut fresh = AppState::from_config_with_data_dir(&cfg, &settings, dir.path().join("config.json"), dir.path().join("data"));
    fresh.wizard.active = false;
    fresh.view = ActiveView::Chat;
    fresh.chat_focus = mochi::tui_state::ChatFocus::Composer;
    for (name, w, h) in [
        ("20_home_empty_160x44", 160u16, 44u16),
        ("21_home_empty_160x22", 160, 22),
        ("22_home_empty_80x24", 80, 24),
    ] {
        let a = TestApp::with_options(w, h, AppOptions::default().with_theme(fresh.theme.to_opentui_theme()));
        let u = MochiUi::build(&a, &fresh.theme);
        u.sync(&fresh);
        save_cap(name, &a.render())?;
    }

    // Clone scaling captures at 160x44: populated Braille chart vs honest empty state
    let a160 = TestApp::with_options(160, 44, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let u160 = MochiUi::build(&a160, &st.theme);
    st.view = ActiveView::Clone;
    u160.sync(&st);
    save_cap("23_clone_scaling_160x44", &a160.render())?;
    fresh.view = ActiveView::Clone;
    fresh.loss_history.clear();
    u160.sync(&fresh);
    save_cap("24_clone_empty_160x44", &a160.render())?;

    // New Rewrite Visual Audit Captures (132x38): Codex Question + Activity, Minimized + Slash Popover, Inline Perm, Cross-View Perm, Inline Esc
    let a132 = TestApp::with_options(132, 38, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let u132 = MochiUi::build(&a132, &st.theme);
    let mut live = st.clone();
    live.wizard.active = false;
    live.view = ActiveView::Chat;
    live.push_chat_line("Milestone: ✓ 2 probe(s) compiled (layout_probe, storage_probe)".into(), None);
    live.apply_update(UiUpdate::PipelinePhase(mochi::tui_state::PipelinePhase::ExecutingWorktrees {
        total: 2, completed: 1, active_detail: "Turn 4 · bash `cargo test`".into(),
    }));
    live.apply_update(UiUpdate::QuestionReady(ClarifyingQuestion {
        question: "Which daily layout feels clearest to you?".into(),
        options: vec!["Single-screen daily grid".into(), "Split list + weekly analytics".into()],
        multi_select: false,
        note_prompt: "Why does that layout feel better for you?".into(),
        clone_prediction: Some("Single-screen daily grid".into()),
    }));
    u132.sync(&live);
    save_cap("25_chat_codex_question_132x38", &a132.render())?;

    live.minimize_question();
    live.input = "/se".into();
    live.slash_dismissed = false;
    u132.sync(&live);
    save_cap("26_chat_minimized_slash_132x38", &a132.render())?;

    live.input.clear();
    live.apply_update(UiUpdate::PermissionNeeded(mochi::tui_modals::PendingPermissionView {
        paths: vec!["/Users/53gf4u1t/Development/shared".into()],
        command: "cargo test --manifest-path ../shared/Cargo.toml".into(),
        reason: "Command references path outside project workspace".into(),
    }));
    u132.sync(&live);
    save_cap("27_chat_inline_perm_132x38", &a132.render())?;

    live.view = ActiveView::Probes;
    live.apply_update(UiUpdate::ProbeStageUpdated { probe_name: "storage_probe".into(), stage: "HARDENING".into() });
    u132.sync(&live);
    save_cap("28_probes_inline_perm_132x38", &a132.render())?;

    live.pending_permission = None;
    live.view = ActiveView::Chat;
    live.apply_update(UiUpdate::EscalationNeeded(JudgeEscalation {
        probe_name: "layout_probe".into(), request_id: "hero".into(),
        question: "Does the hero card feel airy and aligned with Linear minimalism?".into(),
        rubric: "Linear minimalism".into(), cache_key: Some("k1".into()), media_paths: vec!["hero.png".into()],
    }));
    u132.sync(&live);
    save_cap("29_chat_inline_esc_132x38", &a132.render())?;

    // All 8 redesigned inline Settings sections (132x38) + Catppuccin Latte live preview + narrow Help + empty Probes
    live.pending_escalation = None;
    live.view = ActiveView::Settings;
    live.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    live.wizard.provider_view = mochi::setup_wizard::ProviderSubView::List;
    live.wizard.profile_view = mochi::setup_wizard::ProfileSubView::List;
    live.wizard.search_view = mochi::setup_wizard::ProviderSubView::List;
    // Seed sample skills in temp data dir so Extensions screenshot exercises the full colorful pill layout
    for (name, desc) in [
        ("brainstorm", "Refine rough ideas into clear designs through collaborative questioning."),
        ("context-engineering", "Optimize prompts, context budgets, and KV-cache prefix stability."),
        ("test-driven-development", "Write failing tests first, then implement minimal code to pass."),
        ("worktrees", "Parallel git worktree workflows for isolated multi-branch development."),
    ] {
        let sk_dir = live.data_dir.join("extensions").join("skills").join(name);
        let _ = std::fs::create_dir_all(&sk_dir);
        let _ = std::fs::write(
            sk_dir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {desc}\n---\nBody"),
        );
    }
    live.ext_rev = live.ext_rev.wrapping_add(1);
    for (fname, sec) in [
        ("29_settings_general_132x38", mochi::tui_views_extra::SEC_GENERAL),
        ("30_settings_providers_132x38", mochi::tui_views_extra::SEC_PROVIDERS),
        ("31_settings_profiles_132x38", mochi::tui_views_extra::SEC_PROFILES),
        ("33_settings_search_132x38", mochi::tui_views_extra::SEC_SEARCH),
        ("34_settings_clone_132x38", mochi::tui_views_extra::SEC_CLONE),
        ("35_settings_appearance_mocha_132x38", mochi::tui_views_extra::SEC_APPEARANCE),
        ("37_settings_persona_132x38", mochi::tui_views_extra::SEC_PERSONA),
        ("38_settings_extensions_132x38", mochi::tui_views_extra::SEC_EXTENSIONS),
        ("39_settings_runtime_132x38", mochi::tui_views_extra::SEC_RUNTIME),
    ] {
        live.settings_section = sec;
        u132.sync(&live);
        save_cap(fname, &a132.render())?;
    }
    live.settings_section = mochi::tui_views_extra::SEC_PROFILES;
    live.wizard.profile_view = mochi::setup_wizard::ProfileSubView::EditModels;
    live.wizard.reset_picker_to_active_profile();
    u132.sync(&live);
    save_cap("32_settings_profiles_models_132x38", &a132.render())?;
    live.wizard.profile_view = mochi::setup_wizard::ProfileSubView::List;

    live.settings_section = mochi::tui_views_extra::SEC_APPEARANCE;
    live.apply_theme_preset(3); // Catppuccin Latte live preview
    u132.sync(&live);
    save_cap("36_settings_appearance_latte_132x38", &a132.render())?;
    live.apply_theme_preset(0); // Restore Mocha

    fresh.view = ActiveView::Probes;
    fresh.ledger = LivingLedger::new();
    fresh.executor_feed = vec!["Idle — Specifier & parallel worktrees run automatically as you steer.".into()];
    fresh.feed_seq = fresh.feed_seq.wrapping_add(1);
    u132.sync(&fresh);
    save_cap("41_probes_empty_132x38", &a132.render())?;

    let mut sm_help = fresh.clone();
    sm_help.view = ActiveView::Chat;
    sm_help.help_open = true;
    ui_sm.sync(&sm_help);
    save_cap("40_help_narrow_80x24", &app_sm.render())?;

    // Missing sub-screens audit: Streaming card, ProviderErrorCard, Profile Switcher modal,
    // Quick Model Picker modal, Settings -> Providers Configure, Settings -> Profiles Configure
    let mut sub = live.clone();
    sub.view = ActiveView::Chat;
    sub.pending_question = None;
    sub.pending_escalation = None;
    sub.pending_permission = None;
    sub.streaming_reply = "I've analyzed the layout and found 3 spacing improvements:\n\n- Tighten the header chrome\n- Group related settings cleanly\n- Add Catppuccin pastel pills".into();
    u132.sync(&sub);
    save_cap("42_chat_streaming_132x38", &a132.render())?;
    sub.streaming_reply.clear();

    sub.pending_provider_error = Some(mochi::tui_state::PendingProviderError {
        role: mochi::config::ModelRole::Executor,
        provider: "opencode".into(),
        model: "opencode/muse-ember-1.1-free".into(),
        error: "HTTP 429: Free usage limit reached for OpenCode. Switch to another profile or change Executor model.".into(),
        retry_action: Some(mochi::tui_state::RetryableAction::SendUserMessage("Continue build".into())),
    });
    u132.sync(&sub);
    save_cap("43_chat_provider_error_132x38", &a132.render())?;
    sub.pending_provider_error = None;

    sub.open_profile_modal(None);
    u132.sync(&sub);
    save_cap("44_modal_profile_switcher_132x38", &a132.render())?;
    sub.profile_modal_open = false;

    sub.open_quick_picker(Some(mochi::config::ModelRole::Executor), None);
    u132.sync(&sub);
    save_cap("45_modal_quick_picker_132x38", &a132.render())?;
    sub.quick_picker_open = false;

    sub.view = ActiveView::Settings;
    sub.settings_focus = mochi::tui_state::SettingsFocus::Detail;
    sub.settings_section = mochi::tui_views_extra::SEC_PROVIDERS;
    sub.wizard.open_provider_config("opencode");
    u132.sync(&sub);
    save_cap("46_settings_provider_configure_132x38", &a132.render())?;

    sub.settings_section = mochi::tui_views_extra::SEC_PROFILES;
    sub.wizard.open_profile_config("default");
    u132.sync(&sub);
    save_cap("47_settings_profile_configure_132x38", &a132.render())?;

    sub.view = ActiveView::Chat;
    sub.palette_open = true;
    sub.palette_query.clear();
    sub.palette_cursor = 0;
    u132.sync(&sub);
    save_cap("49_modal_palette_132x38", &a132.render())?;
    sub.palette_open = false;

    // Question card with "Other" selected so we visually verify zero L-shaped merged blob
    let mut q_other = live.clone();
    q_other.view = ActiveView::Chat;
    q_other.question_minimized = false;
    q_other.option_cursor = 2;
    q_other.chat_focus = mochi::tui_state::ChatFocus::QuestionOptions;
    u132.sync(&q_other);
    save_cap("48_chat_question_other_132x38", &a132.render())?;

    // 3-Pane Chat Workspace Captures: Wide 160x42 (Left Tree + Chat + Right Progress), Zoomed Specifier, Medium 120x36
    let ws_tmp = tempdir()?;
    let store_w = mochi::session::SessionStore::new(ws_tmp.path().join("data"));
    let p_a = store_w.ensure_project(&ws_tmp.path().join("mochi"))?;
    let p_b = store_w.ensure_project(&ws_tmp.path().join("habit-tracker"))?;
    let c_a1 = store_w.create_conversation(&p_a.id, Some("TUI Polish"))?;
    let _c_a2 = store_w.create_conversation(&p_a.id, Some("Auth Refactor"))?;
    let _c_b1 = store_w.create_conversation(&p_b.id, Some("Daily Grid"))?;
    let sub_a1 = store_w.conversation_dir(&p_a.id, &c_a1.id).join("subconversations");
    fs::create_dir_all(sub_a1.join("executors"))?;
    fs::write(
        sub_a1.join("executors/core.jsonl"),
        format!(
            "{}\n{}\n{}\n{}\n",
            serde_json::to_string(&ResponseItem::user("Add responsive 3-pane Chat workspace and live Probes progress rail."))?,
            serde_json::to_string(&ResponseItem::function_call("c1", "bash", r#"{"command":"grep -rn ChatFocus src/"}"#))?,
            serde_json::to_string(&ResponseItem::function_call_output("c1", "BASH exit=0 (42ms)\nOUT: src/tui_state.rs:48"))?,
            serde_json::to_string(&ResponseItem::assistant("Mapped 4 Probes from workspace layout. Authoring v1 specifications now."))?,
        ),
    )?;
    fs::write(sub_a1.join("executors/default.jsonl"), "")?;
    fs::create_dir_all(sub_a1.join("hardeners"))?;
    fs::write(sub_a1.join("hardeners/theme_tokens.jsonl"), "")?;

    let mut w_st = st.clone();
    w_st.wizard.active = false;
    w_st.view = ActiveView::Chat;
    w_st.pending_question = None;
    w_st.pending_escalation = None;
    w_st.pending_permission = None;
    w_st.data_dir = store_w.data_dir.clone();
    w_st.project_id = Some(p_a.id.clone());
    w_st.conv_id = Some(c_a1.id.clone());
    w_st.project_label = "mochi".into();
    w_st.conv_label = "TUI Polish".into();
    w_st.left_rail_open = true;
    w_st.right_rail_open = true;
    w_st.refresh_workspace_tree();
    w_st.ledger.requirements = vec![
        mochi::ledger::Requirement { id: "theme_tokens".into(), summary: "Catppuccin token sync".into(), rationale: "Consistent palette".into(), context: "TUI".into(), stake: 7, status: mochi::ledger::RequirementStatus::Pass, probe_name: Some("theme_tokens".into()) },
        mochi::ledger::Requirement { id: "rail_collapse".into(), summary: "Responsive breakpoints".into(), rationale: "Never cramped".into(), context: "TUI".into(), stake: 8, status: mochi::ledger::RequirementStatus::Pass, probe_name: Some("rail_collapse".into()) },
        mochi::ledger::Requirement { id: "tree_zoom".into(), summary: "Thread zoom & steer".into(), rationale: "Direct agent control".into(), context: "TUI".into(), stake: 9, status: mochi::ledger::RequirementStatus::Pending, probe_name: Some("tree_zoom".into()) },
        mochi::ledger::Requirement { id: "direct_steer".into(), summary: "Hardener adversarial review".into(), rationale: "Adversarial safety".into(), context: "TUI".into(), stake: 8, status: mochi::ledger::RequirementStatus::Pending, probe_name: Some("direct_steer".into()) },
    ];
    w_st.probe_stages.insert("direct_steer".into(), "HARDENING".into());
    w_st.pipeline_phase = mochi::tui_state::PipelinePhase::ExecutingWorktrees {
        total: 4,
        completed: 2,
        active_detail: "Turn 4 · tree_zoom".into(),
    };
    w_st.last_term_w = 160;
    let a160w = TestApp::with_options(160, 42, AppOptions::default().with_theme(w_st.theme.to_opentui_theme()));
    let u160w = MochiUi::build(&a160w, &w_st.theme);
    u160w.sync(&w_st);
    save_cap("50_chat_wide_3pane_160x42", &a160w.render())?;

    w_st.zoom_thread(mochi::tui_workspace_tree::ThreadTarget::Executor { probe_name: "core".into() });
    w_st.zoomed_entries.push(mochi::tui_workspace_tree::ThreadDisplayEntry::User {
        text: "Make sure narrow terminals (<104 cols) auto-hide both rails cleanly.".into(),
        timestamp: Some("13:20Z".into()),
    });
    w_st.zoomed_epoch = w_st.zoomed_epoch.wrapping_add(1);
    u160w.sync(&w_st);
    save_cap("51_chat_zoomed_specifier_160x42", &a160w.render())?;

    w_st.exit_thread_zoom();
    w_st.last_term_w = 120;
    let a120 = TestApp::with_options(120, 36, AppOptions::default().with_theme(w_st.theme.to_opentui_theme()));
    let u120 = MochiUi::build(&a120, &w_st.theme);
    u120.sync(&w_st);
    save_cap("52_chat_medium_2pane_120x36", &a120.render())?;
    Ok(())
}

#[tokio::test]
async fn specifier_readonly_workspace_inspection_and_clarifying_question() -> Result<()> {
    let dir = tempdir()?;
    fs::write(dir.path().join("db.rs"), "// Uses local SQLite in WAL mode for instant offline persistence\n")?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let llm = Arc::new(MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("p1", "plan", r#"{"plan":"Inspect db.rs and clarify storage preference with user."}"#),
            ResponseItem::function_call("r1", "bash", r#"{"command":"grep -rn -i sqlite .","timeout_sec":10}"#),
        ]),
        MockReply::from(ResponseItem::function_call(
            "q0",
            "ask_question",
            r#"{"question":"Your habits are saved locally on your device so it opens instantly offline. Would you also want optional cloud backup later?","options":["Local-only is great","Keep cloud backup easy later"],"multi_select":false,"note_prompt":"Why does that storage setup feel right?"}"#,
        )),
        MockReply::from("Got it — keeping your habits local-only on your device."),
    ]));
    let mut spec = Specifier::new(cfg, UserSettings::default(), Arc::clone(&llm) as Arc<dyn LlmClient>)?;
    let out1 = spec.run_user_message("Wait, what database are you using?", &[]).await?;
    let q = out1.question.expect("clarifying question");
    assert!(q.question.contains("saved locally on your device"));
    assert!(!q.question.contains("WAL"), "jargon must be stripped before reaching user");

    let summary = spec
        .ingest_user_answer(
            &q,
            &UserAnswer {
                selected: vec!["Local-only is great".into()],
                custom: None,
                note: Some("Instant offline access matters most".into()),
            },
            None,
            None,
            "demo",
            "conv-1",
        )
        .await?;
    assert_eq!(summary.response, "Local-only is great");
    let out2 = spec.continue_after_answer(None).await?;
    assert!(out2.assistant_text.contains("local-only"));
    assert_eq!(llm.recorded_calls().len(), 3);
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

    let sess_cmd = state.handle_key(KeyCode::Char('s'), Modifiers::CTRL);
    assert!(matches!(sess_cmd, Some(UiCommand::RefreshSessions)), "Ctrl+S must offload session/archive scanning via RefreshSessions");
    assert!(state.sessions.open);
    let items = mochi::tui_sessions::load_all_sessions(&data_dir, state.project_id.as_deref(), state.conv_id.as_deref());
    state.apply_update(UiUpdate::SessionsLoaded(items));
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
    let low = rendered.to_ascii_lowercase();
    assert!(!low.contains("archived"), "must not show archived label in switcher UI");
    assert!(low.contains("enter") && low.contains("open") && low.contains("filter"));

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

#[test]
fn unanswered_question_restores_as_card_strips_system_note_and_legacy_shortcuts_work() -> Result<()> {
    use mochi::envelope::{Sender, format_message};
    use mochi::llm::ResponseItem;
    use mochi::tui_state::{ActiveView, ChatFocus};

    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    let mut settings = UserSettings::default();
    settings.set_api_key_for("openrouter", "sk-or-test".into());
    std::fs::create_dir_all(&cfg.conversation_dir)?;

    // Write a realistic specifier.jsonl transcript with:
    // - an internal `plan` call + output (must stay hidden)
    // - a `[From: System]` notice (must stay hidden)
    // - a Specifier reply
    // - an answered `ask_question` followed by an UNANSWERED `ask_question` (no FunctionCallOutput)
    let items = vec![
        ResponseItem::user(format_message(Sender::User, Some("12:00Z"), "Build a habit tracker", None)),
        ResponseItem::function_call("plan1", "plan", r#"{"plan":"Clarify layout then author probes."}"#),
        ResponseItem::function_call_output("plan1", "[c1] ok"),
        ResponseItem::user(format_message(Sender::System, None, "Internal runtime notice", None)),
        ResponseItem::assistant("Got it — let's align on your layout first."),
        ResponseItem::function_call("ask_0", "ask_question", r#"{"question":"Draft style?","options":["Minimal","Dense"],"multi_select":false,"note_prompt":"Why?"}"#),
        ResponseItem::function_call_output("ask_0", format_message(Sender::User, Some("answer"), "Minimal", None)),
        ResponseItem::function_call("ask_1", "ask_question", r#"{"question":"Which daily layout feels clearest?","options":["Single-screen daily grid","Split list + analytics"],"multi_select":false,"note_prompt":"What makes that better?"}"#),
    ];
    let mut raw = String::new();
    for it in &items {
        raw.push_str(&serde_json::to_string(it)?);
        raw.push('\n');
    }
    std::fs::write(cfg.specifier_transcript_path(), raw)?;

    let mut st = AppState::from_config_with_data_dir(&cfg, &settings, tmp.path().join("cfg.json"), tmp.path().join("data"));
    st.wizard.active = false;
    assert!(
        !st.chat_history.iter().any(|e| {
            e.line.contains("[From: System]")
                || e.line.contains("Internal runtime notice")
                || e.line.contains("Clarify layout then author probes")
                || e.line.contains("Which daily layout feels clearest?")
        }),
        "system notes, internal plan tool calls, and pending unanswered questions must NOT leak into plain chat history: {:?}",
        st.chat_history
    );
    assert!(st.chat_history.iter().any(|e| e.line == "User: Build a habit tracker"));
    assert!(st.chat_history.iter().any(|e| e.line == "Specifier: Got it — let's align on your layout first."));
    assert!(st.chat_history.iter().any(|e| e.line == "User: Minimal"));
    let restored_q = st.pending_question.as_ref().expect("unanswered question must restore as interactive QuestionCard");
    assert_eq!(restored_q.question, "Which daily layout feels clearest?");
    assert_eq!(restored_q.options, vec!["Single-screen daily grid", "Split list + analytics"]);
    assert_eq!(st.chat_focus, ChatFocus::QuestionOptions);

    // Ctrl+_ (ASCII 0x1F sent by tmux/legacy terminals for Ctrl+/) toggles Help
    assert!(!st.help_open);
    st.handle_key(KeyCode::Char('_'), Modifiers::CTRL);
    assert!(st.help_open, "Ctrl+_ (legacy Ctrl+/) must open Help");
    st.handle_key(KeyCode::Char('_'), Modifiers::CTRL);
    assert!(!st.help_open, "Ctrl+_ again must close Help");

    // Ctrl+T universal collision-free view cycling (works in tmux, macOS, Linux & Windows!)
    st.handle_key(KeyCode::Char('t'), Modifiers::CTRL);
    assert_eq!(st.view, ActiveView::Probes);
    st.handle_key(KeyCode::Char('t'), Modifiers::CTRL);
    assert_eq!(st.view, ActiveView::Clone);
    st.handle_key(KeyCode::Char('t'), Modifiers::CTRL);
    assert_eq!(st.view, ActiveView::Settings);
    st.handle_key(KeyCode::Char('t'), Modifiers::CTRL);
    assert_eq!(st.view, ActiveView::Chat);

    // Alt+1..4 works alongside Ctrl+1..4 (legacy terminals & tmux without extended-keys)
    st.handle_key(KeyCode::Char('2'), Modifiers::ALT);
    assert_eq!(st.view, ActiveView::Probes);
    st.handle_key(KeyCode::Char('4'), Modifiers::ALT);
    assert_eq!(st.view, ActiveView::Settings);
    st.handle_key(KeyCode::Char('1'), Modifiers::CTRL);
    assert_eq!(st.view, ActiveView::Chat);

    // Verify Extensions view renders with real skills without panic and shows colorful pills
    let skills_dir = tmp.path().join("data/extensions/skills/00-demo-skill");
    std::fs::create_dir_all(&skills_dir)?;
    std::fs::write(
        skills_dir.join("SKILL.md"),
        "---\nname: 00-demo-skill\ndescription: Playful Catppuccin extension check.\n---\nBody",
    )?;
    let sw_cmd = st.switch_view(ActiveView::Settings);
    assert!(matches!(sw_cmd, Some(UiCommand::RefreshExtData { .. })), "switching to Settings must trigger off-thread ext refresh");
    st.settings_section = mochi::tui_views_extra::SEC_EXTENSIONS;
    st.ext_rev = st.ext_rev.wrapping_add(1);
    let (rows, commits) = mochi::tui_views_extra::load_ext_snapshot(&st.workspace_dir, &st.config_path, &st.data_dir);
    st.apply_update(UiUpdate::ExtDataLoaded { rev: st.ext_rev, rows, git_commits: commits });
    let app = TestApp::with_options(132, 38, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui = MochiUi::build(app.app(), &st.theme);
    ui.sync(&st);
    let rendered = app.render().text();
    assert!(rendered.contains("Extensions") && rendered.contains("00-demo-skill") && rendered.contains("SKILL"));
    assert!(rendered.contains("Playful Catppuccin extension check."));
    Ok(())
}

#[test]
fn chat_workspace_3pane_tree_zoom_direct_steer_and_responsive_rails() -> Result<()> {
    use mochi::llm::ResponseItem;
    use mochi::tui_state::{ActiveView, ChatFocus, UiCommand};
    use mochi::tui_workspace_tree::ThreadTarget;

    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");
    let store = mochi::session::SessionStore::new(data_dir.clone());
    let p1 = store.ensure_project(&tmp.path().join("mochi"))?;
    let p2 = store.ensure_project(&tmp.path().join("other-app"))?;
    let c1 = store.create_conversation(&p1.id, Some("Workspace Build"))?;
    let _c2 = store.create_conversation(&p2.id, Some("Side Project"))?;

    let sub = store.conversation_dir(&p1.id, &c1.id).join("subconversations");
    fs::create_dir_all(sub.join("executors"))?;
    fs::create_dir_all(sub.join("hardeners"))?;
    fs::write(
        sub.join("executors/core.jsonl"),
        format!(
            "{}\n{}\n{}\n",
            serde_json::to_string(&ResponseItem::user("Build a tree"))?,
            serde_json::to_string(&ResponseItem::function_call("tc1", "bash", r#"{"command":"ls src"}"#))?,
            serde_json::to_string(&ResponseItem::function_call_output("tc1", "BASH exit=0 (10ms)\nOUT: ok"))?,
        ),
    )?;
    fs::write(sub.join("executors/default.jsonl"), "")?;
    fs::write(sub.join("hardeners/core.jsonl"), "")?;

    let mut cfg = MochiConfig::for_workspace(tmp.path().join("mochi"));
    cfg.project_id = Some(p1.id.clone());
    cfg.project_name = p1.name.clone();
    cfg.conversation_id = Some(c1.id.clone());
    cfg.conversation_title = c1.title.clone();
    cfg.conversation_dir = store.conversation_dir(&p1.id, &c1.id);
    let mut settings = UserSettings::default();
    settings.set_api_key_for("openrouter", "sk-or-test".into());
    let cfg_path = tmp.path().join("config.json");
    settings.save_to(&cfg_path)?;

    let mut st = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path.clone(), data_dir);
    st.wizard.active = false;

    // 1. Empty Home Screen hides Right Progress rail, keeps Left Tree on wide screens
    assert!(st.is_home_screen());
    assert!(st.should_show_left_rail(160));
    assert!(!st.should_show_right_rail(160), "empty home screen must keep right rail hidden");

    // 2. Once chat + Probes exist: wide=3-pane, medium=2-pane (right only), compact=1-pane
    st.push_chat_line("User: Build the layout".into(), None);
    st.ledger.requirements.push(mochi::ledger::Requirement {
        id: "core".into(),
        summary: "Core layout check".into(),
        rationale: "Visual quality".into(),
        context: "Chat".into(),
        stake: 8,
        status: mochi::ledger::RequirementStatus::Pass,
        probe_name: Some("core".into()),
    });
    assert!(st.should_show_left_rail(160) && st.should_show_right_rail(160));
    assert!(!st.should_show_left_rail(120) && st.should_show_right_rail(120));
    assert!(!st.should_show_left_rail(80) && !st.should_show_right_rail(80));

    // 3. Rails stay visible cleanly at wide/medium breakpoints (no tmux-colliding Ctrl+B/Ctrl+L collapse shortcuts)
    st.last_term_w = 160;
    assert!(st.left_rail_open && st.right_rail_open);

    // 4. Tab cycles focus cleanly: Composer -> WorkspaceTree -> ProgressRail -> Composer
    assert_eq!(st.chat_focus, ChatFocus::Composer);
    st.handle_key(KeyCode::Tab, Modifiers::NONE);
    assert_eq!(st.chat_focus, ChatFocus::WorkspaceTree);
    st.handle_key(KeyCode::Tab, Modifiers::NONE);
    assert_eq!(st.chat_focus, ChatFocus::ProgressRail);
    // Enter in ProgressRail jumps straight to Probes view with that Probe selected
    st.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert_eq!(st.view, ActiveView::Probes);
    assert_eq!(st.probe_cursor, 0);
    st.switch_view(ActiveView::Chat);

    // 5. Zoom into Executor thread renders stream-capped tool chip + accepts direct steering + Esc exits
    st.zoom_thread(ThreadTarget::Executor { probe_name: "core".into() });
    assert!(st.is_zoomed_thread());
    assert!(st.zoomed_entries.iter().any(|e| matches!(e, mochi::tui_workspace_tree::ThreadDisplayEntry::ToolChip { tool, ok: true, .. } if tool == "bash")));
    st.input = "Focus on responsive breakpoints".into();
    let cmd = st.submit_chat_input().expect("direct steer command");
    assert!(matches!(cmd, UiCommand::SendThreadMessage { target: ThreadTarget::Executor { probe_name }, text, .. } if probe_name == "core" && text == "Focus on responsive breakpoints"));

    // 6. Adversarial: read-only Hardener thread refuses direct steering (fail closed!)
    st.zoom_thread(ThreadTarget::Hardener { probe_name: "core".into() });
    st.input = "try steering read-only hardener".into();
    assert!(st.submit_chat_input().is_none(), "Hardener thread must fail closed as read-only");
    assert!(st.drain_toasts().iter().any(|t| t.message.contains("Read-only")));

    // Esc returns cleanly to Specifier
    st.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert!(!st.is_zoomed_thread());
    assert_eq!(st.active_thread, ThreadTarget::Specifier);
    Ok(())
}
