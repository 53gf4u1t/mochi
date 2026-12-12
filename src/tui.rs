use crate::archive::spawn_periodic_archive_sweeper;
use crate::banner::{ExitReceipt, print_exit_receipt};
use crate::bench_metrics::{CountingLlmClient, TokenUsageTotals};
use crate::bg_worker::{BgMsg, SharedRag, spawn_continuous_specifier_worker};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, UserSettings};
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::sandbox::{PermissionApprover, PermissionDecision};
use crate::session::SessionStore;
use crate::setup_wizard::{ProviderSubView, WizardStep, fetch_catalogs_for_providers};
use crate::tui_runtime::{TuiPermissionApprover, spawn_ui_command};
use crate::tui_state::{ActiveView, AppState, ChatFocus, UiCommand, UiUpdate};
use crate::tui_toast::ToastItem;
pub use crate::tui_views::MochiUi;
use anyhow::Result;
use opentui::prelude::*;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

/// Mounts the full Mochi OpenTUI interface onto `app` (used by both live `run_tui` and headless `TestApp`).
pub fn mount_mochi_ui(
    app: &App,
    state: Rc<RefCell<AppState>>,
    on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>>,
) -> Rc<MochiUi> {
    let ui = Rc::new(MochiUi::build(app, &state.borrow().theme));
    ui.sync(&state.borrow());
    app.on_resize({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, _, _| { ui2.sync(&st.borrow()); } });

    // OpenCode-style "Copied to clipboard" toast on mouse text selection!
    app.on_selection({
        let toasts = ui.toasts.clone();
        move |_cx, text| {
            if !text.trim().is_empty() { toasts.show(ToastItem::info("Copied to clipboard")); }
        }
    });

    // Smooth ScrollBox: show floating "Jump to latest" pill when user scrolls up; click snaps back!
    ui.chat_scroll.on_scroll({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| {
            let max_y = f64::from((scroll.content_view().rect().height - scroll.wrapper_view().rect().height).max(0.0));
            btn.visible(max_y > 1.0 && ev.position.1 + 1.5 < max_y);
        }
    });
    ui.jump_latest.on_mouse({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { scroll.scroll_to_bottom(); btn.visible(false); } }
    });

    ui.tabs.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, idx, _| { let mut s = st.borrow_mut(); s.view = ActiveView::ALL[idx.min(3)]; ui2.sync(&s); sync_focus(&ui2, &s); } });
    ui.ans_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().input = txt.to_string(); } });
    ui.ans_input.on_submit({ let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd)); move |_cx, txt| { let cmd = { let mut s = st.borrow_mut(); s.input = txt.to_string(); s.submit_chat_input() }; ui2.sync(&st.borrow()); if let Some(c) = cmd { (cb.borrow_mut())(c); } } });
    ui.note_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().note_input = txt.to_string(); } });
    ui.note_input.on_submit({ let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd)); move |_cx, txt| { let cmd = { let mut s = st.borrow_mut(); s.note_input = txt.to_string(); s.submit_chat_input() }; ui2.sync(&st.borrow()); if let Some(c) = cmd { (cb.borrow_mut())(c); } } });
    ui.modals.palette_input.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, txt| { let mut s = st.borrow_mut(); s.palette_query = txt.to_string(); s.palette_cursor = 0; ui2.sync(&s); } });
    ui.modals.palette_list.on_select({ let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd)); move |_cx, idx, _| { let cmd = { let mut s = st.borrow_mut(); s.palette_cursor = idx; s.submit_palette_selection() }; let s = st.borrow(); ui2.sync(&s); sync_focus(&ui2, &s); drop(s); if let Some(c) = cmd { (cb.borrow_mut())(c); } } });
    let close_pal = { let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx: &mut Cx<'_>, ev: &MouseEvent| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { let mut s = st.borrow_mut(); s.palette_open = false; s.palette_query.clear(); ui2.sync(&s); sync_focus(&ui2, &s); } } };
    ui.modals.palette_backdrop.on_mouse(close_pal);
    ui.modals.sessions.filter_input.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, txt| { let mut s = st.borrow_mut(); s.sessions.filter = txt.to_string(); s.sessions.cursor = 0; ui2.sync(&s); } });
    ui.modals.esc_verdict_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().esc_verdict = txt.to_string(); } });
    ui.modals.esc_note_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().esc_note = txt.to_string(); } });
    ui.modals.wizard_panel.key_input.on_change({ let st = Rc::clone(&state); move |_cx, v| { st.borrow_mut().wizard.api_key_input = v.to_string(); } });
    ui.modals.wizard_panel.model_search_input.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, v| { let mut s = st.borrow_mut(); s.wizard.model_search = v.to_string(); s.wizard.model_cursor = 0; ui2.sync(&s); } });
    for (idx, pill) in ui.modals.wizard_panel.step_pills.iter().enumerate() {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        pill.on_mouse(move |_cx, ev| { if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { let mut s = st.borrow_mut(); s.wizard.step = WizardStep::ALL[idx]; s.wizard.provider_view = ProviderSubView::List; ui2.sync(&s); ui2.modals.wizard_panel.focus_active(&s.wizard); } });
    }
    ui.modals.wizard_panel.role_tabs.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, i, _| { let mut s = st.borrow_mut(); s.wizard.role_idx = i.min(4); s.wizard.model_cursor = 0; ui2.sync(&s); } });
    ui.settings_view.rail.on_change({ let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui)); move |_cx, idx, _| { let mut s = st.borrow_mut(); s.settings_section = idx.min(7); ui2.sync(&s); } });
    ui.settings_view.persona_editor.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().persona_text = txt.to_string(); } });

    app.on_key_capture({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |cx, key| {
            if key.code == KeyCode::Escape && ui2.toasts.is_visible() && !st.borrow().has_blocking_modal() {
                ui2.toasts.dismiss();
                st.borrow_mut().active_error = None;
            }
            // Keyboard ScrollBox controls in Chat & Probes Executor Feed
            if !st.borrow().has_blocking_modal() {
                let (view, chat_focus, focus_feed) = { let s = st.borrow(); (s.view, s.chat_focus, s.probes_focus_feed) };
                if view == ActiveView::Chat {
                    match key.code {
                        KeyCode::PageUp => { ui2.chat_scroll.perform(ScrollAction::PageUp); cx.stop_propagation(); return; }
                        KeyCode::PageDown => { ui2.chat_scroll.perform(ScrollAction::PageDown); cx.stop_propagation(); return; }
                        KeyCode::Home if chat_focus == ChatFocus::Nav => { ui2.chat_scroll.scroll_to(0.0, 0.0); cx.stop_propagation(); return; }
                        KeyCode::End if chat_focus == ChatFocus::Nav => { ui2.chat_scroll.scroll_to_bottom(); ui2.jump_latest.visible(false); cx.stop_propagation(); return; }
                        _ => {}
                    }
                } else if view == ActiveView::Probes && focus_feed {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => { ui2.feed_scroll.perform(ScrollAction::Up); cx.stop_propagation(); return; }
                        KeyCode::Down | KeyCode::Char('j') => { ui2.feed_scroll.perform(ScrollAction::Down); cx.stop_propagation(); return; }
                        KeyCode::PageUp => { ui2.feed_scroll.perform(ScrollAction::PageUp); cx.stop_propagation(); return; }
                        KeyCode::PageDown => { ui2.feed_scroll.perform(ScrollAction::PageDown); cx.stop_propagation(); return; }
                        _ => {}
                    }
                }
            }
            let (in_chat_ed, in_persona_ed, in_pal_ed, in_sess_ed, in_esc_ed, in_wiz_key, in_wiz_models, wiz_empty_q, slash_empty, q_arrow) = {
                let s = st.borrow();
                let clean = !s.has_blocking_modal() && !s.quit_armed;
                (
                    clean && s.view == ActiveView::Chat && s.chat_focus != ChatFocus::Nav,
                    clean && s.view == ActiveView::Settings && s.editing_persona,
                    s.palette_open,
                    s.sessions.open && s.sessions.filtering,
                    s.pending_escalation.is_some() && !s.esc_deferred,
                    s.wizard.active && s.wizard.is_editing_key(),
                    s.wizard.active && s.wizard.is_filtering_models(),
                    s.wizard.model_search.is_empty(),
                    key.code == KeyCode::Char('/') && s.chat_focus == ChatFocus::Answer && s.input.is_empty(),
                    matches!(key.code, KeyCode::Up | KeyCode::Down) && s.pending_question.is_some(),
                )
            };
            if in_pal_ed && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Up | KeyCode::Down) { return; }
            if in_sess_ed && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Enter) { return; }
            if in_esc_ed && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab) { return; }
            if in_wiz_key && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Enter) { return; }
            if in_wiz_models && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down)
                && !(wiz_empty_q && matches!(key.code, KeyCode::Left | KeyCode::Right))
            { return; }
            if in_chat_ed && !key.matches("ctrl+c") && !matches!(key.code, KeyCode::Escape | KeyCode::Tab) && !slash_empty && !q_arrow { return; }
            if in_persona_ed && !key.matches("ctrl+c") && key.code != KeyCode::Escape { return; }

            let (cmd, toasts, should_quit) = {
                let mut s = st.borrow_mut();
                let cmd = s.handle_key(key.code, key.modifiers);
                let toasts = s.drain_toasts();
                (cmd, toasts, s.should_quit)
            };
            if should_quit { cx.quit(); return; }
            for item in toasts { ui2.toasts.show(item); }
            let s = st.borrow();
            ui2.sync(&s); sync_focus(&ui2, &s); drop(s);
            if let Some(c) = cmd { (cb.borrow_mut())(c); }
            cx.stop_propagation();
        }
    });
    sync_focus(&ui, &state.borrow());
    ui
}

fn sync_focus(ui: &MochiUi, s: &AppState) {
    if s.wizard.active { ui.modals.wizard_panel.focus_active(&s.wizard); return; }
    if s.palette_open { ui.modals.palette_input.focus(); return; }
    if s.sessions.open && s.sessions.filtering { ui.modals.sessions.filter_input.focus(); return; }
    if s.pending_escalation.is_some() && !s.esc_deferred {
        if s.esc_focus_note { ui.modals.esc_note_input.focus(); } else { ui.modals.esc_verdict_input.focus(); }
        return;
    }
    if s.has_blocking_modal() { return; }
    if s.view == ActiveView::Chat {
        match s.chat_focus { ChatFocus::Answer => { ui.ans_input.focus(); } ChatFocus::Note => { ui.note_input.focus(); } ChatFocus::Nav => { ui.tabs.focus(); } }
    } else if s.view == ActiveView::Settings && s.editing_persona { ui.settings_view.persona_editor.focus(); }
}

pub async fn run_tui(config: MochiConfig, settings: UserSettings, config_path: PathBuf) -> Result<()> {
    let rt = tokio::runtime::Handle::current();
    tokio::task::block_in_place(move || run_tui_sync(config, settings, config_path, rt))
}

fn run_tui_sync(config: MochiConfig, settings: UserSettings, config_path: PathBuf, rt: tokio::runtime::Handle) -> Result<()> {
    let session_started = std::time::Instant::now();
    let session_usage = Arc::new(Mutex::new(TokenUsageTotals::default()));
    let state = Rc::new(RefCell::new(AppState::from_config(&config, &settings, config_path.clone())));
    let cur_cfg = Rc::new(RefCell::new(config.clone()));
    let app = App::new(AppOptions::default().with_title("Mochi").with_theme(state.borrow().theme.to_opentui_theme()))
        .map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let proxy = app.proxy();

    let (perm_tx, mut perm_rx) = mpsc::unbounded_channel::<oneshot::Sender<PermissionDecision>>();
    let pending_reply: Rc<RefCell<Option<oneshot::Sender<PermissionDecision>>>> = Rc::new(RefCell::new(None));
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let bg_spec_tx: Rc<RefCell<Option<mpsc::UnboundedSender<BgMsg>>>> = Rc::new(RefCell::new(None));
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    let proxy_ui = proxy.clone();
    rt.spawn(async move { while let Some(u) = ui_rx.recv().await { if proxy_ui.send(u).is_err() { break; } } });

    let _guard_enter = rt.enter();
    spawn_periodic_archive_sweeper(UserSettings::data_dir(), config.project_id.clone(), config.conversation_id.clone());
    let (cat_px, init_provs) = (proxy.clone(), state.borrow().wizard.catalog_providers());
    rt.spawn(async move { let models = fetch_catalogs_for_providers(&init_provs).await; if !models.is_empty() { let _ = cat_px.send(UiUpdate::SetupCatalogLoaded(models)); } });
    let (tune_tx, mut tune_rx) = mpsc::unbounded_channel();
    let _clone_trainer = spawn_continuous_clone_trainer(UserSettings::data_dir(), config.training_jsonl_path(), config.clone_model.clone(), settings.clone_tune.clone(), tune_tx);
    let proxy_tune = proxy.clone();
    rt.spawn(async move { while let Some(ev) = tune_rx.recv().await { if proxy_tune.send(UiUpdate::CloneTuneUpdate(ev)).is_err() { break; } } });

    let on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>> = Rc::new(RefCell::new({
        let (cfg_rc, cp, ui_tx2, prx, ptx, srag, btx_rc, usage, rt2, preply) = (
            Rc::clone(&cur_cfg), config_path.clone(), ui_tx.clone(), proxy.clone(), perm_tx.clone(),
            Arc::clone(&shared_rag), Rc::clone(&bg_spec_tx), Arc::clone(&session_usage), rt.clone(), Rc::clone(&pending_reply),
        );
        move |cmd: UiCommand| {
            if let UiCommand::ReplyPermission(dec) = cmd { if let Some(tx) = preply.borrow_mut().take() { let _ = tx.send(dec); } return; }
            let cfg_now = cfg_rc.borrow().clone();
            if btx_rc.borrow().is_none() && let Ok(s) = UserSettings::load_from(&cp) && let Some(chain) = ProviderChainClient::from_settings(&s, None) {
                let (btx, brx) = mpsc::unbounded_channel();
                let llm: Arc<dyn LlmClient> = Arc::new(CountingLlmClient::with_shared(Arc::new(chain), Arc::clone(&usage)));
                let approver: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
                    proxy: prx.clone(), prompt_tx: ptx.clone(), store: SessionStore::from_project_data_dir(&cfg_now.project_data_dir),
                    project_id: cfg_now.project_id.clone(), conversation_id: cfg_now.conversation_id.clone(),
                });
                let _e = rt2.enter();
                spawn_continuous_specifier_worker(brx, llm, s, approver, ui_tx2.clone());
                *btx_rc.borrow_mut() = Some(btx);
            }
            spawn_ui_command(&rt2, cmd, cfg_now, cp.clone(), prx.clone(), Arc::clone(&srag), btx_rc.borrow().clone(), Arc::clone(&usage));
        }
    }));

    let ui = mount_mochi_ui(&app, Rc::clone(&state), on_cmd);
    app.on_message({
        let (st, ui2, cfg_rc, preply) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&cur_cfg), Rc::clone(&pending_reply));
        move |_cx, upd: &UiUpdate| {
            if let UiUpdate::ConversationLoaded { config: new_cfg, .. } = upd { *cfg_rc.borrow_mut() = (**new_cfg).clone(); }
            if preply.borrow().is_none() && let Ok(tx) = perm_rx.try_recv() { *preply.borrow_mut() = Some(tx); }
            let mut s = st.borrow_mut();
            s.apply_update(upd.clone());
            s.clone_metrics.tick_smooth();
            let toasts = s.drain_toasts();
            for item in toasts { ui2.toasts.show(item); }
            ui2.sync(&s);
            sync_focus(&ui2, &s);
        }
    });
    app.set_interval(Duration::from_millis(120), {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx| { let mut s = st.borrow_mut(); if s.wizard.bootstrapping || s.wizard.oauth_in_progress { s.wizard.spinner_tick = s.wizard.spinner_tick.wrapping_add(1); ui2.sync(&s); } }
    });

    app.run().map_err(|e| anyhow::anyhow!("OpenTUI error: {e}"))?;
    let usage = session_usage.lock().map(|u| u.clone()).unwrap_or_default();
    let cfg_end = cur_cfg.borrow();
    let turns = state.borrow().chat_history.iter().filter(|l| l.starts_with("User:")).count();
    print_exit_receipt(&ExitReceipt {
        project_name: &cfg_end.project_name, conv_title: &cfg_end.conversation_title,
        conv_id: cfg_end.conversation_id.as_deref(), elapsed: session_started.elapsed(), turns, usage: &usage,
    });
    Ok(())
}
