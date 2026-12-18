use crate::archive::spawn_periodic_archive_sweeper;
use crate::banner::{ExitReceipt, print_exit_receipt};
use crate::bg_worker::{BgMsg, SharedRag, spawn_background_pipeline_worker};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, ModelRole, UserSettings};
use crate::config_panes::ConfigPaneKind;
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::sandbox::{PermissionApprover, PermissionDecision};
use crate::session::SessionStore;
use crate::setup_wizard::{
    ProfileSubView, ProviderSubView, SetupWizardState, WizardStep, fetch_catalogs_for_providers,
    handle_inline_pane_key, handle_wizard_key_mod,
};
use crate::system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals};
use crate::tui_dock::{MAX_Q_OPTS, MAX_SLASH_ROWS};
use crate::tui_keys::PERM_DECISIONS;
use crate::tui_runtime::{TuiPermissionApprover, spawn_ui_command};
use crate::tui_state::{
    ActiveView, AppState, ChatFocus, ChatUiAction, CompanionPhase, SettingsFocus, UiCommand,
    UiUpdate,
};
use crate::tui_toast::ToastItem;
pub use crate::tui_views::MochiUi;
use anyhow::Result;
use opentui::prelude::*;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

fn dispatch_and_sync(
    st: &Rc<RefCell<AppState>>, ui: &Rc<MochiUi>, cb: &Rc<RefCell<dyn FnMut(UiCommand)>>, cmd: Option<UiCommand>,
) {
    let toasts = st.borrow_mut().drain_toasts();
    for item in toasts { ui.toasts.show(item); }
    {
        let s = st.borrow();
        ui.sync(&s);
        sync_focus(ui, &s);
    }
    if let Some(c) = cmd { (cb.borrow_mut())(c); }
}

fn emit_tui_event(pid: Option<&str>, cid: Option<&str>, action: &str, view: ActiveView, detail: String) {
    crate::system_log::emit(pid, cid, SystemEventKind::TuiEvent {
        action: action.into(), tab: format!("{view:?}"), detail,
    });
}

fn set_pane_cursor(w: &mut SetupWizardState, kind: ConfigPaneKind, idx: usize) {
    match kind {
        ConfigPaneKind::Providers if w.provider_view == ProviderSubView::List => w.provider_cursor = idx,
        ConfigPaneKind::Providers if w.provider_view == ProviderSubView::Configure => w.action_cursor = idx,
        ConfigPaneKind::Profiles if w.profile_view == ProfileSubView::List => w.profile_cursor = w.profile_list_window() + idx,
        ConfigPaneKind::Profiles if w.profile_view == ProfileSubView::Configure => w.profile_action_cursor = idx,
        ConfigPaneKind::Search if w.search_view == ProviderSubView::List => w.search_cursor = idx,
        ConfigPaneKind::Search if w.search_view == ProviderSubView::Configure => w.search_action_cursor = idx,
        ConfigPaneKind::Extensions => w.ext_pane_cursor = idx,
        ConfigPaneKind::Clone => w.clone_cursor = idx,
        _ => {}
    }
}

fn wizard_step_pane_kind(step: WizardStep) -> Option<ConfigPaneKind> {
    match step {
        WizardStep::ProviderKey => Some(ConfigPaneKind::Providers),
        WizardStep::Profiles => Some(ConfigPaneKind::Profiles),
        WizardStep::Search => Some(ConfigPaneKind::Search),
        WizardStep::Extensions => Some(ConfigPaneKind::Extensions),
        WizardStep::CloneTune => Some(ConfigPaneKind::Clone),
        WizardStep::Install | WizardStep::Summary => None,
    }
}

fn should_pass_native(s: &AppState, code: KeyCode, is_global: bool) -> bool {
    if is_global { return false; }
    let clean = !s.has_blocking_modal() && s.pending_permission.is_none();
    let filter_nav = matches!(
        code,
        KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down
    );
    if s.palette_open {
        !matches!(code, KeyCode::Escape | KeyCode::Enter | KeyCode::Up | KeyCode::Down)
    } else if (s.sessions.open && s.sessions.filtering) || (s.wizard.active && s.wizard.is_editing_text()) {
        !matches!(code, KeyCode::Escape | KeyCode::Enter)
    } else if (s.wizard.active && s.wizard.is_filtering_models()) || s.quick_picker_open || (clean && s.settings_is_filtering_models()) {
        !filter_nav
    } else if clean && s.settings_is_editing_text() {
        !(code == KeyCode::Escape || (!s.editing_persona && code == KeyCode::Enter))
    } else if clean && s.view == ActiveView::Chat && s.pending_escalation.is_some() && !s.esc_deferred {
        !matches!(code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab)
    } else if clean && s.view == ActiveView::Chat && matches!(s.chat_focus, ChatFocus::QuestionCustom | ChatFocus::QuestionNote) {
        !matches!(code, KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab | KeyCode::Up)
    } else if clean && s.view == ActiveView::Chat && s.chat_focus == ChatFocus::Composer {
        let slash_nav = s.slash_popover_open()
            && matches!(code, KeyCode::Up | KeyCode::Down | KeyCode::Tab | KeyCode::Enter | KeyCode::Escape);
        let empty_up = s.input.is_empty() && s.pending_question.is_some() && code == KeyCode::Up;
        !(slash_nav || empty_up || matches!(code, KeyCode::Escape | KeyCode::Tab | KeyCode::BackTab))
    } else {
        false
    }
}

/// Mounts the full Mochi OpenTUI interface onto `app` (used by both live `run_tui` and headless `TestApp`).
pub fn mount_mochi_ui(
    app: &App, state: Rc<RefCell<AppState>>, on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>>,
) -> Rc<MochiUi> {
    let ui = Rc::new(MochiUi::build(app, &state.borrow().theme));
    state.borrow_mut().last_term_w = app.size().0;
    ui.sync(&state.borrow());

    macro_rules! on_click {
        ($node:expr, |$s:ident| $body:expr) => {{
            let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
            ($node).on_mouse(move |_cx, ev| {
                if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                    let mut $s = st.borrow_mut();
                    $body;
                    ui2.sync(&$s);
                    sync_focus(&ui2, &$s);
                }
            });
        }};
    }
    macro_rules! on_click_cmd {
        ($node:expr, |$s:ident| $body:expr) => {{
            let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
            ($node).on_mouse(move |_cx, ev| {
                if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                    let cmd = { let mut $s = st.borrow_mut(); $body };
                    dispatch_and_sync(&st, &ui2, &cb, cmd);
                }
            });
        }};
    }

    app.on_resize({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, w, _| { st.borrow_mut().last_term_w = w; ui2.sync(&st.borrow()); }
    });
    app.on_selection({
        let toasts = ui.toasts.clone();
        move |_cx, text| { if !text.trim().is_empty() { toasts.show(ToastItem::info("Copied to clipboard")); } }
    });

    // Top bar & footer mouse interactions
    on_click_cmd!(ui.brand, |s| { let cmd = s.switch_view(ActiveView::Chat); s.chat_focus = ChatFocus::Composer; cmd });
    for (idx, tab) in ui.nav_tabs.iter().enumerate() {
        on_click_cmd!(tab, |s| s.switch_view(ActiveView::ALL[idx]));
    }
    on_click!(ui.perm_chip, |s| { if s.pending_permission.is_none() { return; } s.chat_focus = ChatFocus::Permission; });
    on_click_cmd!(ui.esc_chip, |s| {
        if s.pending_escalation.is_some() {
            s.esc_deferred = false;
            let cmd = s.switch_view(ActiveView::Chat);
            s.chat_focus = ChatFocus::EscalationVerdict;
            cmd
        } else { None }
    });
    on_click_cmd!(ui.header_folder, |s| Some(s.open_sessions_modal()));
    on_click!(ui.composer_profile_pill, |s| s.open_profile_modal(None));
    on_click!(ui.footer_help, |s| s.help_open = !s.help_open);

    // Smooth ScrollBox + floating "Jump to latest" pill
    ui.chat_scroll.on_scroll({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| {
            let max_y = f64::from((scroll.content_view().rect().height - scroll.wrapper_view().rect().height).max(0.0));
            btn.visible(max_y > 1.0 && ev.position.1 + 1.5 < max_y);
        }
    });
    ui.jump_latest.on_mouse({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) { scroll.scroll_to_bottom(); btn.visible(false); }
        }
    });

    // Chat Inline Dock mouse & input bindings
    on_click!(ui.dock.activity.root, |s| { if !s.pipeline_phase.is_active() { return; } s.view = ActiveView::Probes; });
    ui.dock.question.mini_dismiss.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                cx.stop_propagation();
                let mut s = st.borrow_mut();
                s.dismiss_question();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    on_click!(ui.dock.question.mini_bar, |s| s.expand_question());
    on_click!(ui.dock.question.hdr_minimize, |s| s.minimize_question());
    for (idx, row) in ui.dock.question.opt_rows.iter().enumerate() {
        on_click_cmd!(row, |s| s.click_question_option(idx));
    }
    on_click_cmd!(ui.dock.question.other_row, |s| {
        let other_idx = s.pending_question.as_ref().map(|q| q.options.len().min(MAX_Q_OPTS - 1)).unwrap_or(0);
        s.click_question_option(other_idx)
    });
    ui.dock.question.custom_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().question_custom = txt.to_string(); } });
    on_click!(ui.dock.question.note_box, |s| s.chat_focus = ChatFocus::QuestionNote);
    ui.dock.question.note_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().note_input = txt.to_string(); } });
    on_click_cmd!(ui.dock.question.submit_btn, |s| s.submit_pending_question());

    // Inline Permission (Chat + Global) and Provider Error rows
    for rows in [&ui.dock.permission.choice_rows, &ui.global_perm.choice_rows] {
        for (idx, row) in rows.iter().enumerate() {
            on_click_cmd!(row, |s| Some(s.decide_permission(PERM_DECISIONS[idx])));
        }
    }
    for (idx, row) in ui.dock.provider_error.choice_rows.iter().enumerate() {
        on_click_cmd!(row, |s| s.resolve_provider_error(idx));
    }

    // Inline Escalation Card bindings
    on_click!(ui.dock.escalation.verdict_box, |s| { s.esc_focus_note = false; s.chat_focus = ChatFocus::EscalationVerdict; });
    on_click!(ui.dock.escalation.note_box, |s| { s.esc_focus_note = true; s.chat_focus = ChatFocus::EscalationNote; });
    ui.dock.escalation.verdict_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().esc_verdict = txt.to_string(); } });
    ui.dock.escalation.note_input.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().esc_note = txt.to_string(); } });
    on_click!(ui.dock.escalation.defer_btn, |s| s.defer_escalation());
    on_click_cmd!(ui.dock.escalation.submit_btn, |s| s.submit_escalation());

    // Inline `/` Slash Popover row clicks
    for (row_idx, row) in ui.dock.slash.rows.iter().enumerate() {
        on_click_cmd!(row, |s| {
            let cur = s.slash_cursor.min(s.slash_matches().len().saturating_sub(1));
            s.execute_slash_entry(cur.saturating_sub(MAX_SLASH_ROWS - 1) + row_idx)
        });
    }

    // Permanent Bottom Chat Composer bindings
    on_click!(ui.ans_box, |s| {
        if s.active_question_expanded() { s.question_minimized = true; }
        s.chat_focus = ChatFocus::Composer;
    });
    ui.ans_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| {
            let mut s = st.borrow_mut();
            let was_empty = s.input.is_empty();
            s.input = txt.to_string();
            if s.input.is_empty() || (was_empty && s.input.starts_with('/')) { s.slash_dismissed = false; }
            if s.input.starts_with('/') { s.slash_cursor = 0; }
            ui2.sync(&s);
        }
    });
    ui.ans_input.on_submit({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, txt| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.input = txt.to_string();
                if s.slash_popover_open() {
                    let idx = s.slash_cursor.min(s.slash_matches().len().saturating_sub(1));
                    s.execute_slash_entry(idx)
                } else {
                    s.submit_chat_input()
                }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });

    // Probes view mouse bindings
    on_click!(ui.probe_table_box, |s| s.probes_focus_feed = false);
    on_click!(ui.feed_box, |s| s.probes_focus_feed = true);
    ui.on_probe_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |idx| { let mut s = st.borrow_mut(); s.probes_focus_feed = false; s.probe_cursor = idx; ui2.sync(&s); }
    });

    // Shared ConfigPane input & role bindings (Settings inline pane + Setup Wizard)
    for pane in [&ui.settings_view.config_pane, &ui.modals.wizard_panel.pane] {
        pane.key_input.on_change({ let st = Rc::clone(&state); move |_cx, v| { st.borrow_mut().wizard.set_active_text_input(v.to_string()); } });
        pane.picker.search_input.on_change({
            let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
            move |_cx, v| { let mut s = st.borrow_mut(); s.wizard.picker.search = v.to_string(); s.wizard.picker.cursor = 0; ui2.sync(&s); }
        });
        pane.picker.on_role_click({
            let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
            move |i| { let mut s = st.borrow_mut(); s.wizard.picker.role = ModelRole::from_index(i); s.wizard.picker.cursor = 0; ui2.sync(&s); }
        });
    }

    // Settings view mouse & inline bindings
    for (idx, row) in ui.settings_view.sidebar_rows.iter().enumerate() {
        on_click_cmd!(row, |s| { s.settings_section = idx; s.reset_inline_subview(); s.enter_settings_detail() });
    }
    for (idx, row) in ui.settings_view.general_row_views().into_iter().enumerate() {
        on_click_cmd!(row, |s| { s.settings_focus = SettingsFocus::Detail; s.activate_general_setting(idx) });
    }
    ui.settings_view.config_pane.picker.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.settings_focus = SettingsFocus::Detail;
                s.wizard.picker.cursor = idx;
                if let Some(kind) = s.settings_inline_pane_kind() {
                    let mut hist = std::mem::take(&mut s.chat_history);
                    let act = handle_inline_pane_key(&mut s.wizard, kind, &mut hist, KeyCode::Enter, false, kind == ConfigPaneKind::Clone);
                    s.chat_history = hist;
                    s.finish_inline_pane_action(act)
                } else { None }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    for (idx, row) in ui.settings_view.config_pane.option_row_views().into_iter().enumerate() {
        on_click_cmd!(row, |s| {
            s.settings_focus = SettingsFocus::Detail;
            if let Some(kind) = s.settings_inline_pane_kind() {
                set_pane_cursor(&mut s.wizard, kind, idx);
                let mut hist = std::mem::take(&mut s.chat_history);
                let act = handle_inline_pane_key(&mut s.wizard, kind, &mut hist, KeyCode::Enter, kind == ConfigPaneKind::Profiles, kind == ConfigPaneKind::Clone);
                s.chat_history = hist;
                s.finish_inline_pane_action(act)
            } else { None }
        });
    }
    for (idx, row) in ui.settings_view.theme_row_views().into_iter().enumerate() {
        on_click_cmd!(row, |s| { s.settings_focus = SettingsFocus::Detail; s.apply_theme_preset(idx); None });
    }
    ui.settings_view.persona_editor.on_change({ let st = Rc::clone(&state); move |_cx, txt| { st.borrow_mut().persona_text = txt.to_string(); } });
    ui.settings_view.on_ext_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let rev = { let mut s = st.borrow_mut(); s.settings_focus = SettingsFocus::Detail; s.ext_cursor = idx; s.toggle_selected_extension(); s.ext_rev };
            dispatch_and_sync(&st, &ui2, &cb, Some(UiCommand::RefreshExtData { rev }));
        }
    });
    for (tab_idx, tab_node) in [(0usize, &ui.settings_view.ext_tab_installed), (1usize, &ui.settings_view.ext_tab_sources)] {
        on_click_cmd!(tab_node, |s| { s.settings_focus = SettingsFocus::Detail; s.ext_subview = tab_idx; None });
    }

    // Chat rails + zoom bar + modals
    ui.workspace_rail.on_row_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| { let cmd = st.borrow_mut().handle_workspace_tree_activate(idx); dispatch_and_sync(&st, &ui2, &cb, cmd); }
    });
    ui.workspace_rail.on_new_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move || { let cmd = Some(st.borrow().new_chat_in_selected_project()); dispatch_and_sync(&st, &ui2, &cb, cmd); }
    });
    ui.progress_rail.on_probe_jump({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            { let mut s = st.borrow_mut(); s.progress_cursor = idx; s.probe_cursor = idx; s.switch_view(ActiveView::Probes); }
            dispatch_and_sync(&st, &ui2, &cb, None);
        }
    });
    ui.zoom_back_btn.on_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_, _| { st.borrow_mut().exit_thread_zoom(); dispatch_and_sync(&st, &ui2, &cb, None); }
    });

    ui.modals.palette_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| { let mut s = st.borrow_mut(); s.palette_query = txt.to_string(); s.palette_cursor = 0; ui2.sync(&s); }
    });
    ui.modals.on_palette_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = { let mut s = st.borrow_mut(); s.palette_cursor = idx; s.submit_palette_selection() };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    on_click!(ui.modals.palette_backdrop, |s| { s.palette_open = false; s.palette_query.clear(); });
    ui.modals.sessions.filter_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| { let mut s = st.borrow_mut(); s.sessions.filter = txt.to_string(); s.sessions.cursor = 0; ui2.sync(&s); }
    });
    ui.modals.sessions.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = {
                let mut s = st.borrow_mut();
                let picked = s.sessions.filtered_items().get(idx).map(|it| (it.project_id.clone(), it.conv_id.clone()));
                picked.map(|(project_id, conv_id)| {
                    s.sessions.open = false;
                    UiCommand::ManageChat(ChatUiAction::SwitchProjectConv { project_id, conv_id })
                })
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    on_click!(ui.modals.sessions.backdrop, |s| s.sessions.open = false);
    on_click!(ui.modals.help_backdrop, |s| s.help_open = false);

    // Quick Model Picker & Profile Switcher modal bindings
    ui.modals.quick_picker.search_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, v| { let mut s = st.borrow_mut(); s.quick_picker.search = v.to_string(); s.quick_picker.cursor = 0; ui2.sync(&s); }
    });
    ui.modals.quick_picker.on_role_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |i| {
            let mut s = st.borrow_mut();
            if s.quick_picker.locked_role.is_none() { s.quick_picker.role = ModelRole::from_index(i); s.quick_picker.cursor = 0; ui2.sync(&s); }
        }
    });
    ui.modals.quick_picker.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.quick_picker.cursor = idx;
                let act = s.quick_picker.confirm_selection();
                s.finish_quick_picker_action(act)
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    on_click!(ui.modals.quick_picker_backdrop, |s| { s.quick_picker_open = false; s.quick_picker_retry = None; });
    ui.modals.profile_list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| { let cmd = st.borrow_mut().apply_profile_at(idx); dispatch_and_sync(&st, &ui2, &cb, cmd); }
    });
    on_click!(ui.modals.profile_backdrop, |s| { s.profile_modal_open = false; s.profile_retry = None; });

    // Setup Wizard mouse bindings
    for (idx, pill) in ui.modals.wizard_panel.step_pills.iter().enumerate() {
        on_click!(pill, |s| { s.wizard.step = WizardStep::ALL[idx]; s.reset_inline_subview(); });
    }
    ui.modals.wizard_panel.pane.picker.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.wizard.picker.cursor = idx;
                let mut hist = std::mem::take(&mut s.chat_history);
                let act = handle_wizard_key_mod(&mut s.wizard, &mut hist, KeyCode::Enter, Modifiers::NONE);
                s.chat_history = hist;
                s.wizard_action_cmd(&act)
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    for (idx, row) in ui.modals.wizard_panel.option_row_views().into_iter().enumerate() {
        on_click_cmd!(row, |s| {
            if let Some(kind) = wizard_step_pane_kind(s.wizard.step) { set_pane_cursor(&mut s.wizard, kind, idx); }
            let mut hist = std::mem::take(&mut s.chat_history);
            let act = handle_wizard_key_mod(&mut s.wizard, &mut hist, KeyCode::Enter, Modifiers::NONE);
            s.chat_history = hist;
            s.wizard_action_cmd(&act)
        });
    }

    // Unified Keyboard Capture Routing
    app.on_key_capture({
        let (app_h, st, ui2, cb) = (app.clone(), Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |cx, key| {
            if key.matches("ctrl+c") && let Some(sel) = app_h.selected_text() && !sel.trim().is_empty() {
                app_h.copy_to_clipboard(&sel);
                app_h.clear_selection();
                ui2.toasts.show(ToastItem::info("Copied selection"));
                cx.stop_propagation();
                return;
            }
            if key.code == KeyCode::Escape && ui2.toasts.is_visible() && !st.borrow().has_blocking_modal() && st.borrow().pending_permission.is_none() {
                ui2.toasts.dismiss();
                st.borrow_mut().active_error = None;
            }
            if !st.borrow().has_blocking_modal() {
                let (view, focus_feed, no_perm) = {
                    let s = st.borrow();
                    (s.view, s.probes_focus_feed, s.pending_permission.is_none())
                };
                if view == ActiveView::Chat && let Some(act) = match key.code {
                    KeyCode::PageUp => Some(ScrollAction::PageUp),
                    KeyCode::PageDown => Some(ScrollAction::PageDown),
                    _ => None,
                } {
                    ui2.chat_scroll.perform(act);
                    cx.stop_propagation();
                    return;
                } else if view == ActiveView::Probes && focus_feed && no_perm && let Some(act) = match key.code {
                    KeyCode::Up | KeyCode::Char('k') => Some(ScrollAction::Up),
                    KeyCode::Down | KeyCode::Char('j') => Some(ScrollAction::Down),
                    KeyCode::PageUp => Some(ScrollAction::PageUp),
                    KeyCode::PageDown => Some(ScrollAction::PageDown),
                    _ => None,
                } {
                    ui2.feed_scroll.perform(act);
                    cx.stop_propagation();
                    return;
                }
            }

            let is_global = key.matches("ctrl+q") || key.matches("ctrl+c") || key.matches("ctrl+d")
                || key.matches("ctrl+p") || key.matches("ctrl+s") || key.matches("ctrl+t")
                || (key.modifiers.contains(Modifiers::CTRL) && matches!(key.code, KeyCode::Char('/' | '_')))
                || key.code == KeyCode::F(1)
                || ((key.modifiers.contains(Modifiers::CTRL) || key.modifiers.contains(Modifiers::ALT))
                    && matches!(key.code, KeyCode::Char('1' | '2' | '3' | '4')));
            if should_pass_native(&st.borrow(), key.code, is_global) { return; }

            let cmd = st.borrow_mut().handle_key(key.code, key.modifiers);
            if st.borrow().should_quit { cx.quit(); return; }
            dispatch_and_sync(&st, &ui2, &cb, cmd);
            cx.stop_propagation();
        }
    });
    sync_focus(&ui, &state.borrow());
    ui
}

fn sync_focus(ui: &MochiUi, s: &AppState) {
    if s.wizard.active { ui.modals.wizard_panel.focus_active(&s.wizard); return; }
    if s.quick_picker_open { ui.modals.quick_picker.search_input.focus(); return; }
    if s.profile_modal_open { ui.modals.profile_list.focus(); return; }
    if s.palette_open { ui.modals.palette_input.focus(); return; }
    if s.sessions.open && s.sessions.filtering { ui.modals.sessions.filter_input.focus(); return; }
    if s.has_blocking_modal() || s.pending_permission.is_some() { return; }
    match s.view {
        ActiveView::Chat => {
            if s.pending_escalation.is_some() && !s.esc_deferred {
                if s.esc_focus_note { ui.dock.escalation.note_input.focus(); } else { ui.dock.escalation.verdict_input.focus(); }
                return;
            }
            match s.chat_focus {
                ChatFocus::Composer => { ui.ans_input.focus(); }
                ChatFocus::QuestionCustom => { ui.dock.question.custom_input.focus(); }
                ChatFocus::QuestionNote => { ui.dock.question.note_input.focus(); }
                ChatFocus::EscalationVerdict => { ui.dock.escalation.verdict_input.focus(); }
                ChatFocus::EscalationNote => { ui.dock.escalation.note_input.focus(); }
                ChatFocus::QuestionOptions | ChatFocus::Permission | ChatFocus::ProviderError
                | ChatFocus::WorkspaceTree | ChatFocus::ProgressRail => { ui.brand.focus(); }
            }
        }
        ActiveView::Settings => {
            if s.editing_persona { ui.settings_view.persona_editor.focus(); }
            else if s.settings_focus == SettingsFocus::Detail && s.settings_inline_pane_kind().is_some() {
                ui.settings_view.config_pane.focus_active(&s.wizard);
            }
        }
        ActiveView::Probes | ActiveView::Clone => {}
    }
}

pub async fn run_tui(config: MochiConfig, settings: UserSettings, config_path: PathBuf) -> Result<()> {
    let rt = tokio::runtime::Handle::current();
    tokio::task::block_in_place(move || run_tui_sync(config, settings, config_path, rt))
}

fn run_tui_sync(
    config: MochiConfig, settings: UserSettings, config_path: PathBuf, rt: tokio::runtime::Handle,
) -> Result<()> {
    let session_started = std::time::Instant::now();
    let session_usage = Arc::new(Mutex::new(TokenUsageTotals::default()));
    let state = Rc::new(RefCell::new(AppState::from_config(&config, &settings, config_path.clone())));
    let cur_cfg = Rc::new(RefCell::new(config.clone()));
    let app = App::new(AppOptions::default().with_title("Mochi").with_theme(state.borrow().theme.to_opentui_theme()))
        .map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let proxy = app.proxy();

    let (perm_tx, mut perm_rx) = mpsc::unbounded_channel::<oneshot::Sender<PermissionDecision>>();
    let pending_replies: Rc<RefCell<VecDeque<oneshot::Sender<PermissionDecision>>>> = Rc::new(RefCell::new(VecDeque::new()));
    let companion_lock: Arc<AsyncMutex<()>> = Arc::new(AsyncMutex::new(()));
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let bg_spec_tx: Rc<RefCell<Option<mpsc::UnboundedSender<BgMsg>>>> = Rc::new(RefCell::new(None));
    let bg_cancel = Arc::new(tokio::sync::Notify::new());
    let active_handles: Rc<RefCell<Vec<tokio::task::JoinHandle<()>>>> = Rc::new(RefCell::new(Vec::new()));
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    let proxy_ui = proxy.clone();
    rt.spawn(async move {
        while let Some(u) = ui_rx.recv().await { if proxy_ui.send(u).is_err() { break; } }
    });

    let _guard_enter = rt.enter();
    spawn_periodic_archive_sweeper(UserSettings::data_dir(), config.project_id.clone(), config.conversation_id.clone());
    let (cat_px, init_provs) = (proxy.clone(), state.borrow().wizard.catalog_providers());
    rt.spawn(async move {
        let models = fetch_catalogs_for_providers(&init_provs).await;
        if !models.is_empty() { let _ = cat_px.send(UiUpdate::SetupCatalogLoaded(models)); }
    });
    let (tune_tx, mut tune_rx) = mpsc::unbounded_channel();
    let _clone_trainer = spawn_continuous_clone_trainer(
        UserSettings::data_dir(), config.training_jsonl_path(), config.clone_model.clone(), settings.clone_tune.clone(), tune_tx,
    );
    let proxy_tune = proxy.clone();
    rt.spawn(async move {
        while let Some(ev) = tune_rx.recv().await { if proxy_tune.send(UiUpdate::CloneTuneUpdate(ev)).is_err() { break; } }
    });

    let approver_scope = Arc::new(parking_lot::RwLock::new(crate::tui_runtime::ActiveConvScope {
        store: SessionStore::from_project_data_dir(&config.project_data_dir),
        project_id: config.project_id.clone(),
        conversation_id: config.conversation_id.clone(),
    }));
    let shared_approver: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
        proxy: proxy.clone(), prompt_tx: perm_tx.clone(), scope: Arc::clone(&approver_scope),
    });

    let on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>> = Rc::new(RefCell::new({
        let (cfg_rc, st_cmd, cp, ui_tx2, prx, srag, btx_rc, usage, rt2, preplies, comp_lock, bg_can, handles, appr) = (
            Rc::clone(&cur_cfg), Rc::clone(&state), config_path.clone(), ui_tx.clone(), proxy.clone(),
            Arc::clone(&shared_rag), Rc::clone(&bg_spec_tx), Arc::clone(&session_usage),
            rt.clone(), Rc::clone(&pending_replies), Arc::clone(&companion_lock), Arc::clone(&bg_cancel), Rc::clone(&active_handles),
            Arc::clone(&shared_approver),
        );
        move |cmd: UiCommand| {
            if let UiCommand::ReplyPermission(dec) = cmd {
                let c = cfg_rc.borrow();
                emit_tui_event(c.project_id.as_deref(), c.conversation_id.as_deref(), "permission_reply", st_cmd.borrow().view, format!("{dec:?}"));
                if let Some(tx) = preplies.borrow_mut().pop_front() { let _ = tx.send(dec); }
                return;
            }
            if matches!(cmd, UiCommand::CancelActiveWork) {
                let c = cfg_rc.borrow();
                emit_tui_event(c.project_id.as_deref(), c.conversation_id.as_deref(), "cancel_active_work", st_cmd.borrow().view, "user_cancelled".into());
                for h in handles.borrow_mut().drain(..) { h.abort(); }
                bg_can.notify_waiters();
                for tx in preplies.borrow_mut().drain(..) { let _ = tx.send(PermissionDecision::Deny); }
                return;
            }
            let (cfg_now, need_bg) = (cfg_rc.borrow().clone(), btx_rc.borrow().is_none());
            if need_bg
                && let Ok(s) = UserSettings::load_from(&cp)
                && let Some(chain) = ProviderChainClient::from_settings(&s, None)
            {
                let (btx, brx) = mpsc::unbounded_channel();
                let llm: Arc<dyn LlmClient> = Arc::new(
                    SystemLogLlmClient::with_shared(Arc::new(chain), Arc::clone(&usage)).with_run_context(
                        std::time::Instant::now(), cfg_now.executor_model.clone(), cfg_now.conversation_dir.clone(),
                        cfg_now.project_id.clone(), cfg_now.conversation_id.clone(),
                    ),
                );
                let _e = rt2.enter();
                spawn_background_pipeline_worker(brx, llm, s, cp.clone(), Arc::clone(&usage), Arc::clone(&appr), ui_tx2.clone(), Arc::clone(&bg_can));
                *btx_rc.borrow_mut() = Some(btx);
            }
            let mut hs = handles.borrow_mut();
            hs.retain(|h| !h.is_finished());
            hs.push(spawn_ui_command(
                &rt2, cmd, cfg_now, cp.clone(), prx.clone(), Arc::clone(&srag),
                btx_rc.borrow().clone(), Arc::clone(&usage), Arc::clone(&comp_lock), Arc::clone(&appr),
            ));
        }
    }));

    let ui = mount_mochi_ui(&app, Rc::clone(&state), on_cmd);
    app.on_message({
        let (st, ui2, cfg_rc, preplies, appr_scope) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&cur_cfg), Rc::clone(&pending_replies), Arc::clone(&approver_scope));
        move |_cx, upd: &UiUpdate| {
            if let UiUpdate::ConversationLoaded { config: new_cfg, .. } = upd {
                emit_tui_event(new_cfg.project_id.as_deref(), new_cfg.conversation_id.as_deref(), "conversation_loaded", st.borrow().view, new_cfg.conversation_title.clone());
                *cfg_rc.borrow_mut() = (**new_cfg).clone();
                let mut sc = appr_scope.write();
                sc.store = SessionStore::from_project_data_dir(&new_cfg.project_data_dir);
                sc.project_id = new_cfg.project_id.clone();
                sc.conversation_id = new_cfg.conversation_id.clone();
            }
            while let Ok(tx) = perm_rx.try_recv() { preplies.borrow_mut().push_back(tx); }
            let mut s = st.borrow_mut();
            s.apply_update(upd.clone());
            s.clone_metrics.tick_smooth();
            for item in s.drain_toasts() { ui2.toasts.show(item); }
            ui2.sync(&s);
            sync_focus(&ui2, &s);
        }
    });
    app.set_interval(Duration::from_millis(120), {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx| {
            let mut s = st.borrow_mut();
            let wiz_anim = s.wizard.bootstrapping || s.wizard.oauth_in_progress;
            let live_anim = s.companion_phase != CompanionPhase::Idle || s.pipeline_phase.is_active();
            if wiz_anim { s.wizard.spinner_tick = s.wizard.spinner_tick.wrapping_add(1); }
            if live_anim { s.spinner_tick = s.spinner_tick.wrapping_add(1); }
            if wiz_anim || live_anim { ui2.sync(&s); }
        }
    });

    {
        let c = cur_cfg.borrow();
        emit_tui_event(c.project_id.as_deref(), c.conversation_id.as_deref(), "tui_mounted", state.borrow().view, c.conversation_title.clone());
    }
    app.run().map_err(|e| anyhow::anyhow!("OpenTUI error: {e}"))?;
    let usage = session_usage.lock().map(|u| u.clone()).unwrap_or_default();
    let cfg_end = cur_cfg.borrow();
    let turns = state.borrow().chat_history.iter().filter(|e| e.line.starts_with("User:")).count();
    emit_tui_event(
        cfg_end.project_id.as_deref(), cfg_end.conversation_id.as_deref(), "tui_exit", state.borrow().view,
        format!("turns={turns} llm_calls={} cost=${:.4}", usage.llm_calls, usage.cost_usd),
    );
    print_exit_receipt(&ExitReceipt {
        project_name: &cfg_end.project_name, conv_title: &cfg_end.conversation_title,
        conv_id: cfg_end.conversation_id.as_deref(), elapsed: session_started.elapsed(), turns, usage: &usage,
    });
    Ok(())
}
