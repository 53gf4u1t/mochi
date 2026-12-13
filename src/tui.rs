use crate::archive::spawn_periodic_archive_sweeper;
use crate::banner::{ExitReceipt, print_exit_receipt};
use crate::bench_metrics::{CountingLlmClient, TokenUsageTotals};
use crate::bg_worker::{BgMsg, SharedRag, spawn_continuous_specifier_worker};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, ModelRole, UserSettings};
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::sandbox::{PermissionApprover, PermissionDecision};
use crate::session::SessionStore;
use crate::setup_wizard::{
    ProfileSubView, ProviderSubView, WizardAction, WizardStep, fetch_catalogs_for_providers,
    handle_wizard_key_mod,
};
use crate::tui_dock::MAX_SLASH_ROWS;
use crate::tui_runtime::{TuiPermissionApprover, spawn_ui_command};
use crate::tui_state::{
    ActiveView, AppState, ChatFocus, ChatUiAction, CompanionPhase, UiCommand, UiUpdate,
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

const PERM_DECISIONS: [PermissionDecision; 4] = [
    PermissionDecision::AllowOnce,
    PermissionDecision::AllowForConversation,
    PermissionDecision::AllowForProject,
    PermissionDecision::Deny,
];

fn dispatch_and_sync(
    st: &Rc<RefCell<AppState>>,
    ui: &Rc<MochiUi>,
    cb: &Rc<RefCell<dyn FnMut(UiCommand)>>,
    cmd: Option<UiCommand>,
) {
    let toasts = st.borrow_mut().drain_toasts();
    for item in toasts {
        ui.toasts.show(item);
    }
    {
        let s = st.borrow();
        ui.sync(&s);
        sync_focus(ui, &s);
    }
    if let Some(c) = cmd {
        (cb.borrow_mut())(c);
    }
}

/// Mounts the full Mochi OpenTUI interface onto `app` (used by both live `run_tui` and headless `TestApp`).
pub fn mount_mochi_ui(
    app: &App,
    state: Rc<RefCell<AppState>>,
    on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>>,
) -> Rc<MochiUi> {
    let ui = Rc::new(MochiUi::build(app, &state.borrow().theme));
    ui.sync(&state.borrow());
    app.on_resize({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, _, _| {
            ui2.sync(&st.borrow());
        }
    });

    // OpenCode-style "Copied to clipboard" toast on mouse text selection
    app.on_selection({
        let toasts = ui.toasts.clone();
        move |_cx, text| {
            if !text.trim().is_empty() {
                toasts.show(ToastItem::info("Copied to clipboard"));
            }
        }
    });

    // Top bar mouse interactions: brand -> Chat, tabs -> views, chips -> Permission/Escalation, session -> Sessions, probes -> Probes
    ui.brand.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.view = ActiveView::Chat;
                if s.chat_focus == ChatFocus::Nav {
                    s.chat_focus = ChatFocus::Composer;
                }
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.tabs.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, idx, _| {
            let mut s = st.borrow_mut();
            s.view = ActiveView::ALL[idx.min(3)];
            ui2.sync(&s);
            sync_focus(&ui2, &s);
        }
    });
    ui.perm_chip.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                if s.pending_permission.is_some() {
                    s.chat_focus = ChatFocus::Permission;
                    ui2.sync(&s);
                    sync_focus(&ui2, &s);
                }
            }
        }
    });
    ui.esc_chip.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                if s.pending_escalation.is_some() {
                    s.esc_deferred = false;
                    s.view = ActiveView::Chat;
                    s.chat_focus = ChatFocus::EscalationVerdict;
                    ui2.sync(&s);
                    sync_focus(&ui2, &s);
                }
            }
        }
    });
    ui.header_session.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                let (dd, pid, cid) = (s.data_dir.clone(), s.project_id.clone(), s.conv_id.clone());
                s.sessions
                    .open_and_refresh(&dd, pid.as_deref(), cid.as_deref());
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.header_probes.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.view = ActiveView::Probes;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });

    // Smooth ScrollBox + floating "Jump to latest" pill
    ui.chat_scroll.on_scroll({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| {
            let max_y = f64::from(
                (scroll.content_view().rect().height - scroll.wrapper_view().rect().height)
                    .max(0.0),
            );
            btn.visible(max_y > 1.0 && ev.position.1 + 1.5 < max_y);
        }
    });
    ui.jump_latest.on_mouse({
        let (scroll, btn) = (ui.chat_scroll.clone(), ui.jump_latest.clone());
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                scroll.scroll_to_bottom();
                btn.visible(false);
            }
        }
    });

    // Chat Inline Dock mouse & input bindings
    ui.dock.activity.root.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                if s.pipeline_phase.is_active() {
                    s.view = ActiveView::Probes;
                    ui2.sync(&s);
                    sync_focus(&ui2, &s);
                }
            }
        }
    });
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
    ui.dock.question.mini_bar.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.expand_question();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.question.hdr_minimize.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.minimize_question();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    for (idx, row) in ui.dock.question.opt_rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = st.borrow_mut().click_question_option(idx);
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }
    ui.dock.question.custom_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.chat_focus = ChatFocus::QuestionCustom;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.question.custom_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().question_custom = txt.to_string();
        }
    });
    ui.dock.question.note_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.chat_focus = ChatFocus::QuestionNote;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.question.note_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().note_input = txt.to_string();
        }
    });
    ui.dock.question.submit_btn.on_mouse({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = st.borrow_mut().submit_pending_question();
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        }
    });

    // Inline Permission Card rows (both in Chat AND cross-view compact bottom dock)
    for (idx, row) in ui.dock.permission.choice_rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = Some(st.borrow_mut().decide_permission(PERM_DECISIONS[idx]));
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }
    for (idx, row) in ui.global_perm.choice_rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = Some(st.borrow_mut().decide_permission(PERM_DECISIONS[idx]));
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }
    // Inline Provider Error Card rows (Switch provider & retry / Retry / Stop)
    for (idx, row) in ui.dock.provider_error.choice_rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = st.borrow_mut().resolve_provider_error(idx);
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }

    // Inline Escalation Card bindings
    ui.dock.escalation.verdict_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.esc_focus_note = false;
                s.chat_focus = ChatFocus::EscalationVerdict;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.escalation.note_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.esc_focus_note = true;
                s.chat_focus = ChatFocus::EscalationNote;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.escalation.verdict_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().esc_verdict = txt.to_string();
        }
    });
    ui.dock.escalation.note_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().esc_note = txt.to_string();
        }
    });
    ui.dock.escalation.defer_btn.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.defer_escalation();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.dock.escalation.submit_btn.on_mouse({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = st.borrow_mut().submit_escalation();
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        }
    });

    // Inline `/` Slash Popover row clicks
    for (row_idx, row) in ui.dock.slash.rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = {
                    let mut s = st.borrow_mut();
                    let matches = s.slash_matches();
                    let cur = s.slash_cursor.min(matches.len().saturating_sub(1));
                    let start = if cur >= MAX_SLASH_ROWS {
                        cur + 1 - MAX_SLASH_ROWS
                    } else {
                        0
                    };
                    s.execute_slash_entry(start + row_idx)
                };
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }

    // Permanent Bottom Chat Composer bindings
    ui.ans_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                if s.active_question_expanded() {
                    s.question_minimized = true;
                }
                s.chat_focus = ChatFocus::Composer;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.ans_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| {
            let mut s = st.borrow_mut();
            let was_empty = s.input.is_empty();
            s.input = txt.to_string();
            if s.input.is_empty() || (was_empty && s.input.starts_with('/')) {
                s.slash_dismissed = false;
            }
            if s.input.starts_with('/') {
                s.slash_cursor = 0;
            }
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
                    let idx = s
                        .slash_cursor
                        .min(s.slash_matches().len().saturating_sub(1));
                    s.execute_slash_entry(idx)
                } else {
                    s.submit_chat_input()
                }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });

    // Probes view mouse bindings
    ui.probe_table_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.probes_focus_feed = false;
                ui2.sync(&s);
            }
        }
    });
    ui.probe_table.on_select({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, idx| {
            let mut s = st.borrow_mut();
            s.probes_focus_feed = false;
            s.probe_cursor = idx;
            ui2.sync(&s);
        }
    });
    ui.feed_box.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.probes_focus_feed = true;
                ui2.sync(&s);
            }
        }
    });

    // Settings view mouse & input bindings
    ui.settings_view.rail.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, idx, _| {
            let mut s = st.borrow_mut();
            s.settings_section = idx.min(7);
            s.settings_focus_ext = false;
            ui2.sync(&s);
            sync_focus(&ui2, &s);
        }
    });
    ui.settings_view.persona_editor.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().persona_text = txt.to_string();
        }
    });
    ui.settings_view.ext_table.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx| {
            {
                let mut s = st.borrow_mut();
                s.settings_focus_ext = true;
                s.ext_cursor = idx;
                s.toggle_selected_extension();
            }
            dispatch_and_sync(&st, &ui2, &cb, None);
        }
    });

    // Modals mouse & input bindings (Command Palette, Sessions, Help, Setup Wizard)
    ui.modals.palette_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| {
            let mut s = st.borrow_mut();
            s.palette_query = txt.to_string();
            s.palette_cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.modals.palette_list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.palette_cursor = idx;
                s.submit_palette_selection()
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.modals.palette_backdrop.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.palette_open = false;
                s.palette_query.clear();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.modals.sessions.filter_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, txt| {
            let mut s = st.borrow_mut();
            s.sessions.filter = txt.to_string();
            s.sessions.cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.modals.sessions.list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| {
            let cmd = {
                let mut s = st.borrow_mut();
                let picked = s
                    .sessions
                    .filtered_items()
                    .get(idx)
                    .map(|it| (it.project_id.clone(), it.conv_id.clone()));
                if let Some((pid, cid)) = picked {
                    s.sessions.open = false;
                    Some(UiCommand::ManageChat(ChatUiAction::SwitchProjectConv {
                        project_id: pid,
                        conv_id: cid,
                    }))
                } else {
                    None
                }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.modals.sessions.backdrop.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.sessions.open = false;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.modals.help_backdrop.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.help_open = false;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });

    // Shared Quick Model Picker modal bindings (Settings -> Models & Error Recovery -> Change <Role> model)
    ui.modals.quick_picker.search_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, v| {
            let mut s = st.borrow_mut();
            s.quick_picker.search = v.to_string();
            s.quick_picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.modals.quick_picker.role_tabs.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, i, _| {
            let mut s = st.borrow_mut();
            if s.quick_picker.locked_role.is_none() {
                s.quick_picker.role = ModelRole::from_index(i);
                s.quick_picker.cursor = 0;
                ui2.sync(&s);
            }
        }
    });
    ui.modals.quick_picker.list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.quick_picker.cursor = idx;
                let act = s.quick_picker.confirm_selection();
                s.finish_quick_picker_action(act)
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.modals.quick_picker_backdrop.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.quick_picker_open = false;
                s.quick_picker_retry = None;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });

    // Profile Switcher modal bindings
    ui.modals.profile_list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| {
            let cmd = st.borrow_mut().apply_profile_at(idx);
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.modals.profile_backdrop.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.profile_modal_open = false;
                s.profile_retry = None;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });

    // Setup Wizard mouse & input bindings
    ui.modals.wizard_panel.key_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, v| {
            st.borrow_mut().wizard.set_active_text_input(v.to_string());
        }
    });
    ui.modals.wizard_panel.picker.search_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, v| {
            let mut s = st.borrow_mut();
            s.wizard.picker.search = v.to_string();
            s.wizard.picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    for (idx, pill) in ui.modals.wizard_panel.step_pills.iter().enumerate() {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        pill.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.wizard.step = WizardStep::ALL[idx];
                s.wizard.provider_view = ProviderSubView::List;
                s.wizard.profile_view = ProfileSubView::List;
                s.wizard.search_view = ProviderSubView::List;
                s.wizard.reset_picker_to_active_profile();
                ui2.sync(&s);
                ui2.modals.wizard_panel.focus_active(&s.wizard);
            }
        });
    }
    ui.modals.wizard_panel.picker.role_tabs.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, i, _| {
            let mut s = st.borrow_mut();
            s.wizard.picker.role = ModelRole::from_index(i);
            s.wizard.picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.modals.wizard_panel.picker.list.on_select({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, idx, _| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.wizard.picker.cursor = idx;
                let mut hist = std::mem::take(&mut s.chat_history);
                let act = handle_wizard_key_mod(
                    &mut s.wizard,
                    &mut hist,
                    KeyCode::Enter,
                    Modifiers::NONE,
                );
                s.chat_history = hist;
                if matches!(act, WizardAction::FetchCatalog) {
                    Some(UiCommand::FetchCatalog(s.wizard.catalog_providers()))
                } else {
                    None
                }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    for (idx, row) in ui
        .modals
        .wizard_panel
        .option_row_views()
        .into_iter()
        .enumerate()
    {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = {
                    let mut s = st.borrow_mut();
                    match s.wizard.step {
                        WizardStep::ProviderKey
                            if s.wizard.provider_view == ProviderSubView::List =>
                        {
                            s.wizard.provider_cursor = idx
                        }
                        WizardStep::ProviderKey
                            if s.wizard.provider_view == ProviderSubView::Configure =>
                        {
                            s.wizard.action_cursor = idx
                        }
                        WizardStep::Profiles if s.wizard.profile_view == ProfileSubView::List => {
                            s.wizard.profile_cursor = s.wizard.profile_list_window() + idx
                        }
                        WizardStep::Profiles
                            if s.wizard.profile_view == ProfileSubView::Configure =>
                        {
                            s.wizard.profile_action_cursor = idx
                        }
                        WizardStep::Search if s.wizard.search_view == ProviderSubView::List => {
                            s.wizard.search_cursor = idx
                        }
                        WizardStep::Search
                            if s.wizard.search_view == ProviderSubView::Configure =>
                        {
                            s.wizard.search_action_cursor = idx
                        }
                        WizardStep::CloneTune => s.wizard.clone_cursor = idx,
                        _ => {}
                    }
                    let mut hist = std::mem::take(&mut s.chat_history);
                    let act = handle_wizard_key_mod(
                        &mut s.wizard,
                        &mut hist,
                        KeyCode::Enter,
                        Modifiers::NONE,
                    );
                    s.chat_history = hist;
                    match act {
                        WizardAction::StartBootstrap => Some(UiCommand::RunSetupBootstrap),
                        WizardAction::StartOAuthLogin => Some(UiCommand::RunOAuthLogin {
                            cancel: s.wizard.oauth_cancel.clone().unwrap_or_else(|| {
                                Arc::new(std::sync::atomic::AtomicBool::new(false))
                            }),
                        }),
                        WizardAction::FetchCatalog => {
                            Some(UiCommand::FetchCatalog(s.wizard.catalog_providers()))
                        }
                        _ => None,
                    }
                };
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }

    // Unified Keyboard Capture Routing
    app.on_key_capture({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |cx, key| {
            if key.code == KeyCode::Escape
                && ui2.toasts.is_visible()
                && !st.borrow().has_blocking_modal()
                && st.borrow().pending_permission.is_none()
            {
                ui2.toasts.dismiss();
                st.borrow_mut().active_error = None;
            }
            // Keyboard ScrollBox controls in Chat & Probes Executor Feed (works even while Question/Permission/Escalation docked!)
            if !st.borrow().has_blocking_modal() {
                let (view, chat_focus, focus_feed) = {
                    let s = st.borrow();
                    (s.view, s.chat_focus, s.probes_focus_feed)
                };
                if view == ActiveView::Chat {
                    match key.code {
                        KeyCode::PageUp => {
                            ui2.chat_scroll.perform(ScrollAction::PageUp);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::PageDown => {
                            ui2.chat_scroll.perform(ScrollAction::PageDown);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::Home if chat_focus == ChatFocus::Nav => {
                            ui2.chat_scroll.scroll_to(0.0, 0.0);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::End if chat_focus == ChatFocus::Nav => {
                            ui2.chat_scroll.scroll_to_bottom();
                            ui2.jump_latest.visible(false);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::Up | KeyCode::Char('k') if chat_focus == ChatFocus::Nav => {
                            ui2.chat_scroll.perform(ScrollAction::Up);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::Down | KeyCode::Char('j') if chat_focus == ChatFocus::Nav => {
                            ui2.chat_scroll.perform(ScrollAction::Down);
                            cx.stop_propagation();
                            return;
                        }
                        _ => {}
                    }
                } else if view == ActiveView::Probes
                    && focus_feed
                    && st.borrow().pending_permission.is_none()
                {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            ui2.feed_scroll.perform(ScrollAction::Up);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            ui2.feed_scroll.perform(ScrollAction::Down);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::PageUp => {
                            ui2.feed_scroll.perform(ScrollAction::PageUp);
                            cx.stop_propagation();
                            return;
                        }
                        KeyCode::PageDown => {
                            ui2.feed_scroll.perform(ScrollAction::PageDown);
                            cx.stop_propagation();
                            return;
                        }
                        _ => {}
                    }
                }
            }

            // Decide whether native focused OpenTUI Input/Textarea should consume typing keystrokes directly
            let (pass_native, should_intercept) = {
                let s = st.borrow();
                let is_ctrl_c = key.matches("ctrl+c");
                let is_ctrl_p = key.matches("ctrl+p");
                let clean =
                    !s.has_blocking_modal() && !s.quit_armed && s.pending_permission.is_none();
                if s.palette_open {
                    (
                        true,
                        is_ctrl_c
                            || is_ctrl_p
                            || matches!(
                                key.code,
                                KeyCode::Escape | KeyCode::Enter | KeyCode::Up | KeyCode::Down
                            ),
                    )
                } else if s.sessions.open && s.sessions.filtering {
                    (
                        true,
                        is_ctrl_c
                            || is_ctrl_p
                            || matches!(key.code, KeyCode::Escape | KeyCode::Enter),
                    )
                } else if s.wizard.active && s.wizard.is_editing_text() {
                    (
                        true,
                        is_ctrl_c || matches!(key.code, KeyCode::Escape | KeyCode::Enter),
                    )
                } else if s.wizard.active && s.wizard.is_filtering_models() {
                    (
                        true,
                        is_ctrl_c
                            || matches!(
                                key.code,
                                KeyCode::Escape
                                    | KeyCode::Enter
                                    | KeyCode::Tab
                                    | KeyCode::BackTab
                                    | KeyCode::Up
                                    | KeyCode::Down
                            ),
                    )
                } else if s.quick_picker_open {
                    (
                        true,
                        is_ctrl_c
                            || matches!(
                                key.code,
                                KeyCode::Escape
                                    | KeyCode::Enter
                                    | KeyCode::Tab
                                    | KeyCode::BackTab
                                    | KeyCode::Up
                                    | KeyCode::Down
                            ),
                    )
                } else if clean
                    && s.view == ActiveView::Chat
                    && s.pending_escalation.is_some()
                    && !s.esc_deferred
                {
                    (
                        true,
                        is_ctrl_c
                            || is_ctrl_p
                            || matches!(
                                key.code,
                                KeyCode::Escape | KeyCode::Enter | KeyCode::Tab | KeyCode::BackTab
                            ),
                    )
                } else if clean
                    && s.view == ActiveView::Chat
                    && matches!(
                        s.chat_focus,
                        ChatFocus::QuestionCustom | ChatFocus::QuestionNote
                    )
                {
                    (
                        true,
                        is_ctrl_c
                            || is_ctrl_p
                            || matches!(
                                key.code,
                                KeyCode::Escape
                                    | KeyCode::Enter
                                    | KeyCode::Tab
                                    | KeyCode::BackTab
                                    | KeyCode::Up
                            ),
                    )
                } else if clean && s.view == ActiveView::Chat && s.chat_focus == ChatFocus::Composer
                {
                    let slash_nav = s.slash_popover_open()
                        && matches!(
                            key.code,
                            KeyCode::Up
                                | KeyCode::Down
                                | KeyCode::Tab
                                | KeyCode::Enter
                                | KeyCode::Escape
                        );
                    let empty_up = s.input.is_empty()
                        && s.pending_question.is_some()
                        && key.code == KeyCode::Up;
                    (
                        true,
                        is_ctrl_c
                            || is_ctrl_p
                            || slash_nav
                            || empty_up
                            || matches!(
                                key.code,
                                KeyCode::Escape | KeyCode::Tab | KeyCode::BackTab
                            ),
                    )
                } else if clean && s.view == ActiveView::Settings && s.editing_persona {
                    (true, is_ctrl_c || is_ctrl_p || key.code == KeyCode::Escape)
                } else {
                    (false, true)
                }
            };
            if pass_native && !should_intercept {
                return;
            }

            let (cmd, toasts, should_quit) = {
                let mut s = st.borrow_mut();
                let cmd = s.handle_key(key.code, key.modifiers);
                let toasts = s.drain_toasts();
                (cmd, toasts, s.should_quit)
            };
            if should_quit {
                cx.quit();
                return;
            }
            for item in toasts {
                ui2.toasts.show(item);
            }
            {
                let s = st.borrow();
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
            if let Some(c) = cmd {
                (cb.borrow_mut())(c);
            }
            cx.stop_propagation();
        }
    });
    sync_focus(&ui, &state.borrow());
    ui
}

fn sync_focus(ui: &MochiUi, s: &AppState) {
    if s.wizard.active {
        ui.modals.wizard_panel.focus_active(&s.wizard);
        return;
    }
    if s.quick_picker_open {
        ui.modals.quick_picker.search_input.focus();
        return;
    }
    if s.profile_modal_open {
        ui.modals.profile_list.focus();
        return;
    }
    if s.palette_open {
        ui.modals.palette_input.focus();
        return;
    }
    if s.sessions.open && s.sessions.filtering {
        ui.modals.sessions.filter_input.focus();
        return;
    }
    if s.has_blocking_modal() || s.pending_permission.is_some() {
        return;
    }
    if s.view == ActiveView::Chat {
        if s.pending_escalation.is_some() && !s.esc_deferred {
            if s.esc_focus_note {
                ui.dock.escalation.note_input.focus();
            } else {
                ui.dock.escalation.verdict_input.focus();
            }
            return;
        }
        match s.chat_focus {
            ChatFocus::Composer => {
                ui.ans_input.focus();
            }
            ChatFocus::QuestionCustom => {
                ui.dock.question.custom_input.focus();
            }
            ChatFocus::QuestionNote => {
                ui.dock.question.note_input.focus();
            }
            ChatFocus::EscalationVerdict => {
                ui.dock.escalation.verdict_input.focus();
            }
            ChatFocus::EscalationNote => {
                ui.dock.escalation.note_input.focus();
            }
            ChatFocus::QuestionOptions
            | ChatFocus::Permission
            | ChatFocus::ProviderError
            | ChatFocus::Nav => {
                ui.tabs.focus();
            }
        }
    } else if s.view == ActiveView::Settings && s.editing_persona {
        ui.settings_view.persona_editor.focus();
    }
}

pub async fn run_tui(
    config: MochiConfig,
    settings: UserSettings,
    config_path: PathBuf,
) -> Result<()> {
    let rt = tokio::runtime::Handle::current();
    tokio::task::block_in_place(move || run_tui_sync(config, settings, config_path, rt))
}

fn run_tui_sync(
    config: MochiConfig,
    settings: UserSettings,
    config_path: PathBuf,
    rt: tokio::runtime::Handle,
) -> Result<()> {
    let session_started = std::time::Instant::now();
    let session_usage = Arc::new(Mutex::new(TokenUsageTotals::default()));
    let state = Rc::new(RefCell::new(AppState::from_config(
        &config,
        &settings,
        config_path.clone(),
    )));
    let cur_cfg = Rc::new(RefCell::new(config.clone()));
    let app = App::new(
        AppOptions::default()
            .with_title("Mochi")
            .with_theme(state.borrow().theme.to_opentui_theme()),
    )
    .map_err(|e| anyhow::anyhow!("OpenTUI init failed: {e}"))?;
    let proxy = app.proxy();

    let (perm_tx, mut perm_rx) = mpsc::unbounded_channel::<oneshot::Sender<PermissionDecision>>();
    let pending_replies: Rc<RefCell<VecDeque<oneshot::Sender<PermissionDecision>>>> =
        Rc::new(RefCell::new(VecDeque::new()));
    let companion_lock: Arc<AsyncMutex<()>> = Arc::new(AsyncMutex::new(()));
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let bg_spec_tx: Rc<RefCell<Option<mpsc::UnboundedSender<BgMsg>>>> = Rc::new(RefCell::new(None));
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();
    let proxy_ui = proxy.clone();
    rt.spawn(async move {
        while let Some(u) = ui_rx.recv().await {
            if proxy_ui.send(u).is_err() {
                break;
            }
        }
    });

    let _guard_enter = rt.enter();
    spawn_periodic_archive_sweeper(
        UserSettings::data_dir(),
        config.project_id.clone(),
        config.conversation_id.clone(),
    );
    let (cat_px, init_provs) = (proxy.clone(), state.borrow().wizard.catalog_providers());
    rt.spawn(async move {
        let models = fetch_catalogs_for_providers(&init_provs).await;
        if !models.is_empty() {
            let _ = cat_px.send(UiUpdate::SetupCatalogLoaded(models));
        }
    });
    let (tune_tx, mut tune_rx) = mpsc::unbounded_channel();
    let _clone_trainer = spawn_continuous_clone_trainer(
        UserSettings::data_dir(),
        config.training_jsonl_path(),
        config.clone_model.clone(),
        settings.clone_tune.clone(),
        tune_tx,
    );
    let proxy_tune = proxy.clone();
    rt.spawn(async move {
        while let Some(ev) = tune_rx.recv().await {
            if proxy_tune.send(UiUpdate::CloneTuneUpdate(ev)).is_err() {
                break;
            }
        }
    });

    let on_cmd: Rc<RefCell<dyn FnMut(UiCommand)>> = Rc::new(RefCell::new({
        let (cfg_rc, cp, ui_tx2, prx, ptx, srag, btx_rc, usage, rt2, preplies, comp_lock) = (
            Rc::clone(&cur_cfg),
            config_path.clone(),
            ui_tx.clone(),
            proxy.clone(),
            perm_tx.clone(),
            Arc::clone(&shared_rag),
            Rc::clone(&bg_spec_tx),
            Arc::clone(&session_usage),
            rt.clone(),
            Rc::clone(&pending_replies),
            Arc::clone(&companion_lock),
        );
        move |cmd: UiCommand| {
            if let UiCommand::ReplyPermission(dec) = cmd {
                if let Some(tx) = preplies.borrow_mut().pop_front() {
                    let _ = tx.send(dec);
                }
                return;
            }
            let cfg_now = cfg_rc.borrow().clone();
            if btx_rc.borrow().is_none()
                && let Ok(s) = UserSettings::load_from(&cp)
                && let Some(chain) = ProviderChainClient::from_settings_in_workspace(
                    &s,
                    None,
                    &cfg_now.workspace_dir,
                )
            {
                let (btx, brx) = mpsc::unbounded_channel();
                let llm: Arc<dyn LlmClient> = Arc::new(CountingLlmClient::with_shared(
                    Arc::new(chain),
                    Arc::clone(&usage),
                ));
                let approver: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
                    proxy: prx.clone(),
                    prompt_tx: ptx.clone(),
                    store: SessionStore::from_project_data_dir(&cfg_now.project_data_dir),
                    project_id: cfg_now.project_id.clone(),
                    conversation_id: cfg_now.conversation_id.clone(),
                });
                let _e = rt2.enter();
                spawn_continuous_specifier_worker(
                    brx,
                    llm,
                    s,
                    cp.clone(),
                    Arc::clone(&usage),
                    approver,
                    ui_tx2.clone(),
                );
                *btx_rc.borrow_mut() = Some(btx);
            }
            spawn_ui_command(
                &rt2,
                cmd,
                cfg_now,
                cp.clone(),
                prx.clone(),
                Arc::clone(&srag),
                btx_rc.borrow().clone(),
                Arc::clone(&usage),
                Arc::clone(&comp_lock),
            );
        }
    }));

    let ui = mount_mochi_ui(&app, Rc::clone(&state), on_cmd);
    app.on_message({
        let (st, ui2, cfg_rc, preplies) = (
            Rc::clone(&state),
            Rc::clone(&ui),
            Rc::clone(&cur_cfg),
            Rc::clone(&pending_replies),
        );
        move |_cx, upd: &UiUpdate| {
            if let UiUpdate::ConversationLoaded {
                config: new_cfg, ..
            } = upd
            {
                *cfg_rc.borrow_mut() = (**new_cfg).clone();
            }
            while let Ok(tx) = perm_rx.try_recv() {
                preplies.borrow_mut().push_back(tx);
            }
            let mut s = st.borrow_mut();
            s.apply_update(upd.clone());
            s.clone_metrics.tick_smooth();
            let toasts = s.drain_toasts();
            for item in toasts {
                ui2.toasts.show(item);
            }
            ui2.sync(&s);
            sync_focus(&ui2, &s);
        }
    });
    // 120ms tick animates Activity Strip spinner & elapsed timer when Companion or Pipeline is active (0 work when idle)
    app.set_interval(Duration::from_millis(120), {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx| {
            let mut s = st.borrow_mut();
            let wiz_anim = s.wizard.bootstrapping || s.wizard.oauth_in_progress;
            let live_anim =
                s.companion_phase != CompanionPhase::Idle || s.pipeline_phase.is_active();
            if wiz_anim {
                s.wizard.spinner_tick = s.wizard.spinner_tick.wrapping_add(1);
            }
            if live_anim {
                s.spinner_tick = s.spinner_tick.wrapping_add(1);
            }
            if wiz_anim || live_anim {
                ui2.sync(&s);
            }
        }
    });

    app.run()
        .map_err(|e| anyhow::anyhow!("OpenTUI error: {e}"))?;
    let usage = session_usage.lock().map(|u| u.clone()).unwrap_or_default();
    let cfg_end = cur_cfg.borrow();
    let turns = state
        .borrow()
        .chat_history
        .iter()
        .filter(|l| l.starts_with("User:"))
        .count();
    print_exit_receipt(&ExitReceipt {
        project_name: &cfg_end.project_name,
        conv_title: &cfg_end.conversation_title,
        conv_id: cfg_end.conversation_id.as_deref(),
        elapsed: session_started.elapsed(),
        turns,
        usage: &usage,
    });
    Ok(())
}
