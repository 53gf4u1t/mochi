use crate::archive::spawn_periodic_archive_sweeper;
use crate::banner::{ExitReceipt, print_exit_receipt};
use crate::system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals};
use crate::bg_worker::{BgMsg, SharedRag, spawn_background_pipeline_worker};
use crate::clone_trainer::spawn_continuous_clone_trainer;
use crate::config::{MochiConfig, ModelRole, UserSettings};
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::sandbox::{PermissionApprover, PermissionDecision};
use crate::session::SessionStore;
use crate::setup_wizard::{
    ProfileSubView, ProviderSubView, WizardAction, WizardStep, fetch_catalogs_for_providers,
    handle_inline_pane_key, handle_wizard_key_mod,
};
use crate::tui_dock::MAX_SLASH_ROWS;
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
    {
        let (tw, _) = app.size();
        state.borrow_mut().last_term_w = tw;
    }
    ui.sync(&state.borrow());
    app.on_resize({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, w, _| {
            st.borrow_mut().last_term_w = w;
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

    // Top bar & footer mouse interactions: brand -> Chat, pill tabs -> views, chips -> Permission/Escalation, folder -> Sessions, composer profile pill -> Profiles, footer help -> Help
    ui.brand.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.switch_view(ActiveView::Chat);
                s.chat_focus = ChatFocus::Composer;
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    for (idx, tab) in ui.nav_tabs.iter().enumerate() {
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        tab.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.switch_view(ActiveView::ALL[idx]);
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        });
    }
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
                    s.switch_view(ActiveView::Chat);
                    s.chat_focus = ChatFocus::EscalationVerdict;
                    ui2.sync(&s);
                    sync_focus(&ui2, &s);
                }
            }
        }
    });
    ui.header_folder.on_mouse({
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
    ui.composer_profile_pill.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.open_profile_modal(None);
                ui2.sync(&s);
                sync_focus(&ui2, &s);
            }
        }
    });
    ui.footer_help.on_mouse({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let mut s = st.borrow_mut();
                s.help_open = !s.help_open;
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
    ui.dock.question.other_row.on_mouse({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = {
                    let mut s = st.borrow_mut();
                    let other_idx = s
                        .pending_question
                        .as_ref()
                        .map(|q| q.options.len().min(crate::tui_dock::MAX_Q_OPTS - 1))
                        .unwrap_or(0);
                    s.click_question_option(other_idx)
                };
                dispatch_and_sync(&st, &ui2, &cb, cmd);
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
    ui.on_probe_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |idx| {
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

    // Settings view mouse & inline component bindings (zero Wizard detours!)
    for (idx, row) in ui.settings_view.sidebar_rows.iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = {
                    let mut s = st.borrow_mut();
                    s.settings_section = idx;
                    s.reset_inline_subview();
                    s.enter_settings_detail()
                };
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }
    ui.settings_view.config_pane.key_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, v| {
            st.borrow_mut().wizard.set_active_text_input(v.to_string());
        }
    });
    ui.settings_view.config_pane.picker.search_input.on_change({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |_cx, v| {
            let mut s = st.borrow_mut();
            s.wizard.picker.search = v.to_string();
            s.wizard.picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.settings_view.config_pane.picker.on_role_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |i| {
            let mut s = st.borrow_mut();
            s.wizard.picker.role = ModelRole::from_index(i);
            s.wizard.picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    for (idx, row) in ui.settings_view.general_row_views().into_iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                {
                    let mut s = st.borrow_mut();
                    s.settings_focus = SettingsFocus::Detail;
                    s.activate_general_setting(idx);
                }
                dispatch_and_sync(&st, &ui2, &cb, None);
            }
        });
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
                    let act = handle_inline_pane_key(
                        &mut s.wizard,
                        kind,
                        &mut hist,
                        KeyCode::Enter,
                        false,
                        kind == crate::config_panes::ConfigPaneKind::Clone,
                    );
                    s.chat_history = hist;
                    s.finish_inline_pane_action(act)
                } else {
                    None
                }
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    for (idx, row) in ui.settings_view.config_pane.option_row_views().into_iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                let cmd = {
                    let mut s = st.borrow_mut();
                    s.settings_focus = SettingsFocus::Detail;
                    if let Some(kind) = s.settings_inline_pane_kind() {
                        match kind {
                            crate::config_panes::ConfigPaneKind::Providers => {
                                if s.wizard.provider_view == ProviderSubView::List {
                                    s.wizard.provider_cursor = idx;
                                } else if s.wizard.provider_view == ProviderSubView::Configure {
                                    s.wizard.action_cursor = idx;
                                }
                            }
                            crate::config_panes::ConfigPaneKind::Profiles => {
                                if s.wizard.profile_view == ProfileSubView::List {
                                    s.wizard.profile_cursor = s.wizard.profile_list_window() + idx;
                                } else if s.wizard.profile_view == ProfileSubView::Configure {
                                    s.wizard.profile_action_cursor = idx;
                                }
                            }
                            crate::config_panes::ConfigPaneKind::Search => {
                                if s.wizard.search_view == ProviderSubView::List {
                                    s.wizard.search_cursor = idx;
                                } else if s.wizard.search_view == ProviderSubView::Configure {
                                    s.wizard.search_action_cursor = idx;
                                }
                            }
                            crate::config_panes::ConfigPaneKind::Extensions => s.wizard.ext_pane_cursor = idx,
                            crate::config_panes::ConfigPaneKind::Clone => s.wizard.clone_cursor = idx,
                            crate::config_panes::ConfigPaneKind::Runtime => {}
                        }
                        let mut hist = std::mem::take(&mut s.chat_history);
                        let act = handle_inline_pane_key(
                            &mut s.wizard,
                            kind,
                            &mut hist,
                            KeyCode::Enter,
                            kind == crate::config_panes::ConfigPaneKind::Profiles,
                            kind == crate::config_panes::ConfigPaneKind::Clone,
                        );
                        s.chat_history = hist;
                        s.finish_inline_pane_action(act)
                    } else {
                        None
                    }
                };
                dispatch_and_sync(&st, &ui2, &cb, cmd);
            }
        });
    }
    for (idx, row) in ui.settings_view.theme_row_views().into_iter().enumerate() {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                {
                    let mut s = st.borrow_mut();
                    s.settings_focus = SettingsFocus::Detail;
                    s.apply_theme_preset(idx);
                }
                dispatch_and_sync(&st, &ui2, &cb, None);
            }
        });
    }
    ui.settings_view.persona_editor.on_change({
        let st = Rc::clone(&state);
        move |_cx, txt| {
            st.borrow_mut().persona_text = txt.to_string();
        }
    });
    ui.settings_view.on_ext_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            {
                let mut s = st.borrow_mut();
                s.settings_focus = SettingsFocus::Detail;
                s.ext_cursor = idx;
                s.toggle_selected_extension();
            }
            dispatch_and_sync(&st, &ui2, &cb, None);
        }
    });
    for (tab_idx, tab_node) in [
        (0usize, &ui.settings_view.ext_tab_installed),
        (1usize, &ui.settings_view.ext_tab_sources),
    ] {
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        tab_node.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) {
                {
                    let mut s = st.borrow_mut();
                    s.settings_focus = SettingsFocus::Detail;
                    s.ext_subview = tab_idx;
                }
                dispatch_and_sync(&st, &ui2, &cb, None);
            }
        });
    }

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
    ui.modals.on_palette_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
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
    ui.workspace_rail.on_row_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            let cmd = {
                let mut s = st.borrow_mut();
                s.handle_workspace_tree_activate(idx)
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.workspace_rail.on_new_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move || {
            let cmd = {
                let s = st.borrow();
                let pid = s
                    .workspace_tree
                    .selected_project_id()
                    .or_else(|| s.project_id.clone());
                Some(UiCommand::ManageChat(match pid {
                    Some(project_id) => ChatUiAction::NewInProject { project_id },
                    None => ChatUiAction::New(None),
                }))
            };
            dispatch_and_sync(&st, &ui2, &cb, cmd);
        }
    });
    ui.progress_rail.on_probe_jump({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
            {
                let mut s = st.borrow_mut();
                s.progress_cursor = idx;
                s.probe_cursor = idx;
                s.switch_view(ActiveView::Probes);
            }
            dispatch_and_sync(&st, &ui2, &cb, None);
        }
    });
    ui.zoom_back_btn.on_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |_, _| {
            st.borrow_mut().exit_thread_zoom();
            dispatch_and_sync(&st, &ui2, &cb, None);
        }
    });
    ui.modals.sessions.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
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
    ui.modals.quick_picker.on_role_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |i| {
            let mut s = st.borrow_mut();
            if s.quick_picker.locked_role.is_none() {
                s.quick_picker.role = ModelRole::from_index(i);
                s.quick_picker.cursor = 0;
                ui2.sync(&s);
            }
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
    ui.modals.wizard_panel.pane.key_input.on_change({
        let st = Rc::clone(&state);
        move |_cx, v| {
            st.borrow_mut().wizard.set_active_text_input(v.to_string());
        }
    });
    ui.modals.wizard_panel.pane.picker.search_input.on_change({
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
    ui.modals.wizard_panel.pane.picker.on_role_click({
        let (st, ui2) = (Rc::clone(&state), Rc::clone(&ui));
        move |i| {
            let mut s = st.borrow_mut();
            s.wizard.picker.role = ModelRole::from_index(i);
            s.wizard.picker.cursor = 0;
            ui2.sync(&s);
        }
    });
    ui.modals.wizard_panel.pane.picker.on_item_click({
        let (st, ui2, cb) = (Rc::clone(&state), Rc::clone(&ui), Rc::clone(&on_cmd));
        move |idx| {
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
                        WizardStep::Extensions => s.wizard.ext_pane_cursor = idx,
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
        let (app_h, st, ui2, cb) = (
            app.clone(),
            Rc::clone(&state),
            Rc::clone(&ui),
            Rc::clone(&on_cmd),
        );
        move |cx, key| {
            // Windows-safe selection-first Ctrl+C: copy active selection instead of clearing or quitting
            if key.matches("ctrl+c")
                && let Some(sel) = app_h.selected_text()
                && !sel.trim().is_empty()
            {
                app_h.copy_to_clipboard(&sel);
                app_h.clear_selection();
                ui2.toasts.show(ToastItem::info("Copied selection"));
                cx.stop_propagation();
                return;
            }
            if key.code == KeyCode::Escape
                && ui2.toasts.is_visible()
                && !st.borrow().has_blocking_modal()
                && st.borrow().pending_permission.is_none()
            {
                ui2.toasts.dismiss();
                st.borrow_mut().active_error = None;
            }
            // Keyboard ScrollBox controls in Chat & Probes Executor Feed
            if !st.borrow().has_blocking_modal() {
                let (view, focus_feed) = {
                    let s = st.borrow();
                    (s.view, s.probes_focus_feed)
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
                let is_global = key.matches("ctrl+q")
                    || key.matches("ctrl+c")
                    || key.matches("ctrl+d")
                    || key.matches("ctrl+p")
                    || key.matches("ctrl+s")
                    || key.matches("ctrl+t")
                    || (key.modifiers.contains(Modifiers::CTRL)
                        && matches!(key.code, KeyCode::Char('/' | '_')))
                    || key.code == KeyCode::F(1)
                    || ((key.modifiers.contains(Modifiers::CTRL)
                        || key.modifiers.contains(Modifiers::ALT))
                        && matches!(key.code, KeyCode::Char('1' | '2' | '3' | '4')));
                let clean = !s.has_blocking_modal() && s.pending_permission.is_none();
                if s.palette_open {
                    (
                        true,
                        is_global
                            || matches!(
                                key.code,
                                KeyCode::Escape | KeyCode::Enter | KeyCode::Up | KeyCode::Down
                            ),
                    )
                } else if s.sessions.open && s.sessions.filtering {
                    (
                        true,
                        is_global || matches!(key.code, KeyCode::Escape | KeyCode::Enter),
                    )
                } else if s.wizard.active && s.wizard.is_editing_text() {
                    (
                        true,
                        is_global || matches!(key.code, KeyCode::Escape | KeyCode::Enter),
                    )
                } else if s.wizard.active && s.wizard.is_filtering_models() {
                    (
                        true,
                        is_global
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
                        is_global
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
                } else if clean && s.settings_is_editing_text() {
                    (
                        true,
                        is_global
                            || key.code == KeyCode::Escape
                            || (!s.editing_persona && key.code == KeyCode::Enter),
                    )
                } else if clean && s.settings_is_filtering_models() {
                    (
                        true,
                        is_global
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
                        is_global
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
                        is_global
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
                        is_global
                            || slash_nav
                            || empty_up
                            || matches!(key.code, KeyCode::Escape | KeyCode::Tab | KeyCode::BackTab),
                    )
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
            | ChatFocus::WorkspaceTree
            | ChatFocus::ProgressRail => {
                ui.brand.focus();
            }
        }
    } else if s.view == ActiveView::Settings {
        if s.editing_persona {
            ui.settings_view.persona_editor.focus();
        } else if s.settings_focus == SettingsFocus::Detail && s.settings_inline_pane_kind().is_some() {
            ui.settings_view.config_pane.focus_active(&s.wizard);
        }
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
    let bg_cancel = Arc::new(tokio::sync::Notify::new());
    let active_handles: Rc<RefCell<Vec<tokio::task::JoinHandle<()>>>> =
        Rc::new(RefCell::new(Vec::new()));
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
        let (cfg_rc, st_cmd, cp, ui_tx2, prx, ptx, srag, btx_rc, usage, rt2, preplies, comp_lock, bg_can, handles) = (
            Rc::clone(&cur_cfg),
            Rc::clone(&state),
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
            Arc::clone(&bg_cancel),
            Rc::clone(&active_handles),
        );
        move |cmd: UiCommand| {
            if let UiCommand::ReplyPermission(dec) = cmd {
                crate::system_log::emit(
                    cfg_rc.borrow().project_id.as_deref(),
                    cfg_rc.borrow().conversation_id.as_deref(),
                    SystemEventKind::TuiEvent {
                        action: "permission_reply".into(),
                        tab: format!("{:?}", st_cmd.borrow().view),
                        detail: format!("{dec:?}"),
                    },
                );
                if let Some(tx) = preplies.borrow_mut().pop_front() {
                    let _ = tx.send(dec);
                }
                return;
            }
            if matches!(cmd, UiCommand::CancelActiveWork) {
                crate::system_log::emit(
                    cfg_rc.borrow().project_id.as_deref(),
                    cfg_rc.borrow().conversation_id.as_deref(),
                    SystemEventKind::TuiEvent {
                        action: "cancel_active_work".into(),
                        tab: format!("{:?}", st_cmd.borrow().view),
                        detail: "user_cancelled".into(),
                    },
                );
                for h in handles.borrow_mut().drain(..) {
                    h.abort();
                }
                bg_can.notify_waiters();
                for tx in preplies.borrow_mut().drain(..) {
                    let _ = tx.send(PermissionDecision::Deny);
                }
                return;
            }
            let cfg_now = cfg_rc.borrow().clone();
            if btx_rc.borrow().is_none()
                && let Ok(s) = UserSettings::load_from(&cp)
                && let Some(chain) = ProviderChainClient::from_settings(&s, None)
            {
                let (btx, brx) = mpsc::unbounded_channel();
                let llm: Arc<dyn LlmClient> = Arc::new(
                    SystemLogLlmClient::with_shared(Arc::new(chain), Arc::clone(&usage))
                        .with_run_context(
                            std::time::Instant::now(),
                            cfg_now.executor_model.clone(),
                            cfg_now.conversation_dir.clone(),
                            cfg_now.project_id.clone(),
                            cfg_now.conversation_id.clone(),
                        ),
                );
                let approver: Arc<dyn PermissionApprover> = Arc::new(TuiPermissionApprover {
                    proxy: prx.clone(),
                    prompt_tx: ptx.clone(),
                    store: SessionStore::from_project_data_dir(&cfg_now.project_data_dir),
                    project_id: cfg_now.project_id.clone(),
                    conversation_id: cfg_now.conversation_id.clone(),
                });
                let _e = rt2.enter();
                spawn_background_pipeline_worker(
                    brx,
                    llm,
                    s,
                    cp.clone(),
                    Arc::clone(&usage),
                    approver,
                    ui_tx2.clone(),
                    Arc::clone(&bg_can),
                );
                *btx_rc.borrow_mut() = Some(btx);
            }
            let mut hs = handles.borrow_mut();
            hs.retain(|h| !h.is_finished());
            let jh = spawn_ui_command(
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
            hs.push(jh);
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
                crate::system_log::emit(
                    new_cfg.project_id.as_deref(),
                    new_cfg.conversation_id.as_deref(),
                    SystemEventKind::TuiEvent {
                        action: "conversation_loaded".into(),
                        tab: format!("{:?}", st.borrow().view),
                        detail: new_cfg.conversation_title.clone(),
                    },
                );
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

    crate::system_log::emit(
        cur_cfg.borrow().project_id.as_deref(),
        cur_cfg.borrow().conversation_id.as_deref(),
        SystemEventKind::TuiEvent {
            action: "tui_mounted".into(),
            tab: format!("{:?}", state.borrow().view),
            detail: cur_cfg.borrow().conversation_title.clone(),
        },
    );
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
    crate::system_log::emit(
        cfg_end.project_id.as_deref(),
        cfg_end.conversation_id.as_deref(),
        SystemEventKind::TuiEvent {
            action: "tui_exit".into(),
            tab: format!("{:?}", state.borrow().view),
            detail: format!("turns={turns} llm_calls={} cost=${:.4}", usage.llm_calls, usage.cost_usd),
        },
    );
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
