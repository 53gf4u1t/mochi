use crate::config::{MochiConfig, UserSettings};
use crate::llm::{MessageRole, ResponseItem};
use crate::orchestrator::{CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, load_history_file};
use crate::prompts::extract_json_value;
use crate::research::FACT_TOOL_PREFIX;
pub use crate::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_sessions::SessionsModal;
use crate::tui_state::{AppState, PendingEscalation};
use opentui::prelude::*;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct PendingPermissionView { pub paths: Vec<PathBuf>, pub command: String, pub reason: String }

#[derive(Debug, Clone, Copy)]
pub struct PaletteEntry { pub id: &'static str, pub label: &'static str, pub badge: &'static str }

const ALL_PALETTE: &[PaletteEntry] = &[
    PaletteEntry { id: "view_chat", label: "1 Chat — Orchestrator Zen Stream", badge: "VIEW" },
    PaletteEntry { id: "view_probes", label: "2 Probes — LivingLedger & Worktrees", badge: "VIEW" },
    PaletteEntry { id: "view_clone", label: "3 Clone — QLoRA Loss & RAG Telemetry", badge: "VIEW" },
    PaletteEntry { id: "view_settings", label: "4 Settings — Theme, Models & PERSONA", badge: "VIEW" },
    PaletteEntry { id: "setup", label: "Setup Wizard — API Key, Models & Runtime", badge: "SETUP" },
    PaletteEntry { id: "persona", label: "Edit PERSONA.md — Standing Preferences", badge: "EDIT" },
    PaletteEntry { id: "web_search", label: "Web Search — RustXNG & Research Model", badge: "WEB" },
    PaletteEntry { id: "extensions", label: "Extensions — Plugins, Skills & MCP Servers", badge: "EXT" },
    PaletteEntry { id: "toggle_decider", label: "Toggle Judge Decider (Decision API / LLM)", badge: "CONFIG" },
    PaletteEntry { id: "toggle_pause", label: "Pause / Resume Continuous Clone Trainer", badge: "CLONE" },
    PaletteEntry { id: "preset_feather", label: "Clone Preset: Feather (ultra-light default)", badge: "CLONE" },
    PaletteEntry { id: "preset_balanced", label: "Clone Preset: Balanced (medium GPU)", badge: "CLONE" },
    PaletteEntry { id: "preset_fast", label: "Clone Preset: Fast (max throughput)", badge: "CLONE" },
    PaletteEntry { id: "chat_new", label: "New Isolated Conversation", badge: "CHAT" },
    PaletteEntry { id: "sessions", label: "Sessions — Projects & Conversations", badge: "CHAT" },
    PaletteEntry { id: "escalation", label: "Open Pending Escalation Verdict Modal", badge: "JUDGE" },
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    ALL_PALETTE.iter().copied().filter(|e| e.label.to_ascii_lowercase().contains(&q) || e.badge.to_ascii_lowercase().contains(&q)).collect()
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    let key_status = settings.credential_for(settings.effective_primary_provider()).map(|c| format!("{} ready ({})", settings.provider_label(), c.summary()))
        .unwrap_or_else(|| "Credentials unset — run `mochi auth login` or press / then choose Setup Wizard".into());
    let mut lines = vec![format!("Project={} · Conv={} · {key_status}", config.project_name, config.conversation_title)];
    let items = load_history_file(&config.orchestrator_transcript_path());
    for (i, item) in items.iter().enumerate() {
        match item {
            ResponseItem::Reasoning { .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) || output.starts_with(FACT_TOOL_PREFIX) => continue,
            ResponseItem::FunctionCall { name, .. } if name == "ask_project_fact" => continue,
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))) => continue,
            ResponseItem::Message { role: MessageRole::User, content } => lines.push(format!("User: {content}")),
            ResponseItem::Message { role: MessageRole::Assistant, content } => lines.push(format!("Orch: {content}")),
            ResponseItem::Message { role: MessageRole::Developer, content } => lines.push(format!("Sys: {content}")),
            ResponseItem::FunctionCallOutput { output, .. } => lines.push(format!("User: {}", output.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(output))),
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments).ok().and_then(|v| v.get("question").and_then(|q| q.as_str()).map(str::to_string)).unwrap_or_else(|| arguments.clone());
                lines.push(format!("Orch: {q}"));
            }
        }
    }
    lines
}

fn overlay(app: &App, t: &Theme, z: i32, card: &View) -> View {
    View::new(app).absolute().position(Edge::All, 0).bg(t.backdrop())
        .justify(Justify::Center).align_items(Align::Center).z_index(z).visible(false).child(card)
}

fn card(app: &App, t: &Theme, title: &str, border: Color, w: u32, child: &Text) -> View {
    View::new(app).border(BorderStyle::Rounded).border_color(border).bg(t.mantle)
        .title(title).title_color(border).padding_x(2).padding_y(1).width(w).child(child)
}

/// All floating OpenTUI modals layered cleanly with Yoga centering & dimmed backdrops.
pub struct ModalsLayer {
    pub wizard_backdrop: View,
    pub wizard_panel: WizardPanel,
    pub sessions: SessionsModal,
    pub palette_backdrop: View,
    palette_query: Text,
    pub palette_list: Select,
    palette_empty: Text,
    esc_backdrop: View,
    esc_card: View,
    esc_body: Text,
    perm_backdrop: View,
    perm_body: Text,
    help_backdrop: View,
    err_backdrop: View,
    err_body: Text,
}

impl ModalsLayer {
    pub fn new(app: &App, t: &Theme) -> Self {
        let wizard_panel = WizardPanel::new(app, t, false);
        let wizard_backdrop = overlay(app, t, 140, &wizard_panel.root);
        let sessions = SessionsModal::new(app, t);

        let palette_query = Text::new(app, "").fg(t.text);
        let palette_list = Select::new(app).show_description(false).show_scroll_indicator(true).selected_colors(t.text, t.surface0).height(10);
        let palette_empty = Text::new(app, "  Press Enter to execute slash command directly").fg(t.subtext0).visible(false);
        let pal_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "Move"), ("Enter", "Run"), ("Esc", "Close")]));
        let pal_card = View::new(app).border(BorderStyle::Rounded).border_color(t.accent).bg(t.mantle)
            .title(" / Command Palette ").title_color(t.accent).padding_x(1).padding_y(1).gap(1).width(78).max_width(86)
            .child(&palette_query).child(&palette_list).child(&palette_empty).child(&pal_hint);
        let palette_backdrop = overlay(app, t, 130, &pal_card);

        let esc_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let esc_card = card(app, t, " Escalation ", t.accent, 88, &esc_body);
        let esc_backdrop = overlay(app, t, 115, &esc_card);

        let perm_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let perm_backdrop = overlay(app, t, 150, &card(app, t, " Sandbox Allowance Prompt ", t.red, 84, &perm_body));

        let mut help_sp = vec![
            "Mochi Keyboard Guide (Zero F-Keys · Safe Quit)\n\n".fg(t.accent).bold(),
            "  1 / 2 / 3 / 4  Switch views (Chat · Probes · Clone · Settings)\n  s              Open Projects & Conversations switcher\n  Esc / i        Toggle typing vs quick navigation in Chat\n  Tab            Switch Answer ↔ Reasoning Note (or pane focus)\n  Shift+Enter    Insert newline in multi-line Chat composer\n  ↑ / ↓          Pick AskQuestion options or navigate lists\n  /              Open floating Command & Action Palette\n  q twice (q×2)  Safe quit (prevents accidental misclicks)\n\n".fg(t.text),
        ];
        help_sp.extend(t.keycap_spans(&[("Esc / ?", "Close Help")]));
        let help_backdrop = overlay(app, t, 135, &card(app, t, " Help ", t.accent, 72, &Text::new(app, help_sp)));

        let err_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let err_backdrop = overlay(app, t, 110, &card(app, t, " Notice ", t.red, 76, &err_body));

        Self {
            wizard_backdrop, wizard_panel, sessions, palette_backdrop, palette_query, palette_list, palette_empty,
            esc_backdrop, esc_card, esc_body, perm_backdrop, perm_body, help_backdrop, err_backdrop, err_body,
        }
    }

    pub fn attach_to(&self, root: &View) {
        root.add(&self.err_backdrop).add(&self.esc_backdrop).add(&self.sessions.backdrop)
            .add(&self.palette_backdrop).add(&self.help_backdrop).add(&self.wizard_backdrop).add(&self.perm_backdrop);
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let mut shown = false;
        self.perm_backdrop.visible(s.pending_permission.is_some());
        if let Some(perm) = &s.pending_permission {
            shown = true;
            let mut sp: Vec<Span<'static>> = vec![
                "Sandbox blocked access outside Project / App Data / tmp\n".fg(t.red).bold(),
                format!("Reason: {} | Cmd: {}\n", perm.reason, perm.command).fg(t.text),
            ];
            for p in &perm.paths { sp.push(format!("  - {}\n", p.display()).fg(t.subtext1)); }
            sp.push("\n".into());
            sp.extend(t.keycap_spans(&[("y", "Once"), ("c", "Conv"), ("p", "Project"), ("n/Esc", "Deny")]));
            self.perm_body.set_text(sp);
        }

        let show_wiz = !shown && s.wizard.active;
        self.wizard_backdrop.visible(show_wiz);
        if show_wiz { shown = true; self.wizard_panel.sync(&s.wizard, t); }

        let show_help = !shown && s.help_open;
        self.help_backdrop.visible(show_help);
        if show_help { shown = true; }

        let show_pal = !shown && s.palette_open;
        self.palette_backdrop.visible(show_pal);
        if show_pal {
            shown = true;
            let matches = palette_entries(&s.palette_query);
            self.palette_query.set_text(vec![
                "/ ".fg(t.accent).bold(), format!("{}_", s.palette_query).fg(t.text),
                format!("   ({} matches · or type /new, /chats, /attach)", matches.len()).fg(t.overlay0),
            ]);
            if matches.is_empty() { self.palette_list.visible(false); self.palette_empty.visible(true); }
            else {
                self.palette_empty.visible(false);
                let rows: Vec<String> = matches.iter().map(|e| format!("{:<56} [{}]", e.label, e.badge)).collect();
                self.palette_list.options(rows.clone()).select(s.palette_cursor.min(rows.len().saturating_sub(1))).visible(true);
            }
        }

        if !shown && s.sessions.open { shown = true; self.sessions.sync(&s.sessions, t); } else { self.sessions.backdrop.visible(false); }

        let show_esc = !shown && s.pending_escalation.is_some() && !s.esc_deferred;
        self.esc_backdrop.visible(show_esc);
        if show_esc && let Some(esc) = &s.pending_escalation { shown = true; self.sync_escalation(esc, s, t); }

        let show_err = !shown && s.active_error.is_some();
        self.err_backdrop.visible(show_err);
        if show_err && let Some(err) = &s.active_error {
            let mut sp = vec![
                format!(" {} ", err.badge).fg(t.red).bg(t.surface0).bold(), "  ".into(),
                format!("{}\n\n", err.title).fg(t.text).bold(), format!("{}\n", err.detail).fg(t.subtext0),
                format!("{}\n\n", err.hint).fg(t.blue),
            ];
            sp.extend(t.keycap_spans(&[("Esc", "Dismiss")]));
            self.err_body.set_text(sp);
        }
    }

    fn sync_escalation(&self, esc: &PendingEscalation, s: &AppState, t: &Theme) {
        let kind = if esc.kind == "judge" { "Judge" } else { "Contradiction" };
        self.esc_card.title(format!(" {kind} Escalation · {}/{} ", esc.probe_name, esc.request_id));
        let v_line = if !s.esc_focus_note { format!("{}_", s.esc_verdict) } else { s.esc_verdict.clone() };
        let n_line = if s.esc_focus_note { format!("{}_", s.esc_note) } else { s.esc_note.clone() };
        let mut sp = vec![
            "Question  : ".fg(t.subtext0), format!("{}\n", esc.question).fg(t.text).bold(),
            "Context   : ".fg(t.subtext0), format!("{}\n", esc.contradiction).fg(t.subtext1),
            "Decider   : ".fg(t.subtext0), format!("{} ({:?})\n", s.settings.decider_model, s.settings.decider_kind).fg(t.blue),
            "On reply  : Logs to RAG + QLoRA, caches verdict, resumes WIP worktree directly.\n\n".fg(t.overlay0),
            "Verdict   › ".fg(if !s.esc_focus_note { t.accent } else { t.subtext0 }).bold(), format!("{v_line}\n").fg(t.text),
            "Reasoning › ".fg(if s.esc_focus_note { t.accent } else { t.subtext0 }).bold(), format!("{n_line}\n\n").fg(t.text),
        ];
        sp.extend(t.keycap_spans(&[("Tab", "Field"), ("Enter", "Submit"), ("Esc", "Defer")]));
        self.esc_body.set_text(sp);
    }
}
