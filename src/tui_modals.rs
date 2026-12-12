use crate::config::{MochiConfig, UserSettings};
use crate::llm::{MessageRole, ResponseItem};
use crate::companion::{CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, load_history_file};
use crate::prompts::extract_json_value;
use crate::research::FACT_TOOL_PREFIX;
pub use crate::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key, handle_wizard_key_mod};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_sessions::SessionsModal;
use crate::tui_state::{AppState, PendingEscalation};
use opentui::prelude::*;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct PendingPermissionView { pub paths: Vec<PathBuf>, pub command: String, pub reason: String }

#[derive(Debug, Clone, Copy)]
pub struct PaletteEntry { pub id: &'static str, pub label: &'static str, pub badge: &'static str, pub hint: &'static str }

const ALL_PALETTE: &[PaletteEntry] = &[
    PaletteEntry { id: "view_chat", label: "Chat — Companion Zen Stream", badge: "VIEW", hint: "1" },
    PaletteEntry { id: "view_probes", label: "Probes — LivingLedger & Worktrees", badge: "VIEW", hint: "2" },
    PaletteEntry { id: "view_clone", label: "Clone — QLoRA Loss & RAG Telemetry", badge: "VIEW", hint: "3" },
    PaletteEntry { id: "view_settings", label: "Settings — Theme, Models & PERSONA", badge: "VIEW", hint: "4" },
    PaletteEntry { id: "setup", label: "Setup Wizard — Providers, Keys & Runtime", badge: "SETUP", hint: "" },
    PaletteEntry { id: "persona", label: "Edit PERSONA.md — Standing Preferences", badge: "EDIT", hint: "" },
    PaletteEntry { id: "web_search", label: "Web Search — RustXNG & Research Model", badge: "WEB", hint: "" },
    PaletteEntry { id: "extensions", label: "Extensions — Plugins, Skills & MCP", badge: "EXT", hint: "" },
    PaletteEntry { id: "toggle_decider", label: "Toggle Judge Decider (Decision API / LLM)", badge: "CONFIG", hint: "" },
    PaletteEntry { id: "toggle_pause", label: "Pause / Resume Continuous Clone Trainer", badge: "CLONE", hint: "p" },
    PaletteEntry { id: "preset_feather", label: "Clone Preset: Feather (ultra-light default)", badge: "CLONE", hint: "f" },
    PaletteEntry { id: "preset_balanced", label: "Clone Preset: Balanced (medium GPU)", badge: "CLONE", hint: "b" },
    PaletteEntry { id: "preset_fast", label: "Clone Preset: Fast (max throughput)", badge: "CLONE", hint: "" },
    PaletteEntry { id: "chat_new", label: "New Isolated Conversation", badge: "CHAT", hint: "/new" },
    PaletteEntry { id: "sessions", label: "Sessions — Projects & Conversations", badge: "CHAT", hint: "s" },
    PaletteEntry { id: "escalation", label: "Open Pending Escalation Verdict Modal", badge: "JUDGE", hint: "e" },
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    ALL_PALETTE.iter().copied().filter(|e| e.label.to_ascii_lowercase().contains(&q) || e.badge.to_ascii_lowercase().contains(&q)).collect()
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    let mut lines = Vec::new();
    if settings.credential_for(settings.effective_primary_provider()).is_none() {
        lines.push("No enabled provider credentials — press / and open Setup Wizard.".into());
    }
    let items = load_history_file(&config.companion_transcript_path());
    for (i, item) in items.iter().enumerate() {
        match item {
            ResponseItem::Reasoning { .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) || output.starts_with(FACT_TOOL_PREFIX) => continue,
            ResponseItem::FunctionCall { name, .. } if name == "ask_project_fact" => continue,
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))) => continue,
            ResponseItem::Message { role: MessageRole::User, content } => lines.push(format!("User: {content}")),
            ResponseItem::Message { role: MessageRole::Assistant, content } => lines.push(format!("Comp: {content}")),
            ResponseItem::Message { role: MessageRole::Developer, content } => lines.push(format!("Sys: {content}")),
            ResponseItem::FunctionCallOutput { output, .. } => lines.push(format!("User: {}", output.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(output))),
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments).ok().and_then(|v| v.get("question").and_then(|q| q.as_str()).map(str::to_string)).unwrap_or_else(|| arguments.clone());
                lines.push(format!("Comp: {q}"));
            }
        }
    }
    lines
}

fn overlay(app: &App, t: &Theme, z: i32, card: &View) -> View {
    View::new(app).absolute().position(Edge::All, 0).bg(t.backdrop())
        .justify(Justify::Center).align_items(Align::Center).z_index(z).visible(false).child(card)
}

fn tonal_card(app: &App, t: &Theme, stripe: Option<Color>, max_w: u32) -> View {
    let v = View::new(app).bg(t.mantle).padding_x(4).padding_y(2).gap(1).width(Length::percent(86.0)).max_width(max_w);
    match stripe { Some(c) => v.border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(c), None => v }
}

fn modal_header(app: &App, t: &Theme, title: &str, subtitle: &str, col: Color) -> (View, Text) {
    let title_t = Text::new(app, title).fg(col).bold();
    let sub_t = Text::new(app, subtitle).fg(t.subtext0).wrap(WrapMode::Word);
    let hdr = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&title_t).child(&sub_t);
    (hdr, title_t)
}

/// All floating OpenTUI dialogs (responsive OpenCode-style Command Palette + Sessions + Escalation + Wizard).
pub struct ModalsLayer {
    app: App,
    pub wizard_backdrop: View,
    pub wizard_panel: WizardPanel,
    pub sessions: SessionsModal,
    pub palette_backdrop: View,
    pub palette_input: Input,
    pub palette_list: Select,
    palette_empty: Text,
    esc_backdrop: View,
    esc_title: Text,
    esc_body: Text,
    esc_verdict_box: View,
    pub esc_verdict_input: Input,
    esc_note_box: View,
    pub esc_note_input: Input,
    perm_backdrop: View,
    perm_body: Text,
    pub help_backdrop: View,
}

impl ModalsLayer {
    pub fn new(app: &App, t: &Theme) -> Self {
        let wizard_panel = WizardPanel::new(app, t, false);
        let wizard_backdrop = overlay(app, t, 140, &wizard_panel.root);
        let sessions = SessionsModal::new(app, t);

        // Unified borderless tonal Command Palette (OpenTUI Input + Select, zero duplicate corner chrome)
        let (pal_hdr, _) = modal_header(app, t, "Command Palette", "Search actions or run /new, /chats, /attach directly.", t.text);
        let palette_input = Input::new(app).placeholder("Type to filter commands…").bind("ctrl+v", EditorAction::Paste);
        let pal_input_wrap = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.base).padding_x(2).height(1).child(&palette_input);
        let palette_list = Select::new(app).show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.accent, t.surface0).height(12);
        let palette_empty = Text::new(app, "  No matching commands — runs as slash command").fg(t.subtext0).visible(false);
        let pal_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "run"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let pal_card = tonal_card(app, t, None, 78)
            .child(&pal_hdr).child(&pal_input_wrap).child(&palette_list).child(&palette_empty).child(&pal_hint);
        pal_card.on_mouse(|cx, _| cx.stop_propagation());
        let palette_backdrop = overlay(app, t, 130, &pal_card);

        let (esc_hdr, esc_title) = modal_header(app, t, "Escalation", "Resolve to cache verdict, log to RAG + Clone, and resume worktree.", t.accent);
        let esc_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let esc_verdict_input = Input::new(app).placeholder("Verdict (e.g. approve, reject, or specific guidance)…").bind("ctrl+v", EditorAction::Paste);
        let esc_verdict_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.base).padding_x(2).height(1).child(&esc_verdict_input);
        let esc_note_input = Input::new(app).placeholder("Optional reasoning (why does this feel right?)…").bind("ctrl+v", EditorAction::Paste);
        let esc_note_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.base).padding_x(2).height(1).child(&esc_note_input);
        let esc_hint = Text::new(app, t.keycap_spans(&[("tab", "field"), ("enter", "submit"), ("esc", "defer")])).margin_edge(Edge::Top, 1);
        let esc_card = tonal_card(app, t, Some(t.accent), 88)
            .child(&esc_hdr).child(&esc_body).child(&esc_verdict_box).child(&esc_note_box).child(&esc_hint);
        let esc_backdrop = overlay(app, t, 115, &esc_card);

        let (perm_hdr, _) = modal_header(app, t, "Sandbox Allowance", "Command requested access outside the project workspace.", t.red);
        let perm_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let perm_hint = Text::new(app, t.keycap_spans(&[("y", "once"), ("c", "conv"), ("p", "project"), ("n/esc", "deny")])).margin_edge(Edge::Top, 1);
        let perm_backdrop = overlay(app, t, 150, &tonal_card(app, t, Some(t.red), 84).child(&perm_hdr).child(&perm_body).child(&perm_hint));

        let (help_hdr, _) = modal_header(app, t, "Keyboard Guide", "Consistent zero-F-key shortcuts across every view.", t.accent);
        let help_body = Text::new(app,
            "  1 – 4          Switch views (Chat · Probes · Clone · Settings)\n\
             \x20 /              Open Command Palette\n\
             \x20 s              Open Projects & Conversations\n\
             \x20 PgUp / PgDn    Scroll stream (Home / End jump to top / latest)\n\
             \x20 Mouse drag     Select & copy text to clipboard\n\
             \x20 Esc / Enter    Toggle typing vs navigation in Chat\n\
             \x20 Tab            Switch pane or input field\n\
             \x20 Shift+Enter    Insert newline in Chat composer\n\
             \x20 q twice (q×2)  Safe quit"
        ).fg(t.text);
        let help_hint = Text::new(app, t.keycap_spans(&[("esc", "close")])).margin_edge(Edge::Top, 1);
        let help_backdrop = overlay(app, t, 135, &tonal_card(app, t, None, 74).child(&help_hdr).child(&help_body).child(&help_hint));

        Self {
            app: app.clone(), wizard_backdrop, wizard_panel, sessions, palette_backdrop, palette_input, palette_list, palette_empty,
            esc_backdrop, esc_title, esc_body, esc_verdict_box, esc_verdict_input, esc_note_box, esc_note_input, perm_backdrop, perm_body, help_backdrop,
        }
    }

    pub fn attach_to(&self, root: &View) {
        root.add(&self.esc_backdrop).add(&self.sessions.backdrop)
            .add(&self.palette_backdrop).add(&self.help_backdrop)
            .add(&self.wizard_backdrop).add(&self.perm_backdrop);
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let mut shown = false;
        self.perm_backdrop.visible(s.pending_permission.is_some());
        if let Some(perm) = &s.pending_permission {
            shown = true;
            let mut sp: Vec<Span<'static>> = vec![
                "  Reason   ".fg(t.overlay0), format!("{}\n", perm.reason).fg(t.text),
                "  Command  ".fg(t.overlay0), format!("{}\n\n", perm.command).fg(t.text),
            ];
            for p in &perm.paths { sp.push(format!("  · {}\n", p.display()).fg(t.subtext1)); }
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
            if self.palette_input.value() != s.palette_query { self.palette_input.set_value(&s.palette_query); }
            let matches = palette_entries(&s.palette_query);
            if matches.is_empty() {
                self.palette_list.visible(false);
                self.palette_empty.visible(true);
            } else {
                let (tw, th) = self.app.size();
                let label_w = ((tw as usize * 80 / 100).min(74)).saturating_sub(22).clamp(24, 52);
                self.palette_empty.visible(false);
                let opts: Vec<String> = matches.iter().map(|e| {
                    let right = if e.hint.is_empty() { format!("[{}]", e.badge) } else { format!("[{} · {}]", e.badge, e.hint) };
                    let lbl: String = e.label.chars().take(label_w).collect();
                    format!("{lbl:<label_w$} {right}")
                }).collect();
                let sel = s.palette_cursor.min(opts.len().saturating_sub(1));
                let list_h = (th.saturating_sub(12)).clamp(4, 14) as u32;
                self.palette_list.height(list_h).options(opts).select(sel).visible(true);
            }
        }

        if !shown && s.sessions.open { shown = true; self.sessions.sync(&s.sessions, t); } else { self.sessions.backdrop.visible(false); }

        let show_esc = !shown && s.pending_escalation.is_some() && !s.esc_deferred;
        self.esc_backdrop.visible(show_esc);
        if show_esc && let Some(esc) = &s.pending_escalation { self.sync_escalation(esc, s, t); }
    }

    fn sync_escalation(&self, esc: &PendingEscalation, s: &AppState, t: &Theme) {
        let kind = if esc.kind == "judge" { "Judge" } else { "Contradiction" };
        self.esc_title.set_text(format!("{kind} Escalation · {}/{}", esc.probe_name, esc.request_id).fg(t.accent).bold());
        self.esc_body.set_text(vec![
            "  Question  ".fg(t.overlay0), format!("{}\n", esc.question).fg(t.text).bold(),
            "  Context   ".fg(t.overlay0), format!("{}\n", esc.contradiction).fg(t.subtext1),
            "  Decider   ".fg(t.overlay0), format!("{} ({:?})", s.settings.decider_model, s.settings.decider_kind).fg(t.blue),
        ]);
        self.esc_verdict_box.border_color(if !s.esc_focus_note { t.accent } else { t.surface1 });
        self.esc_note_box.border_color(if s.esc_focus_note { t.accent } else { t.surface1 });
        if self.esc_verdict_input.value() != s.esc_verdict { self.esc_verdict_input.set_value(&s.esc_verdict); }
        if self.esc_note_input.value() != s.esc_note { self.esc_note_input.set_value(&s.esc_note); }
    }
}
