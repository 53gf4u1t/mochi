use crate::companion::{CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, load_history_file};
use crate::config::{MochiConfig, UserSettings};
use crate::llm::{MessageRole, ResponseItem};
use crate::model_picker::{ModelPickerWidget, format_role_model_badge};
use crate::prompts::extract_json_value;
use crate::research::FACT_TOOL_PREFIX;
pub use crate::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key, handle_wizard_key_mod};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_sessions::SessionsModal;
use crate::tui_state::AppState;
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
    PaletteEntry { id: "view_settings", label: "Settings — Providers, Models & PERSONA", badge: "VIEW", hint: "4" },
    PaletteEntry { id: "models", label: "Models — Assign per-role (provider, model)", badge: "MODEL", hint: "/models" },
    PaletteEntry { id: "profile", label: "Switch Profile — Fast preset model switching", badge: "PROFILE", hint: "/profile" },
    PaletteEntry { id: "setup", label: "Setup Wizard — Providers, Keys & Runtime", badge: "SETUP", hint: "/setup" },
    PaletteEntry { id: "persona", label: "Edit PERSONA.md — Standing Preferences", badge: "EDIT", hint: "" },
    PaletteEntry { id: "web_search", label: "Web Search — TinyFish, Exa & RustXNG", badge: "WEB", hint: "" },
    PaletteEntry { id: "extensions", label: "Extensions — Plugins, Skills & MCP", badge: "EXT", hint: "" },
    PaletteEntry { id: "toggle_decider", label: "Toggle Judge Decider (Decision API / LLM)", badge: "CONFIG", hint: "" },
    PaletteEntry { id: "toggle_pause", label: "Pause / Resume Continuous Clone Trainer", badge: "CLONE", hint: "p" },
    PaletteEntry { id: "preset_feather", label: "Clone Preset: Feather (ultra-light default)", badge: "CLONE", hint: "f" },
    PaletteEntry { id: "preset_balanced", label: "Clone Preset: Balanced (medium GPU)", badge: "CLONE", hint: "b" },
    PaletteEntry { id: "preset_fast", label: "Clone Preset: Fast (max throughput)", badge: "CLONE", hint: "" },
    PaletteEntry { id: "chat_new", label: "New Isolated Conversation", badge: "CHAT", hint: "/new" },
    PaletteEntry { id: "sessions", label: "Sessions — Projects & Conversations", badge: "CHAT", hint: "s" },
    PaletteEntry { id: "escalation", label: "Open Pending Escalation Card", badge: "JUDGE", hint: "e" },
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    ALL_PALETTE.iter().copied().filter(|e| e.label.to_ascii_lowercase().contains(&q) || e.badge.to_ascii_lowercase().contains(&q)).collect()
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    let mut lines = Vec::new();
    if !settings.has_any_credential() {
        lines.push("No provider credentials — press Ctrl+P (or type /setup) to sign in to OpenCode or OpenRouter.".into());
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

fn tonal_card(app: &App, t: &Theme, max_w: u32) -> View {
    View::new(app).bg(t.mantle).padding_x(4).padding_y(2).gap(1).width(Length::percent(86.0)).max_width(max_w)
}

fn modal_header(app: &App, t: &Theme, title: &str, subtitle: &str, col: Color) -> View {
    let title_t = Text::new(app, title).fg(col).bold();
    let sub_t = Text::new(app, subtitle).fg(t.subtext0).wrap(WrapMode::Word);
    View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&title_t).child(&sub_t)
}

/// Floating OpenTUI overlays (Setup Wizard, shared Quick Model Picker, Profile Switcher, Sessions, Command Palette, Help).
pub struct ModalsLayer {
    app: App,
    pub wizard_backdrop: View,
    pub wizard_panel: WizardPanel,
    pub quick_picker_backdrop: View,
    quick_picker_title: Text,
    quick_picker_sub: Text,
    pub quick_picker: ModelPickerWidget,
    quick_picker_hint: Text,
    pub profile_backdrop: View,
    profile_sub: Text,
    pub profile_list: Select,
    pub sessions: SessionsModal,
    pub palette_backdrop: View,
    pub palette_input: Input,
    pub palette_list: Select,
    palette_empty: Text,
    pub help_backdrop: View,
}

impl ModalsLayer {
    pub fn new(app: &App, t: &Theme) -> Self {
        let wizard_panel = WizardPanel::new(app, t, false);
        let wizard_backdrop = overlay(app, t, 140, &wizard_panel.root);
        let sessions = SessionsModal::new(app, t);

        // Shared Model Picker overlay (reused by Settings -> Models AND Error Recovery -> Change <Role> model)
        let quick_picker_title = Text::new(app, "Models").fg(t.text).bold();
        let quick_picker_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word);
        let qp_hdr = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&quick_picker_title).child(&quick_picker_sub);
        let quick_picker = ModelPickerWidget::new(app, t);
        let quick_picker_hint = Text::new(app, "").fg(t.overlay0).margin_edge(Edge::Top, 1);
        let qp_card = tonal_card(app, t, 96).child(&qp_hdr).child(&quick_picker.root).child(&quick_picker_hint);
        qp_card.on_mouse(|cx, _| cx.stop_propagation());
        let quick_picker_backdrop = overlay(app, t, 138, &qp_card);

        // Compact Profile Switcher modal (reused by Settings, /profile, Command Palette, and Error Recovery)
        let prof_title = Text::new(app, "Profiles").fg(t.accent).bold();
        let profile_sub = Text::new(app, "Switch all 5 role models at once with a saved profile.").fg(t.subtext0).wrap(WrapMode::Word);
        let prof_hdr = View::new(app).gap(0).padding_edge(Edge::Bottom, 1).child(&prof_title).child(&profile_sub);
        let profile_list = Select::new(app).show_description(true).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.text, t.surface0).height(10);
        let prof_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let prof_card = tonal_card(app, t, 88).child(&prof_hdr).child(&profile_list).child(&prof_hint);
        prof_card.on_mouse(|cx, _| cx.stop_propagation());
        let profile_backdrop = overlay(app, t, 136, &prof_card);

        let pal_hdr = modal_header(app, t, "Command Palette", "Search actions or type /models, /profile, /settings, /probes, /clone, /sessions, /new.", t.text);
        let palette_input = Input::new(app).placeholder("Type to filter commands…").bind("ctrl+v", EditorAction::Paste);
        let pal_input_wrap = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle).padding_x(2).height(1).child(&palette_input);
        let palette_list = Select::new(app).show_description(false).show_scroll_indicator(true)
            .colors(t.subtext1, t.mantle).selected_colors(t.accent, t.surface0).height(12);
        let palette_empty = Text::new(app, "  No matching commands — press Enter to run as slash command").fg(t.subtext0).visible(false);
        let pal_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "run"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let pal_card = tonal_card(app, t, 78)
            .child(&pal_hdr).child(&pal_input_wrap).child(&palette_list).child(&palette_empty).child(&pal_hint);
        pal_card.on_mouse(|cx, _| cx.stop_propagation());
        let palette_backdrop = overlay(app, t, 130, &pal_card);

        let help_hdr = modal_header(app, t, "Keyboard & Mouse Guide", "Every view works seamlessly with both keyboard and mouse.", t.accent);
        let help_body = Text::new(app,
            "  Ctrl+P         Open Command Palette from anywhere\n\
             \x20 /...           Inline slash autocomplete in Chat (/models, /profile, /settings, /probes, /clone, /sessions, /setup, /new)\n\
             \x20 Question Card  ↑/↓ choose · Space multi-toggle · Tab inline note · Enter submit · Esc minimize\n\
             \x20 Permission     ↑/↓ + Enter or y / c / p / n (click any row to decide)\n\
             \x20 Model Error    m change role model · p switch profile · r retry · esc stop\n\
             \x20 Escalation     Tab verdict ↔ reasoning · Enter submit · Esc defer to top bar\n\
             \x20 Views & Tabs   Click top bar · Tab on empty Chat input · or Esc → 1–4\n\
             \x20 Sessions       Click project · conv in top bar, type /sessions, or press s in nav\n\
             \x20 Scroll & Copy  Mouse wheel or PgUp/PgDn · drag text to copy to clipboard\n\
             \x20 Quit           Ctrl+C immediately, or q twice (q×2) in navigation mode"
        ).fg(t.text);
        let help_hint = Text::new(app, t.keycap_spans(&[("esc", "close")])).margin_edge(Edge::Top, 1);
        let help_card = tonal_card(app, t, 88).child(&help_hdr).child(&help_body).child(&help_hint);
        help_card.on_mouse(|cx, _| cx.stop_propagation());
        let help_backdrop = overlay(app, t, 135, &help_card);

        Self {
            app: app.clone(), wizard_backdrop, wizard_panel,
            quick_picker_backdrop, quick_picker_title, quick_picker_sub, quick_picker, quick_picker_hint,
            profile_backdrop, profile_sub, profile_list,
            sessions, palette_backdrop, palette_input, palette_list, palette_empty, help_backdrop,
        }
    }

    pub fn attach_to(&self, root: &View) {
        root.add(&self.sessions.backdrop)
            .add(&self.palette_backdrop)
            .add(&self.help_backdrop)
            .add(&self.profile_backdrop)
            .add(&self.quick_picker_backdrop)
            .add(&self.wizard_backdrop);
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let (tw, th) = self.app.size();
        self.wizard_backdrop.visible(s.wizard.active);
        if s.wizard.active { self.wizard_panel.sync(&s.wizard, t); }

        self.quick_picker_backdrop.visible(s.quick_picker_open);
        if s.quick_picker_open {
            let p = &s.quick_picker;
            let active_prof = s.settings.active_profile_name();
            let title = match p.locked_role {
                Some(r) => format!("Change {} Model", r.label()),
                None => format!("Profile '{active_prof}' · Models"),
            };
            self.quick_picker_title.set_text(title.fg(t.accent).bold());
            let sub = if p.locked_role.is_some() {
                "Pick a replacement model across connected providers".to_string()
            } else {
                "Type to filter models across connected providers".to_string()
            };
            self.quick_picker_sub.set_text(sub.fg(t.subtext0));
            let inner_w = ((tw as usize * 86) / 100).min(96).saturating_sub(8);
            let list_h = (th.saturating_sub(14)).clamp(5, 14) as u32;
            self.quick_picker.sync(p, t, inner_w, list_h);
            let hints: &[(&str, &str)] = if p.locked_role.is_some() {
                &[("type", "filter"), ("↑/↓", "move"), ("enter", "assign & retry"), ("esc", "cancel")]
            } else {
                &[("type", "filter"), ("tab", "role"), ("↑/↓", "move"), ("enter", "assign"), ("esc", "done")]
            };
            self.quick_picker_hint.set_text(t.keycap_spans(hints));
        }

        self.profile_backdrop.visible(s.profile_modal_open);
        if s.profile_modal_open {
            let profiles = s.settings.available_profiles();
            let active_lbl = s.settings.active_profile_name();
            self.profile_sub.set_text(format!("Active: {active_lbl}  ·  Pick a profile to switch all 5 role models at once.").fg(t.subtext0));
            let fb = s.settings.active_provider();
            let opts: Vec<SelectOption> = profiles.iter().map(|(name, prof)| {
                let is_cur = active_lbl.eq_ignore_ascii_case(name);
                let dot = if is_cur { "●" } else { "○" };
                let provs = prof.providers_used(fb).into_iter().map(UserSettings::provider_label_for).collect::<Vec<_>>().join(" + ");
                SelectOption::new(
                    format!("{dot} {name}   ({provs})"),
                    format!("Comp: {} · Exec: {}", format_role_model_badge(&prof.companion_model, fb), format_role_model_badge(&prof.executor_model, fb)),
                )
            }).collect();
            let h = (opts.len() * 2).clamp(4, 12) as u32;
            let sel = s.profile_cursor.min(opts.len().saturating_sub(1));
            self.profile_list.height(h).options(opts).select(sel);
        }

        self.sessions.sync(&s.sessions, t);
        self.help_backdrop.visible(s.help_open);

        self.palette_backdrop.visible(s.palette_open);
        if s.palette_open {
            if self.palette_input.value() != s.palette_query { self.palette_input.set_value(&s.palette_query); }
            let matches = palette_entries(&s.palette_query);
            let list_h = if th < 28 { 6 } else { 12 };
            if matches.is_empty() {
                self.palette_list.visible(false);
                self.palette_empty.visible(true);
            } else {
                self.palette_empty.visible(false);
                let opts: Vec<String> = matches.iter().map(|e| {
                    let badge = if e.hint.is_empty() { format!("[{}]", e.badge) } else { format!("[{} · {}]", e.badge, e.hint) };
                    format!("{:<48} {badge}", e.label)
                }).collect();
                let len = opts.len();
                self.palette_list.height(list_h).visible(true).options(opts).select(s.palette_cursor.min(len.saturating_sub(1)));
            }
        }
    }
}
