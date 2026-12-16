use crate::companion::{
    CLONE_TOOL_PREFIX, ClarifyingQuestion, PENDING_WIRE_NOTE, PLAN_TOOL_PREFIX,
    SKIPPED_QUESTION_PREFIX, USER_ANSWER_PREFIX, find_pending_ask_call_id, load_history_records,
    parse_clarifying_question,
};
use crate::config::{MochiConfig, UserSettings};
use crate::llm::{MessageRole, ResponseItem};
use crate::model_picker::ModelPickerWidget;
use crate::prompts::extract_json_value;
use crate::research::FACT_TOOL_PREFIX;
pub use crate::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key, handle_wizard_key_mod};
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_sessions::SessionsModal;
use crate::tui_state::AppState;
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

struct PaletteRowWidget {
    row: View,
    left: Text,
    right: Text,
}

type PaletteClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

#[derive(Debug, Clone)]
pub struct PendingPermissionView { pub paths: Vec<PathBuf>, pub command: String, pub reason: String }

#[derive(Debug, Clone, Copy)]
pub struct PaletteEntry { pub id: &'static str, pub label: &'static str, pub badge: &'static str, pub hint: &'static str }

const ALL_PALETTE: &[PaletteEntry] = &[
    PaletteEntry { id: "view_chat", label: "Chat — Companion Stream", badge: "VIEW", hint: "/chat" },
    PaletteEntry { id: "view_probes", label: "Probes — LivingLedger & Worktrees", badge: "VIEW", hint: "/probes" },
    PaletteEntry { id: "view_clone", label: "Clone — QLoRA Loss & Telemetry", badge: "VIEW", hint: "/clone" },
    PaletteEntry { id: "view_settings", label: "Settings — General, Providers & Profiles", badge: "VIEW", hint: "/settings" },
    PaletteEntry { id: "models", label: "Models — Assign active profile role models", badge: "MODEL", hint: "/models" },
    PaletteEntry { id: "profile", label: "Switch Profile — Fast preset switching", badge: "PROFILE", hint: "/profile" },
    PaletteEntry { id: "setup", label: "Setup Wizard — Full Guided Walkthrough", badge: "SETUP", hint: "/setup" },
    PaletteEntry { id: "persona", label: "Edit Persona — Standing Preferences", badge: "EDIT", hint: "" },
    PaletteEntry { id: "web_search", label: "Web Search — TinyFish, Firecrawl, Exa & RustXNG", badge: "WEB", hint: "" },
    PaletteEntry { id: "extensions", label: "Extensions — Plugins, Skills & MCP", badge: "EXT", hint: "" },
    PaletteEntry { id: "toggle_decider", label: "Toggle Judge Decider (Decision API / LLM)", badge: "CONFIG", hint: "" },
    PaletteEntry { id: "toggle_pause", label: "Pause / Resume Continuous Clone Trainer", badge: "CLONE", hint: "" },
    PaletteEntry { id: "preset_feather", label: "Clone Tier: Feather (lightweight default)", badge: "CLONE", hint: "" },
    PaletteEntry { id: "preset_balanced", label: "Clone Tier: Balanced (medium GPU)", badge: "CLONE", hint: "" },
    PaletteEntry { id: "preset_fast", label: "Clone Tier: Fast (max throughput)", badge: "CLONE", hint: "" },
    PaletteEntry { id: "chat_new", label: "New Conversation", badge: "CHAT", hint: "/new" },
    PaletteEntry { id: "sessions", label: "Sessions — Projects & Conversations", badge: "CHAT", hint: "Ctrl+S" },
    PaletteEntry { id: "escalation", label: "Open Pending Escalation Card", badge: "JUDGE", hint: "" },
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    let mut scored: Vec<(f32, usize, PaletteEntry)> = ALL_PALETTE
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(idx, e)| {
            let score = crate::fuzzy::score_fields_all(
                q,
                &[(e.label, 3.0), (e.badge, 2.0), (e.hint, 1.5)],
            )?;
            Some((score, idx, e))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, _, e)| e).collect()
}

pub fn hydrate_companion_session(
    config: &MochiConfig,
    settings: &UserSettings,
) -> (Vec<String>, Option<ClarifyingQuestion>) {
    let (lines, _, pending) = hydrate_companion_session_with_meta(config, settings);
    (lines, pending)
}

pub fn hydrate_companion_session_with_meta(
    config: &MochiConfig,
    settings: &UserSettings,
) -> (Vec<String>, Vec<Option<String>>, Option<ClarifyingQuestion>) {
    let mut lines = Vec::new();
    let mut timestamps: Vec<Option<String>> = Vec::new();
    if !settings.has_any_credential() {
        lines.push("No provider credentials — press Ctrl+T to open Settings or type /setup to sign in to OpenCode, OpenRouter, or FreeLLMApi.".into());
        timestamps.push(None);
    }
    let records = load_history_records(&config.companion_transcript_path());
    let items: Vec<ResponseItem> = records.iter().map(|r| r.item.clone()).collect();
    let pending_call_id = find_pending_ask_call_id(&items);

    let mut pending_question: Option<ClarifyingQuestion> = None;
    let mut last_clone_pred: Option<String> = None;

    for (i, rec) in records.iter().enumerate() {
        match &rec.item {
            ResponseItem::Reasoning { .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. }
                if output.starts_with(CLONE_TOOL_PREFIX) =>
            {
                if let Some((_, rest)) = output.split_once("]: ") {
                    let pred = rest.lines().next().unwrap_or("").trim();
                    if !pred.is_empty() {
                        last_clone_pred = Some(pred.to_string());
                    }
                }
                continue;
            }
            ResponseItem::Message {
                role: crate::llm::MessageRole::Developer,
                ..
            } => continue,
            ResponseItem::FunctionCallOutput { output, .. }
                if output.starts_with(FACT_TOOL_PREFIX)
                    || output.starts_with(PLAN_TOOL_PREFIX)
                    || output.starts_with(crate::ext_maintainer::EXT_TOOL_PREFIX)
                    || output.starts_with(SKIPPED_QUESTION_PREFIX)
                    || output.starts_with("[c")
                    || output.starts_with("ok (")
                    || output.starts_with("rejected:")
                    || output == PENDING_WIRE_NOTE =>
            {
                continue;
            }
            ResponseItem::FunctionCall { name, .. }
                if matches!(
                    name.as_str(),
                    "ask_project_fact"
                        | "commit_probe_plan"
                        | "dispatch_direct_executor"
                        | "review_direct_executor_failures"
                        | "bash"
                        | "mark_prunable"
                        | "schedule"
                        | "web_research_spawn"
                        | "web_research_send"
                        | "web_research_kill"
                        | "manage_extension"
                        | "search_extensions"
                        | "read_skill"
                        | "mcp_call"
                        | "mcp_read_resource"
                ) =>
            {
                continue;
            }
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| {
                    matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))
                }) =>
            {
                continue;
            }
            ResponseItem::Message {
                role: MessageRole::User,
                content,
            } => {
                let (stripped, footer) = crate::llm::split_message_meta_footer(content);
                let cleaned = stripped.trim();
                if !cleaned.is_empty() {
                    let ts = crate::llm::format_bubble_timestamp(rec.meta.as_ref(), footer.as_ref());
                    let display = cleaned.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(cleaned);
                    if let Some((ans, note)) = display.split_once("\n[User Reasoning (<think>)]: ") {
                        lines.push(format!("User: {ans} [Note: {note}]"));
                    } else {
                        lines.push(format!("User: {display}"));
                    }
                    timestamps.push(ts);
                }
            }
            ResponseItem::Message {
                role: MessageRole::Assistant,
                content,
            } => {
                lines.push(format!("Comp: {content}"));
                timestamps.push(crate::llm::format_bubble_timestamp(rec.meta.as_ref(), None));
            }
            ResponseItem::FunctionCallOutput { output, .. } => {
                last_clone_pred = None;
                let (stripped, footer) = crate::llm::split_message_meta_footer(output);
                let ts = crate::llm::format_bubble_timestamp(rec.meta.as_ref(), footer.as_ref());
                let cleaned = stripped.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(stripped);
                if let Some((ans, note)) = cleaned.split_once("\n[User Reasoning (<think>)]: ") {
                    lines.push(format!("User: {ans} [Note: {note}]"));
                } else {
                    lines.push(format!("User: {cleaned}"));
                }
                timestamps.push(ts);
            }
            ResponseItem::FunctionCall {
                call_id,
                name,
                arguments,
            } if name == "ask_question" && pending_call_id.as_deref() == Some(call_id.as_str()) => {
                if let Some(q) = parse_clarifying_question(arguments, last_clone_pred.take()) {
                    pending_question = Some(q);
                }
            }
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments)
                    .ok()
                    .and_then(|v| v.get("question").and_then(|q| q.as_str()).map(str::to_string))
                    .unwrap_or_else(|| arguments.clone());
                lines.push(format!("Comp: {q}"));
                timestamps.push(crate::llm::format_bubble_timestamp(rec.meta.as_ref(), None));
            }
        }
    }
    (lines, timestamps, pending_question)
}

pub fn hydrate_chat_lines(config: &MochiConfig, settings: &UserSettings) -> Vec<String> {
    hydrate_companion_session(config, settings).0
}

fn overlay(app: &App, t: &Theme, z: i32, card: &View) -> View {
    View::new(app)
        .absolute()
        .position(Edge::All, 0)
        .bg(t.backdrop())
        .justify(Justify::Center)
        .align_items(Align::Center)
        .z_index(z)
        .visible(false)
        .child(card)
}

fn rounded_modal_card(app: &App, t: &Theme, max_w: u32) -> View {
    View::new(app)
        .border(BorderStyle::Single)
        .border_sides(Sides::LEFT)
        .border_color(t.accent)
        .bg(t.base)
        .padding_x(4)
        .padding_y(2)
        .gap(1)
        .width(Length::percent(88.0))
        .max_width(max_w)
}

fn help_section(app: &App, t: &Theme, title: &str, pill_col: Color, rows: &[(&str, &str)]) -> View {
    let hdr = Text::new(app, t.pill_spans(title, t.crust, pill_col, t.base)).shrink(0.0);
    let mut box_v = View::new(app).gap(0).grow(1.0).child(&hdr);
    let mut list = View::new(app).gap(0).margin_edge(Edge::Top, 1);
    for (k, desc) in rows {
        let key_t = Text::new(app, *k).fg(t.lavender).bold().width(14).shrink(0.0);
        let desc_t = Text::new(app, *desc).fg(t.subtext1).wrap(WrapMode::Word).grow(1.0);
        let row = View::new(app).row().gap(2).shrink(0.0).child(&key_t).child(&desc_t);
        list = list.child(&row);
    }
    box_v = box_v.child(&list);
    box_v
}

/// Floating OpenTUI overlays (Setup Wizard, shared Quick Model Picker, Profile Switcher, Sessions, Command Palette, Help).
pub struct ModalsLayer {
    app: App,
    pub wizard_backdrop: View,
    pub wizard_panel: WizardPanel,
    pub quick_picker_backdrop: View,
    quick_picker_card: View,
    quick_picker_title: Text,
    quick_picker_sub: Text,
    pub quick_picker: ModelPickerWidget,
    quick_picker_hint: Text,
    pub profile_backdrop: View,
    profile_card: View,
    profile_title: Text,
    profile_sub: Text,
    pub profile_list: Select,
    profile_hint: Text,
    pub sessions: SessionsModal,
    pub palette_backdrop: View,
    palette_card: View,
    pub palette_input: Input,
    palette_input_wrap: View,
    palette_scroll: ScrollBox,
    palette_rows: RefCell<Vec<PaletteRowWidget>>,
    palette_on_click: PaletteClickCb,
    palette_empty: Text,
    palette_hint: Text,
    pub help_backdrop: View,
    help_card: View,
    help_scroll: ScrollBox,
    help_row_top: View,
    help_row_bot: View,
    help_sections: [View; 4],
    help_hint: Text,
}

impl ModalsLayer {
    pub fn new(app: &App, t: &Theme) -> Self {
        let wizard_panel = WizardPanel::new(app, t, false);
        let wizard_backdrop = overlay(app, t, 140, &wizard_panel.root);
        let sessions = SessionsModal::new(app, t);

        // Shared Model Picker overlay (reused by /models AND Error Recovery -> Change <Role> model)
        let quick_picker_title = Text::new(app, "Models").fg(t.text).bold();
        let quick_picker_sub = Text::new(app, "").fg(t.subtext0).wrap(WrapMode::Word);
        let qp_hdr = View::new(app).gap(0).margin_edge(Edge::Bottom, 1).child(&quick_picker_title).child(&quick_picker_sub);
        let quick_picker = ModelPickerWidget::new(app, t);
        let quick_picker_hint = Text::new(app, "").fg(t.overlay1).margin_edge(Edge::Top, 1);
        let quick_picker_card = rounded_modal_card(app, t, 96)
            .child(&qp_hdr)
            .child(&quick_picker.root)
            .child(&quick_picker_hint);
        quick_picker_card.on_mouse(|cx, _| cx.stop_propagation());
        let quick_picker_backdrop = overlay(app, t, 138, &quick_picker_card);

        // Compact Profile Switcher modal
        let profile_title = Text::new(app, "Profiles").fg(t.accent).bold();
        let profile_sub = Text::new(app, "Switch all 5 role models at once.").fg(t.subtext0).wrap(WrapMode::Word);
        let prof_hdr = View::new(app).gap(0).margin_edge(Edge::Bottom, 1).child(&profile_title).child(&profile_sub);
        let profile_list = Select::new(app)
            .show_description(true)
            .show_scroll_indicator(true)
            .colors(t.subtext1, t.base)
            .selected_colors(t.text, t.surface0)
            .height(10);
        let profile_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let profile_card = rounded_modal_card(app, t, 88)
            .child(&prof_hdr)
            .child(&profile_list)
            .child(&profile_hint);
        profile_card.on_mouse(|cx, _| cx.stop_propagation());
        let profile_backdrop = overlay(app, t, 136, &profile_card);

        // Command Palette (Generous padded filter box + colorful Catppuccin category pills)
        let pal_title = Text::new(app, "Command Palette").fg(t.text).bold();
        let pal_sub = Text::new(app, "Search actions or type /models, /profile, /settings, /probes, /clone, /sessions, /new.")
            .fg(t.subtext0)
            .wrap(WrapMode::Word);
        let pal_hdr = View::new(app).gap(0).margin_edge(Edge::Bottom, 1).child(&pal_title).child(&pal_sub);
        let palette_input = Input::new(app).placeholder("Type to filter commands…").bind("ctrl+v", EditorAction::Paste);
        let palette_input_wrap = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.surface0)
            .padding_x(3)
            .padding_y(1)
            .shrink(0.0)
            .child(&palette_input);
        let palette_scroll = ScrollBox::new(app)
            .scroll_acceleration(MacOsScroll::default())
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .content_gap(1)
            .height(14);
        let palette_empty = Text::new(app, "  No matching commands — press Enter to run as slash command")
            .fg(t.overlay1)
            .visible(false);
        let palette_hint = Text::new(app, t.keycap_spans(&[("↑/↓", "move"), ("enter", "run"), ("esc", "close")])).margin_edge(Edge::Top, 1);
        let palette_card = rounded_modal_card(app, t, 88)
            .child(&pal_hdr)
            .child(&palette_input_wrap)
            .child(&palette_scroll)
            .child(&palette_empty)
            .child(&palette_hint);
        palette_card.on_mouse(|cx, _| cx.stop_propagation());
        let palette_backdrop = overlay(app, t, 130, &palette_card);

        // Redesigned 2-Column Structured Keyboard & Mouse Guide (zero raw text wrap breakage!)
        let help_title = Text::new(app, "Keyboard & Mouse Guide").fg(t.accent).bold();
        let help_sub = Text::new(app, "Modeless navigation — every action works cleanly with keyboard or mouse.")
            .fg(t.subtext0)
            .wrap(WrapMode::Word);
        let help_hdr = View::new(app).gap(0).margin_edge(Edge::Bottom, 1).child(&help_title).child(&help_sub);

        let sec_nav = help_section(app, t, "Navigation", t.accent, &[
            ("Ctrl+T", "Cycle view (Chat, Probes, Clone, Settings)"),
            ("Ctrl+P", "Open Command Palette"),
            ("Ctrl+S", "Open Sessions switcher"),
            ("Tab / S-Tab", "Cycle focus across Chat panes or card fields"),
            ("Esc", "Exit thread zoom, step back, or close modal"),
        ]);
        let sec_chat = help_section(app, t, "Chat & Composer", t.blue, &[
            ("Enter", "Send message"),
            ("Shift+Enter", "Insert newline (also Alt+Enter / Ctrl+J)"),
            ("/", "Inline slash commands (/models, /profile, /new)"),
            ("PgUp / PgDn", "Scroll conversation (or use mouse wheel)"),
        ]);
        let sec_cards = help_section(app, t, "Interactive Cards", t.teal, &[
            ("↑ / ↓", "Choose option or scroll list"),
            ("Space", "Toggle checkbox in multi-select questions"),
            ("y / c / p / n", "Permission approval decisions"),
            ("m / p / r", "Model error: change model, profile, or retry"),
        ]);
        let sec_general = help_section(app, t, "General", t.pink, &[
            ("Mouse", "Click tabs, cards, rows, or drag text to copy"),
            ("Ctrl+C", "Copy selection, clear draft, or stop turn"),
            ("Ctrl+Q", "Quit Mochi (safe on macOS, Linux & Windows)"),
            ("Ctrl+/ · F1", "Toggle this guide"),
        ]);

        let help_row_top = View::new(app).row().gap(4).shrink(0.0).child(&sec_nav).child(&sec_chat);
        let help_row_bot = View::new(app).row().gap(4).margin_edge(Edge::Top, 1).shrink(0.0).child(&sec_cards).child(&sec_general);
        let help_scroll = ScrollBox::new(app)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.base)
            .height(18);
        help_scroll.add(&help_row_top).add(&help_row_bot);
        let help_hint = Text::new(app, t.keycap_spans(&[("esc", "close"), ("enter", "close")])).margin_edge(Edge::Top, 1);
        let help_card = rounded_modal_card(app, t, 100)
            .child(&help_hdr)
            .child(&help_scroll)
            .child(&help_hint);
        help_card.on_mouse(|cx, _| cx.stop_propagation());
        let help_backdrop = overlay(app, t, 135, &help_card);

        Self {
            app: app.clone(),
            wizard_backdrop,
            wizard_panel,
            quick_picker_backdrop,
            quick_picker_card,
            quick_picker_title,
            quick_picker_sub,
            quick_picker,
            quick_picker_hint,
            profile_backdrop,
            profile_card,
            profile_title,
            profile_sub,
            profile_list,
            profile_hint,
            sessions,
            palette_backdrop,
            palette_card,
            palette_input,
            palette_input_wrap,
            palette_scroll,
            palette_rows: RefCell::new(Vec::new()),
            palette_on_click: Rc::new(RefCell::new(None)),
            palette_empty,
            palette_hint,
            help_backdrop,
            help_card,
            help_scroll,
            help_row_top,
            help_row_bot,
            help_sections: [sec_nav, sec_chat, sec_cards, sec_general],
            help_hint,
        }
    }

    pub fn on_palette_click(&self, f: impl Fn(usize) + 'static) {
        *self.palette_on_click.borrow_mut() = Some(Box::new(f));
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
        if s.wizard.active {
            self.wizard_panel.sync(&s.wizard, t);
        }

        self.quick_picker_backdrop.visible(s.quick_picker_open);
        if s.quick_picker_open {
            self.quick_picker_card.bg(t.base).border_color(t.accent);
            let p = &s.quick_picker;
            let active_prof = s.settings.active_profile_name();
            let title = match p.locked_role {
                Some(r) => format!("Change {} Model", r.label()),
                None => format!("Profile '{active_prof}' · Models"),
            };
            self.quick_picker_title.set_text(title.fg(t.accent).bold());
            let sub = if p.locked_role.is_some() {
                "Pick a replacement model across connected providers"
            } else {
                "Type to filter models across connected providers"
            };
            self.quick_picker_sub.set_text(sub.fg(t.subtext0));
            let inner_w = ((tw as usize * 88) / 100).min(96).saturating_sub(10);
            let list_h = (th.saturating_sub(16)).clamp(5, 14) as u32;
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
            self.profile_card.bg(t.base).border_color(t.accent);
            self.profile_title.fg(t.accent);
            self.profile_list.colors(t.subtext1, t.base).selected_colors(t.text, t.surface0);
            self.profile_hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")]));
            let profiles = s.settings.available_profiles();
            let active_lbl = s.settings.active_profile_name();
            self.profile_sub
                .set_text(format!("Active: {active_lbl}  ·  Pick a profile to switch all 5 role models at once.").fg(t.subtext0));
            let fb = s.settings.active_provider();
            let opts: Vec<SelectOption> = profiles
                .iter()
                .map(|(name, prof)| {
                    let is_cur = active_lbl.eq_ignore_ascii_case(name);
                    let dot = if is_cur { "●" } else { "○" };
                    let provs = prof
                        .providers_used(fb)
                        .into_iter()
                        .map(UserSettings::provider_label_for)
                        .collect::<Vec<_>>()
                        .join(" + ");
                    SelectOption::new(
                        format!("{dot} {name}   ({provs})"),
                        format!(
                            "Comp: {}  ·  Exec: {}",
                            s.wizard.display_name_for_model(&prof.companion_model),
                            s.wizard.display_name_for_model(&prof.executor_model),
                        ),
                    )
                })
                .collect();
            let h = (opts.len() * 2).clamp(4, 12) as u32;
            let sel = s.profile_cursor.min(opts.len().saturating_sub(1));
            self.profile_list.height(h).options(opts).select(sel);
        }

        self.sessions.sync(&s.sessions, t);

        self.help_backdrop.visible(s.help_open);
        if s.help_open {
            let narrow = tw < 96;
            self.help_card
                .bg(t.base)
                .border_color(t.accent)
                .padding_x(if narrow { 2 } else { 4 })
                .padding_y(if th < 28 { 1 } else { 2 });
            let scroll_h = (th as u32).saturating_sub(if th < 28 { 9 } else { 14 }).clamp(8, 22);
            self.help_scroll.height(scroll_h).scrollbar_colors(t.surface2, t.base);
            for sec in &self.help_sections {
                if narrow {
                    sec.grow(0.0).shrink(0.0);
                } else {
                    sec.grow(1.0).shrink(1.0);
                }
            }
            if narrow {
                self.help_row_top.column().gap(1);
                self.help_row_bot.column().gap(1);
            } else {
                self.help_row_top.row().gap(4);
                self.help_row_bot.row().gap(4);
            }
            self.help_hint.set_text(t.keycap_spans(&[("esc", "close"), ("enter", "close")]));
        }

        self.palette_backdrop.visible(s.palette_open);
        if s.palette_open {
            self.palette_card.bg(t.base).border_color(t.accent);
            self.palette_input_wrap
                .bg(t.surface0)
                .border_color(t.accent)
                .padding_x(if tw < 90 { 2 } else { 3 })
                .padding_y(u32::from(th >= 28));
            self.palette_scroll.scrollbar_colors(t.surface2, t.base);
            self.palette_hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "run"), ("esc", "close")]));
            if self.palette_input.value() != s.palette_query {
                self.palette_input.set_value(&s.palette_query);
            }
            let matches = palette_entries(&s.palette_query);
            let list_h = if th < 28 { 6 } else { 14 };
            if matches.is_empty() {
                self.palette_scroll.visible(false);
                self.palette_empty.fg(t.overlay1).visible(true);
            } else {
                self.palette_empty.visible(false);
                self.palette_scroll.visible(true).height(list_h);
                let total = matches.len();
                let mut pool = self.palette_rows.borrow_mut();
                if pool.len() != total {
                    self.palette_scroll.clear();
                    pool.clear();
                    for idx in 0..total {
                        let left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                        let right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                        let row = View::new(&self.app)
                            .row()
                            .justify(Justify::SpaceBetween)
                            .align_items(Align::Center)
                            .gap(2)
                            .border(BorderStyle::Single)
                            .border_sides(Sides::LEFT)
                            .border_color(t.base)
                            .bg(t.base)
                            .padding_x(2)
                            .height(1)
                            .shrink(0.0)
                            .child(&left)
                            .child(&right);
                        let cb = Rc::clone(&self.palette_on_click);
                        row.on_mouse(move |_cx, ev| {
                            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left))
                                && let Some(f) = cb.borrow().as_ref()
                            {
                                f(idx);
                            }
                        });
                        self.palette_scroll.add(&row);
                        pool.push(PaletteRowWidget { row, left, right });
                    }
                }
                let sel = s.palette_cursor.min(total - 1);
                for (i, (e, w)) in matches.iter().zip(pool.iter()).enumerate() {
                    let is_sel = i == sel;
                    let fill = if is_sel { t.surface0 } else { t.base };
                    w.row.bg(fill).border_color(if is_sel { t.accent } else { t.base });
                    let badge_col = match e.badge {
                        "VIEW" => t.accent,
                        "MODEL" | "WEB" => t.blue,
                        "PROFILE" | "EDIT" => t.teal,
                        "SETUP" => t.peach,
                        "CLONE" => t.green,
                        "CHAT" | "HELP" => t.lavender,
                        "EXT" => t.pink,
                        "JUDGE" => t.yellow,
                        "EXIT" => t.red,
                        _ => t.accent,
                    };
                    let mut lsp = t.pill_spans(format!("{:^7}", e.badge), t.crust, badge_col, fill);
                    lsp.push("  ".into());
                    if is_sel {
                        lsp.push(e.label.fg(t.text).bold());
                    } else {
                        lsp.push(e.label.fg(t.subtext1));
                    }
                    w.left.set_text(lsp);
                    if e.hint.is_empty() {
                        w.right.set_text("");
                    } else if is_sel {
                        w.right.set_text(e.hint.fg(t.lavender).bold());
                    } else {
                        w.right.set_text(e.hint.fg(t.overlay1));
                    }
                }
                if let Some(sel_w) = pool.get(sel) {
                    self.palette_scroll.scroll_into_view(&sel_w.row);
                }
            }
        }
    }
}
