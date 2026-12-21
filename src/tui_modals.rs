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
use crate::setup_wizard_ui::WizardPanel;
use crate::theme::Theme;
use crate::tui_components::{ClickRow, RowClickCb, card_input, ensure_click_rows, left_card, mac_scroll, pill_text};
use crate::tui_sessions::SessionsModal;
use crate::tui_state::AppState;
use opentui::prelude::*;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub struct PendingPermissionView { pub paths: Vec<PathBuf>, pub command: String, pub reason: String }

#[derive(Debug, Clone, Copy)]
pub struct PaletteEntry { pub id: &'static str, pub label: &'static str, pub badge: &'static str, pub hint: &'static str }

const fn pe(id: &'static str, label: &'static str, badge: &'static str, hint: &'static str) -> PaletteEntry {
    PaletteEntry { id, label, badge, hint }
}

const ALL_PALETTE: &[PaletteEntry] = &[
    pe("view_chat", "Chat — Companion Stream", "VIEW", "/chat"), pe("view_probes", "Probes — LivingLedger & Worktrees", "VIEW", "/probes"),
    pe("view_clone", "Clone — QLoRA Loss & Telemetry", "VIEW", "/clone"), pe("view_settings", "Settings — General, Providers & Profiles", "VIEW", "/settings"),
    pe("models", "Models — Assign active profile role models", "MODEL", "/models"), pe("profile", "Switch Profile — Fast preset switching", "PROFILE", "/profile"),
    pe("setup", "Setup Wizard — Full Guided Walkthrough", "SETUP", "/setup"), pe("persona", "Edit Persona — Standing Preferences", "EDIT", ""),
    pe("web_search", "Web Search — TinyFish, Firecrawl, Exa & RustXNG", "WEB", ""), pe("extensions", "Extensions — Plugins, Skills & MCP", "EXT", ""),
    pe("toggle_decider", "Toggle Judge Decider (Decision API / LLM)", "CONFIG", ""), pe("toggle_pause", "Pause / Resume Continuous Clone Trainer", "CLONE", ""),
    pe("preset_feather", "Clone Tier: Feather (lightweight default)", "CLONE", ""), pe("preset_balanced", "Clone Tier: Balanced (medium GPU)", "CLONE", ""),
    pe("preset_fast", "Clone Tier: Fast (max throughput)", "CLONE", ""), pe("chat_new", "New Conversation", "CHAT", "/new"),
    pe("sessions", "Sessions — Projects & Conversations", "CHAT", "Ctrl+S"), pe("escalation", "Open Pending Escalation Card", "JUDGE", ""),
    pe("stats", "Stats — Usage, 52-Week Heatmap & Share Cards", "STATS", "/stats"),
    pe("report", "Report — Verified Result Walk-through & Live Verify", "REPORT", "/report"),
    pe("allow_net", "Network — Toggle Sandbox Localhost & Outbound Net", "CONFIG", "/allow-net"),
];

pub fn palette_entries(query: &str) -> Vec<PaletteEntry> {
    let q = query.trim();
    if q.is_empty() { return ALL_PALETTE.to_vec(); }
    let mut scored: Vec<(f32, usize, PaletteEntry)> = ALL_PALETTE.iter().copied().enumerate()
        .filter_map(|(i, e)| crate::fuzzy::score_fields_all(q, &[(e.label, 3.0), (e.badge, 2.0), (e.hint, 1.5)]).map(|s| (s, i, e)))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, _, e)| e).collect()
}

const IGNORED_TOOLS: &[&str] = &[
    "ask_project_fact", "commit_probe_plan", "dispatch_direct_executor", "review_direct_executor_failures",
    "bash", "mark_prunable", "schedule", "web_research_spawn", "web_research_send", "web_research_kill",
    "manage_extension", "search_extensions", "read_skill", "mcp_call", "mcp_read_resource",
];

fn push_user_line(entries: &mut Vec<crate::tui_state::ChatEntry>, raw: &str, ts: Option<String>) {
    let display = raw.strip_prefix(USER_ANSWER_PREFIX).unwrap_or(raw);
    let line = display.split_once("\n[User Reasoning (<think>)]: ").map_or_else(
        || format!("User: {display}"), |(ans, note)| format!("User: {ans} [Note: {note}]"),
    );
    entries.push(crate::tui_state::ChatEntry::new(line, ts));
}

pub fn hydrate_companion_session_with_meta(
    config: &MochiConfig, settings: &UserSettings,
) -> (Vec<crate::tui_state::ChatEntry>, Option<ClarifyingQuestion>) {
    let mut entries = Vec::new();
    if !settings.has_any_credential() {
        entries.push(crate::tui_state::ChatEntry::new("No provider credentials — press Ctrl+T to open Settings or type /setup to sign in to OpenCode, OpenRouter, or FreeLLMApi.", None));
    }
    let records = load_history_records(&config.companion_transcript_path());
    let items: Vec<ResponseItem> = records.iter().map(|r| r.item.clone()).collect();
    let pending_call_id = find_pending_ask_call_id(&items);
    let (mut pending_question, mut last_clone_pred) = (None, None);
    let ignored_out = |o: &str| o == PENDING_WIRE_NOTE || [
        FACT_TOOL_PREFIX, PLAN_TOOL_PREFIX, crate::ext_maintainer::EXT_TOOL_PREFIX,
        SKIPPED_QUESTION_PREFIX, "[c", "ok (", "rejected:",
    ].iter().any(|p| o.starts_with(p));
    for (i, rec) in records.iter().enumerate() {
        match &rec.item {
            ResponseItem::Reasoning { .. } | ResponseItem::Message { role: MessageRole::Developer, .. } => continue,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) => {
                if let Some((_, rest)) = output.split_once("]: ") {
                    let pred = rest.lines().next().unwrap_or("").trim();
                    if !pred.is_empty() { last_clone_pred = Some(pred.to_string()); }
                }
            }
            ResponseItem::FunctionCallOutput { output, .. } if ignored_out(output) => continue,
            ResponseItem::FunctionCall { name, .. } if IGNORED_TOOLS.contains(&name.as_str()) => continue,
            ResponseItem::FunctionCall { .. }
                if items.get(i + 1).is_some_and(|n| matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))) => continue,
            ResponseItem::Message { role: MessageRole::User, content } => {
                let (cleaned, env) = match crate::envelope::parse_envelope(content) {
                    Some(e) => {
                        if crate::envelope::Entity::parse_label(&e.from) != Some(crate::envelope::Entity::User) { continue; }
                        (e.body.trim().to_string(), Some(e))
                    }
                    None => (content.trim().to_string(), None),
                };
                if !cleaned.is_empty() {
                    push_user_line(&mut entries, &cleaned, crate::llm::format_bubble_timestamp(rec.meta.as_ref(), env.as_ref()));
                }
            }
            ResponseItem::Message { role: MessageRole::Assistant, content } => {
                entries.push(crate::tui_state::ChatEntry::new(format!("Companion: {content}"), crate::llm::format_bubble_timestamp(rec.meta.as_ref(), None)));
            }
            ResponseItem::FunctionCallOutput { output, .. } => {
                last_clone_pred = None;
                let env = crate::envelope::parse_envelope(output);
                let body = env.as_ref().map(|e| e.body.as_str()).unwrap_or(output.as_str());
                push_user_line(&mut entries, body, crate::llm::format_bubble_timestamp(rec.meta.as_ref(), env.as_ref()));
            }
            ResponseItem::FunctionCall { call_id, name, arguments }
                if name == "ask_question" && pending_call_id.as_deref() == Some(call_id.as_str()) =>
            {
                if let Some(q) = parse_clarifying_question(arguments, last_clone_pred.take()) { pending_question = Some(q); }
            }
            ResponseItem::FunctionCall { arguments, .. } => {
                let q = extract_json_value(arguments).ok().and_then(|v| v.get("question")?.as_str().map(str::to_string)).unwrap_or_else(|| arguments.clone());
                entries.push(crate::tui_state::ChatEntry::new(format!("Companion: {q}"), crate::llm::format_bubble_timestamp(rec.meta.as_ref(), None)));
            }
        }
    }
    if entries.len() > crate::tui_state::MAX_CHAT_HISTORY {
        entries.drain(..(entries.len() - crate::tui_state::MAX_CHAT_HISTORY));
    }
    (entries, pending_question)
}

fn overlay(app: &App, t: &Theme, z: i32, card: &View) -> View {
    View::new(app).absolute().position(Edge::All, 0).bg(t.backdrop())
        .justify(Justify::Center).align_items(Align::Center).z_index(z).visible(false).child(card)
}

fn modal_shell(app: &App, t: &Theme, z: i32, max_w: u32, title: &str, col: Color, sub: &str) -> (View, View, Text, Text) {
    let (tt, st) = (Text::new(app, title).fg(col).bold(), Text::new(app, sub).fg(t.subtext0).wrap(WrapMode::Word));
    let hdr = View::new(app).gap(0).margin_edge(Edge::Bottom, 1).child(&tt).child(&st);
    let card = left_card(app, t.accent, Some(t.base), 4, 2).gap(1).width(Length::percent(88.0)).max_width(max_w).child(&hdr);
    card.on_mouse(|cx, _| cx.stop_propagation());
    let backdrop = overlay(app, t, z, &card);
    (backdrop, card, tt, st)
}

fn modal_hint(app: &App, t: &Theme, keys: &[(&str, &str)]) -> Text {
    Text::new(app, t.keycap_spans(keys)).margin_edge(Edge::Top, 1)
}

fn help_section(app: &App, t: &Theme, title: &str, pill_col: Color, rows: &[(&str, &str)]) -> View {
    let hdr = pill_text(app, t, title, t.crust, pill_col, t.base);
    let mut list = View::new(app).gap(0).margin_edge(Edge::Top, 1);
    for (k, desc) in rows {
        let (key_t, desc_t) = (Text::new(app, *k).fg(t.lavender).bold().width(14).shrink(0.0), Text::new(app, *desc).fg(t.subtext1).wrap(WrapMode::Word).grow(1.0));
        list = list.child(&View::new(app).row().gap(2).shrink(0.0).child(&key_t).child(&desc_t));
    }
    View::new(app).gap(0).grow(1.0).child(&hdr).child(&list)
}

/// Floating OpenTUI overlays (Setup Wizard, shared Quick Model Picker, Profile Switcher, Sessions, Command Palette, Help).
pub struct ModalsLayer {
    app: App,
    pub wizard_backdrop: View, pub wizard_panel: WizardPanel,
    pub quick_picker_backdrop: View, quick_picker_card: View, quick_picker_title: Text,
    quick_picker_sub: Text, pub quick_picker: ModelPickerWidget, quick_picker_hint: Text,
    pub profile_backdrop: View, profile_card: View, profile_title: Text,
    profile_sub: Text, pub profile_list: Select, profile_hint: Text,
    pub sessions: SessionsModal,
    pub palette_backdrop: View, palette_card: View, pub palette_input: Input, palette_input_wrap: View,
    palette_scroll: ScrollBox, palette_rows: RefCell<Vec<ClickRow>>, palette_on_click: RowClickCb,
    palette_empty: Text, palette_hint: Text,
    pub help_backdrop: View, help_card: View, help_scroll: ScrollBox,
    help_row_top: View, help_row_bot: View, help_sections: [View; 4], help_hint: Text,
    pub stats_backdrop: View, stats_card: View, stats_title: Text, stats_sub: Text,
    stats_scroll: ScrollBox, stats_body: Text, stats_footer: Text, stats_hint: Text,
    pub report_backdrop: View, report_card: View, report_title: Text, report_sub: Text,
    report_scroll: ScrollBox, report_body: Text, report_hint: Text,
}

impl ModalsLayer {
    pub fn new(app: &App, t: &Theme) -> Self {
        let wizard_panel = WizardPanel::new(app, t);
        let wizard_backdrop = overlay(app, t, 140, &wizard_panel.root);
        let sessions = SessionsModal::new(app, t);

        let (quick_picker_backdrop, quick_picker_card, quick_picker_title, quick_picker_sub) = modal_shell(app, t, 138, 96, "Models", t.text, "");
        let quick_picker = ModelPickerWidget::new(app, t);
        let quick_picker_hint = Text::new(app, "").fg(t.overlay1).margin_edge(Edge::Top, 1);
        quick_picker_card.add(&quick_picker.root).add(&quick_picker_hint);

        let (profile_backdrop, profile_card, profile_title, profile_sub) = modal_shell(app, t, 136, 88, "Profiles", t.accent, "Switch all 6 role models at once.");
        let profile_list = Select::new(app).show_description(true).show_scroll_indicator(true).colors(t.subtext1, t.base).selected_colors(t.text, t.surface0).height(10);
        let profile_hint = modal_hint(app, t, &[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")]);
        profile_card.add(&profile_list).add(&profile_hint);

        let (palette_backdrop, palette_card, _, _) = modal_shell(app, t, 130, 88, "Command Palette", t.text, "Search actions or type /models, /profile, /settings, /probes, /clone, /sessions, /new.");
        let palette_input = card_input(app, "Type to filter commands…");
        let palette_input_wrap = left_card(app, t.accent, Some(t.surface0), 3, 1).shrink(0.0).child(&palette_input);
        let palette_scroll = mac_scroll(app, t.surface2, t.base).content_gap(1).height(14);
        let palette_empty = Text::new(app, "  No matching commands — press Enter to run as slash command").fg(t.overlay1).visible(false);
        let palette_hint = modal_hint(app, t, &[("↑/↓", "move"), ("enter", "run"), ("esc", "close")]);
        palette_card.add(&palette_input_wrap).add(&palette_scroll).add(&palette_empty).add(&palette_hint);

        let (help_backdrop, help_card, _, _) = modal_shell(app, t, 135, 100, "Keyboard & Mouse Guide", t.accent, "Modeless navigation — every action works cleanly with keyboard or mouse.");
        type HelpSectionDef<'a> = (&'a str, Color, &'a [(&'a str, &'a str)]);
        let help_defs: [HelpSectionDef<'_>; 4] = [
            ("Navigation", t.accent, &[("Ctrl+T", "Cycle view (Chat, Probes, Clone, Settings)"), ("Ctrl+P", "Open Command Palette"), ("Ctrl+S", "Open Sessions switcher"), ("Tab / S-Tab", "Cycle focus across Chat panes or card fields"), ("Esc", "Exit thread zoom, step back, or close modal")]),
            ("Chat & Composer", t.blue, &[("Enter", "Send message"), ("Shift+Enter", "Insert newline (also Alt+Enter / Ctrl+J)"), ("/", "Inline slash commands (/models, /profile, /new)"), ("PgUp / PgDn", "Scroll conversation (or use mouse wheel)")]),
            ("Interactive Cards", t.teal, &[("↑ / ↓", "Choose option or scroll list"), ("Space", "Toggle checkbox in multi-select questions"), ("y / c / p / n", "Permission approval decisions"), ("m / p / r", "Model error: change model, profile, or retry")]),
            ("General", t.pink, &[("Mouse", "Click tabs, cards, rows, or drag text to copy"), ("Ctrl+C", "Copy selection, clear draft, or stop turn"), ("Ctrl+Q", "Quit Mochi (safe on macOS, Linux & Windows)"), ("Ctrl+/ · F1", "Toggle this guide")]),
        ];
        let help_sections = std::array::from_fn(|i| help_section(app, t, help_defs[i].0, help_defs[i].1, help_defs[i].2));
        let help_row_top = View::new(app).row().gap(4).shrink(0.0).child(&help_sections[0]).child(&help_sections[1]);
        let help_row_bot = View::new(app).row().gap(4).margin_edge(Edge::Top, 1).shrink(0.0).child(&help_sections[2]).child(&help_sections[3]);
        let help_scroll = ScrollBox::new(app).scrollbars(true).scrollbar_colors(t.surface2, t.base).height(18);
        help_scroll.add(&help_row_top).add(&help_row_bot);
        let help_hint = modal_hint(app, t, &[("esc", "close"), ("enter", "close")]);
        help_card.add(&help_scroll).add(&help_hint);

        let (stats_backdrop, stats_card, stats_title, stats_sub) = modal_shell(app, t, 134, 108, "Usage Statistics", t.accent, "Loading usage rollup…");
        let stats_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let stats_scroll = mac_scroll(app, t.surface2, t.base).height(20).child(&stats_body);
        let stats_footer = Text::new(app, "").fg(t.teal);
        let stats_hint = modal_hint(app, t, &[("1-5", "range"), ("p", "scope"), ("←/→/↑/↓", "scrub"), ("e", "export SVG"), ("o", "open"), ("esc", "close")]);
        stats_card.add(&stats_scroll).add(&stats_footer).add(&stats_hint);

        let (report_backdrop, report_card, report_title, report_sub) = modal_shell(app, t, 134, 108, "Verification Walkthrough Report", t.accent, "Loading latest report…");
        let report_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let report_scroll = mac_scroll(app, t.surface2, t.base).height(22).child(&report_body);
        let report_hint = modal_hint(app, t, &[("o", "open HTML"), ("v", "live verify"), ("e", "export"), ("r", "reload"), ("esc", "close")]);
        report_card.add(&report_scroll).add(&report_hint);

        Self {
            app: app.clone(), wizard_backdrop, wizard_panel,
            quick_picker_backdrop, quick_picker_card, quick_picker_title, quick_picker_sub, quick_picker, quick_picker_hint,
            profile_backdrop, profile_card, profile_title, profile_sub, profile_list, profile_hint, sessions,
            palette_backdrop, palette_card, palette_input, palette_input_wrap, palette_scroll,
            palette_rows: RefCell::new(Vec::new()), palette_on_click: Rc::new(RefCell::new(None)), palette_empty, palette_hint,
            help_backdrop, help_card, help_scroll, help_row_top, help_row_bot, help_sections, help_hint,
            stats_backdrop, stats_card, stats_title, stats_sub, stats_scroll, stats_body, stats_footer, stats_hint,
            report_backdrop, report_card, report_title, report_sub, report_scroll, report_body, report_hint,
        }
    }

    pub fn on_palette_click(&self, f: impl Fn(usize) + 'static) { *self.palette_on_click.borrow_mut() = Some(Box::new(f)); }
    pub fn attach_to(&self, root: &View) {
        root.add(&self.sessions.backdrop).add(&self.palette_backdrop).add(&self.help_backdrop)
            .add(&self.stats_backdrop).add(&self.report_backdrop)
            .add(&self.profile_backdrop).add(&self.quick_picker_backdrop).add(&self.wizard_backdrop);
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let (tw, th) = self.app.size();
        self.wizard_backdrop.visible(s.wizard.active);
        if s.wizard.active { self.wizard_panel.sync(&s.wizard, t); }
        self.quick_picker_backdrop.visible(s.quick_picker_open);
        if s.quick_picker_open {
            self.quick_picker_card.bg(t.base).border_color(t.accent);
            let p = &s.quick_picker;
            let title = p.locked_role.map_or_else(|| format!("Profile '{}' · Models", s.settings.active_profile_name()), |r| format!("Change {} Model", r.label()));
            self.quick_picker_title.set_text(title.fg(t.accent).bold());
            self.quick_picker_sub.set_text((if p.locked_role.is_some() { "Pick a replacement model across connected providers" } else { "Type to filter models across connected providers" }).fg(t.subtext0));
            self.quick_picker.sync(p, t, ((tw as usize * 88) / 100).min(96).saturating_sub(10), th.saturating_sub(16).clamp(5, 14) as u32);
            self.quick_picker_hint.set_text(t.keycap_spans(if p.locked_role.is_some() {
                &[("type", "filter"), ("↑/↓", "move"), ("enter", "assign & retry"), ("esc", "cancel")]
            } else { &[("type", "filter"), ("tab", "role"), ("↑/↓", "move"), ("enter", "assign"), ("esc", "done")] }));
        }
        self.profile_backdrop.visible(s.profile_modal_open);
        if s.profile_modal_open {
            self.profile_card.bg(t.base).border_color(t.accent); self.profile_title.fg(t.accent);
            self.profile_list.colors(t.subtext1, t.base).selected_colors(t.text, t.surface0);
            self.profile_hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "apply"), ("esc", "close")]));
            let (profiles, active_lbl, fb) = (s.settings.available_profiles(), s.settings.active_profile_name(), s.settings.active_provider());
            self.profile_sub.set_text(format!("Active: {active_lbl}  ·  Pick a profile to switch all 6 role models at once.").fg(t.subtext0));
            let opts: Vec<SelectOption> = profiles.iter().map(|(name, prof)| {
                let dot = if active_lbl.eq_ignore_ascii_case(name) { "●" } else { "○" };
                let provs = prof.providers_used(fb).into_iter().map(UserSettings::provider_label_for).collect::<Vec<_>>().join(" + ");
                SelectOption::new(format!("{dot} {name}   ({provs})"), format!(
                    "Comp: {}  ·  Exec: {}", s.wizard.display_name_for_model(&prof.companion_model), s.wizard.display_name_for_model(&prof.executor_model),
                ))
            }).collect();
            let (h, sel) = ((opts.len() * 2).clamp(4, 12) as u32, s.profile_cursor.min(opts.len().saturating_sub(1)));
            self.profile_list.height(h).options(opts).select(sel);
        }
        self.sessions.sync(&s.sessions, t);
        self.stats_backdrop.visible(s.stats_modal.open);
        if s.stats_modal.open {
            self.stats_card.bg(t.base).border_color(t.accent);
            self.stats_scroll.height((th as u32).saturating_sub(13).clamp(10, 26)).scrollbar_colors(t.surface2, t.base);
            self.stats_hint.set_text(t.keycap_spans(&[("1-5", "range"), ("p", "scope"), ("←/→/↑/↓", "scrub"), ("e", "export SVG"), ("o", "open"), ("esc", "close")]));
            let scope = if s.stats_modal.project_only { s.project_label.as_str() } else { "All Projects" };
            self.stats_title.set_text(format!("Usage Statistics · {scope} · {}", s.stats_modal.range.label()).fg(t.accent).bold());
            let ranges = crate::usage_stats::UsageRange::all_variants()
                .iter()
                .enumerate()
                .map(|(i, r)| if *r == s.stats_modal.range { format!("[{}:{}]", i + 1, r.short_label()) } else { format!("{}:{}", i + 1, r.short_label()) })
                .collect::<Vec<_>>()
                .join("  ");
            self.stats_sub.set_text(format!("{ranges}   ·   Scope: {}", if s.stats_modal.project_only { "Project (p)" } else { "Global (p)" }).fg(t.subtext0));
            if s.stats_modal.loading && s.stats_modal.report.is_none() {
                self.stats_body.set_text("Syncing usage.db from system.jsonl…".fg(t.overlay1));
                self.stats_footer.set_text("");
            } else if let Some(err) = &s.stats_modal.error {
                self.stats_body.set_text(format!("Error: {err}").fg(t.red));
                self.stats_footer.set_text("");
            } else if let Some(rep) = &s.stats_modal.report {
                use crate::usage_card::{format_cost, format_duration_ms, format_tokens};
                let mut sp: Vec<Span<'static>> = Vec::new();
                sp.push("Tokens   ".fg(t.subtext0).bold());
                sp.push(format_tokens(rep.total_tokens).fg(t.text).bold());
                sp.push(format!("  (In {} · Cached {} [{:.1}%] · Out {})\n", format_tokens(rep.input_tokens), format_tokens(rep.cached_tokens), rep.cache_hit_pct, format_tokens(rep.output_tokens)).fg(t.overlay1));
                sp.push("Spend    ".fg(t.subtext0).bold());
                sp.push(format_cost(rep.cost_usd).fg(t.green).bold());
                sp.push(format!("  (Est. cache savings {} · {} calls · {})\n", format_cost(rep.estimated_cache_savings_usd), rep.llm_calls, format_duration_ms(rep.active_ms)).fg(t.teal));
                sp.push("Streaks  ".fg(t.subtext0).bold());
                sp.push(format!("{}d current", rep.current_streak).fg(t.peach).bold());
                sp.push(format!("  ·  Longest {}d  ·  {} active days ({} all-time)  ·  {} chats\n", rep.longest_streak, rep.active_days, rep.all_time_active_days, rep.total_chats).fg(t.overlay1));
                if let Some(pd) = &rep.peak_day {
                    sp.push("Peak Day ".fg(t.subtext0).bold());
                    sp.push(format!("{}  ·  {} tokens  ·  {}  ·  {}\n", pd.day, format_tokens(pd.total_tokens), format_cost(pd.cost_usd), pd.top_model).fg(t.text));
                }
                if let Some(pc) = &rep.peak_chat {
                    sp.push("PeakChat ".fg(t.subtext0).bold());
                    sp.push(format!("{}  ·  {} tokens  ·  {} msgs  ·  {}\n", crate::fs_util::truncate_chars(&pc.title, 34), format_tokens(pc.total_tokens), pc.user_messages, format_cost(pc.cost_usd)).fg(t.text));
                }
                sp.push("\nActivity Heatmap (52 weeks)\n".fg(t.accent).bold());
                let ramp = [t.surface0, Color::rgb(59, 94, 76), Color::rgb(85, 139, 103), Color::rgb(120, 186, 133), t.green];
                const DOW_LBL: [&str; 7] = ["Mon ", "    ", "Wed ", "    ", "Fri ", "    ", "    "];
                let sel_w = s.stats_modal.cursor_week.min(rep.heatmap.weeks.saturating_sub(1));
                let sel_d = s.stats_modal.cursor_day.min(6);
                for (dow, lbl) in DOW_LBL.iter().enumerate() {
                    sp.push((*lbl).fg(t.overlay1));
                    for w in 0..rep.heatmap.weeks {
                        if let Some(cell) = rep.heatmap.cell(w, dow) {
                            let is_sel = w == sel_w && dow == sel_d;
                            if is_sel {
                                sp.push("◆".fg(t.accent).bold());
                            } else if cell.in_future {
                                sp.push(" ".into());
                            } else {
                                sp.push("▪".fg(ramp[cell.level.min(4) as usize]));
                            }
                        }
                    }
                    sp.push("\n".into());
                }
                sp.push("    Less ".fg(t.overlay1));
                for c in ramp { sp.push("▪ ".fg(c)); }
                sp.push("More\n".fg(t.overlay1));
                if !rep.top_models.is_empty() {
                    sp.push("\nTop Models\n".fg(t.accent).bold());
                    for m in rep.top_models.iter().take(5) {
                        let filled = ((m.share_pct / 100.0) * 14.0).round().clamp(0.0, 14.0) as usize;
                        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(14 - filled));
                        sp.push(format!("  {:<24} ", crate::fs_util::truncate_chars(&m.model, 24)).fg(t.text));
                        sp.push(bar.fg(t.blue));
                        sp.push(format!("  {:>7} ({:>4.1}%)  cache {:>4.1}%  {}\n", format_tokens(m.total_tokens), m.share_pct, m.cache_hit_pct, format_cost(m.cost_usd)).fg(t.subtext1));
                    }
                }
                self.stats_body.set_text(sp);
                if let Some(cell) = rep.heatmap.cell(sel_w, sel_d) {
                    let foot = if cell.in_future {
                        format!("Selected: {} (future)", cell.date)
                    } else {
                        let mdl = if cell.top_model.is_empty() { "—".to_string() } else { cell.top_model.clone() };
                        format!("Selected: {}  ·  {} tokens  ·  {}  ·  {} calls  ·  top: {mdl}", cell.date, format_tokens(cell.total_tokens), format_cost(cell.cost_usd), cell.llm_calls)
                    };
                    self.stats_footer.set_text(foot.fg(t.teal));
                } else {
                    self.stats_footer.set_text("");
                }
            }
        }

        self.report_backdrop.visible(s.report_modal.open);
        if s.report_modal.open {
            self.report_card.bg(t.base).border_color(t.accent);
            self.report_scroll.height((th as u32).saturating_sub(12).clamp(10, 26)).scrollbar_colors(t.surface2, t.base);
            self.report_hint.set_text(t.keycap_spans(&[("o", "open HTML"), ("v", "live verify"), ("e", "export"), ("r", "reload"), ("esc", "close")]));
            if s.report_modal.loading && s.report_modal.report.is_none() {
                self.report_title.set_text("Verification Walkthrough Report".fg(t.accent).bold());
                self.report_sub.set_text("Loading latest walkthrough report…".fg(t.subtext0));
                self.report_body.set_text("");
            } else if let Some(err) = &s.report_modal.error {
                self.report_title.set_text("Verification Walkthrough Report".fg(t.red).bold());
                self.report_sub.set_text(err.clone().fg(t.red));
                self.report_body.set_text("");
            } else if let Some(rep) = &s.report_modal.report {
                let vcol = match rep.verdict {
                    crate::report::WalkthroughVerdict::VerifiedPass => t.green,
                    crate::report::WalkthroughVerdict::Partial => t.yellow,
                    crate::report::WalkthroughVerdict::Escalated => t.peach,
                    crate::report::WalkthroughVerdict::Failed => t.red,
                };
                self.report_title.set_text(format!("Walkthrough · {} · {}", rep.verdict.label(), rep.run_id).fg(vcol).bold());
                self.report_sub.set_text(format!("{}  ·  {}/{} Probes PASS  ·  {} visual proof(s)", rep.created_at_iso, rep.probes_passed(), rep.probes.len(), rep.visual_proof_count()).fg(t.subtext0));
                let mut sp: Vec<Span<'static>> = Vec::new();
                if s.report_modal.verifying {
                    sp.push("● Running live Probe verification against workspace…\n\n".fg(t.yellow).bold());
                } else if let Some(live) = &s.report_modal.live_verify {
                    let ok = live.matches_report && live.all_passed_now;
                    sp.push(format!("Live Verification: {}\n", if ok { "MATCHES REPORT" } else { "DRIFTED" }).fg(if ok { t.green } else { t.red }).bold());
                    for p in &live.probes {
                        let tag = if p.missing { "MISSING" } else if p.live_passed { "PASS" } else { "FAIL" };
                        sp.push(format!("  [{tag}] {} ({}) — {}\n", p.name, if p.source_hash_matched { "hash ok" } else { "hash drifted" }, p.detail).fg(if p.live_passed && p.source_hash_matched { t.green } else { t.red }));
                    }
                    sp.push("\n".into());
                }
                sp.push(crate::report::render_walkthrough_terminal(rep, false).fg(t.text));
                self.report_body.set_text(sp);
            } else {
                self.report_title.set_text("Verification Walkthrough Report".fg(t.accent).bold());
                self.report_sub.set_text("No walkthrough report generated for this conversation yet.".fg(t.subtext0));
                self.report_body.set_text("Run a task to generate an evidence-backed walkthrough automatically (saved under the conversation's reports/ folder — zero workspace git pollution).".fg(t.overlay1));
            }
        }

        self.help_backdrop.visible(s.help_open);
        if s.help_open {
            let narrow = tw < 96;
            self.help_card.bg(t.base).border_color(t.accent).padding_x(if narrow { 2 } else { 4 }).padding_y(if th < 28 { 1 } else { 2 });
            self.help_scroll.height((th as u32).saturating_sub(if th < 28 { 9 } else { 14 }).clamp(8, 22)).scrollbar_colors(t.surface2, t.base);
            for sec in &self.help_sections { if narrow { sec.grow(0.0).shrink(0.0); } else { sec.grow(1.0).shrink(1.0); } }
            for row in [&self.help_row_top, &self.help_row_bot] { if narrow { row.column().gap(1); } else { row.row().gap(4); } }
            self.help_hint.set_text(t.keycap_spans(&[("esc", "close"), ("enter", "close")]));
        }
        self.palette_backdrop.visible(s.palette_open);
        if s.palette_open {
            self.palette_card.bg(t.base).border_color(t.accent);
            self.palette_input_wrap.bg(t.surface0).border_color(t.accent).padding_x(if tw < 90 { 2 } else { 3 }).padding_y(u32::from(th >= 28));
            self.palette_scroll.scrollbar_colors(t.surface2, t.base);
            self.palette_hint.set_text(t.keycap_spans(&[("↑/↓", "move"), ("enter", "run"), ("esc", "close")]));
            if self.palette_input.value() != s.palette_query { self.palette_input.set_value(&s.palette_query); }
            let matches = palette_entries(&s.palette_query);
            if matches.is_empty() { self.palette_scroll.visible(false); self.palette_empty.fg(t.overlay1).visible(true); return; }
            self.palette_empty.visible(false);
            self.palette_scroll.visible(true).height(if th < 28 { 6 } else { 14 });
            let mut pool = self.palette_rows.borrow_mut();
            ensure_click_rows(&self.app, &self.palette_scroll, &mut pool, matches.len(), t.base, &self.palette_on_click);
            let sel = s.palette_cursor.min(matches.len() - 1);
            for (i, (e, w)) in matches.iter().zip(pool.iter()).enumerate() {
                let (is_sel, fill) = (i == sel, if i == sel { t.surface0 } else { t.base });
                w.row.bg(fill).border_color(if is_sel { t.accent } else { t.base });
                let badge_col = match e.badge {
                    "MODEL" | "WEB" | "STATS" => t.blue, "PROFILE" | "EDIT" | "REPORT" => t.teal, "SETUP" => t.peach, "CLONE" => t.green,
                    "CHAT" => t.lavender, "EXT" => t.pink, "JUDGE" => t.yellow, _ => t.accent,
                };
                let mut lsp = t.pill_spans(format!("{:^7}", e.badge), t.crust, badge_col, fill);
                lsp.push("  ".into());
                lsp.push(if is_sel { e.label.fg(t.text).bold() } else { e.label.fg(t.subtext1) });
                w.left.set_text(lsp);
                if e.hint.is_empty() { w.right.set_text(""); }
                else if is_sel { w.right.set_text(e.hint.fg(t.lavender).bold()); }
                else { w.right.set_text(e.hint.fg(t.overlay1)); }
            }
            if let Some(sel_w) = pool.get(sel) { self.palette_scroll.scroll_into_view(&sel_w.row); }
        }
    }
}
