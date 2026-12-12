use crate::{
    banner::ASCII_LINES, clone_trainer::CloneTunePreset, config::{DeciderKind, UserSettings},
    setup::resources_dir, setup_wizard::{SetupWizardState, WizardStep}, theme::Theme,
};
use opentui::prelude::*;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Reusable OpenTUI Setup Wizard panel (used both standalone and as a centered TUI modal).
pub struct WizardPanel {
    pub root: View,
    banner: Text,
    timeline: Text,
    step_header: Text,
    step_body: Text,
    models_list: Select,
    presets_list: Select,
    footer: Text,
}

impl WizardPanel {
    pub fn new(app: &App, t: &Theme, standalone: bool) -> Self {
        let banner = Text::new(app, "").fg(t.text);
        let timeline = Text::new(app, "").fg(t.subtext0);
        let timeline_box = View::new(app)
            .border(BorderStyle::Single).border_sides(Sides::RIGHT).border_color(t.surface0)
            .width(26).padding_x(1).child(&timeline);

        let step_header = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let step_body = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let models_list = Select::new(app)
            .show_description(false).show_scroll_indicator(true)
            .selected_colors(t.yellow, t.surface0).grow(1.0).visible(false);
        let presets_list = Select::new(app)
            .show_description(false)
            .selected_colors(t.green, t.surface0).height(6).visible(false);

        let step_panel = View::new(app)
            .padding_x(2).gap(1).grow(1.0)
            .child(&step_header).child(&step_body).child(&models_list).child(&presets_list);

        let body = View::new(app).row().grow(1.0).child(&timeline_box).child(&step_panel);
        let footer = Text::new(app, "").bg(t.mantle);

        let (wp, hp) = if standalone { (94.0, 92.0) } else { (88.0, 84.0) };
        let root = View::new(app)
            .border(BorderStyle::Rounded).border_color(t.accent).bg(t.mantle)
            .title(" ◆ MOCHI SETUP ").title_color(t.accent)
            .width(Length::percent(wp)).max_width(114)
            .height(Length::percent(hp)).max_height(34)
            .padding_x(1).gap(1)
            .child(&banner).child(&body).child(&footer);
        Self { root, banner, timeline, step_header, step_body, models_list, presets_list, footer }
    }

    pub fn sync(&self, w: &SetupWizardState, t: &Theme) {
        let step_badge = format!("Step {} of 5 — {}", w.step.index() + 1, w.step.title());
        self.banner.set_text(vec![
            format!(" {}  ", ASCII_LINES[0]).fg(t.accent).bold(), "Done right, not just done.\n".fg(t.text).bold(),
            format!(" {}  ", ASCII_LINES[1]).fg(t.accent).bold(), format!("{step_badge}\n").fg(t.yellow).bold(),
            format!(" {}  ", ASCII_LINES[2]).fg(t.accent).bold(), w.config_path.display().to_string().fg(t.overlay0),
        ]);

        let cur = w.step.index();
        let mut tl: Vec<Span<'static>> = Vec::new();
        for (idx, step) in WizardStep::ALL.iter().enumerate() {
            let (dot, col) = if idx < cur { ("✓", t.green) } else if idx == cur { ("●", t.accent) } else { ("○", t.overlay0) };
            let line = format!(" {dot} {}. {}\n", idx + 1, step.title());
            tl.push(if idx <= cur { line.fg(col).bold() } else { line.fg(col) });
            if idx + 1 < WizardStep::ALL.len() {
                tl.push(" │\n".fg(if idx < cur { t.green } else { t.surface1 }));
            }
        }
        self.timeline.set_text(tl);

        self.models_list.visible(false);
        self.presets_list.visible(false);
        match w.step {
            WizardStep::ProviderKey => self.sync_provider(w, t),
            WizardStep::Models => self.sync_models(w, t),
            WizardStep::CloneTune => self.sync_clone(w, t),
            WizardStep::Install => self.sync_install(w, t),
            WizardStep::Summary => self.sync_summary(w, t),
        }
        self.sync_footer(w, t);
    }

    fn sync_provider(&self, w: &SetupWizardState, t: &Theme) {
        let is_oc = w.provider == "opencode";
        let chain = w.provider_priority.iter().enumerate().map(|(i, p)| {
            let st = if w.is_provider_enabled(p) { "ON" } else { "OFF" };
            format!("{}. {} [{st}, {}]", i + 1, UserSettings::provider_label_for(p), w.key_mask_for(p))
        }).collect::<Vec<_>>().join("  →  ");
        let ph = if is_oc { "(blank keeps current, or paste OpenCode Console API key)" } else { "(blank keeps current, or paste sk-or-v1-...)" };
        let masked = if w.api_key_input.is_empty() { ph.fg(t.overlay0) }
            else { format!("{}_", "*".repeat(w.api_key_input.len())).fg(t.accent).bold() };
        let oc_sp = if is_oc { " OpenCode ".fg(t.crust).bg(t.accent).bold() } else { " OpenCode ".fg(t.subtext0).bg(t.surface0) };
        let or_sp = if !is_oc { " OpenRouter ".fg(t.crust).bg(t.accent).bold() } else { " OpenRouter ".fg(t.subtext0).bg(t.surface0) };
        self.step_header.set_text("Providers, Priority & Credentials".fg(t.text).bold());
        let mut spans: Vec<Span<'static>> = vec![
            "Editing  : ".fg(t.subtext0), oc_sp, " ".into(), or_sp, "  (Tab/←/→)\n".fg(t.overlay0),
            "Fallback : ".fg(t.subtext0), format!("{chain}\n").fg(t.green),
            "Controls : ".fg(t.subtext0), "↑ promote #1 · ↓ toggle ON/OFF · 0600 auth.json\n\n".fg(t.overlay0),
            (if is_oc { "OpenCode API Key (OPENCODE_API_KEY):\n" } else { "OpenRouter API Key (OPENROUTER_API_KEY):\n" }).fg(t.yellow),
            "▸ ".fg(t.accent), masked, "\n\n".into(),
            w.status_msg.clone().fg(t.yellow),
        ];
        if is_oc { spans.push("\nNote: OpenCode Console API -> Settings/API -> Create API key.".fg(t.overlay0)); }
        if crate::auth::opencode_oauth_enabled() { spans.push("\nDev preview: `mochi auth login opencode --oauth` then reopen this wizard.".fg(t.overlay0)); }
        self.step_body.set_text(spans);
    }

    fn sync_models(&self, w: &SetupWizardState, t: &Theme) {
        let roles = ["Orch", "Spec", "Exec", "Decider", "Research"];
        let d_mode = if w.decider_kind == DeciderKind::Decision { "Decision API" } else { "LLM" };
        let filtered = w.filtered_models();
        let cat_tag = if w.catalog_live { format!("{} live", w.catalog.len()) } else { "curated (fetching live...)".into() };
        let mut hdr: Vec<Span<'static>> = vec![format!("Searchable Model Picker (Tab: role · → on Decider: {d_mode})\n").fg(t.text).bold()];
        for (i, label) in roles.iter().enumerate() {
            hdr.push(if i == w.role_idx { format!(" {label} ").fg(t.crust).bg(t.accent).bold() } else { format!(" {label} ").fg(t.subtext0).bg(t.surface0) });
            hdr.push(" ".into());
        }
        self.step_header.set_text(hdr);
        self.step_body.set_text(vec![
            "Active: ".fg(t.subtext0), format!("{}\n", w.current_role_model()).fg(t.green),
            "Search: ".fg(t.yellow), format!("{}_", w.model_search).fg(t.accent),
            format!("   ({} matches · {cat_tag})", filtered.len()).fg(t.overlay0),
        ]);
        let opts: Vec<String> = filtered.iter().map(|m| {
            let badge = if m.free { "[FREE]" } else { "[PAID]" };
            format!("{:<38} {badge} {:<4} {}", m.id, m.context_label, m.tag)
        }).collect();
        let sel = w.model_cursor.min(opts.len().saturating_sub(1));
        self.models_list.options(opts).select(sel).visible(true);
    }

    fn sync_clone(&self, w: &SetupWizardState, t: &Theme) {
        self.step_header.set_text("Local User Clone & Continuous Fine-Tuning".fg(t.text).bold());
        self.step_body.set_text(vec![
            "Base Model : ".fg(t.subtext0), format!("{}\n", w.clone_model).fg(t.accent),
            "Endpoint   : ".fg(t.subtext0), format!("{}\n\n", w.clone_url).fg(t.overlay0),
            "Select background QLoRA preset (changeable anytime in 4 Settings):".fg(t.yellow),
        ]);
        let presets = [CloneTunePreset::Feather, CloneTunePreset::Balanced, CloneTunePreset::Fast, CloneTunePreset::Custom];
        let opts: Vec<String> = presets.iter().enumerate().map(|(i, p)| {
            let mark = if *p == w.clone_preset { "●" } else { "○" };
            format!("{mark} ({}) {}", i + 1, p.description())
        }).collect();
        let idx = presets.iter().position(|p| *p == w.clone_preset).unwrap_or(0);
        self.presets_list.options(opts).select(idx).visible(true);
    }

    fn sync_install(&self, w: &SetupWizardState, t: &Theme) {
        let spin = SPINNER[w.spinner_tick % SPINNER.len()];
        self.step_header.set_text(vec![
            "Install & Verify Local Runtime\n".fg(t.text).bold(),
            "Resources: ".fg(t.subtext0), resources_dir(&w.data_dir).display().to_string().fg(t.overlay0),
        ]);
        let mut spans: Vec<Span<'static>> = Vec::new();
        for item in w.readiness.checklist_lines() {
            let ok = item.starts_with("[x]");
            let (sym, col) = if ok { ("✓", t.green) } else if w.bootstrapping { (spin, t.accent) } else { ("○", t.yellow) };
            spans.push(format!("{sym} {}\n", item.trim_start_matches("[x] ").trim_start_matches("[ ] ")).fg(col));
        }
        if !w.bootstrap_log.is_empty() {
            spans.push("\n".into());
            for l in &w.bootstrap_log { spans.push(format!("› {l}\n").fg(t.overlay0)); }
        }
        let prompt = if w.bootstrapping { format!("\n{spin} Installing local dependencies & RAG model...") }
            else if w.readiness.is_complete() { "\n✓ Everything is installed! Press Enter to review summary.".into() }
            else { "\nPress Enter to install missing components, or [S] to skip for now.".into() };
        spans.push(prompt.fg(t.yellow));
        self.step_body.set_text(spans);
    }

    fn sync_summary(&self, w: &SetupWizardState, t: &Theme) {
        let key = w.key_mask_for(&w.provider);
        let (lbl, col) = if w.readiness.is_complete() { ("✓ Ready — all components verified", t.green) } else { ("● Partial — some local items skipped", t.yellow) };
        self.step_header.set_text(lbl.fg(col).bold());
        self.step_body.set_text(vec![
            "Provider     : ".fg(t.subtext0), format!("{} ({key})\n", w.provider).fg(t.text),
            "Orchestrator : ".fg(t.subtext0), format!("{}\n", w.orchestrator_model).fg(t.text),
            "Specifier    : ".fg(t.subtext0), format!("{}\n", w.specifier_model).fg(t.text),
            "Executor     : ".fg(t.subtext0), format!("{}\n", w.executor_model).fg(t.text),
            "Decider      : ".fg(t.subtext0), format!("{} ({:?})\n", w.decider_model, w.decider_kind).fg(t.blue),
            "Web Research : ".fg(t.subtext0), format!("{}\n", w.research_model).fg(t.text),
            "Clone Preset : ".fg(t.subtext0), format!("{} ({})\n", w.clone_preset.label(), w.clone_model).fg(t.accent),
            "Config Path  : ".fg(t.subtext0), format!("{}\n\n", w.config_path.display()).fg(t.overlay0),
            "Press Enter to launch Mochi!".fg(t.accent).bold(),
        ]);
    }

    fn sync_footer(&self, w: &SetupWizardState, t: &Theme) {
        let pairs: &[(&str, &str)] = match w.step {
            WizardStep::ProviderKey => &[("Tab/←/→", "Provider"), ("↑", "#1 Priority"), ("↓", "ON/OFF"), ("Enter", "Save & Next"), ("Esc", "Exit")],
            WizardStep::Models => &[("Type", "Search"), ("↑/↓", "Pick"), ("Tab", "Role"), ("→", "Decider API"), ("Enter", "Assign/Next"), ("Shift+Tab", "Back")],
            WizardStep::CloneTune => &[("↑/↓", "Preset"), ("1-4", "Pick"), ("Enter", "Next"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
            WizardStep::Install => &[("Enter", "Install/Next"), ("S", "Skip"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
            WizardStep::Summary => &[("Enter", "Launch Mochi"), ("Shift+Tab", "Back"), ("Esc", "Exit")],
        };
        let mut spans: Vec<Span<'static>> = vec![" ".into()];
        for (k, lbl) in pairs {
            spans.push(format!(" {k} ").fg(t.text).bg(t.surface0).bold());
            spans.push(format!(" {lbl}  ").fg(t.subtext0));
        }
        self.footer.set_text(spans);
    }
}
