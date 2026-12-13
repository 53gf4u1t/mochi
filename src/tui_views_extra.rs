use crate::config::{PERSONA_WRITING_GUIDE, UserSettings, mask_api_key};
use crate::ext_cli::format_badges;
use crate::ext_router::ExtensionsStore;
use crate::mcp_config::discover_mcp_servers;
use crate::session::SessionStore;
use crate::setup::{SetupReadiness, check_readiness, resources_dir};
use crate::skills::discover_skills;
use crate::theme::{Theme, ThemePalette, render_braille_chart};
use crate::tui_state::AppState;
use crate::web_search::{VALID_CATEGORIES, find_rustxng_binary, rustxng_config_path};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::RefCell;
use std::time::{Duration, Instant};

const SETTINGS_SECTIONS: [&str; 8] = [
    "1. Providers", "2. Models & Decider", "3. Clone Fine-Tune", "4. Theme & Colors",
    "5. PERSONA.md", "6. Cold Archives", "7. Web Search", "8. Extensions",
];

fn kpi_card(app: &App, title: &str, t: &Theme) -> (View, Text) {
    let val = Text::new(app, "—").fg(t.text).bold().wrap(WrapMode::None);
    let card = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
        .padding_x(3).padding_y(1).grow(1.0).child(&Text::new(app, title).fg(t.overlay0).wrap(WrapMode::None)).child(&val);
    (card, val)
}

/// 3 Clone Lab & Telemetry (4 KPI cards + responsive Y-axis Braille EMA loss sparkline + Config/Health).
pub struct CloneView {
    app: App,
    pub root: View,
    kpi_cards: [View; 4],
    kpi_vals: [Text; 4],
    chart_panel: View,
    chart_text: Text,
    cfg_card: View,
    cfg_text: Text,
    health_card: View,
    health_text: Text,
    readiness_cache: RefCell<Option<(Instant, SetupReadiness)>>,
}

impl CloneView {
    pub fn new(app: &App, t: &Theme) -> Self {
        let ((c0, v0), (c1, v1), (c2, v2), (c3, v3)) = (
            kpi_card(app, "Clone Base", t), kpi_card(app, "Preset / State", t),
            kpi_card(app, "EMA Loss", t), kpi_card(app, "Steps / RAM", t),
        );
        let kpi_row = View::new(app).row().gap(2).child(&c0).child(&c1).child(&c2).child(&c3);
        let chart_text = Text::new(app, "").fg(t.blue);
        let chart_panel = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.accent).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(1).grow(1.0)
            .child(&Text::new(app, "Continuous QLoRA EMA Loss (Local MLX / llama-server)").fg(t.text).bold().shrink(0.0)).child(&chart_text);
        let (cfg_text, health_text) = (Text::new(app, "").fg(t.text), Text::new(app, "").fg(t.text));
        let cfg_card = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(0).height(6).grow(1.2)
            .child(&Text::new(app, "Trainer Config").fg(t.subtext0).bold()).child(&cfg_text);
        let health_card = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT).border_color(t.surface1).bg(t.mantle)
            .padding_x(3).padding_y(1).gap(0).height(6).grow(1.0)
            .child(&Text::new(app, "Runtime Health").fg(t.subtext0).bold()).child(&health_text);
        let bottom = View::new(app).row().gap(2).child(&cfg_card).child(&health_card);
        let root = View::new(app).gap(1).padding_x(2).grow(1.0).visible(false).child(&kpi_row).child(&chart_panel).child(&bottom);
        Self { app: app.clone(), root, kpi_cards: [c0, c1, c2, c3], kpi_vals: [v0, v1, v2, v3], chart_panel, chart_text, cfg_card, cfg_text, health_card, health_text, readiness_cache: RefCell::new(None) }
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let base = s.settings.clone_model.rsplit('/').next().unwrap_or("Qwen3.5-2B").to_string();
        let loss_s = s.clone_metrics.ema_loss.map(|l| format!("{l:.4}")).unwrap_or_else(|| "warming".into());
        let preset_lbl = {
            let mut c = s.clone_metrics.preset.chars();
            match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
        };
        let state_lbl = match s.clone_metrics.state.as_str() {
            "waiting_data" => "Waiting", "idle" => "Idle", "paused" => "Paused", "training" => "Training", other => other,
        };
        let (tw, th) = self.app.size();
        let compact = th < 30;
        let box_px = if tw < 96 { 2 } else { 3 };
        let kpi_py = u32::from(!compact);
        for c in &self.kpi_cards { c.padding_x(if tw < 96 { 1 } else { box_px }).padding_y(kpi_py); }
        self.kpi_vals[0].set_text((if tw < 96 { base.split('-').take(2).collect::<Vec<_>>().join("-") } else { base }).fg(t.accent).bold());
        self.kpi_vals[1].set_text(format!("{preset_lbl} · {state_lbl}").fg(t.green).bold());
        self.kpi_vals[2].set_text(loss_s.fg(t.blue).bold());
        self.kpi_vals[3].set_text(format!("{} st · {} MB", s.clone_metrics.total_trained_steps, s.clone_metrics.mem_mb.unwrap_or(0)).fg(t.text).bold());
        self.chart_panel.padding_x(box_px);
        let bottom_h = if compact { 4 } else { 6 };
        self.cfg_card.height(bottom_h).padding_x(box_px).padding_y(if compact { 0 } else { 1 });
        self.health_card.height(bottom_h).padding_x(box_px).padding_y(if compact { 0 } else { 1 });
        let mut sp: Vec<Span<'static>> = vec![
            format!("{} · {} examples · {:.2} st/s\n", s.clone_metrics.message, s.clone_metrics.examples, s.clone_metrics.ema_steps_per_sec.unwrap_or(0.0)).fg(t.subtext0),
        ];
        if s.loss_history.is_empty() {
            sp.push("\n  No training steps yet — your Clone starts learning automatically as you answer questions and review verdicts.".fg(t.overlay0));
        } else {
            let (lo, hi) = s.loss_history.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.70, 1.50) };
            let root_px = if tw < 92 { 1 } else if tw >= 150 { 3 } else { 2 };
            let root_py = usize::from(th >= 26);
            let kpi_h = 2 + 2 * (kpi_py as usize);
            let overhead_x = 2 * root_px + 1 + 2 * (box_px as usize) + 7;
            // header(1) + footer(1) + root_py*2 + kpi_h + bottom_h + root_gaps(2) + chart_py(2) + title(1) + gap(1) + subtitle(1)
            let overhead_y = 2 + 2 * root_py + kpi_h + (bottom_h as usize) + 7;
            let chart_cols = (tw as usize).saturating_sub(overhead_x).max(20);
            let chart_rows = (th as usize).saturating_sub(overhead_y).max(4);
            let rows = render_braille_chart(&s.loss_history, chart_cols, chart_rows);
            let total = rows.len().max(1);
            for (idx, row) in rows.into_iter().enumerate() {
                let axis = if idx == 0 { format!("{hi:>4.2} ┤ ") } else if idx + 1 == total { format!("{lo:>4.2} ┤ ") }
                    else if idx == total / 2 { format!("{:>4.2} ┤ ", (lo + hi) * 0.5) } else { "     │ ".into() };
                sp.push(axis.fg(t.overlay0));
                let nl = if idx + 1 < total { "\n" } else { "" };
                sp.push(format!("{row}{nl}").fg(t.blue));
            }
        }
        self.chart_text.set_text(sp);
        let ep = if tw < 96 { s.settings.clone_url.trim_start_matches("http://").trim_start_matches("https://").split('/').next().unwrap_or(&s.settings.clone_url) } else { &s.settings.clone_url };
        self.cfg_text.set_text(vec![
            format!("Endpoint : {ep}\nLoRA     : r={} · seq={} · bs={}\nCooldown : {}ms · MLX cache {}MB",
                s.settings.clone_tune.rank, s.settings.clone_tune.max_seq_length,
                s.settings.clone_tune.batch_size, s.settings.clone_tune.step_cooldown_ms, s.settings.clone_tune.mlx_cache_mb).fg(t.text),
        ]);
        let rd = {
            let mut cache = self.readiness_cache.borrow_mut();
            match cache.as_ref() {
                Some((ts, r)) if ts.elapsed() < Duration::from_secs(5) => r.clone(),
                _ => { let r = check_readiness(&s.config_path, &s.data_dir, &s.settings); *cache = Some((Instant::now(), r.clone())); r }
            }
        };
        let dec = s.settings.decider_model.rsplit('/').next().unwrap_or(&s.settings.decider_model);
        self.health_text.set_text(vec![
            "Embedder   ".fg(t.subtext0), (if rd.embedding_model_installed { "● Ready\n" } else { "○ Missing\n" }).fg(if rd.embedding_model_installed { t.green } else { t.yellow }),
            "Clone Venv ".fg(t.subtext0), (if rd.clone_runtime_synced { "● Ready\n" } else { "○ Missing\n" }).fg(if rd.clone_runtime_synced { t.green } else { t.yellow }),
            "Decider    ".fg(t.subtext0), format!("{dec} · {:?}", s.settings.decider_kind).fg(t.blue),
        ]);
    }
}

type ExtRowsCache = RefCell<Option<(Instant, u64, Vec<[String; 5]>)>>;

/// 4 Settings (prebuilt `Select` left sidebar + detail `ScrollBox` + `Table` for Extensions + `Textarea` for PERSONA.md).
pub struct SettingsView {
    app: App,
    pub root: View,
    pub rail: Select,
    rail_box: View,
    detail_card: View,
    detail_text: Text,
    pub ext_table: Table,
    pub persona_editor: Textarea,
    palette_cache: RefCell<Option<(Instant, ThemePalette)>>,
    ext_rows_cache: ExtRowsCache,
    rustxng_bin_cache: RefCell<Option<(Instant, bool)>>,
}

impl SettingsView {
    pub fn new(app: &App, t: &Theme) -> Self {
        let rail = Select::new(app).options(SETTINGS_SECTIONS).show_description(false).colors(t.subtext0, t.mantle).selected_colors(t.accent, t.surface0).grow(1.0);
        let rail_box = View::new(app).border(BorderStyle::Single).border_sides(Sides::RIGHT).border_color(t.surface0).bg(t.mantle)
            .padding_x(2).padding_y(1).gap(1).width(26)
            .child(&Text::new(app, "Settings").fg(t.text).bold()).child(&rail);
        let detail_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word).selectable(true);
        let ext_table = Table::new(app).set_columns([
            Column::new("Kind").width(ColumnWidth::Cells(7)), Column::new("State").width(ColumnWidth::Cells(6)),
            Column::new("Name").width(ColumnWidth::Cells(22)), Column::new("Agents").width(ColumnWidth::Cells(22)), Column::new("Source"),
        ]).striped(true).grow(1.0).visible(false);
        let persona_editor = Textarea::new(app).placeholder("Write standing preferences for Mochi...")
            .wrap(WrapMode::Word).bind("ctrl+v", EditorAction::Paste).grow(1.0).visible(false);
        let scroll = ScrollBox::new(app).scroll_acceleration(MacOsScroll::default()).content_gap(1).grow(1.0);
        scroll.add(&detail_text).add(&ext_table).add(&persona_editor);
        let detail_card = View::new(app).bg(t.mantle).padding_x(3).padding_y(1).grow(1.0).child(&scroll);
        let root = View::new(app).row().gap(0).padding_x(2).grow(1.0).visible(false).child(&rail_box).child(&detail_card);
        Self {
            app: app.clone(), root, rail, rail_box, detail_card, detail_text, ext_table, persona_editor,
            palette_cache: RefCell::new(None), ext_rows_cache: RefCell::new(None), rustxng_bin_cache: RefCell::new(None),
        }
    }

    pub fn sync(&self, s: &AppState, t: &Theme) {
        let (tw, th) = self.app.size();
        let roomy = tw >= 100 && th >= 30;
        self.rail_box.width(if tw < 92 { 24 } else { 28 }).padding_x(if tw < 92 { 1 } else { 2 }).padding_y(if roomy { 2 } else { 1 });
        self.detail_card.padding_x(if roomy { 4 } else { 2 }).padding_y(if roomy { 2 } else { 1 });
        self.rail.select(s.settings_section.min(7));
        self.detail_card.border_color(if s.editing_persona { t.accent } else { t.mantle });
        if s.settings_section != 7 { self.ext_table.visible(false); }
        self.persona_editor.visible(s.settings_section == 4);
        match s.settings_section {
            0 => {
                let mut sp: Vec<Span<'static>> = vec![
                    "Providers\n".fg(t.text).bold(),
                    "Connect OpenCode, OpenRouter, or BOTH simultaneously. Each role model routes directly to its own provider (zero auto-fallback).\n\n".fg(t.subtext0),
                ];
                for p in UserSettings::ALL_PROVIDERS {
                    let cred = s.settings.credential_for(p);
                    let connected = cred.is_some();
                    let (cred_str, cred_col) = match cred {
                        Some(c) if c.is_oauth() => (format!("Signed in via {}", c.summary()), t.subtext0),
                        Some(c) => (format!("API key ({})", c.summary()), t.subtext0),
                        None => (if p == "opencode" { "Not signed in (choose OAuth OR API key)".into() } else { "Not signed in".into() }, t.yellow),
                    };
                    sp.push(format!("  {:<12}", UserSettings::provider_label_for(p)).fg(t.text).bold());
                    sp.push((if connected { "● Connected  " } else { "○ Unset      " }).fg(if connected { t.green } else { t.overlay0 }));
                    sp.push(format!("  {cred_str}\n").fg(cred_col));
                }
                sp.push("\n  Press Enter to manage providers in Setup Wizard\n".fg(t.accent));
                sp.push(format!("  Config  {}\n  Auth    {}", s.config_path.display(), UserSettings::auth_file_path_for(&s.config_path).display()).fg(t.overlay0));
                self.detail_text.set_text(sp);
            }
            1 => {
                let ft = |n: usize| if n == 0 { "Unlimited".into() } else { n.to_string() };
                let turns = if s.settings.max_specifier_turns == s.settings.max_executor_turns { ft(s.settings.max_executor_turns) }
                    else { format!("Spec {} · Exec {}", ft(s.settings.max_specifier_turns), ft(s.settings.max_executor_turns)) };
                let prof = s.settings.active_profile.as_deref().unwrap_or("Custom");
                let profiles_n = s.settings.available_profiles().len();
                self.detail_text.set_text(vec![
                    "Models, Profiles & Turn Budget\n".fg(t.text).bold(),
                    "Each role picks its own (provider, model). Switch fast with Profiles.\n\n".fg(t.subtext0),
                    "  Profile       ".fg(t.overlay0), format!("{prof}  ({profiles_n} available · press p to switch)\n").fg(t.accent).bold(),
                    "  Companion     ".fg(t.overlay0), format!("{}\n", s.wizard.display_name_for_model(&s.settings.companion_model)).fg(t.text),
                    "  Specifier     ".fg(t.overlay0), format!("{}\n", s.wizard.display_name_for_model(&s.settings.specifier_model)).fg(t.text),
                    "  Executor      ".fg(t.overlay0), format!("{}\n", s.wizard.display_name_for_model(&s.settings.executor_model)).fg(t.text),
                    "  Decider       ".fg(t.overlay0), format!("{} ({:?})\n", s.wizard.display_name_for_model(&s.settings.decider_model), s.settings.decider_kind).fg(t.blue),
                    "  Research      ".fg(t.overlay0), format!("{}\n", s.wizard.display_name_for_model(&s.settings.research_model)).fg(t.text),
                    "  Turn Budget   ".fg(t.overlay0), format!("{turns}\n\n").fg(t.text),
                    "  Press Enter to open Model Picker · p to switch Profile · d decider mode · t turn budget".fg(t.accent),
                ]);
            }
            2 => {
                let paused = s.settings.clone_tune.paused;
                self.detail_text.set_text(vec![
                    "Continuous Background Clone Fine-Tuning\n".fg(t.text).bold(),
                    "Learns your engineering preferences locally without blocking work.\n\n".fg(t.subtext0),
                    "  Tier    ".fg(t.overlay0), format!("{}\n", s.settings.clone_tune.preset.description()).fg(t.text),
                    "  Status  ".fg(t.overlay0), (if paused { "○ Paused" } else { "● Running" }).fg(if paused { t.yellow } else { t.green }),
                ]);
            }
            3 => {
                let pal = {
                    let mut cache = self.palette_cache.borrow_mut();
                    match cache.as_ref() {
                        Some((ts, p)) if ts.elapsed() < Duration::from_secs(2) => p.clone(),
                        _ => { let p = ThemePalette::load_or_default(&ThemePalette::file_path()); *cache = Some((Instant::now(), p.clone())); p }
                    }
                };
                self.detail_text.set_text(vec![
                    "Theme & Custom Palette\n".fg(t.text).bold(),
                    "Customize hex tokens in theme.json or reset via `mochi theme reset`.\n\n".fg(t.subtext0),
                    "  Active  ".fg(t.overlay0), format!("{}\n", t.name).fg(t.accent).bold(),
                    "  File    ".fg(t.overlay0), format!("{}\n\n", ThemePalette::file_path().display()).fg(t.subtext1),
                    format!("  ● Accent {}   ", pal.accent).fg(t.accent), format!("● Pass {}   ", pal.green).fg(t.green),
                    format!("● Info {}\n", pal.blue).fg(t.blue),
                    format!("  ● Warn   {}   ", pal.peach).fg(t.peach), format!("● Fail {}", pal.red).fg(t.red),
                ]);
            }
            4 => {
                let guide: String = PERSONA_WRITING_GUIDE.lines().take(3).collect::<Vec<_>>().join("\n");
                let st = if s.editing_persona { "● Editing" } else { "Standing preferences" };
                self.detail_text.set_text(vec![
                    "PERSONA.md  ".fg(t.text).bold(), format!("· {st}\n").fg(if s.editing_persona { t.accent } else { t.overlay0 }),
                    format!("{guide}\n").fg(t.overlay0),
                ]);
                if self.persona_editor.text() != s.persona_text { self.persona_editor.set_text(&s.persona_text); }
            }
            5 => {
                self.detail_text.set_text(vec![
                    "Cold Conversation Auto-Archive\n".fg(t.text).bold(),
                    "Keeps disk usage tiny by compressing idle conversations automatically.\n\n".fg(t.subtext0),
                    "  Policy     ".fg(t.overlay0), "Compress conversations untouched >7 days into .tar.zst (zstd-6)\n".fg(t.text),
                    "  Recovery   ".fg(t.overlay0), "Transparently decompressed on demand when resumed\n".fg(t.text),
                    "  Resources  ".fg(t.overlay0), format!("{}", resources_dir(&s.data_dir).display()).fg(t.subtext1),
                ]);
            }
            6 => {
                let has_rx_bin = {
                    let mut cache = self.rustxng_bin_cache.borrow_mut();
                    match *cache {
                        Some((ts, v)) if ts.elapsed() < Duration::from_secs(3) => v,
                        _ => { let v = find_rustxng_binary(&s.data_dir).is_some(); *cache = Some((Instant::now(), v)); v }
                    }
                };
                let tf_s = match s.settings.resolve_tinyfish_api_key() {
                    Some(k) if s.settings.tinyfish_enabled => format!("● Enabled ({} · 12k search + 1k fetch/day)", mask_api_key(&k)).fg(t.green),
                    Some(k) => format!("○ Disabled ({})", mask_api_key(&k)).fg(t.overlay0),
                    None => "○ Unset (mochi config set --tinyfish-api-key <key>)".fg(t.yellow),
                };
                let exa_s = match s.settings.resolve_exa_api_key() {
                    Some(k) if s.settings.exa_enabled => format!("● Enabled ({} · semantic/entity/fresh)", mask_api_key(&k)).fg(t.green),
                    Some(k) => format!("○ Disabled ({})", mask_api_key(&k)).fg(t.overlay0),
                    None => "○ Optional (mochi config set --exa-api-key <key>)".fg(t.overlay0),
                };
                let rx_s = if s.settings.rustxng_enabled && has_rx_bin { "● Enabled · Ready (local)".fg(t.green) }
                    else if s.settings.rustxng_enabled { "● Enabled · Installs lazily on first use".fg(t.yellow) }
                    else { "○ Off by default (enable in Setup → Search)".fg(t.overlay0) };
                let ep = s.settings.web_search_url.clone().unwrap_or_else(|| format!("http://127.0.0.1:{}", s.settings.web_search_port));
                self.detail_text.set_text(vec![
                    "Web Search & Fetch\n".fg(t.text).bold(),
                    "TinyFish (free primary + JS/Cloudflare batch fetch), Exa (semantic/fresh), and optional lazy RustXNG.\n\n".fg(t.subtext0),
                    "  TinyFish        ".fg(t.overlay0), tf_s, "\n".into(),
                    "  Exa Search      ".fg(t.overlay0), exa_s, "\n".into(),
                    "  RustXNG Local   ".fg(t.overlay0), rx_s, "\n\n".into(),
                    "  Research Model  ".fg(t.overlay0), format!("{}\n", s.settings.research_model).fg(t.text),
                    "  Categories      ".fg(t.overlay0), format!("{}\n", VALID_CATEGORIES.join(", ")).fg(t.subtext1),
                    format!("  RustXNG Config  {} ({ep})", rustxng_config_path(&s.data_dir).display()).fg(t.overlay0),
                ]);
            }
            _ => self.sync_extensions(s, t),
        }
    }

    fn sync_extensions(&self, s: &AppState, t: &Theme) {
        let rows = {
            let mut cache = self.ext_rows_cache.borrow_mut();
            match cache.as_ref() {
                Some((ts, rev, cached)) if *rev == s.ext_rev && ts.elapsed() < Duration::from_secs(3) => cached.clone(),
                _ => {
                    let cfg_dir = s.config_path.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
                    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&cfg_dir));
                    let trusted = SessionStore::new(s.data_dir.clone()).ensure_project(&s.workspace_dir).map(|p| p.trusted_mcp_servers).unwrap_or_default();
                    let skills = discover_skills(&s.workspace_dir, &s.data_dir, &store);
                    let mcps = discover_mcp_servers(&s.workspace_dir, &cfg_dir, &s.data_dir, &store, &trusted);
                    let mut rows: Vec<[String; 5]> = store.plugins.values()
                        .map(|p| ["PLUGIN".into(), if p.enabled { "ON".into() } else { "OFF".into() }, p.name.clone(), format!("{}sk/{}mcp", p.skills.len(), p.mcps.len()), p.version.clone()]).collect();
                    for sk in &skills {
                        let r = store.skills.get(&sk.name);
                        rows.push(["SKILL".into(), if r.map(|x| x.enabled).unwrap_or(true) { "ON".into() } else { "OFF".into() }, sk.name.clone(), r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()), sk.source.clone()]);
                    }
                    for m in &mcps {
                        let r = store.mcps.get(&m.name);
                        let on = m.trusted && r.map(|x| x.enabled).unwrap_or(true);
                        rows.push(["MCP".into(), if on { "ON".into() } else { "OFF".into() }, m.name.clone(), r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()), if m.trusted { m.source.clone() } else { "UNTRUSTED · mochi mcp trust".into() }]);
                    }
                    *cache = Some((Instant::now(), s.ext_rev, rows.clone()));
                    rows
                }
            }
        };
        let total = rows.len();
        self.detail_text.set_text(vec![
            "Extensions  ".fg(t.text).bold(), format!("· {total} installed\n").fg(t.overlay0),
            "Manage plugins, skills, and MCP servers via `mochi plugin|skill|mcp`.".fg(t.subtext0),
        ]);
        if total > 0 { self.ext_table.set_rows(rows).select(Some(s.ext_cursor.min(total - 1))).visible(true); } else { self.ext_table.visible(false); }
    }
}
