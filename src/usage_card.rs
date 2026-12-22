//! Terminal dashboard, shareable Markdown/Unicode card, and self-contained SVG card renderers
//! for Mochi usage statistics.

use crate::{fs_util::{atomic_write, truncate_chars}, usage_stats::{HeatmapGrid, UsageReport}};
use anyhow::Result;
use std::{fmt::Write as _, path::{Path, PathBuf}};

/// Catppuccin Mocha 5-level heatmap hex ramp (level 0 = Surface0, level 4 = Mocha Green).
pub const HEATMAP_HEX: [&str; 5] = ["#313244", "#3b5e4c", "#558b67", "#78ba85", "#a6e3a1"];
const HEATMAP_RGB: [(u8, u8, u8); 5] = [(49, 50, 68), (59, 94, 76), (85, 139, 103), (120, 186, 133), (166, 227, 161)];
const MODEL_BAR_HEX: [&str; 5] = ["#cba6f7", "#89b4fa", "#a6e3a1", "#fab387", "#94e2d5"];
const PLAIN_HEATMAP_GLYPHS: [char; 5] = ['·', '░', '▒', '▓', '█'];
const HEATMAP_ROW_LABELS: [&str; 7] = ["Mon", "   ", "Wed", "   ", "Fri", "   ", "   "];

// Catppuccin Mocha RGB accents for ANSI 24-bit terminal rendering
const RGB_MAUVE: (u8, u8, u8) = (203, 166, 247); const RGB_BLUE: (u8, u8, u8) = (137, 180, 250); const RGB_GREEN: (u8, u8, u8) = (166, 227, 161);
const RGB_PEACH: (u8, u8, u8) = (250, 179, 135); const RGB_TEAL: (u8, u8, u8) = (148, 226, 213); const RGB_TEXT: (u8, u8, u8) = (205, 214, 244);
const RGB_SUBTEXT: (u8, u8, u8) = (166, 173, 200); const RGB_MUTED: (u8, u8, u8) = (108, 112, 134); const RGB_SURFACE: (u8, u8, u8) = (69, 71, 90);
const MODEL_BAR_RGB: [(u8, u8, u8); 5] = [RGB_MAUVE, RGB_BLUE, RGB_GREEN, RGB_PEACH, RGB_TEAL];

const SVG_DEFS_AND_BG: &str = r##"
  <defs>
    <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#181825"/><stop offset="100%" stop-color="#1e1e2e"/></linearGradient>
    <linearGradient id="top-accent" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#cba6f7"/><stop offset="50%" stop-color="#89b4fa"/><stop offset="100%" stop-color="#a6e3a1"/></linearGradient>
    <clipPath id="card-clip"><rect x="0" y="0" width="1200" height="630" rx="20"/></clipPath>
    <style>.sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, Helvetica, Arial, sans-serif; } .mono { font-family: 'JetBrains Mono', 'SF Mono', ui-monospace, Menlo, Consolas, monospace; }</style>
  </defs>
  <g clip-path="url(#card-clip)">
    <rect x="0" y="0" width="1200" height="630" rx="20" fill="url(#bg-grad)"/><rect x="0" y="0" width="1200" height="4" fill="url(#top-accent)"/><rect x="0.75" y="0.75" width="1198.5" height="628.5" rx="19.5" fill="none" stroke="#313244" stroke-width="1.5"/>
"##;

pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000_000 { format!("{:.1}B", n as f64 / 1e9) } else if n >= 1_000_000 { format!("{:.1}M", n as f64 / 1e6) }
    else if n >= 1_000 { format!("{:.1}K", n as f64 / 1e3) } else { n.to_string() }
}

pub fn format_cost(usd: f64) -> String {
    if !usd.is_finite() || usd <= 0.0 { "$0.00".into() } else if usd >= 0.01 { format!("${usd:.2}") }
    else if usd >= 0.001 { format!("${usd:.3}") } else { format!("${usd:.4}") }
}

pub fn format_duration_ms(ms: u64) -> String {
    let total_secs = ms / 1000;
    if ms > 0 && total_secs == 0 { return format!("{ms}ms"); }
    let (h, m, s) = (total_secs / 3600, (total_secs % 3600) / 60, total_secs % 60);
    if h > 0 { format!("{h}h {m:02}m") } else if m > 0 { format!("{m}m {s:02}s") } else { format!("{s}s") }
}

fn paint(text: &str, rgb: (u8, u8, u8), bold: bool, use_color: bool) -> String {
    if !use_color { return text.to_string(); }
    format!("\x1b[{}38;2;{};{};{}m{text}\x1b[0m", if bold { "1;" } else { "" }, rgb.0, rgb.1, rgb.2)
}

fn paint_pad(text: &str, width: usize, rgb: (u8, u8, u8), bold: bool, use_color: bool) -> String {
    paint(&format!("{text:<width$}"), rgb, bold, use_color)
}

fn format_token_breakdown(r: &UsageReport) -> String {
    let mut s = format!("In {} · Cached {} ({:.1}%) · Out {}", format_tokens(r.input_tokens), format_tokens(r.cached_tokens), r.cache_hit_pct, format_tokens(r.output_tokens));
    if r.reasoning_tokens > 0 { let _ = write!(s, " · Reasoning {}", format_tokens(r.reasoning_tokens)); }
    s
}

pub fn render_cli_dashboard(report: &UsageReport, use_color: bool) -> String {
    let mut out = String::with_capacity(4096);
    let c = use_color;
    let peak_lbl = |k| paint_pad(k, 16, RGB_SUBTEXT, false, c);

    let _ = writeln!(out, "{}\n{}", paint(&format!("Mochi Usage · {} · {}", report.scope_label, report.range_label), RGB_MAUVE, true, c), paint(&"─".repeat(76), RGB_SURFACE, false, c));
    let streak_detail = match (&report.longest_streak_start, &report.longest_streak_end) {
        (Some(s), Some(e)) => format!("{}d ({s}..{e})", report.longest_streak),
        _ => format!("{}d", report.longest_streak),
    };
    let kpis = [
        ("Tokens", format_tokens(report.total_tokens), RGB_TEXT, format_token_breakdown(report), RGB_MUTED),
        ("Spend", format_cost(report.cost_usd), RGB_GREEN, format!("Est. cache savings {}", format_cost(report.estimated_cache_savings_usd)), RGB_TEAL),
        ("Activity", format!("{} calls", report.llm_calls), RGB_BLUE, format!("{} active · {} active days · {} chats", format_duration_ms(report.active_ms), report.active_days, report.total_chats), RGB_MUTED),
        ("Streaks", format!("{}d current", report.current_streak), RGB_PEACH, format!("Longest {streak_detail} · {} all-time active days", report.all_time_active_days), RGB_MUTED),
    ];
    for (lbl, val, v_rgb, sub, s_rgb) in kpis {
        let _ = writeln!(out, "  {} {}   {}", paint_pad(lbl, 12, RGB_SUBTEXT, true, c), paint(&val, v_rgb, true, c), paint(&sub, s_rgb, false, c));
    }
    if report.llm_calls == 0 && report.total_chats == 0 {
        let _ = writeln!(out, "\n  {}", paint("No usage recorded yet for this scope and time range.", RGB_MUTED, false, c));
    }

    let _ = writeln!(out, "\n{}", paint("Peaks & Records", RGB_MAUVE, true, c));
    if let Some(pd) = &report.peak_day {
        let _ = writeln!(out, "  {} {} · {} · {} · {} calls · {}", peak_lbl("Peak Day"), paint(&pd.day, RGB_TEXT, true, c), paint(&format_tokens(pd.total_tokens), RGB_GREEN, true, c), format_cost(pd.cost_usd), pd.llm_calls, paint(&truncate_chars(&pd.top_model, 24), RGB_BLUE, false, c));
    } else {
        let _ = writeln!(out, "  {} {}", peak_lbl("Peak Day"), paint("—", RGB_MUTED, false, c));
    }
    if let Some(pc) = &report.peak_chat {
        let _ = writeln!(out, "  {} {} · {} · {} msgs · {} · {}", peak_lbl("Peak Chat"), paint(&truncate_chars(&pc.title, 30), RGB_TEXT, true, c), paint(&format_tokens(pc.total_tokens), RGB_MAUVE, true, c), pc.user_messages, format_duration_ms(pc.duration_ms), format_cost(pc.cost_usd));
    }
    if let Some(lc) = &report.longest_chat_by_turns {
        let _ = writeln!(out, "  {} {} · {} msgs · {} · {}", peak_lbl("Longest Chat"), paint(&truncate_chars(&lc.title, 30), RGB_TEXT, true, c), paint(&lc.user_messages.to_string(), RGB_BLUE, true, c), format_duration_ms(lc.duration_ms), format_tokens(lc.total_tokens));
    }
    if let Some(call) = &report.peak_call {
        let _ = writeln!(out, "  {} {} ({} in / {} out) · {} ({}) · {}", peak_lbl("Peak Call"), paint(&format_tokens(call.total_tokens), RGB_PEACH, true, c), format_tokens(call.input_tokens), format_tokens(call.output_tokens), paint(&truncate_chars(&call.model, 24), RGB_TEXT, false, c), call.role, call.day);
    }

    let range_span = format!("({} .. {})", report.heatmap.start_date, report.heatmap.end_date);
    let _ = writeln!(out, "\n{} {}", paint("Activity Heatmap", RGB_MAUVE, true, c), paint(&range_span, RGB_MUTED, false, c));
    write_terminal_heatmap(&mut out, &report.heatmap, c);

    if !report.top_models.is_empty() {
        let _ = writeln!(out, "\n{}", paint("Top Models", RGB_MAUVE, true, c));
        for (idx, m) in report.top_models.iter().take(8).enumerate() {
            let bar = render_unicode_bar(m.share_pct, 18, c, MODEL_BAR_RGB[idx % MODEL_BAR_RGB.len()]);
            let _ = writeln!(out, "  {} {bar} {:>7} ({:>4.1}%)  cache {:>4.1}%  {:>7}", paint_pad(&truncate_chars(&m.model, 24), 24, RGB_TEXT, false, c), format_tokens(m.total_tokens), m.share_pct, m.cache_hit_pct, format_cost(m.cost_usd));
        }
    }
    if !report.by_role.is_empty() {
        let _ = writeln!(out, "\n{}", paint("Agent Roles", RGB_MAUVE, true, c));
        for (idx, r) in report.by_role.iter().take(8).enumerate() {
            let bar = render_unicode_bar(r.share_pct, 18, c, MODEL_BAR_RGB[(idx + 1) % MODEL_BAR_RGB.len()]);
            let _ = writeln!(out, "  {} {bar} {:>7} ({:>4.1}%)  {:>4} calls  {:>7}  {:>7}", paint_pad(&truncate_chars(&r.role, 16), 16, RGB_TEXT, false, c), format_tokens(r.total_tokens), r.share_pct, r.llm_calls, format_duration_ms(r.active_ms), format_cost(r.cost_usd));
        }
    }
    out
}

fn write_terminal_heatmap(out: &mut String, grid: &HeatmapGrid, use_color: bool) {
    let mut header_chars = vec![' '; grid.weeks];
    let mut next_free = 0usize;
    for (week, label) in &grid.month_labels {
        if *week < next_free || *week >= grid.weeks { continue; }
        let chars: Vec<char> = label.chars().collect();
        if *week + chars.len() <= grid.weeks {
            header_chars[*week..*week + chars.len()].copy_from_slice(&chars);
            next_free = *week + chars.len() + 1;
        }
    }
    let header_line: String = header_chars.into_iter().collect();
    let _ = writeln!(out, "      {}", paint(header_line.trim_end(), RGB_MUTED, false, use_color));

    for (dow, label) in HEATMAP_ROW_LABELS.iter().enumerate() {
        let _ = write!(out, "  {} ", paint(label, RGB_MUTED, false, use_color));
        for w in 0..grid.weeks {
            let Some(cell) = grid.cell(w, dow) else { continue };
            if cell.in_future { out.push(' '); }
            else if use_color { let (r, g, b) = HEATMAP_RGB[cell.level.min(4) as usize]; let _ = write!(out, "\x1b[38;2;{r};{g};{b}m▪\x1b[0m"); }
            else { out.push(PLAIN_HEATMAP_GLYPHS[cell.level.min(4) as usize]); }
        }
        out.push('\n');
    }
    if use_color {
        let _ = write!(out, "      {} ", paint("Less", RGB_MUTED, false, true));
        for (r, g, b) in HEATMAP_RGB { let _ = write!(out, "\x1b[38;2;{r};{g};{b}m▪\x1b[0m "); }
        let _ = writeln!(out, "{}", paint("More", RGB_MUTED, false, true));
    } else {
        let _ = writeln!(out, "      Less · ░ ▒ ▓ █ More");
    }
}

fn render_unicode_bar(share_pct: f64, width: usize, use_color: bool, rgb: (u8, u8, u8)) -> String {
    let clamped = if share_pct.is_finite() { share_pct.clamp(0.0, 100.0) } else { 0.0 };
    let mut filled = ((clamped / 100.0) * width as f64).round() as usize;
    if clamped > 0.0 && filled == 0 { filled = 1; }
    filled = filled.min(width);
    let (f_str, e_str) = ("█".repeat(filled), "░".repeat(width.saturating_sub(filled)));
    if use_color { format!("\x1b[38;2;{};{};{}m{f_str}\x1b[38;2;{};{};{}m{e_str}\x1b[0m", rgb.0, rgb.1, rgb.2, RGB_SURFACE.0, RGB_SURFACE.1, RGB_SURFACE.2) }
    else { format!("{f_str}{e_str}") }
}

pub fn render_share_card_text(report: &UsageReport) -> String {
    let mut out = String::with_capacity(1536);
    let _ = writeln!(out, "**Mochi Usage** · {} · {}", sanitize_single_line(&report.scope_label), sanitize_single_line(&report.range_label));
    let _ = writeln!(out, "Tokens: **{}** ({:.1}% cache hit) · Cost: **{}** (est. saved {})", format_tokens(report.total_tokens), report.cache_hit_pct, format_cost(report.cost_usd), format_cost(report.estimated_cache_savings_usd));
    let _ = writeln!(out, "Streak: **{}d** current / **{}d** longest · Active: **{}d** ({} calls, {})", report.current_streak, report.longest_streak, report.active_days, report.llm_calls, format_duration_ms(report.active_ms));
    if let Some(pd) = &report.peak_day { let _ = writeln!(out, "Peak Day: `{}` · {} tokens · {} ({})", pd.day, format_tokens(pd.total_tokens), format_cost(pd.cost_usd), sanitize_single_line(&pd.top_model)); }
    if let Some(lc) = &report.longest_chat_by_tokens { let _ = writeln!(out, "Longest Chat: \"{}\" · {} tokens · {} msgs · {}", sanitize_single_line(&truncate_chars(&lc.title, 36)), format_tokens(lc.total_tokens), lc.user_messages, format_cost(lc.cost_usd)); }
    if let Some(call) = &report.peak_call { let _ = writeln!(out, "Peak Call: {} tokens · {} ({}) on `{}`", format_tokens(call.total_tokens), sanitize_single_line(&call.model), sanitize_single_line(&call.role), call.day); }

    // Compact 26-week mini-heatmap strip (fits cleanly in Discord/Slack/GitHub/X code blocks)
    let strip_weeks = report.heatmap.weeks.min(26);
    let start_week = report.heatmap.weeks.saturating_sub(strip_weeks);
    let _ = writeln!(out, "\n```text");
    for (dow, lbl) in HEATMAP_ROW_LABELS.iter().enumerate() {
        let _ = write!(out, "{lbl} ");
        for w in start_week..report.heatmap.weeks {
            if let Some(cell) = report.heatmap.cell(w, dow) { out.push(if cell.in_future { ' ' } else { PLAIN_HEATMAP_GLYPHS[cell.level.min(4) as usize] }); }
        }
        out.push('\n');
    }
    let _ = writeln!(out, "    Less · ░ ▒ ▓ █ More  (last {strip_weeks}w)\n```");

    if !report.top_models.is_empty() {
        let _ = writeln!(out, "Top Models:");
        for m in report.top_models.iter().take(5) {
            let bar = render_unicode_bar(m.share_pct, 12, false, MODEL_BAR_RGB[0]);
            let _ = writeln!(out, "- `{}` {bar} {} ({:.0}%) · {}", truncate_chars(&m.model, 28), format_tokens(m.total_tokens), m.share_pct, format_cost(m.cost_usd));
        }
    }
    out
}

pub fn render_share_card_svg(report: &UsageReport) -> String {
    let mut svg = String::with_capacity(28 * 1024);
    let scope_clean = sanitize_single_line(&truncate_chars(&report.scope_label, 38));
    let range_clean = sanitize_single_line(&report.range_label);
    let gen_date = report.generated_at_iso.get(..10).filter(|s| s.len() == 10).unwrap_or(&report.generated_at_iso);
    let aria = xml_attr(&format!("Mochi Usage for {scope_clean} ({range_clean}): {} tokens, {}", format_tokens(report.total_tokens), format_cost(report.cost_usd)));

    let _ = write!(svg, r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="{aria}">{SVG_DEFS_AND_BG}"##);
    let _ = writeln!(svg, r##"    <text x="36" y="50" class="sans" font-size="19" font-weight="700" letter-spacing="1.8" fill="#cba6f7">MOCHI USAGE</text><text x="206" y="50" class="sans" font-size="16" font-weight="600" fill="#6c7086">·</text><text x="224" y="50" class="sans" font-size="16" font-weight="600" fill="#cdd6f4">{}</text><text x="1164" y="50" text-anchor="end" class="mono" font-size="12.5" fill="#7f849c">{} · {}</text>"##, xml_text(&scope_clean), xml_text(&range_clean), xml_text(&sanitize_single_line(gen_date)));

    // 4 Hero KPI Cards
    let (kpi_peak_val, kpi_peak_sub) = match &report.peak_day {
        Some(p) => (format_tokens(p.total_tokens), format!("{} · {} active days", p.day, report.active_days)),
        None => ("—".into(), format!("{} active days", report.active_days)),
    };
    let cards = [
        ("#cba6f7", "TOTAL TOKENS", format_tokens(report.total_tokens), format!("Cache hit {:.1}% · {} calls", report.cache_hit_pct, report.llm_calls)),
        ("#a6e3a1", "TOTAL COST", format_cost(report.cost_usd), format!("Est. saved {} · {}", format_cost(report.estimated_cache_savings_usd), format_duration_ms(report.active_ms))),
        ("#fab387", "STREAK", format!("{}d", report.current_streak), format!("Longest {}d · {}d all-time", report.longest_streak, report.all_time_active_days)),
        ("#89b4fa", "PEAK DAY", kpi_peak_val, kpi_peak_sub),
    ];
    for (idx, (accent, label, val, sub)) in cards.iter().enumerate() {
        let (x, tx) = (36 + idx * 287, 36 + idx * 287 + 28);
        let _ = writeln!(svg, r##"    <rect x="{x}" y="76" width="267" height="104" rx="12" fill="#181825" stroke="#313244" stroke-width="1"/><rect x="{}" y="92" width="4" height="72" rx="2" fill="{accent}"/><text x="{tx}" y="106" class="sans" font-size="11" font-weight="600" letter-spacing="1.2" fill="#a6adc8">{}</text><text x="{tx}" y="142" class="mono" font-size="28" font-weight="700" fill="#cdd6f4">{}</text><text x="{tx}" y="164" class="sans" font-size="12" fill="#7f849c">{}</text>"##, x + 12, xml_text(label), xml_text(val), xml_text(&sanitize_single_line(sub)));
    }

    // 52-week Heatmap Panel
    let _ = writeln!(svg, r##"    <rect x="36" y="196" width="1128" height="190" rx="12" fill="#181825" stroke="#313244" stroke-width="1"/><text x="56" y="222" class="sans" font-size="11" font-weight="600" letter-spacing="1.2" fill="#a6adc8">ACTIVITY HEATMAP · 52 WEEKS</text><text x="1024" y="222" text-anchor="end" class="sans" font-size="11" fill="#7f849c">Less</text>"##);
    for (lvl, hex) in HEATMAP_HEX.iter().enumerate() { let _ = writeln!(svg, r##"    <rect x="{}" y="212" width="12" height="12" rx="2.5" fill="{hex}"/>"##, 1032 + lvl * 16); }
    let _ = writeln!(svg, r##"    <text x="1116" y="222" class="sans" font-size="11" fill="#7f849c">More</text>"##);
    for (week, month) in &report.heatmap.month_labels {
        if *week < report.heatmap.weeks { let _ = writeln!(svg, r##"    <text x="{}" y="244" class="sans" font-size="10.5" fill="#7f849c">{}</text>"##, 96 + week * 20, xml_text(month)); }
    }
    for (dow, lbl) in [(0usize, "Mon"), (2, "Wed"), (4, "Fri")] {
        let _ = writeln!(svg, r##"    <text x="56" y="{}" class="sans" font-size="10.5" fill="#7f849c">{lbl}</text>"##, 254 + dow * 17 + 11);
    }
    for w in 0..report.heatmap.weeks {
        for dow in 0..7 {
            let Some(cell) = report.heatmap.cell(w, dow) else { continue };
            let (cx, cy) = (96 + w * 20, 254 + dow * 17);
            if cell.in_future {
                let _ = writeln!(svg, r##"    <rect x="{cx}" y="{cy}" width="14" height="14" rx="3" fill="#1e1e2e" stroke="#313244" stroke-width="0.75" opacity="0.5"/>"##);
            } else {
                let hex = HEATMAP_HEX[cell.level.min(4) as usize];
                if cell.total_tokens > 0 || cell.llm_calls > 0 {
                    let model_s = if cell.top_model.is_empty() { String::new() } else { format!(" ({})", sanitize_single_line(&cell.top_model)) };
                    let tip = format!("{}: {} tokens, {} calls, {}{model_s}", cell.date, format_tokens(cell.total_tokens), cell.llm_calls, format_cost(cell.cost_usd));
                    let _ = writeln!(svg, r##"    <rect x="{cx}" y="{cy}" width="14" height="14" rx="3" fill="{hex}"><title>{}</title></rect>"##, xml_text(&tip));
                } else {
                    let _ = writeln!(svg, r##"    <rect x="{cx}" y="{cy}" width="14" height="14" rx="3" fill="{hex}"/>"##);
                }
            }
        }
    }

    // Bottom Left: Top Models Panel
    let _ = writeln!(svg, r##"    <rect x="36" y="402" width="640" height="192" rx="12" fill="#181825" stroke="#313244" stroke-width="1"/><text x="56" y="428" class="sans" font-size="11" font-weight="600" letter-spacing="1.2" fill="#a6adc8">TOP MODELS</text><text x="656" y="428" text-anchor="end" class="mono" font-size="11" fill="#7f849c">{} models · {} chats</text>"##, report.top_models.len(), report.total_chats);
    if report.top_models.is_empty() {
        let _ = writeln!(svg, r##"    <text x="356" y="510" text-anchor="middle" class="sans" font-size="13" fill="#6c7086">No model usage recorded yet</text>"##);
    } else {
        for (idx, m) in report.top_models.iter().take(5).enumerate() {
            let (ry, bar_color) = (444 + idx * 28, MODEL_BAR_HEX[idx % MODEL_BAR_HEX.len()]);
            let pct = if m.share_pct.is_finite() { m.share_pct.clamp(0.0, 100.0) } else { 0.0 };
            let bar_w = if pct > 0.0 { ((pct / 100.0) * 210.0).round().clamp(4.0, 210.0) as u32 } else { 0 };
            let ml = xml_text(&sanitize_single_line(&truncate_chars(&m.model, 24)));
            let sl = xml_text(&format!("{} · {:.0}% · {}", format_tokens(m.total_tokens), pct, format_cost(m.cost_usd)));
            let _ = writeln!(svg, r##"    <text x="56" y="{ty}" class="mono" font-size="12" fill="#cdd6f4">{ml}</text><rect x="252" y="{by}" width="210" height="12" rx="6" fill="#313244"/><rect x="252" y="{by}" width="{bar_w}" height="12" rx="6" fill="{bar_color}"/><text x="656" y="{ty}" text-anchor="end" class="mono" font-size="11.5" fill="#a6adc8">{sl}</text>"##, ty = ry + 13, by = ry + 3);
        }
    }

    // Bottom Right: Peaks & Records Spotlight Panel
    let _ = writeln!(svg, r##"    <rect x="696" y="402" width="468" height="192" rx="12" fill="#181825" stroke="#313244" stroke-width="1"/><text x="716" y="428" class="sans" font-size="11" font-weight="600" letter-spacing="1.2" fill="#a6adc8">PEAKS &amp; SPOTLIGHT</text>"##);
    let spotlights = [
        ("#cba6f7", "LONGEST CHAT (TOKENS)", match &report.longest_chat_by_tokens {
            Some(c) => (sanitize_single_line(&truncate_chars(&c.title, 34)), format!("{} tokens · {} msgs · {} · {}", format_tokens(c.total_tokens), c.user_messages, format_cost(c.cost_usd), c.day)),
            None => ("No conversations yet".into(), "—".into()),
        }),
        ("#89b4fa", "LONGEST CHAT (TURNS)", match &report.longest_chat_by_turns {
            Some(c) => (sanitize_single_line(&truncate_chars(&c.title, 34)), format!("{} msgs · {} · {} tokens", c.user_messages, format_duration_ms(c.duration_ms), format_tokens(c.total_tokens))),
            None => ("No conversations yet".into(), "—".into()),
        }),
        ("#a6e3a1", "PEAK SINGLE CALL", match &report.peak_call {
            Some(c) => (format!("{} tokens ({} in / {} out)", format_tokens(c.total_tokens), format_tokens(c.input_tokens), format_tokens(c.output_tokens)), format!("{} · {} · {}", sanitize_single_line(&truncate_chars(&c.model, 24)), sanitize_single_line(&c.role), sanitize_single_line(&c.day))),
            None => ("No calls recorded yet".into(), "—".into()),
        }),
    ];
    for (idx, (accent, heading, (line1, line2))) in spotlights.iter().enumerate() {
        let by = 440 + idx * 48;
        let _ = writeln!(svg, r##"    <rect x="712" y="{by}" width="436" height="42" rx="8" fill="#1e1e2e"/><rect x="712" y="{by}" width="3.5" height="42" rx="1.75" fill="{accent}"/><text x="726" y="{t1}" class="sans" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{accent}">{hd}</text><text x="1136" y="{t1}" text-anchor="end" class="mono" font-size="11" fill="#cdd6f4">{l1}</text><text x="726" y="{t2}" class="mono" font-size="11" fill="#a6adc8">{l2}</text>"##, t1 = by + 15, t2 = by + 33, hd = xml_text(heading), l1 = xml_text(&truncate_chars(line1, 26)), l2 = xml_text(&truncate_chars(line2, 52)));
    }

    let _ = write!(svg, r##"    <text x="36" y="615" class="sans" font-size="11" fill="#6c7086">mochi usage · local rollup</text><text x="1164" y="615" text-anchor="end" class="mono" font-size="11" fill="#6c7086">{}</text>
  </g>
</svg>"##, xml_text(&format_token_breakdown(report)));
    svg
}

pub fn export_share_card(report: &UsageReport, dest: &Path) -> Result<PathBuf> {
    let is_svg = dest.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("svg"));
    atomic_write(dest, if is_svg { render_share_card_svg(report) } else { render_share_card_text(report) }.as_bytes())?;
    Ok(dest.to_path_buf())
}

fn sanitize_single_line(s: &str) -> String { s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect() }
fn xml_text(s: &str) -> String { html_escape::encode_text(s).into_owned() }
fn xml_attr(s: &str) -> String { html_escape::encode_double_quoted_attribute(s).into_owned() }
