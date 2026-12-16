use crate::config::UserSettings;
use anyhow::Result;
use opentui::{style::{Color, Span, Stylize}, widget::MarkdownColors};
use serde::{Deserialize, Serialize};
use std::{fs, path::{Path, PathBuf}};

fn d_surface2() -> String { "#585b70".into() }
fn d_overlay1() -> String { "#7f849c".into() }
fn d_teal() -> String { "#94e2d5".into() }
fn d_pink() -> String { "#f5c2e7".into() }

/// Powerline rounded pill caps (matches Catppuccin tmux/Ghostty rounded bubble pills).
pub const PILL_L: &str = "\u{e0b6}";
pub const PILL_R: &str = "\u{e0b4}";

/// Serializable hex color theme (defaults to Catppuccin Mocha; customizable via `theme.json`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThemePalette {
    pub name: String,
    pub crust: String, pub mantle: String, pub base: String, pub surface0: String, pub surface1: String,
    #[serde(default = "d_surface2")] pub surface2: String, pub overlay0: String,
    #[serde(default = "d_overlay1")] pub overlay1: String, pub subtext0: String, pub subtext1: String,
    pub text: String, pub accent: String, #[serde(default = "d_pink")] pub pink: String,
    pub lavender: String, pub blue: String, #[serde(default = "d_teal")] pub teal: String,
    pub green: String, pub yellow: String, pub peach: String, pub red: String,
}
impl Default for ThemePalette { fn default() -> Self { Self::catppuccin_mocha() } }

impl ThemePalette {
    fn from_hex(name: &str, c: [&str; 20]) -> Self {
        let [crust, mantle, base, surface0, surface1, surface2, overlay0, overlay1, subtext0, subtext1,
             text, accent, pink, lavender, blue, teal, green, yellow, peach, red] = c.map(String::from);
        Self { name: name.into(), crust, mantle, base, surface0, surface1, surface2, overlay0, overlay1,
               subtext0, subtext1, text, accent, pink, lavender, blue, teal, green, yellow, peach, red }
    }
    pub fn catppuccin_mocha() -> Self {
        Self::from_hex("Catppuccin Mocha", ["#11111b", "#181825", "#1e1e2e", "#313244", "#45475a", "#585b70", "#6c7086", "#7f849c", "#a6adc8", "#bac2de",
            "#cdd6f4", "#cba6f7", "#f5c2e7", "#b4befe", "#89b4fa", "#94e2d5", "#a6e3a1", "#f9e2af", "#fab387", "#f38ba8"])
    }
    pub fn catppuccin_macchiato() -> Self {
        Self::from_hex("Catppuccin Macchiato", ["#181926", "#1e2030", "#24273a", "#363a4f", "#494d64", "#5b6078", "#6e738d", "#8087a2", "#a5adcb", "#b8c0e0",
            "#cad3f5", "#c6a0f6", "#f5bde6", "#b7bdf8", "#8aadf4", "#8bd5ca", "#a6da95", "#eed49f", "#f5a97f", "#ed8796"])
    }
    pub fn catppuccin_frappe() -> Self {
        Self::from_hex("Catppuccin Frappé", ["#232634", "#292c3c", "#303446", "#414559", "#51576d", "#626880", "#737994", "#838ba7", "#a5adce", "#b5bfe2",
            "#c6d0f5", "#ca9ee6", "#f4b8e4", "#babbf1", "#8caaee", "#81c8be", "#a6d189", "#e5c890", "#ef9f76", "#e78284"])
    }
    pub fn catppuccin_latte() -> Self {
        Self::from_hex("Catppuccin Latte", ["#dce0e8", "#e6e9ef", "#eff1f5", "#ccd0da", "#bcc0cc", "#acb0be", "#9ca0b0", "#8c8fa1", "#6c6f85", "#5c5f77",
            "#4c4f69", "#8839ef", "#ea76cb", "#7287fd", "#1e66f5", "#179299", "#40a02b", "#df8e1d", "#fe640b", "#d20f39"])
    }
    pub fn presets() -> [(ThemePalette, &'static str); 4] {
        [
            (Self::catppuccin_mocha(), "Rich dark palette — default for night & high contrast"),
            (Self::catppuccin_macchiato(), "Medium-dark palette with balanced muted contrast"),
            (Self::catppuccin_frappe(), "Soft muted dark palette for lower contrast glare"),
            (Self::catppuccin_latte(), "Crisp warm light palette for bright environments"),
        ]
    }
    pub fn file_path() -> PathBuf { UserSettings::config_dir().join("theme.json") }
    pub fn load_or_default(path: &Path) -> Self {
        if !path.is_file() { return Self::catppuccin_mocha(); }
        fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        fs::write(path, serde_json::to_string_pretty(self)?)?; Ok(())
    }
    pub fn to_theme(&self) -> Theme {
        let (fb, c) = (Self::catppuccin_mocha(), parse_hex);
        Theme {
            name: self.name.clone(),
            crust: c(&self.crust, &fb.crust), mantle: c(&self.mantle, &fb.mantle), base: c(&self.base, &fb.base),
            surface0: c(&self.surface0, &fb.surface0), surface1: c(&self.surface1, &fb.surface1), surface2: c(&self.surface2, &fb.surface2),
            overlay0: c(&self.overlay0, &fb.overlay0), overlay1: c(&self.overlay1, &fb.overlay1), subtext0: c(&self.subtext0, &fb.subtext0),
            subtext1: c(&self.subtext1, &fb.subtext1), text: c(&self.text, &fb.text), accent: c(&self.accent, &fb.accent),
            pink: c(&self.pink, &fb.pink), lavender: c(&self.lavender, &fb.lavender), blue: c(&self.blue, &fb.blue), teal: c(&self.teal, &fb.teal),
            green: c(&self.green, &fb.green), yellow: c(&self.yellow, &fb.yellow), peach: c(&self.peach, &fb.peach), red: c(&self.red, &fb.red),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Theme {
    pub name: String,
    pub crust: Color, pub mantle: Color, pub base: Color, pub surface0: Color, pub surface1: Color, pub surface2: Color,
    pub overlay0: Color, pub overlay1: Color, pub subtext0: Color, pub subtext1: Color, pub text: Color,
    pub accent: Color, pub pink: Color, pub lavender: Color, pub blue: Color, pub teal: Color,
    pub green: Color, pub yellow: Color, pub peach: Color, pub red: Color,
}
impl Default for Theme { fn default() -> Self { ThemePalette::catppuccin_mocha().to_theme() } }

impl Theme {
    pub fn load_global() -> Self { ThemePalette::load_or_default(&ThemePalette::file_path()).to_theme() }
    pub fn to_opentui_theme(&self) -> opentui::theme::Theme {
        opentui::theme::Theme {
            background: self.base, surface: self.mantle, foreground: self.text, muted: self.subtext0, accent: self.accent,
            border: self.surface1, focus: self.accent, selection_bg: self.surface1, selection_fg: self.text,
            highlight_bg: self.surface0, highlight_fg: self.text, input_bg: self.surface0, input_focused_bg: self.surface0,
            cursor: self.accent, track: self.mantle, thumb: self.surface2, success: self.green, warning: self.yellow, error: self.red,
        }
    }
    pub fn markdown_colors(&self) -> MarkdownColors {
        MarkdownColors { text: self.text, heading: self.accent, emphasis: self.lavender, code: self.yellow, code_bg: self.mantle, link: self.blue, quote: self.subtext0, marker: self.accent, rule: self.surface1 }
    }
    pub fn backdrop(&self) -> Color { Color::rgba(self.crust.r, self.crust.g, self.crust.b, 190) }
    pub fn pill_spans(&self, label: impl Into<String>, fg: Color, pill_bg: Color, outer_bg: Color) -> Vec<Span<'static>> {
        vec![PILL_L.fg(pill_bg).bg(outer_bg), format!(" {} ", label.into()).fg(fg).bg(pill_bg).bold(), PILL_R.fg(pill_bg).bg(outer_bg)]
    }
    #[allow(clippy::too_many_arguments)]
    pub fn segmented_tab_spans(
        &self, label: &str, idx: usize, total: usize, is_active: bool,
        active_fg: Color, active_bg: Color, inactive_fg: Color, track_bg: Color, outer_bg: Color,
    ) -> Vec<Span<'static>> {
        let (is_first, is_last) = (idx == 0, idx + 1 >= total);
        let mut out = Vec::with_capacity(5);
        if is_active {
            out.extend([PILL_L.fg(active_bg).bg(if is_first { outer_bg } else { track_bg }), format!(" {label} ").fg(active_fg).bg(active_bg).bold(), PILL_R.fg(active_bg).bg(if is_last { outer_bg } else { track_bg })]);
        } else {
            if is_first { out.push(PILL_L.fg(track_bg).bg(outer_bg)); }
            out.push(format!(" {label} ").fg(inactive_fg).bg(track_bg));
            if is_last { out.push(PILL_R.fg(track_bg).bg(outer_bg)); }
        }
        out
    }
    pub fn keycap_spans(&self, pairs: &[(&str, &str)]) -> Vec<Span<'static>> {
        let mut out = Vec::with_capacity(pairs.len() * 3);
        for (i, (k, l)) in pairs.iter().enumerate() {
            if i > 0 { out.push("   ".fg(self.surface1)); }
            out.extend([k.to_string().fg(self.lavender).bold(), format!(" {l}").fg(self.overlay1)]);
        }
        out
    }
}

pub fn parse_hex(raw: &str, fallback: &str) -> Color {
    let parse = |s: &str| -> Option<Color> {
        let h = s.trim().strip_prefix('#').filter(|h| h.len() == 6)?;
        Some(Color::rgb(u8::from_str_radix(&h[0..2], 16).ok()?, u8::from_str_radix(&h[2..4], 16).ok()?, u8::from_str_radix(&h[4..6], 16).ok()?))
    };
    parse(raw).or_else(|| parse(fallback)).unwrap_or(Color::WHITE)
}

/// Renders a real Unicode Braille dot sparkline (`⠀..⣿`) for a series of floats (e.g. Clone EMA loss).
pub fn render_braille_chart(values: &[f32], cols: usize, rows: usize) -> Vec<String> {
    if cols == 0 || rows == 0 { return Vec::new(); }
    let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let data = match finite.len() { 0 => vec![1.5, 1.2, 0.9, 0.7], 1 => vec![finite[0], finite[0]], _ => finite };
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &data { lo = lo.min(v); hi = hi.max(v); }
    let (span, w, h) = ((hi - lo).max(0.05), cols * 2, rows * 4);
    let mut grid = vec![false; w * h];
    for x in 0..w {
        let pos = (x as f32) * ((data.len() - 1) as f32) / ((w - 1).max(1) as f32);
        let (i0, i1) = ((pos.floor() as usize).min(data.len() - 1), ((pos.floor() as usize) + 1).min(data.len() - 1));
        let frac = pos - (i0 as f32);
        let norm = ((data[i0] * (1.0 - frac) + data[i1] * frac - lo) / span).clamp(0.0, 1.0);
        grid[(((1.0 - norm) * ((h - 1) as f32)).round() as usize).min(h - 1) * w + x] = true;
    }
    const BITS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
    (0..rows).map(|r| (0..cols).map(|c| {
        let mut mask = 0u8;
        for (dy, rb) in BITS.iter().enumerate() { for (dx, &bit) in rb.iter().enumerate() { if grid[(r * 4 + dy) * w + (c * 2 + dx)] { mask |= bit; } } }
        char::from_u32(0x2800 + mask as u32).unwrap_or(' ')
    }).collect()).collect()
}
