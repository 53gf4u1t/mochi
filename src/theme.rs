use crate::config::UserSettings;
use anyhow::Result;
use opentui::style::Color;
use opentui::widget::MarkdownColors;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

fn d_surface2() -> String { "#585b70".into() }
fn d_overlay1() -> String { "#7f849c".into() }
fn d_teal() -> String { "#94e2d5".into() }
fn d_pink() -> String { "#f5c2e7".into() }

/// Powerline rounded pill caps (matches Catppuccin tmux/Ghostty rounded bubble pills).
pub const PILL_L: &str = "\u{e0b6}";
pub const PILL_R: &str = "\u{e0b4}";

/// Serializable color theme using hex strings (`#rrggbb`).
/// Defaults to Catppuccin Mocha; users can pick any official flavor or customize `theme.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThemePalette {
    pub name: String,
    pub crust: String,
    pub mantle: String,
    pub base: String,
    pub surface0: String,
    pub surface1: String,
    #[serde(default = "d_surface2")]
    pub surface2: String,
    pub overlay0: String,
    #[serde(default = "d_overlay1")]
    pub overlay1: String,
    pub subtext0: String,
    pub subtext1: String,
    pub text: String,
    pub accent: String,
    #[serde(default = "d_pink")]
    pub pink: String,
    pub lavender: String,
    pub blue: String,
    #[serde(default = "d_teal")]
    pub teal: String,
    pub green: String,
    pub yellow: String,
    pub peach: String,
    pub red: String,
}

impl Default for ThemePalette {
    fn default() -> Self { Self::catppuccin_mocha() }
}

impl ThemePalette {
    pub fn catppuccin_mocha() -> Self {
        Self {
            name: "Catppuccin Mocha".into(),
            crust: "#11111b".into(),
            mantle: "#181825".into(),
            base: "#1e1e2e".into(),
            surface0: "#313244".into(),
            surface1: "#45475a".into(),
            surface2: "#585b70".into(),
            overlay0: "#6c7086".into(),
            overlay1: "#7f849c".into(),
            subtext0: "#a6adc8".into(),
            subtext1: "#bac2de".into(),
            text: "#cdd6f4".into(),
            accent: "#cba6f7".into(),
            pink: "#f5c2e7".into(),
            lavender: "#b4befe".into(),
            blue: "#89b4fa".into(),
            teal: "#94e2d5".into(),
            green: "#a6e3a1".into(),
            yellow: "#f9e2af".into(),
            peach: "#fab387".into(),
            red: "#f38ba8".into(),
        }
    }

    pub fn catppuccin_macchiato() -> Self {
        Self {
            name: "Catppuccin Macchiato".into(),
            crust: "#181926".into(),
            mantle: "#1e2030".into(),
            base: "#24273a".into(),
            surface0: "#363a4f".into(),
            surface1: "#494d64".into(),
            surface2: "#5b6078".into(),
            overlay0: "#6e738d".into(),
            overlay1: "#8087a2".into(),
            subtext0: "#a5adcb".into(),
            subtext1: "#b8c0e0".into(),
            text: "#cad3f5".into(),
            accent: "#c6a0f6".into(),
            pink: "#f5bde6".into(),
            lavender: "#b7bdf8".into(),
            blue: "#8aadf4".into(),
            teal: "#8bd5ca".into(),
            green: "#a6da95".into(),
            yellow: "#eed49f".into(),
            peach: "#f5a97f".into(),
            red: "#ed8796".into(),
        }
    }

    pub fn catppuccin_frappe() -> Self {
        Self {
            name: "Catppuccin Frappé".into(),
            crust: "#232634".into(),
            mantle: "#292c3c".into(),
            base: "#303446".into(),
            surface0: "#414559".into(),
            surface1: "#51576d".into(),
            surface2: "#626880".into(),
            overlay0: "#737994".into(),
            overlay1: "#838ba7".into(),
            subtext0: "#a5adce".into(),
            subtext1: "#b5bfe2".into(),
            text: "#c6d0f5".into(),
            accent: "#ca9ee6".into(),
            pink: "#f4b8e4".into(),
            lavender: "#babbf1".into(),
            blue: "#8caaee".into(),
            teal: "#81c8be".into(),
            green: "#a6d189".into(),
            yellow: "#e5c890".into(),
            peach: "#ef9f76".into(),
            red: "#e78284".into(),
        }
    }

    pub fn catppuccin_latte() -> Self {
        Self {
            name: "Catppuccin Latte".into(),
            crust: "#dce0e8".into(),
            mantle: "#e6e9ef".into(),
            base: "#eff1f5".into(),
            surface0: "#ccd0da".into(),
            surface1: "#bcc0cc".into(),
            surface2: "#acb0be".into(),
            overlay0: "#9ca0b0".into(),
            overlay1: "#8c8fa1".into(),
            subtext0: "#6c6f85".into(),
            subtext1: "#5c5f77".into(),
            text: "#4c4f69".into(),
            accent: "#8839ef".into(),
            pink: "#ea76cb".into(),
            lavender: "#7287fd".into(),
            blue: "#1e66f5".into(),
            teal: "#179299".into(),
            green: "#40a02b".into(),
            yellow: "#df8e1d".into(),
            peach: "#fe640b".into(),
            red: "#d20f39".into(),
        }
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
        fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn to_theme(&self) -> Theme {
        let fb = Self::catppuccin_mocha();
        Theme {
            name: self.name.clone(),
            crust: parse_hex(&self.crust, &fb.crust),
            mantle: parse_hex(&self.mantle, &fb.mantle),
            base: parse_hex(&self.base, &fb.base),
            surface0: parse_hex(&self.surface0, &fb.surface0),
            surface1: parse_hex(&self.surface1, &fb.surface1),
            surface2: parse_hex(&self.surface2, &fb.surface2),
            overlay0: parse_hex(&self.overlay0, &fb.overlay0),
            overlay1: parse_hex(&self.overlay1, &fb.overlay1),
            subtext0: parse_hex(&self.subtext0, &fb.subtext0),
            subtext1: parse_hex(&self.subtext1, &fb.subtext1),
            text: parse_hex(&self.text, &fb.text),
            accent: parse_hex(&self.accent, &fb.accent),
            pink: parse_hex(&self.pink, &fb.pink),
            lavender: parse_hex(&self.lavender, &fb.lavender),
            blue: parse_hex(&self.blue, &fb.blue),
            teal: parse_hex(&self.teal, &fb.teal),
            green: parse_hex(&self.green, &fb.green),
            yellow: parse_hex(&self.yellow, &fb.yellow),
            peach: parse_hex(&self.peach, &fb.peach),
            red: parse_hex(&self.red, &fb.red),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Theme {
    pub name: String,
    pub crust: Color, pub mantle: Color, pub base: Color,
    pub surface0: Color, pub surface1: Color, pub surface2: Color,
    pub overlay0: Color, pub overlay1: Color,
    pub subtext0: Color, pub subtext1: Color, pub text: Color,
    pub accent: Color, pub pink: Color, pub lavender: Color, pub blue: Color, pub teal: Color,
    pub green: Color, pub yellow: Color, pub peach: Color, pub red: Color,
}

impl Default for Theme {
    fn default() -> Self { ThemePalette::catppuccin_mocha().to_theme() }
}

impl Theme {
    pub fn load_global() -> Self { ThemePalette::load_or_default(&ThemePalette::file_path()).to_theme() }

    /// Converts Catppuccin Mocha / user `theme.json` tokens into OpenTUI's built-in widget theme.
    pub fn to_opentui_theme(&self) -> opentui::theme::Theme {
        opentui::theme::Theme {
            background: self.base,
            surface: self.mantle,
            foreground: self.text,
            muted: self.subtext0,
            accent: self.accent,
            border: self.surface1,
            focus: self.accent,
            selection_bg: self.surface1,
            selection_fg: self.text,
            highlight_bg: self.surface0,
            highlight_fg: self.text,
            input_bg: self.surface0,
            input_focused_bg: self.surface0,
            cursor: self.accent,
            track: self.mantle,
            thumb: self.surface2,
            success: self.green,
            warning: self.yellow,
            error: self.red,
        }
    }

    pub fn markdown_colors(&self) -> MarkdownColors {
        MarkdownColors {
            text: self.text, heading: self.accent, emphasis: self.lavender,
            code: self.yellow, code_bg: self.mantle, link: self.blue,
            quote: self.subtext0, marker: self.accent, rule: self.surface1,
        }
    }

    pub fn backdrop(&self) -> Color { Color::rgba(self.crust.r, self.crust.g, self.crust.b, 190) }

    /// Renders a rounded Catppuccin pill bubble (` label `) that blends cleanly into `outer_bg`.
    pub fn pill_spans(
        &self,
        label: impl Into<String>,
        fg: Color,
        pill_bg: Color,
        outer_bg: Color,
    ) -> Vec<opentui::style::Span<'static>> {
        use opentui::style::Stylize;
        vec![
            PILL_L.fg(pill_bg).bg(outer_bg),
            format!(" {} ", label.into()).fg(fg).bg(pill_bg).bold(),
            PILL_R.fg(pill_bg).bg(outer_bg),
        ]
    }

    /// Renders a two-tone rounded Catppuccin bubble (` left | right `), matching the Catppuccin tmux pill style.
    #[allow(clippy::too_many_arguments)]
    pub fn split_pill_spans(
        &self,
        left: impl Into<String>,
        left_fg: Color,
        left_bg: Color,
        right: impl Into<String>,
        right_fg: Color,
        right_bg: Color,
        outer_bg: Color,
    ) -> Vec<opentui::style::Span<'static>> {
        use opentui::style::Stylize;
        vec![
            PILL_L.fg(left_bg).bg(outer_bg),
            format!(" {} ", left.into()).fg(left_fg).bg(left_bg).bold(),
            format!(" {} ", right.into()).fg(right_fg).bg(right_bg),
            PILL_R.fg(right_bg).bg(outer_bg),
        ]
    }

    /// Renders one segment of a unified segmented-pill tab bar ("bubble inside a bubble").
    /// Place all `total` segments in a `.row().gap(0)` container so the outer `track_bg`
    /// forms one seamless rounded pill while the active tab pops as a rounded inner pill.
    #[allow(clippy::too_many_arguments)]
    pub fn segmented_tab_spans(
        &self,
        label: &str,
        idx: usize,
        total: usize,
        is_active: bool,
        active_fg: Color,
        active_bg: Color,
        inactive_fg: Color,
        track_bg: Color,
        outer_bg: Color,
    ) -> Vec<opentui::style::Span<'static>> {
        use opentui::style::Stylize;
        let is_first = idx == 0;
        let is_last = idx + 1 >= total;
        let mut out = Vec::with_capacity(5);
        if is_active {
            out.push(PILL_L.fg(active_bg).bg(if is_first { outer_bg } else { track_bg }));
            out.push(format!(" {label} ").fg(active_fg).bg(active_bg).bold());
            out.push(PILL_R.fg(active_bg).bg(if is_last { outer_bg } else { track_bg }));
        } else {
            if is_first {
                out.push(PILL_L.fg(track_bg).bg(outer_bg));
            }
            out.push(format!(" {label} ").fg(inactive_fg).bg(track_bg));
            if is_last {
                out.push(PILL_R.fg(track_bg).bg(outer_bg));
            }
        }
        out
    }

    pub fn keycap_spans(&self, pairs: &[(&str, &str)]) -> Vec<opentui::style::Span<'static>> {
        use opentui::style::Stylize;
        let mut out = Vec::with_capacity(pairs.len() * 3);
        for (i, (k, l)) in pairs.iter().enumerate() {
            if i > 0 { out.push("   ".fg(self.surface1)); }
            out.push(k.to_string().fg(self.lavender).bold());
            out.push(format!(" {l}").fg(self.overlay1));
        }
        out
    }
}

pub fn parse_hex(raw: &str, fallback: &str) -> Color {
    let parse = |s: &str| -> Option<Color> {
        let h = s.trim().strip_prefix('#')?;
        if h.len() != 6 { return None; }
        let r = u8::from_str_radix(&h[0..2], 16).ok()?;
        let g = u8::from_str_radix(&h[2..4], 16).ok()?;
        let b = u8::from_str_radix(&h[4..6], 16).ok()?;
        Some(Color::rgb(r, g, b))
    };
    parse(raw).or_else(|| parse(fallback)).unwrap_or(Color::WHITE)
}

/// Renders a real Unicode Braille dot sparkline (`⠀..⣿`) for a series of floats (e.g. Clone EMA loss).
pub fn render_braille_chart(values: &[f32], cols: usize, rows: usize) -> Vec<String> {
    if cols == 0 || rows == 0 { return Vec::new(); }
    let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let data: Vec<f32> = match finite.len() {
        0 => vec![1.5, 1.2, 0.9, 0.7],
        1 => vec![finite[0], finite[0]],
        _ => finite,
    };
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &data { lo = lo.min(v); hi = hi.max(v); }
    let span = (hi - lo).max(0.05);
    let (w, h) = (cols * 2, rows * 4);
    let mut grid = vec![false; w * h];
    for x in 0..w {
        let pos = (x as f32) * ((data.len() - 1) as f32) / ((w - 1).max(1) as f32);
        let i0 = (pos.floor() as usize).min(data.len() - 1);
        let i1 = (i0 + 1).min(data.len() - 1);
        let frac = pos - (i0 as f32);
        let val = data[i0] * (1.0 - frac) + data[i1] * frac;
        let norm = ((val - lo) / span).clamp(0.0, 1.0);
        let y = (((1.0 - norm) * ((h - 1) as f32)).round() as usize).min(h - 1);
        grid[y * w + x] = true;
    }
    const BITS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
    (0..rows).map(|r| {
        (0..cols).map(|c| {
            let mut mask = 0u8;
            for (dy, row_bits) in BITS.iter().enumerate() {
                for (dx, &bit) in row_bits.iter().enumerate() {
                    if grid[(r * 4 + dy) * w + (c * 2 + dx)] { mask |= bit; }
                }
            }
            char::from_u32(0x2800 + mask as u32).unwrap_or(' ')
        }).collect()
    }).collect()
}
