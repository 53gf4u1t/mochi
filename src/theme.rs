use crate::config::UserSettings;
use anyhow::Result;
use opentui::style::{Color, Style};
use opentui::widget::MarkdownColors;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Serializable color theme using hex strings (`#rrggbb`).
/// Defaults to Catppuccin Mocha; users can customize any token in `~/.config/mochi/theme.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThemePalette {
    pub name: String,
    pub crust: String,
    pub mantle: String,
    pub base: String,
    pub surface0: String,
    pub surface1: String,
    pub overlay0: String,
    pub subtext0: String,
    pub subtext1: String,
    pub text: String,
    pub accent: String,
    pub lavender: String,
    pub blue: String,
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
            overlay0: "#6c7086".into(),
            subtext0: "#a6adc8".into(),
            subtext1: "#bac2de".into(),
            text: "#cdd6f4".into(),
            accent: "#cba6f7".into(),
            lavender: "#b4befe".into(),
            blue: "#89b4fa".into(),
            green: "#a6e3a1".into(),
            yellow: "#f9e2af".into(),
            peach: "#fab387".into(),
            red: "#f38ba8".into(),
        }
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
            overlay0: parse_hex(&self.overlay0, &fb.overlay0),
            subtext0: parse_hex(&self.subtext0, &fb.subtext0),
            subtext1: parse_hex(&self.subtext1, &fb.subtext1),
            text: parse_hex(&self.text, &fb.text),
            accent: parse_hex(&self.accent, &fb.accent),
            lavender: parse_hex(&self.lavender, &fb.lavender),
            blue: parse_hex(&self.blue, &fb.blue),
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
    pub surface0: Color, pub surface1: Color, pub overlay0: Color,
    pub subtext0: Color, pub subtext1: Color, pub text: Color,
    pub accent: Color, pub lavender: Color, pub blue: Color,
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
            border: self.surface0,
            focus: self.accent,
            selection_bg: self.surface1,
            selection_fg: self.text,
            highlight_bg: self.surface0,
            highlight_fg: self.text,
            input_bg: self.mantle,
            input_focused_bg: self.crust,
            cursor: self.accent,
            track: self.mantle,
            thumb: self.surface1,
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
    pub fn pill_accent(&self) -> Style { Style::new().fg(self.crust).bg(self.accent).bold() }
    pub fn pill_green(&self) -> Style { Style::new().fg(self.green).bg(self.surface0).bold() }
    pub fn pill_blue(&self) -> Style { Style::new().fg(self.blue).bg(self.surface0).bold() }
    pub fn pill_yellow(&self) -> Style { Style::new().fg(self.yellow).bg(self.surface0).bold() }
    pub fn pill_red(&self) -> Style { Style::new().fg(self.red).bg(self.surface0).bold() }
    pub fn keycap(&self) -> Style { Style::new().fg(self.text).bg(self.surface0).bold() }
    pub fn key_label(&self) -> Style { Style::new().fg(self.subtext0) }
    pub fn keycap_spans(&self, pairs: &[(&str, &str)]) -> Vec<opentui::style::Span<'static>> {
        use opentui::style::Stylize;
        pairs.iter().flat_map(|(k, l)| [format!(" {k} ").fg(self.text).bg(self.surface0).bold(), format!(" {l}  ").fg(self.subtext0)]).collect()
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
    let data: Vec<f32> = if values.len() >= 2 { values.to_vec() } else { vec![1.5, 1.2, 0.9, 0.7] };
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
