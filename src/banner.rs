use crate::bench_metrics::TokenUsageTotals;
use clap::builder::styling::{RgbColor, Style, Styles};
use std::io::IsTerminal;
use std::time::Duration;

pub const ASCII_LINES: [&str; 3] = [
    "█▀▄▀█ ▄▀▀▄ ▄▀▀▀ █  █ ▀█▀",
    "█ ▀ █ █  █ █    █▀▀█  █ ",
    "▀   ▀  ▀▀   ▀▀▀ ▀  ▀ ▀▀▀",
];

pub fn cli_color_enabled() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

/// True-color Catppuccin Mocha clap help styles (`Usage:`, `Commands:`, flags, placeholders, errors).
pub fn clap_styles() -> Styles {
    let mauve = RgbColor(203, 166, 247);
    let blue = RgbColor(137, 180, 250);
    let peach = RgbColor(250, 179, 135);
    let green = RgbColor(166, 227, 161);
    let red = RgbColor(243, 139, 168);
    let subtext0 = RgbColor(166, 173, 200);
    Styles::styled()
        .header(Style::new().bold().fg_color(Some(mauve.into())))
        .usage(Style::new().bold().fg_color(Some(mauve.into())))
        .literal(Style::new().bold().fg_color(Some(blue.into())))
        .placeholder(Style::new().fg_color(Some(peach.into())))
        .valid(Style::new().bold().fg_color(Some(green.into())))
        .invalid(Style::new().bold().fg_color(Some(red.into())))
        .error(Style::new().bold().fg_color(Some(red.into())))
        .context(Style::new().fg_color(Some(subtext0.into())))
}

/// Colorized Catppuccin Mocha CLI header banner for `mochi --help` (respects TTY & NO_COLOR).
pub fn cli_help_banner() -> String {
    let f = CliFmt::auto();
    let ver = if f.accent.is_empty() {
        format!("v{}", env!("CARGO_PKG_VERSION"))
    } else {
        f.pill(&format!("v{}", env!("CARGO_PKG_VERSION")), (137, 180, 250))
    };
    format!(
        "  {}{}{}{r}   {ver}\n  {}{}{}{r}   {}{}Done right, not just done.{r}\n  {}{}{}{r}   {}Launch `mochi` for TUI, or drive any workflow below.{r}",
        f.accent, f.bold, ASCII_LINES[0],
        f.accent, f.bold, ASCII_LINES[1], f.text, f.bold,
        f.accent, f.bold, ASCII_LINES[2], f.dim,
        r = f.reset,
    )
}

/// Compact Catppuccin Mocha Quick Start footer for `mochi --help`.
pub fn cli_after_help() -> String {
    let f = CliFmt::auto();
    format!(
        "{}{}Quick Start:{r}\n  {}{}mochi{r}                    {}Launch interactive TUI{r}\n  {}{}mochi setup{r}              {}Configure providers, models & local Clone{r}\n  {}{}mochi ask{r} {}\"<prompt>\"{r}     {}Start a stateful CLI workflow{r}",
        f.accent, f.bold,
        f.blue, f.bold, f.dim,
        f.blue, f.bold, f.dim,
        f.blue, f.bold, f.peach, f.dim,
        r = f.reset,
    )
}

pub struct ExitReceipt<'a> {
    pub project_name: &'a str,
    pub conv_title: &'a str,
    pub conv_id: Option<&'a str>,
    pub elapsed: Duration,
    pub turns: usize,
    pub usage: &'a TokenUsageTotals,
}

fn fmt_tokens(n: usize) -> String {
    if n >= 1_000_000 { format!("{:.1}M", n as f64 / 1_000_000.0) }
    else if n >= 1_000 { format!("{:.1}k", n as f64 / 1_000.0) }
    else { n.to_string() }
}

fn fmt_duration(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 { format!("{}h {}m", s / 3600, (s % 3600) / 60) }
    else if s >= 60 { format!("{}m {}s", s / 60, s % 60) }
    else { format!("{s}s") }
}

/// Formats a compact, Claude Code / OpenCode-inspired TUI exit receipt with ASCII banner,
/// session metrics (duration, turns, tokens, prompt cache %, cost), and resume command.
pub fn format_exit_receipt(r: &ExitReceipt<'_>, color: bool) -> String {
    let f = CliFmt::new(color);
    let cache_str = if r.usage.input_tokens > 0 { format!(" ({:.0}% cached)", r.usage.cache_hit_pct()) } else { String::new() };
    let stats = format!(
        "{} · {} turns · {} in{cache_str} · {} out · ${:.4}",
        fmt_duration(r.elapsed), r.turns, fmt_tokens(r.usage.input_tokens), fmt_tokens(r.usage.output_tokens), r.usage.cost_usd,
    );
    let resume_cmd = match r.conv_id {
        Some(id) if !id.is_empty() => format!("mochi --resume {id}"),
        _ => "mochi -c".into(),
    };
    let ver = if color {
        f.pill(&format!("v{}", env!("CARGO_PKG_VERSION")), (137, 180, 250))
    } else {
        format!("v{}", env!("CARGO_PKG_VERSION"))
    };
    format!(
        "\n  {acc}{b}{l0}{r}   {ver}\n  {acc}{b}{l1}{r}   {txt}{b}{proj}{r} {dim}· {title}{r}\n  {acc}{b}{l2}{r}   {dim}{stats}{r}\n\n  {dim}Continue this conversation:{r}\n  {grn}{b}{resume_cmd}{r}  {dim}(or `mochi -c` for latest){r}\n",
        acc = f.accent, b = f.bold, txt = f.text, dim = f.dim, grn = f.green, r = f.reset,
        l0 = ASCII_LINES[0], l1 = ASCII_LINES[1], l2 = ASCII_LINES[2],
        proj = r.project_name, title = r.conv_title,
    )
}

pub fn print_exit_receipt(r: &ExitReceipt<'_>) {
    print!("{}", format_exit_receipt(r, cli_color_enabled()));
}

/// Minimal TTY-aware Catppuccin Mocha true-color CLI formatter shared across all subcommands.
#[derive(Clone, Copy)]
pub struct CliFmt {
    pub accent: &'static str,
    pub blue: &'static str,
    pub teal: &'static str,
    pub green: &'static str,
    pub yellow: &'static str,
    pub peach: &'static str,
    pub red: &'static str,
    pub text: &'static str,
    pub dim: &'static str,
    pub muted: &'static str,
    pub bold: &'static str,
    pub reset: &'static str,
}

impl CliFmt {
    pub fn auto() -> Self { Self::new(cli_color_enabled()) }
    pub fn stderr() -> Self { Self::new(std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()) }
    pub fn new(color: bool) -> Self {
        if color {
            Self {
                accent: "\x1b[38;2;203;166;247m",
                blue: "\x1b[38;2;137;180;250m",
                teal: "\x1b[38;2;148;226;213m",
                green: "\x1b[38;2;166;227;161m",
                yellow: "\x1b[38;2;249;226;175m",
                peach: "\x1b[38;2;250;179;135m",
                red: "\x1b[38;2;243;139;168m",
                text: "\x1b[38;2;205;214;244m",
                dim: "\x1b[38;2;166;173;200m",
                muted: "\x1b[38;2;108;112;134m",
                bold: "\x1b[1m",
                reset: "\x1b[0m",
            }
        } else {
            Self { accent: "", blue: "", teal: "", green: "", yellow: "", peach: "", red: "", text: "", dim: "", muted: "", bold: "", reset: "" }
        }
    }
    pub fn heading(&self, title: &str) {
        if self.accent.is_empty() {
            println!("\n  {title}\n");
        } else {
            println!("\n  {}\n", self.pill(title, (203, 166, 247)));
        }
    }
    pub fn kv(&self, key: &str, val: impl std::fmt::Display) { println!("  {}{key:<14}{} {}{val}{}", self.dim, self.reset, self.text, self.reset); }
    pub fn ok(&self, msg: impl std::fmt::Display) { println!("  {}{}✓{} {}{msg}{}", self.green, self.bold, self.reset, self.text, self.reset); }
    pub fn warn(&self, msg: impl std::fmt::Display) { println!("  {}{}▲{} {}{msg}{}", self.yellow, self.bold, self.reset, self.text, self.reset); }
    pub fn err(&self, msg: impl std::fmt::Display) { eprintln!("  {}{}✗{} {}{msg}{}", self.red, self.bold, self.reset, self.text, self.reset); }
    pub fn info(&self, msg: impl std::fmt::Display) { println!("  {}●{} {}{msg}{}", self.teal, self.reset, self.text, self.reset); }
    pub fn badge(&self, status: &str) -> String {
        let s = status.trim();
        let (fg_rgb, bg_rgb) = match s.to_ascii_uppercase().as_str() {
            "PASS" | "DONE" | "READY" | "ON" | "OK" => ("38;2;166;227;161", "48;2;166;227;161"),
            "FAIL" | "ERROR" | "DENY" => ("38;2;243;139;168", "48;2;243;139;168"),
            "APPEAL" | "ESCALATED" | "WARN" => ("38;2;250;179;135", "48;2;250;179;135"),
            "HARDENING" | "PLANNING" => ("38;2;203;166;247", "48;2;203;166;247"),
            "EXECUTING" | "ACTIVE" => ("38;2;137;180;250", "48;2;137;180;250"),
            _ => ("38;2;49;50;68", "48;2;49;50;68"),
        };
        if self.accent.is_empty() {
            return format!("[{s}]");
        }
        let text_fg = if bg_rgb == "48;2;49;50;68" { "38;2;186;194;222" } else { "38;2;17;17;27" };
        format!("\x1b[{fg_rgb}m\u{e0b6}\x1b[{bg_rgb};{text_fg};1m {s} \x1b[0m\x1b[{fg_rgb}m\u{e0b4}\x1b[0m")
    }
    pub fn pill(&self, label: &str, rgb: (u8, u8, u8)) -> String {
        if self.accent.is_empty() {
            return format!("[{label}]");
        }
        let (r, g, b) = rgb;
        format!("\x1b[38;2;{r};{g};{b}m\u{e0b6}\x1b[48;2;{r};{g};{b};38;2;17;17;27;1m {label} \x1b[0m\x1b[38;2;{r};{g};{b}m\u{e0b4}\x1b[0m")
    }
    pub fn state_dot(&self, on: bool) -> String {
        if on { self.pill("Enabled", (166, 227, 161)) } else { format!("{}○ Disabled{}", self.muted, self.reset) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_receipt_aligns_all_three_ascii_lines() {
        let usage = TokenUsageTotals::default();
        let rec = ExitReceipt {
            project_name: "mochi",
            conv_title: "New Conversation",
            conv_id: Some("conv-123"),
            elapsed: Duration::from_secs(75),
            turns: 2,
            usage: &usage,
        };
        let rendered = format_exit_receipt(&rec, false);
        let lines: Vec<&str> = rendered.lines().collect();
        // Leading blank line, then 3 aligned ASCII lines each indented by exactly 2 spaces.
        assert!(lines[1].starts_with(&format!("  {}", ASCII_LINES[0])), "line 0 misaligned: {:?}", lines[1]);
        assert!(lines[2].starts_with(&format!("  {}", ASCII_LINES[1])), "line 1 misaligned: {:?}", lines[2]);
        assert!(lines[3].starts_with(&format!("  {}", ASCII_LINES[2])), "line 2 misaligned: {:?}", lines[3]);
    }
}
