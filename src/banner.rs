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
    format!(
        "  {}{}{}{r}   {}v{}{r}\n  {}{}{}{r}   {}{}Done right, not just done.{r}\n  {}{}{}{r}   {}Launch `mochi` for TUI, or drive any workflow below.{r}",
        f.accent, f.bold, ASCII_LINES[0], f.blue, env!("CARGO_PKG_VERSION"),
        f.accent, f.bold, ASCII_LINES[1], f.text, f.bold,
        f.accent, f.bold, ASCII_LINES[2], f.dim,
        r = f.reset,
    )
}

/// Compact Catppuccin Mocha Quick Start footer for `mochi --help`.
pub fn cli_after_help() -> String {
    let f = CliFmt::auto();
    format!(
        "{}{}Quick Start:{r}\n  {}{}mochi{r}                    {}Launch interactive TUI{r}\n  {}{}mochi setup{r}              {}Configure providers, models & local Clone{r}\n  {}{}mochi ask{r} {}\"<prompt>\"{r}   {}Start a stateful CLI workflow{r}",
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
    format!(
        "\n  {}{}{}{r}  {}v{}{r}\n\
           {}{}{}{r}  {}{}{}{r} {}· {}{r}\n\
           {}{}{}{r}  {}{stats}{r}\n\n\
         {}Continue this conversation:{r}\n\
           {}{}{resume_cmd}{r}  {}(or `mochi -c` for latest){r}\n",
        f.accent, f.bold, ASCII_LINES[0], f.blue, env!("CARGO_PKG_VERSION"),
        f.accent, f.bold, ASCII_LINES[1], f.text, f.bold, r.project_name, f.dim, r.conv_title,
        f.accent, f.bold, ASCII_LINES[2], f.dim,
        f.dim, f.green, f.bold, f.dim,
        r = f.reset,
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
    pub fn heading(&self, title: &str) { println!("\n  {}{}{title}{}", self.accent, self.bold, self.reset); }
    pub fn kv(&self, key: &str, val: impl std::fmt::Display) { println!("  {}{key:<14}{} {}{val}{}", self.dim, self.reset, self.text, self.reset); }
    pub fn ok(&self, msg: impl std::fmt::Display) { println!("  {}{}✓{} {}{msg}{}", self.green, self.bold, self.reset, self.text, self.reset); }
    pub fn warn(&self, msg: impl std::fmt::Display) { println!("  {}{}▲{} {}{msg}{}", self.yellow, self.bold, self.reset, self.text, self.reset); }
    pub fn err(&self, msg: impl std::fmt::Display) { eprintln!("  {}{}✗{} {}{msg}{}", self.red, self.bold, self.reset, self.text, self.reset); }
    pub fn info(&self, msg: impl std::fmt::Display) { println!("  {}◆{} {}{msg}{}", self.accent, self.reset, self.text, self.reset); }
    pub fn badge(&self, status: &str) -> String {
        let col = match status.trim().to_ascii_uppercase().as_str() {
            "PASS" | "DONE" | "READY" | "ON" => self.green,
            "FAIL" | "ERROR" | "DENY" => self.red,
            "APPEAL" | "ESCALATED" | "WARN" => self.peach,
            "HARDENING" | "PLANNING" => self.accent,
            "EXECUTING" | "ACTIVE" => self.blue,
            _ => self.muted,
        };
        format!("{col}{}{status:<10}{}", self.bold, self.reset)
    }
    pub fn state_dot(&self, on: bool) -> String {
        if on { format!("{}● Enabled {}", self.green, self.reset) } else { format!("{}○ Disabled{}", self.muted, self.reset) }
    }
}
