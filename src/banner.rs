use std::io::IsTerminal;
use std::time::Duration;
use crate::bench_metrics::TokenUsageTotals;

pub const ASCII_LINES: [&str; 3] = [
    "█▀▄▀█ ▄▀▀▄ ▄▀▀▀ █  █ ▀█▀",
    "█ ▀ █ █  █ █    █▀▀█  █ ",
    "▀   ▀  ▀▀   ▀▀▀ ▀  ▀ ▀▀▀",
];

pub const CLI_HELP_BANNER: &str = "\
█▀▄▀█ ▄▀▀▄ ▄▀▀▀ █  █ ▀█▀
█ ▀ █ █  █ █    █▀▀█  █
▀   ▀  ▀▀   ▀▀▀ ▀  ▀ ▀▀▀";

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
/// session metrics (duration, turns, tokens, prompt cache %, cost, probes), and resume command.
pub fn format_exit_receipt(r: &ExitReceipt<'_>, color: bool) -> String {
    let (accent, dim, bold, green, reset) = if color {
        ("\x1b[38;2;203;166;247m", "\x1b[38;2;166;173;200m", "\x1b[1m", "\x1b[38;2;166;227;161m", "\x1b[0m")
    } else {
        ("", "", "", "", "")
    };
    let cache_str = if r.usage.input_tokens > 0 {
        format!(" ({:.0}% cached)", r.usage.cache_hit_pct())
    } else {
        String::new()
    };
    let stats = format!(
        "{} · {} turns · {} in{cache_str} · {} out · ${:.4}",
        fmt_duration(r.elapsed),
        r.turns,
        fmt_tokens(r.usage.input_tokens),
        fmt_tokens(r.usage.output_tokens),
        r.usage.cost_usd,
    );
    let resume_cmd = match r.conv_id {
        Some(id) if !id.is_empty() => format!("mochi --resume {id}"),
        _ => "mochi -c".into(),
    };
    format!(
        "\n  {accent}{bold}{}{reset}  {dim}v{}{reset}\n\
           {accent}{bold}{}{reset}  {bold}{}{reset} {dim}· {}{reset}\n\
           {accent}{bold}{}{reset}  {dim}{stats}{reset}\n\n\
         {dim}Continue this conversation:{reset}\n\
           {green}{bold}{resume_cmd}{reset}  {dim}(or `mochi -c` for latest){reset}\n",
        ASCII_LINES[0], env!("CARGO_PKG_VERSION"),
        ASCII_LINES[1], r.project_name, r.conv_title,
        ASCII_LINES[2],
    )
}

pub fn print_exit_receipt(r: &ExitReceipt<'_>) {
    print!("{}", format_exit_receipt(r, std::io::stdout().is_terminal()));
}

/// Minimal TTY-aware Catppuccin Mocha CLI formatter shared across all subcommands.
#[derive(Clone, Copy)]
pub struct CliFmt {
    pub accent: &'static str,
    pub dim: &'static str,
    pub bold: &'static str,
    pub green: &'static str,
    pub yellow: &'static str,
    pub red: &'static str,
    pub reset: &'static str,
}

impl CliFmt {
    pub fn auto() -> Self { Self::new(std::io::stdout().is_terminal()) }
    pub fn new(color: bool) -> Self {
        if color {
            Self {
                accent: "\x1b[38;2;203;166;247m", dim: "\x1b[38;2;166;173;200m", bold: "\x1b[1m",
                green: "\x1b[38;2;166;227;161m", yellow: "\x1b[38;2;249;226;175m", red: "\x1b[38;2;243;139;168m",
                reset: "\x1b[0m",
            }
        } else {
            Self { accent: "", dim: "", bold: "", green: "", yellow: "", red: "", reset: "" }
        }
    }
    pub fn heading(&self, title: &str) { println!("\n  {}{}{title}{}", self.accent, self.bold, self.reset); }
    pub fn kv(&self, key: &str, val: impl std::fmt::Display) { println!("  {}{key:<14}{} {val}", self.dim, self.reset); }
    pub fn ok(&self, msg: impl std::fmt::Display) { println!("  {}✓{} {msg}", self.green, self.reset); }
    pub fn warn(&self, msg: impl std::fmt::Display) { println!("  {}!{} {msg}", self.yellow, self.reset); }
    pub fn info(&self, msg: impl std::fmt::Display) { println!("  {}●{} {msg}", self.accent, self.reset); }
    pub fn state_dot(&self, on: bool) -> String {
        if on { format!("{}● Enabled {}", self.green, self.reset) } else { format!("{}○ Disabled{}", self.dim, self.reset) }
    }
}
