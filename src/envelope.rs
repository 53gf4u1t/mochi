//! Minimal 1-line sender header framing for multi-party `Specifier` messages.
use crate::openai_types::{format_utc_hm, now_unix_ms};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sender { User, Specifier, Hardener, Executor, WebResearch, System }
impl Sender {
    pub const fn label(self) -> &'static str {
        match self { Self::User => "User", Self::Specifier => "Specifier", Self::Hardener => "Hardener", Self::Executor => "Executor", Self::WebResearch => "WebResearch", Self::System => "System" }
    }
    pub const fn meta_key(self) -> &'static str {
        match self { Self::User => "user", Self::Specifier => "specifier", Self::Hardener => "hardener", Self::Executor => "executor", Self::WebResearch => "web_research", Self::System => "system" }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEnvelope { pub from: String, pub detail: Option<String>, pub time_utc: Option<String>, pub body: String }

/// Formats a message with a 1-line `[From: ...]` header and optional trailing Freehand meter.
pub fn format_message(sender: Sender, detail: Option<&str>, body: &str, meter: Option<&str>) -> String {
    let mut header = format!("[From: {}", sender.label());
    if let Some(d) = detail.map(str::trim).filter(|s| !s.is_empty()) { header.push_str(" | "); header.push_str(d); }
    header.push(']');
    let mut out = format!("{header}\n{}", body.trim_end());
    if let Some(m) = meter.map(str::trim).filter(|s| !s.is_empty()) { out.push_str("\n\n"); out.push_str(m); }
    out
}
/// Formats a User message with `[From: User | HH:MMZ]`.
pub fn format_user_message(body: &str, sent_ms: u64, meter: Option<&str>) -> String {
    format_message(Sender::User, Some(&format_utc_hm(if sent_ms == 0 { now_unix_ms() } else { sent_ms })), body, meter)
}
/// Formats a 1-line Executor completion or blocker message for Specifier's reactive inbox.
pub fn format_executor_message(probe_name: &str, status: &str, merged: Option<&str>, body: &str) -> String {
    let detail = match merged { Some(m) => format!("probe: {probe_name} | status: {status} | merged: {m}"), None => format!("probe: {probe_name} | status: {status}") };
    format_message(Sender::Executor, Some(&detail), body, None)
}
/// Parses a 1-line `[From: ...]` framed message (`None` for plain text).
pub fn parse_envelope(raw: &str) -> Option<ParsedEnvelope> {
    let (first, rest) = raw.split_once('\n')?;
    let inner = first.trim().strip_prefix("[From: ")?.strip_suffix(']')?;
    let mut parts = inner.split(" | ").map(str::trim).filter(|s| !s.is_empty());
    let (from, extra) = (parts.next()?.to_string(), parts.collect::<Vec<_>>());
    let time_utc = extra.iter().find(|p| p.ends_with('Z') && p.contains(':')).map(|s| (*s).to_string());
    let detail = (!extra.is_empty()).then(|| extra.join(" | "));
    Some(ParsedEnvelope { from, detail, time_utc, body: strip_trailing_meter(rest).to_string() })
}
fn strip_trailing_meter(s: &str) -> &str {
    let trimmed = s.trim_end();
    if let Some((head, tail)) = trimmed.rsplit_once("\n\n") && tail.starts_with("[Turn ") && tail.ends_with(']') { return head; }
    trimmed
}
