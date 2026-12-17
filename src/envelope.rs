//! Universal Mochi Runtime Message Envelope (`MochiEnvelope`).
//! Frames every `role: "user"` turn across all agent loops with a canonical entity roster,
//! delimiter-injection resistance, and lossless parsing for TUI display and transcript recovery.

use crate::openai_types::{format_utc_datetime, now_unix_ms};

const OPEN_TAG: &str = "<message>";
const CLOSE_TAG: &str = "</message>";
const ESCAPED_CLOSE_TAG: &str = "&lt;/message&gt;";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Entity {
    User, MochiRuntime, Companion, Specifier, Exploiter, Executor,
    FastPathExecutor, ProjectFactAgent, WebResearchAgent, SystemEnhancer,
}

impl Entity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "User", Self::MochiRuntime => "Mochi Runtime",
            Self::Companion => "Companion", Self::Specifier => "Specifier",
            Self::Exploiter => "Exploiter", Self::Executor => "Executor",
            Self::FastPathExecutor => "FastPathExecutor", Self::ProjectFactAgent => "ProjectFactAgent",
            Self::WebResearchAgent => "WebResearchAgent", Self::SystemEnhancer => "SystemEnhancer",
        }
    }
    pub const fn meta_key(self) -> &'static str {
        match self {
            Self::User => "user", Self::MochiRuntime => "mochi_runtime",
            Self::Companion => "companion", Self::Specifier => "specifier",
            Self::Exploiter => "exploiter", Self::Executor => "executor",
            Self::FastPathExecutor => "fast_executor", Self::ProjectFactAgent => "project_fact",
            Self::WebResearchAgent => "web_research", Self::SystemEnhancer => "system_enhancer",
        }
    }
    pub fn parse_label(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" => Some(Self::User),
            "mochi runtime" | "mochi_runtime" | "system" | "schedule" | "probe_hub" => Some(Self::MochiRuntime),
            "companion" => Some(Self::Companion),
            "specifier" => Some(Self::Specifier),
            "exploiter" => Some(Self::Exploiter),
            "executor" => Some(Self::Executor),
            "fastpathexecutor" | "fast_executor" => Some(Self::FastPathExecutor),
            "projectfactagent" | "project_fact" => Some(Self::ProjectFactAgent),
            "webresearchagent" | "web_research" => Some(Self::WebResearchAgent),
            "systemenhancer" | "system_enhancer" => Some(Self::SystemEnhancer),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyChannel {
    CompanionInteractive,
    RuntimeToolsOnly { recipient: Entity },
    ReportToSender { recipient: Entity },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeEvent {
    UserMessage, UserAnswer, Delegation, FollowUpDelta, ProbeAssignment, ProbeUpdate, ProbeSource,
    ExploitReport, Appeal, ExecutorKickoff, WebResearchReport, ScheduleFired, ContextPressure,
    RuntimeNotice, PruneSummary, CompactionDigest,
}

impl EnvelopeEvent {
    pub const fn label(self) -> Option<&'static str> {
        match self {
            Self::UserMessage => None, Self::UserAnswer => Some("User Answer"),
            Self::Delegation => Some("Delegation"), Self::FollowUpDelta => Some("Follow-Up Delta"),
            Self::ProbeAssignment => Some("Probe Assignment"), Self::ProbeUpdate => Some("Probe Update"),
            Self::ProbeSource => Some("Probe Source"), Self::ExploitReport => Some("Exploit Report"),
            Self::Appeal => Some("Appeal"), Self::ExecutorKickoff => Some("Task Kickoff"),
            Self::WebResearchReport => Some("Web Research Report"), Self::ScheduleFired => Some("Schedule Fired"),
            Self::ContextPressure => Some("Context Pressure"), Self::RuntimeNotice => Some("Runtime Notice"),
            Self::PruneSummary => Some("Prune Summary"), Self::CompactionDigest => Some("Compaction Digest"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EnvelopeMeta {
    pub header_note: Option<String>,
    pub delta_note: Option<String>,
    pub meter: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEnvelope {
    pub from: String,
    pub event: Option<String>,
    pub sent_utc: String,
    pub delivered_utc: String,
    pub body: String,
}

fn escape_close_tag(raw: &str) -> String {
    let (mut out, bytes, tag_len, mut i) = (String::with_capacity(raw.len()), raw.as_bytes(), CLOSE_TAG.len(), 0);
    while i < bytes.len() {
        if i + tag_len <= bytes.len() && bytes[i..i + tag_len].eq_ignore_ascii_case(CLOSE_TAG.as_bytes()) {
            out.push_str(ESCAPED_CLOSE_TAG);
            i += tag_len;
        } else {
            let ch = raw[i..].chars().next().expect("valid utf8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn routing_line(from: Entity, channel: ReplyChannel) -> String {
    match channel {
        ReplyChannel::CompanionInteractive if from == Entity::MochiRuntime =>
            "(To Companion. Plain-text replies go to User; delegation tool payloads are read directly by the target peer agent, NOT by User.)".into(),
        ReplyChannel::CompanionInteractive =>
            "(Forwarded by Mochi Runtime to Companion. Plain-text replies go to User; delegation tool payloads are read directly by the target peer agent, NOT by User.)".into(),
        ReplyChannel::RuntimeToolsOnly { recipient } if from == Entity::MochiRuntime =>
            format!("(To {}. Respond only via tool calls; no human reads plain text. Peer-facing tool payloads are read directly by the target peer, NOT by User.)", recipient.as_str()),
        ReplyChannel::RuntimeToolsOnly { recipient } =>
            format!("(Forwarded by Mochi Runtime to {}. Respond only via tool calls; no human reads plain text. Peer-facing tool payloads are read directly by the target peer, NOT by User.)", recipient.as_str()),
        ReplyChannel::ReportToSender { recipient } if from == Entity::MochiRuntime =>
            format!("(Mochi Runtime notice to {}. Use tool calls to gather evidence; your final plain-text response is returned to the caller.)", recipient.as_str()),
        ReplyChannel::ReportToSender { recipient } =>
            format!("(Forwarded by Mochi Runtime to {}. Use tool calls to gather evidence; your final plain-text response is returned to {}.)", recipient.as_str(), from.as_str()),
    }
}

/// Formats an immutable Mochi Runtime Message Envelope (idempotent if already enveloped).
pub fn render_envelope(
    from: Entity, event: EnvelopeEvent, channel: ReplyChannel, body: &str, meta: &EnvelopeMeta,
    sent_ms: u64, delivered_ms: u64,
) -> String {
    if parse_envelope(body).is_some() { return body.to_string(); }
    let eff_deliv = if delivered_ms == 0 { now_unix_ms() } else { delivered_ms };
    let eff_sent = if sent_ms == 0 { eff_deliv } else { sent_ms };
    let eff_deliv = eff_deliv.max(eff_sent);
    let (sent_utc, deliv_utc) = (format_utc_datetime(eff_sent), format_utc_datetime(eff_deliv));
    let ts_part = if eff_deliv.saturating_sub(eff_sent) >= 2_000 { format!("sent {sent_utc} -> delivered {deliv_utc}") } else { sent_utc };
    let header = match event.label() {
        Some(ev) => format!("[Message from: {} | Event: {ev} | {ts_part}]", from.as_str()),
        None => format!("[Message from: {} | {ts_part}]", from.as_str()),
    };
    let mut out = format!("{header}\n{}", routing_line(from, channel));
    if let Some(hn) = meta.header_note.as_deref().map(str::trim).filter(|s| !s.is_empty()) { out.push('\n'); out.push_str(hn); }
    out.push_str(&format!("\n\n{OPEN_TAG}\n{}\n{CLOSE_TAG}", escape_close_tag(body.trim_end_matches('\n'))));
    let tail: Vec<&str> = [meta.delta_note.as_deref(), meta.meter.as_deref()].into_iter().flatten().map(str::trim).filter(|s| !s.is_empty()).collect();
    if !tail.is_empty() { out.push_str("\n\n"); out.push_str(&tail.join("\n")); }
    out
}

/// Parses a rendered Mochi Runtime Message Envelope (`None` for plain text).
pub fn parse_envelope(raw: &str) -> Option<ParsedEnvelope> {
    let first_nl = raw.find('\n')?;
    let inner = raw[..first_nl].trim().strip_prefix("[Message from: ")?.strip_suffix(']')?;
    let parts: Vec<&str> = inner.split(" | ").map(str::trim).collect();
    let (from, event, ts_str) = match parts.as_slice() {
        [f, ts] if !f.is_empty() => ((*f).to_string(), None, *ts),
        [f, ev, ts] if !f.is_empty() => ((*f).to_string(), Some(ev.strip_prefix("Event: ")?.trim().to_string()), *ts),
        _ => return None,
    };
    let (sent_utc, delivered_utc) = if let Some((s, d)) = ts_str.split_once(" -> ") {
        let (su, du) = (s.strip_prefix("sent ")?.trim(), d.strip_prefix("delivered ")?.trim());
        if !su.ends_with('Z') || !du.ends_with('Z') { return None; }
        (su.to_string(), du.to_string())
    } else {
        if !ts_str.ends_with('Z') { return None; }
        (ts_str.to_string(), ts_str.to_string())
    };
    let rest = &raw[first_nl + 1..];
    let open_needle = format!("\n\n{OPEN_TAG}\n");
    let after_open = &rest[rest.find(&open_needle)? + open_needle.len()..];
    let close_needle = format!("\n{CLOSE_TAG}");
    let close_pos = after_open.rfind(&close_needle)?;
    let after_close = &after_open[close_pos + close_needle.len()..];
    if !after_close.is_empty() && !after_close.starts_with('\n') { return None; }
    Some(ParsedEnvelope { from, event, sent_utc, delivered_utc, body: after_open[..close_pos].replace(ESCAPED_CLOSE_TAG, CLOSE_TAG) })
}
