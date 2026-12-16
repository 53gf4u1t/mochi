use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    Developer,
    User,
    Assistant,
}

/// Native OpenAI Responses API / OpenResponses typed item (`input` & `output` + JSONL transcripts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseItem {
    Message {
        role: MessageRole,
        content: String,
    },
    Reasoning {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Vec<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: String,
    },
}

impl ResponseItem {
    pub fn developer(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::Developer,
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::User,
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Message {
            role: MessageRole::Assistant,
            content: content.into(),
        }
    }
    pub fn function_call(
        call_id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self::FunctionCall {
            call_id: call_id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }
    pub fn function_call_output(call_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::FunctionCallOutput {
            call_id: call_id.into(),
            output: output.into(),
        }
    }

    pub fn is_developer(&self) -> bool {
        matches!(
            self,
            Self::Message {
                role: MessageRole::Developer,
                ..
            }
        )
    }
    pub fn is_function_call_output(&self) -> bool {
        matches!(self, Self::FunctionCallOutput { .. })
    }

    pub fn text(&self) -> &str {
        match self {
            Self::Message { content, .. } => content,
            Self::FunctionCallOutput { output, .. } => output,
            Self::FunctionCall { arguments, .. } => arguments,
            Self::Reasoning { .. } => "",
        }
    }

    pub fn estimated_tokens(&self) -> usize {
        let bytes = match self {
            Self::Message { content, .. } => content.len(),
            Self::FunctionCall {
                call_id,
                name,
                arguments,
            } => call_id.len() + name.len() + arguments.len() + 16,
            Self::FunctionCallOutput { call_id, output } => call_id.len() + output.len() + 12,
            Self::Reasoning {
                summary,
                content,
                encrypted_content,
                ..
            } => {
                serde_json::to_string(summary).map(|s| s.len()).unwrap_or(0)
                    + content
                        .as_ref()
                        .and_then(|c| serde_json::to_string(c).ok())
                        .map(|s| s.len())
                        .unwrap_or(0)
                    + encrypted_content.as_deref().map(str::len).unwrap_or(0)
            }
        };
        bytes.div_ceil(4) + 8
    }
}

/// Flattened OpenAI Responses API function tool definition (`strict: true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub strict: bool,
}

impl ToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: "function".into(),
            name: name.into(),
            description: description.into(),
            parameters,
            strict: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Named(String),
}

impl Serialize for ToolChoice {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::None => s.serialize_str("none"),
            Self::Named(name) => serde_json::json!({"type": "function", "name": name}).serialize(s),
        }
    }
}

pub type TextDeltaCallback = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone)]
pub struct ResponseRequest<'a> {
    pub model: &'a str,
    pub instructions: Option<&'a str>,
    pub input: &'a [ResponseItem],
    pub tools: &'a [ToolDefinition],
    pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>,
    pub session_id: Option<&'a str>,
    pub on_text_delta: Option<TextDeltaCallback>,
}

impl std::fmt::Debug for ResponseRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseRequest")
            .field("model", &self.model)
            .field("instructions", &self.instructions)
            .field("input_len", &self.input.len())
            .field("tools_len", &self.tools.len())
            .field("tool_choice", &self.tool_choice)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("session_id", &self.session_id)
            .field("on_text_delta", &self.on_text_delta.is_some())
            .finish()
    }
}

impl<'a> ResponseRequest<'a> {
    pub fn new(model: &'a str, input: &'a [ResponseItem]) -> Self {
        Self {
            model,
            instructions: None,
            input,
            tools: &[],
            tool_choice: None,
            max_output_tokens: None,
            session_id: None,
            on_text_delta: None,
        }
    }
    pub fn with_on_text_delta(mut self, cb: TextDeltaCallback) -> Self {
        self.on_text_delta = Some(cb);
        self
    }
    pub fn with_instructions(mut self, instructions: &'a str) -> Self {
        self.instructions = Some(instructions);
        self
    }
    pub fn with_tools(mut self, tools: &'a [ToolDefinition], choice: ToolChoice) -> Self {
        self.tools = tools;
        self.tool_choice = Some(choice);
        self
    }
    pub fn with_max_output_tokens(mut self, max: u32) -> Self {
        self.max_output_tokens = Some(max);
        self
    }
    pub fn with_session_id(mut self, session_id: &'a str) -> Self {
        self.session_id = Some(session_id);
        self
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelResponse {
    #[serde(default)]
    pub output: Vec<ResponseItem>,
    pub input_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    pub output_tokens: u32,
    #[serde(default)]
    pub reasoning_tokens: u32,
    pub cost_usd: f64,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_reason: Option<String>,
}

impl ModelResponse {
    pub fn output_text(&self) -> String {
        let mut parts = Vec::new();
        for item in &self.output {
            if let ResponseItem::Message {
                role: MessageRole::Assistant,
                content,
            } = item
                && !content.is_empty()
            {
                parts.push(content.as_str());
            }
        }
        parts.join("\n")
    }

    pub fn function_calls(&self) -> Vec<(&str, &str, &str)> {
        self.output
            .iter()
            .filter_map(|item| match item {
                ResponseItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                } => Some((call_id.as_str(), name.as_str(), arguments.as_str())),
                _ => None,
            })
            .collect()
    }

    pub fn effective_model(&self, fallback: &str) -> String {
        if let Some(r) = self.routed_model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return r.to_string();
        }
        let m = self.model.trim();
        if !m.is_empty() {
            return m.to_string();
        }
        fallback.to_string()
    }
}

/// On-disk per-entry metadata persisted in JSONL transcripts ONLY (never sent on LLM wire payloads).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemMeta {
    pub sent_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivered_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl ItemMeta {
    pub fn now() -> Self {
        Self {
            sent_ms: now_unix_ms(),
            delivered_ms: None,
            from: None,
            model: None,
        }
    }

    pub fn message(from: impl Into<String>, sent_ms: u64, delivered_ms: u64) -> Self {
        let sent = if sent_ms == 0 { delivered_ms } else { sent_ms };
        Self {
            sent_ms: sent,
            delivered_ms: Some(delivered_ms.max(sent)),
            from: Some(from.into()),
            model: None,
        }
    }

    pub fn assistant(from: impl Into<String>, model: impl Into<String>) -> Self {
        let m = model.into();
        Self {
            sent_ms: now_unix_ms(),
            delivered_ms: None,
            from: Some(from.into()),
            model: (!m.trim().is_empty()).then_some(m),
        }
    }
}

/// JSONL record pairing an OpenAI wire `ResponseItem` with local-only `ItemMeta`.
/// Deserializes legacy JSONL lines without `meta` transparently (`meta = None`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptRecord {
    #[serde(flatten)]
    pub item: ResponseItem,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<ItemMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMessageFooter {
    pub from: String,
    pub sent_utc: String,
    pub delivered_utc: String,
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Converts Unix epoch milliseconds to UTC `YYYY-MM-DD HH:MM:SSZ` (Howard Hinnant civil-from-days).
pub fn format_utc_datetime(epoch_ms: u64) -> String {
    let total_secs = (epoch_ms / 1000) as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}Z")
}

pub fn format_utc_hm(epoch_ms: u64) -> String {
    let secs_of_day = ((epoch_ms / 1000) as i64).rem_euclid(86_400);
    format!("{:02}:{:02}Z", secs_of_day / 3600, (secs_of_day % 3600) / 60)
}

pub fn format_utc_hms(epoch_ms: u64) -> String {
    let secs_of_day = ((epoch_ms / 1000) as i64).rem_euclid(86_400);
    format!(
        "{:02}:{:02}:{:02}Z",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    let year = y + i64::from(m <= 2);
    (year, m, d)
}

/// Appends the single universal UTC metadata footer to an incoming message ONCE at delivery time
/// (immutable thereafter so prompt KV-caching is never invalidated):
/// `[from:<sender> | sent:<YYYY-MM-DD HH:MM:SSZ> | delivered:<YYYY-MM-DD HH:MM:SSZ>]`
pub fn stamp_message_with_meta(content: &str, from: &str, sent_ms: u64, delivered_ms: u64) -> String {
    if split_message_meta_footer(content).1.is_some() {
        return content.to_string();
    }
    let eff_delivered = if delivered_ms == 0 { now_unix_ms() } else { delivered_ms };
    let eff_sent = if sent_ms == 0 { eff_delivered } else { sent_ms };
    let eff_delivered = eff_delivered.max(eff_sent);
    let body = content.trim_end_matches('\n');
    let sent_utc = format_utc_datetime(eff_sent);
    let deliv_utc = format_utc_datetime(eff_delivered);
    if body.is_empty() {
        format!("[from:{from} | sent:{sent_utc} | delivered:{deliv_utc}]")
    } else {
        format!("{body}\n[from:{from} | sent:{sent_utc} | delivered:{deliv_utc}]")
    }
}

/// Splits a trailing `[from:... | sent:... | delivered:...]` footer from message text for clean UI display.
pub fn split_message_meta_footer(content: &str) -> (&str, Option<ParsedMessageFooter>) {
    let trimmed = content.trim_end_matches(['\r', '\n']);
    let (body, last_line) = match trimmed.rsplit_once('\n') {
        Some((prefix, tail)) => (prefix, tail),
        None => ("", trimmed),
    };
    let Some(inner) = last_line.strip_prefix("[from:").and_then(|s| s.strip_suffix(']')) else {
        return (content, None);
    };
    let mut parts = inner.split(" | ");
    let Some(from) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
        return (content, None);
    };
    let Some(sent_utc) = parts.next().and_then(|s| s.strip_prefix("sent:")).map(str::trim).filter(|s| s.ends_with('Z')) else {
        return (content, None);
    };
    let Some(delivered_utc) = parts.next().and_then(|s| s.strip_prefix("delivered:")).map(str::trim).filter(|s| s.ends_with('Z')) else {
        return (content, None);
    };
    if parts.next().is_some() {
        return (content, None);
    }
    (
        body,
        Some(ParsedMessageFooter {
            from: from.to_string(),
            sent_utc: sent_utc.to_string(),
            delivered_utc: delivered_utc.to_string(),
        }),
    )
}

/// Formats a compact WhatsApp-style UTC timestamp label for TUI message headers.
/// Shows `HH:MMZ` when immediate (< 2s delay) and `HH:MM:SSZ → HH:MM:SSZ` when queued/delayed.
/// Never displays `model` (kept in transcript metadata only).
pub fn format_bubble_timestamp(
    meta: Option<&ItemMeta>,
    footer: Option<&ParsedMessageFooter>,
) -> Option<String> {
    if let Some(m) = meta && m.sent_ms > 0 {
        if let Some(d) = m.delivered_ms && d.saturating_sub(m.sent_ms) >= 2_000 {
            return Some(format!("{} → {}", format_utc_hms(m.sent_ms), format_utc_hms(d)));
        }
        return Some(format_utc_hm(m.sent_ms));
    }
    let f = footer?;
    let sent_hms = f.sent_utc.split_once(' ').map(|(_, t)| t).unwrap_or(&f.sent_utc);
    let deliv_hms = f.delivered_utc.split_once(' ').map(|(_, t)| t).unwrap_or(&f.delivered_utc);
    if sent_hms != deliv_hms {
        Some(format!("{sent_hms} → {deliv_hms}"))
    } else if sent_hms.len() >= 5 {
        Some(format!("{}Z", &sent_hms[..5]))
    } else {
        Some(sent_hms.to_string())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelCaps {
    pub context_length: usize,
    pub supports_cache_write: bool,
    pub supports_cache_read: bool,
    pub supports_tools: bool,
    /// `input_cache_read / prompt` price ratio (e.g. 0.10 = 90% KV cache discount).
    pub cache_read_ratio: f32,
}

impl Default for ModelCaps {
    fn default() -> Self {
        Self {
            context_length: 0,
            supports_cache_write: false,
            supports_cache_read: false,
            supports_tools: false,
            cache_read_ratio: 0.15,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResourceMeter {
    pub turn: usize,
    pub max_turns: usize,
    pub context_tokens: usize,
    pub context_limit: usize,
    pub compaction_ratio: f32,
    pub live_outputs: usize,
    pub live_output_tokens: usize,
    pub cost_usd: f64,
    pub cached_tokens: u64,
    started_at: Instant,
}

impl ResourceMeter {
    pub fn new(max_turns: usize, context_limit: usize) -> Self {
        Self {
            turn: 0,
            max_turns,
            context_tokens: 0,
            context_limit,
            compaction_ratio: 0.75,
            live_outputs: 0,
            live_output_tokens: 0,
            cost_usd: 0.0,
            cached_tokens: 0,
            started_at: Instant::now(),
        }
    }
    pub fn with_compaction_ratio(mut self, ratio: f32) -> Self {
        self.compaction_ratio = ratio.clamp(0.1, 0.99);
        self
    }
    pub fn compaction_threshold(&self) -> usize {
        ((self.context_limit as f32) * self.compaction_ratio).max(1.0) as usize
    }
    pub fn add_cost(&mut self, delta: f64) {
        self.cost_usd += delta;
    }
    pub fn add_cached_tokens(&mut self, delta: u32) {
        self.cached_tokens += u64::from(delta);
    }
    pub fn remaining_turns(&self) -> usize {
        if self.max_turns == 0 {
            64
        } else {
            self.max_turns.saturating_sub(self.turn)
        }
    }
    pub fn format(&self) -> String {
        let elapsed = self.started_at.elapsed().as_secs();
        let time_str = if elapsed >= 60 {
            format!("{}m {:02}s", elapsed / 60, elapsed % 60)
        } else {
            format!("{elapsed}s")
        };
        let turn_str = if self.max_turns == 0 {
            format!("Turn {}", self.turn)
        } else {
            format!("Turn {}/{}", self.turn, self.max_turns)
        };
        let prune_hint = if self.live_outputs >= 6 || self.live_output_tokens >= 4_000 {
            format!(
                " | Live outputs: {} (~{} tok) — prune finished [cN] via mark_prunable",
                self.live_outputs,
                fmt_commas(self.live_output_tokens)
            )
        } else {
            String::new()
        };
        format!(
            "[{turn_str} | Context {}/{} (auto-cut @ {}){prune_hint} | Cost ${:.4} | Time {}]",
            fmt_commas(self.context_tokens),
            fmt_commas(self.context_limit),
            fmt_commas(self.compaction_threshold()),
            self.cost_usd,
            time_str
        )
    }
}

fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
