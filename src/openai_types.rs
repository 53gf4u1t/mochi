use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole { Developer, User, Assistant }

/// Native OpenAI Responses API / OpenResponses typed item (`input` & `output` + JSONL transcripts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseItem {
    Message { role: MessageRole, content: String },
    Reasoning {
        #[serde(default, skip_serializing_if = "Option::is_none")] id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] summary: Vec<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")] content: Option<Vec<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")] encrypted_content: Option<String>,
    },
    FunctionCall { call_id: String, name: String, arguments: String },
    FunctionCallOutput { call_id: String, output: String },
}
impl ResponseItem {
    pub fn developer(content: impl Into<String>) -> Self { Self::Message { role: MessageRole::Developer, content: content.into() } }
    pub fn user(content: impl Into<String>) -> Self { Self::Message { role: MessageRole::User, content: content.into() } }
    pub fn assistant(content: impl Into<String>) -> Self { Self::Message { role: MessageRole::Assistant, content: content.into() } }
    pub fn function_call(call_id: impl Into<String>, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self::FunctionCall { call_id: call_id.into(), name: name.into(), arguments: arguments.into() }
    }
    pub fn function_call_output(call_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::FunctionCallOutput { call_id: call_id.into(), output: output.into() }
    }
    pub fn is_developer(&self) -> bool { matches!(self, Self::Message { role: MessageRole::Developer, .. }) }
    pub fn is_function_call_output(&self) -> bool { matches!(self, Self::FunctionCallOutput { .. }) }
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
            Self::FunctionCall { call_id, name, arguments } => call_id.len() + name.len() + arguments.len() + 16,
            Self::FunctionCallOutput { call_id, output } => call_id.len() + output.len() + 12,
            Self::Reasoning { summary, content, encrypted_content, .. } => {
                serde_json::to_string(summary).map_or(0, |s| s.len())
                    + content.as_ref().and_then(|c| serde_json::to_string(c).ok()).map_or(0, |s| s.len())
                    + encrypted_content.as_deref().map_or(0, str::len)
            }
        };
        bytes.div_ceil(4) + 8
    }
}

/// Flattened OpenAI Responses API function tool definition (`strict` auto-derived from schema).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")] pub kind: String,
    pub name: String, pub description: String, pub parameters: Value, pub strict: bool,
}
impl ToolDefinition {
    pub fn function(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        let strict = schema_is_openai_strict(&parameters);
        Self { kind: "function".into(), name: name.into(), description: description.into(), parameters, strict }
    }
}

pub fn schema_is_openai_strict(v: &Value) -> bool {
    let Some(obj) = v.as_object() else { return true };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        if obj.get("additionalProperties") != Some(&Value::Bool(false)) { return false; }
        let req: std::collections::HashSet<&str> = obj.get("required").and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        if !props.keys().all(|k| req.contains(k.as_str())) || !props.values().all(schema_is_openai_strict) { return false; }
    }
    obj.get("items").is_none_or(schema_is_openai_strict)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice { Auto, Required, None }
impl Serialize for ToolChoice {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self { Self::Auto => s.serialize_str("auto"), Self::Required => s.serialize_str("required"), Self::None => s.serialize_str("none") }
    }
}

pub type TextDeltaCallback = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone)]
pub struct ResponseRequest<'a> {
    pub model: &'a str, pub instructions: Option<&'a str>, pub input: &'a [ResponseItem],
    pub tools: &'a [ToolDefinition], pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>, pub session_id: Option<&'a str>, pub on_text_delta: Option<TextDeltaCallback>,
}
impl std::fmt::Debug for ResponseRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseRequest")
            .field("model", &self.model).field("instructions", &self.instructions)
            .field("input_len", &self.input.len()).field("tools_len", &self.tools.len())
            .field("tool_choice", &self.tool_choice).field("max_output_tokens", &self.max_output_tokens)
            .field("session_id", &self.session_id).field("on_text_delta", &self.on_text_delta.is_some()).finish()
    }
}
impl<'a> ResponseRequest<'a> {
    pub fn new(model: &'a str, input: &'a [ResponseItem]) -> Self {
        Self { model, instructions: None, input, tools: &[], tool_choice: None, max_output_tokens: None, session_id: None, on_text_delta: None }
    }
    pub fn with_on_text_delta(mut self, cb: TextDeltaCallback) -> Self { self.on_text_delta = Some(cb); self }
    pub fn with_instructions(mut self, instructions: &'a str) -> Self { self.instructions = Some(instructions); self }
    pub fn with_tools(mut self, tools: &'a [ToolDefinition], choice: ToolChoice) -> Self { self.tools = tools; self.tool_choice = Some(choice); self }
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_max_output_tokens(mut self, max: u32) -> Self { self.max_output_tokens = Some(max); self }
    pub fn with_session_id(mut self, session_id: &'a str) -> Self { self.session_id = Some(session_id); self }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelResponse {
    #[serde(default)] pub output: Vec<ResponseItem>,
    pub input_tokens: u32,
    #[serde(default)] pub cached_tokens: u32,
    pub output_tokens: u32,
    #[serde(default)] pub reasoning_tokens: u32,
    pub cost_usd: f64,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub routed_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub incomplete_reason: Option<String>,
}
impl ModelResponse {
    pub fn output_text(&self) -> String {
        self.output.iter().filter_map(|it| match it {
            ResponseItem::Message { role: MessageRole::Assistant, content } if !content.is_empty() => Some(content.as_str()),
            _ => None,
        }).collect::<Vec<_>>().join("\n")
    }
    pub fn function_calls(&self) -> Vec<(&str, &str, &str)> {
        self.output.iter().filter_map(|it| match it {
            ResponseItem::FunctionCall { call_id, name, arguments } => Some((call_id.as_str(), name.as_str(), arguments.as_str())),
            _ => None,
        }).collect()
    }
    pub fn effective_model(&self, fallback: &str) -> String {
        self.routed_model.as_deref().into_iter().chain([self.model.as_str()])
            .map(str::trim).find(|s| !s.is_empty()).unwrap_or(fallback).to_string()
    }
}

/// On-disk per-entry metadata persisted in JSONL transcripts ONLY (never sent on LLM wire payloads).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemMeta {
    pub sent_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub delivered_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub event: Option<String>,
}
impl ItemMeta {
    pub fn now() -> Self { Self { sent_ms: now_unix_ms(), ..Default::default() } }
    pub fn message(from: impl Into<String>, sent_ms: u64, delivered_ms: u64) -> Self {
        let sent = if sent_ms == 0 { delivered_ms } else { sent_ms };
        Self { sent_ms: sent, delivered_ms: Some(delivered_ms.max(sent)), from: Some(from.into()), model: None, event: None }
    }
    pub fn with_event(mut self, event: impl Into<String>) -> Self {
        let e = event.into();
        self.event = (!e.trim().is_empty()).then_some(e);
        self
    }
    pub fn assistant(from: impl Into<String>, model: impl Into<String>) -> Self {
        let m = model.into();
        Self { sent_ms: now_unix_ms(), delivered_ms: None, from: Some(from.into()), model: (!m.trim().is_empty()).then_some(m), event: None }
    }
}

/// JSONL record pairing an OpenAI wire `ResponseItem` with local-only `ItemMeta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptRecord {
    #[serde(flatten)] pub item: ResponseItem,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub meta: Option<ItemMeta>,
}

pub fn now_unix_ms() -> u64 { crate::fs_util::now_unix_ms() }
fn hms(epoch_ms: u64) -> (i64, i64, i64) {
    let s = ((epoch_ms / 1000) as i64).rem_euclid(86_400);
    (s / 3600, (s % 3600) / 60, s % 60)
}
/// Converts Unix epoch milliseconds to UTC `YYYY-MM-DD HH:MM:SSZ` (Howard Hinnant civil-from-days).
pub fn format_utc_datetime(epoch_ms: u64) -> String {
    let (y, mo, d) = civil_from_days(((epoch_ms / 1000) as i64).div_euclid(86_400));
    let (h, mi, s) = hms(epoch_ms);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}Z")
}
pub fn format_utc_hm(epoch_ms: u64) -> String { let (h, m, _) = hms(epoch_ms); format!("{h:02}:{m:02}Z") }
pub fn format_utc_hms(epoch_ms: u64) -> String { let (h, m, s) = hms(epoch_ms); format!("{h:02}:{m:02}:{s:02}Z") }

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = ((doy - (153 * mp + 2) / 5 + 1) as u32, (if mp < 10 { mp + 3 } else { mp - 9 }) as u32);
    ((yoe as i64) + era * 400 + i64::from(m <= 2), m, d)
}

/// Formats a compact WhatsApp-style UTC timestamp label (`HH:MMZ` or `HH:MM:SSZ → HH:MM:SSZ` when delayed >= 2s).
pub fn format_bubble_timestamp(meta: Option<&ItemMeta>, env: Option<&crate::envelope::ParsedEnvelope>) -> Option<String> {
    if let Some(m) = meta && m.sent_ms > 0 {
        return Some(if let Some(d) = m.delivered_ms && d.saturating_sub(m.sent_ms) >= 2_000 {
            format!("{} → {}", format_utc_hms(m.sent_ms), format_utc_hms(d))
        } else { format_utc_hm(m.sent_ms) });
    }
    let e = env?;
    let sent = e.sent_utc.split_once(' ').map(|(_, t)| t).unwrap_or(&e.sent_utc);
    let deliv = e.delivered_utc.split_once(' ').map(|(_, t)| t).unwrap_or(&e.delivered_utc);
    Some(if sent != deliv { format!("{sent} → {deliv}") } else {
        let hm: String = sent.chars().take(5).collect();
        if hm.chars().count() == 5 { format!("{hm}Z") } else { sent.into() }
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelCaps {
    pub context_length: usize, pub supports_cache_write: bool, pub supports_cache_read: bool,
    pub supports_tools: bool, pub cache_read_ratio: f32,
}
impl Default for ModelCaps {
    fn default() -> Self {
        Self { context_length: 0, supports_cache_write: false, supports_cache_read: false, supports_tools: false, cache_read_ratio: 0.15 }
    }
}

#[derive(Debug, Clone)]
pub struct ResourceMeter {
    pub turn: usize, pub max_turns: usize, pub context_tokens: usize, pub context_limit: usize,
    pub compaction_ratio: f32, pub live_outputs: usize, pub live_output_tokens: usize,
    pub cost_usd: f64, pub cached_tokens: u64,
    token_scale: f64, api_anchor: Option<(usize, usize)>, has_scale_sample: bool,
    started_at: Instant,
}
impl ResourceMeter {
    pub const CONTEXT_ROT_GATE_TOKENS: usize = 64_000;
    pub fn new(max_turns: usize, context_limit: usize) -> Self {
        Self {
            turn: 0, max_turns, context_tokens: 0, context_limit, compaction_ratio: 0.75,
            live_outputs: 0, live_output_tokens: 0, cost_usd: 0.0, cached_tokens: 0,
            token_scale: 1.0, api_anchor: None, has_scale_sample: false, started_at: Instant::now(),
        }
    }
    pub fn with_compaction_ratio(mut self, ratio: f32) -> Self { self.compaction_ratio = ratio.clamp(0.1, 0.99); self }
    pub fn compaction_threshold(&self) -> usize { ((self.context_limit as f32) * self.compaction_ratio).max(1.0) as usize }
    pub fn context_gate_threshold(&self) -> usize { (((self.compaction_threshold().max(1) as f64) * 0.80).round() as usize).clamp(1, Self::CONTEXT_ROT_GATE_TOKENS) }
    pub fn add_cost(&mut self, delta: f64) { self.cost_usd += delta; }
    pub fn add_cached_tokens(&mut self, delta: u32) { self.cached_tokens += u64::from(delta); }
    pub fn scale_tokens(&self, raw_est: usize) -> usize { ((raw_est as f64) * self.token_scale).round() as usize }
    /// Anchors local `chars/4` estimates to observed provider `input_tokens` so numeric/JSON outputs stay calibrated.
    pub fn record_api_usage(&mut self, pre_call_raw_est: usize, actual_input_tokens: u32) {
        let actual = actual_input_tokens as usize;
        if actual == 0 { return; }
        self.context_tokens = actual;
        let prev_anchor = self.api_anchor;
        self.api_anchor = Some((pre_call_raw_est, actual));
        if let Some((prev_raw, prev_actual)) = prev_anchor {
            let same_dir = (pre_call_raw_est > prev_raw && actual > prev_actual)
                || (prev_raw > pre_call_raw_est && prev_actual > actual);
            let delta_raw = pre_call_raw_est.abs_diff(prev_raw);
            let delta_actual = actual.abs_diff(prev_actual);
            if same_dir && delta_raw >= 1_000 {
                let ratio = (delta_actual as f64 / delta_raw as f64).clamp(0.5, 2.2);
                self.token_scale = if self.has_scale_sample {
                    (0.7 * self.token_scale + 0.3 * ratio).clamp(0.5, 2.2)
                } else {
                    ratio
                };
                self.has_scale_sample = true;
                return;
            }
        }
        if !self.has_scale_sample && pre_call_raw_est >= 4_000 {
            let ratio = (actual as f64 / pre_call_raw_est as f64).clamp(0.5, 2.2);
            self.token_scale = ratio;
            self.has_scale_sample = true;
        }
    }
    pub fn apply_transcript_estimate(&mut self, raw_total: usize, live_outputs: usize, raw_live_tokens: usize) {
        self.context_tokens = match self.api_anchor {
            Some((anchor_raw, anchor_api)) if raw_total >= anchor_raw => {
                anchor_api.saturating_add(self.scale_tokens(raw_total - anchor_raw))
            }
            Some((anchor_raw, anchor_api)) => {
                anchor_api.saturating_sub(self.scale_tokens(anchor_raw - raw_total)).max(raw_total / 2)
            }
            None => self.scale_tokens(raw_total),
        };
        self.live_outputs = live_outputs;
        self.live_output_tokens = self.scale_tokens(raw_live_tokens);
    }
    pub fn remaining_turns(&self) -> usize { if self.max_turns == 0 { 64 } else { self.max_turns.saturating_sub(self.turn) } }
    pub fn format(&self) -> String {
        let el = self.started_at.elapsed().as_secs();
        let time_str = if el >= 60 { format!("{}m {:02}s", el / 60, el % 60) } else { format!("{el}s") };
        let turn_str = if self.max_turns == 0 { format!("Turn {}", self.turn) } else { format!("Turn {}/{}", self.turn, self.max_turns) };
        let (cut, gate) = (self.compaction_threshold().max(1), self.context_gate_threshold());
        let prune = if self.live_outputs == 0 { String::new() }
            else if self.context_tokens >= gate && self.live_output_tokens >= 6_000 { format!(" | WARN: prune gate ({}/{} tok; {} unmarked, ~{} tok) — call mark_prunable NOW", fmt_commas(self.context_tokens), fmt_commas(gate), self.live_outputs, fmt_commas(self.live_output_tokens)) }
            else { format!(" | {} unmarked (~{} tok)", self.live_outputs, fmt_commas(self.live_output_tokens)) };
        format!("[{turn_str} | Context {}/{} (auto-cut @ {}){prune} | Cost ${:.4} | Time {time_str}]", fmt_commas(self.context_tokens), fmt_commas(self.context_limit), fmt_commas(cut), self.cost_usd)
    }
}

fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) { out.push(','); }
        out.push(ch);
    }
    out
}
