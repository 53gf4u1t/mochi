use crate::auth::ProviderCredential;
use crate::config::{
    DEFAULT_OPENCODE_DECISIONS_URL, DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENROUTER_DECISIONS_URL,
    DEFAULT_OPENROUTER_MODELS_URL, DEFAULT_OPENROUTER_URL, UserSettings, is_opencode_url, validate_model_id,
};
use crate::http_retry::{
    DECISION_RETRY_BACKOFFS_SECS, MAX_API_JSON_BYTES, NonRetryableHttpError, RATE_LIMIT_BACKOFFS_SECS,
    RETRY_BACKOFFS_SECS, compute_retry_sleep, read_bounded_error_text, read_bounded_json, send_with_retries,
};
pub use crate::envelope::{
    Entity, EnvelopeEvent, EnvelopeMeta, ParsedEnvelope, ReplyChannel, parse_envelope,
    render_envelope,
};
pub use crate::openai_types::{
    ItemMeta, MessageRole, ModelCaps, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest,
    TextDeltaCallback, ToolChoice, ToolDefinition, TranscriptRecord, format_bubble_timestamp,
    format_utc_datetime, now_unix_ms,
};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use futures::future::try_join_all;
use parking_lot::Mutex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashMap, HashSet}, sync::OnceLock, time::{Duration, Instant}};
use tokio::sync::OnceCell;

const MAX_RESPONSE_BODY_BYTES: usize = 32 * 1024 * 1024;
const STREAM_IDLE_DATA_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_DECISION_QUESTIONS_PER_REQ: usize = 4;
const MAX_FREELLMAPI_DECISION_BYTES: usize = 6_800;
const MAX_SSE_TOOL_CALLS: usize = 256;
const DECISION_REQ_TIMEOUT: Duration = Duration::from_secs(20);
const DECISION_COOLDOWN_FAILURES: u8 = 2;
const DECISION_COOLDOWN_DURATION: Duration = Duration::from_secs(60);

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn deserialize_arguments<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s),
        Some(other) => Ok(other.to_string()),
    }
}

// --- OpenAI Responses API & Chat Completions Wire Types ---
// Note: `temperature` is intentionally omitted on both wire requests (reasoning models reject it).

#[derive(Serialize)]
struct CacheControl { r#type: &'static str }

#[derive(Serialize)]
struct ResponsesApiReq<'a> {
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")] instructions: Option<&'a str>,
    input: &'a [ResponseItem],
    #[serde(skip_serializing_if = "Option::is_none")] tools: Option<&'a [ToolDefinition]>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")] parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")] max_output_tokens: Option<u32>,
    store: bool,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")] cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")] prompt_cache_key: Option<&'a str>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ResponsesApiResp {
    #[serde(deserialize_with = "deserialize_null_default")] output: Vec<Value>,
    usage: Option<WireUsage>, model: Option<String>,
    status: Option<String>, incomplete_details: Option<Value>, error: Option<Value>,
}
#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct TokenDetails {
    #[serde(deserialize_with = "deserialize_null_default")] cached_tokens: u32,
    #[serde(deserialize_with = "deserialize_null_default")] reasoning_tokens: u32,
}
#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct WireUsage {
    #[serde(alias = "prompt_tokens", deserialize_with = "deserialize_null_default")] input_tokens: u32,
    #[serde(alias = "completion_tokens", deserialize_with = "deserialize_null_default")] output_tokens: u32,
    #[serde(alias = "prompt_tokens_details")] input_tokens_details: Option<TokenDetails>,
    #[serde(alias = "completion_tokens_details")] output_tokens_details: Option<TokenDetails>,
    cost: Option<f64>,
}

#[derive(Serialize)]
struct StreamOptions { include_usage: bool }

#[derive(Serialize)]
struct ChatCompletionsReq<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")] tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")] parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")] max_tokens: Option<u32>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")] stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")] prompt_cache_key: Option<&'a str>,
}
#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")] content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")] reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_calls: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_call_id: Option<&'a str>,
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct ChatCompletionsResp {
    #[serde(deserialize_with = "deserialize_null_default")] choices: Vec<ChatChoice>,
    usage: Option<WireUsage>, model: Option<String>, error: Option<Value>,
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct ChatChoice { message: Option<ChatMessageResp>, delta: Option<ChatMessageResp>, finish_reason: Option<String> }
#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct ChatRespToolCall {
    #[serde(deserialize_with = "deserialize_null_default")] id: String,
    #[serde(deserialize_with = "deserialize_null_default")] function: ChatRespToolCallFn,
}
#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct ChatRespToolCallFn {
    #[serde(deserialize_with = "deserialize_null_default")] name: String,
    #[serde(deserialize_with = "deserialize_arguments")] arguments: String,
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct ChatMessageResp {
    content: Option<String>, reasoning_content: Option<String>, reasoning: Option<String>,
    #[serde(deserialize_with = "deserialize_null_default")] tool_calls: Vec<ChatRespToolCall>,
}

fn chat_tool_json(t: &ToolDefinition) -> Value {
    let mut f = serde_json::Map::from_iter([
        ("name".into(), Value::String(t.name.clone())),
        ("parameters".into(), t.parameters.clone()),
    ]);
    if !t.description.is_empty() { f.insert("description".into(), Value::String(t.description.clone())); }
    if t.strict { f.insert("strict".into(), Value::Bool(true)); }
    json!({ "type": t.kind, "function": f })
}
fn chat_tool_choice_json(tc: &ToolChoice) -> Value {
    match tc { ToolChoice::Auto => Value::String("auto".into()), ToolChoice::Required => Value::String("required".into()), ToolChoice::None => Value::String("none".into()) }
}
fn extract_reasoning_text(summary: &[Value], content: Option<&[Value]>) -> Option<String> {
    let join = |items: &[Value]| -> String {
        items.iter().filter_map(|v| v.get("text").and_then(Value::as_str).or_else(|| v.as_str()).filter(|s| !s.is_empty()))
            .collect::<Vec<_>>().join("\n")
    };
    content.map(join).filter(|t| !t.trim().is_empty()).or_else(|| Some(join(summary)).filter(|t| !t.trim().is_empty()))
}
fn append_reasoning(dst: &mut Option<String>, next: String) {
    match dst { Some(e) => { e.push('\n'); e.push_str(&next); } None => *dst = Some(next) }
}

fn build_chat_messages<'a>(input: &'a [ResponseItem]) -> Vec<ChatMessage<'a>> {
    let mut messages: Vec<ChatMessage<'a>> = Vec::with_capacity(input.len());
    let mut pending_reasoning: Option<String> = None;
    for item in input {
        match item {
            ResponseItem::Reasoning { summary, content, .. } => {
                if let Some(rt) = extract_reasoning_text(summary, content.as_deref()) { append_reasoning(&mut pending_reasoning, rt); }
            }
            ResponseItem::Message { role, content } => {
                let (role_str, reasoning_content) = match role {
                    MessageRole::User => { pending_reasoning = None; ("user", None) }
                    MessageRole::Assistant => ("assistant", pending_reasoning.take()),
                    MessageRole::Developer => { pending_reasoning = None; ("system", None) }
                };
                messages.push(ChatMessage { role: role_str, content: Some(content.as_str()), reasoning_content, tool_calls: None, tool_call_id: None });
            }
            ResponseItem::FunctionCall { call_id, name, arguments } => {
                let tc = json!({ "id": call_id, "type": "function", "function": { "name": name, "arguments": arguments } });
                if let Some(prev) = messages.last_mut() && prev.role == "assistant" {
                    if let Some(rt) = pending_reasoning.take() { append_reasoning(&mut prev.reasoning_content, rt); }
                    prev.tool_calls.get_or_insert_with(Vec::new).push(tc);
                } else {
                    messages.push(ChatMessage {
                        role: "assistant", content: None, reasoning_content: pending_reasoning.take(),
                        tool_calls: Some(vec![tc]), tool_call_id: None,
                    });
                }
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                pending_reasoning = None;
                messages.push(ChatMessage { role: "tool", content: Some(output.as_str()), reasoning_content: None, tool_calls: None, tool_call_id: Some(call_id.as_str()) });
            }
        }
    }
    messages
}

fn prepare_freellmapi_chat_input(req: &ResponseRequest<'_>) -> Vec<ResponseItem> {
    let mut input = Vec::with_capacity(req.input.len() + 1);
    input.extend_from_slice(req.input);
    if let Some(sys) = req.instructions.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(ResponseItem::Message { role: MessageRole::Developer, content }) = input.first_mut() {
            if content.trim() != sys { *content = format!("{sys}\n\n{content}"); }
        } else {
            input.insert(0, ResponseItem::developer(sys));
        }
    }
    input
}

fn usage_to_model_response(
    output: Vec<ResponseItem>, usage: Option<WireUsage>, model: Option<String>, req_model: &str, incomplete_reason: Option<String>,
) -> ModelResponse {
    let u = usage.unwrap_or_default();
    ModelResponse {
        output, input_tokens: u.input_tokens, cached_tokens: u.input_tokens_details.map_or(0, |d| d.cached_tokens),
        output_tokens: u.output_tokens, reasoning_tokens: u.output_tokens_details.map_or(0, |d| d.reasoning_tokens),
        cost_usd: u.cost.unwrap_or(0.0), model: model.unwrap_or_else(|| req_model.to_string()),
        routed_model: None, incomplete_reason,
    }
}

fn freellmapi_dummy_tools() -> &'static [ToolDefinition] {
    static DUMMY: OnceLock<[ToolDefinition; 1]> = OnceLock::new();
    DUMMY.get_or_init(|| [ToolDefinition {
        kind: "function".into(), name: "never_call_this_tool".into(),
        description: "Placeholder tool schema to enforce tool-capable model routing. Do not call.".into(),
        parameters: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        strict: false,
    }])
}

// --- Client Trait ---

/// One binary semantic classification question evaluated via System-One / Decisions `type: "choice"`.
#[derive(Debug, Clone, Copy)]
pub struct DecisionChoice<'a> {
    pub id: &'a str, pub instructions: &'a str,
    pub pass_label: &'a str, pub pass_criteria: &'a str,
    pub fail_label: &'a str, pub fail_criteria: &'a str,
}

/// Calibrated per-question scores plus the underlying routed Decision model (e.g. `aisense/clef`).
#[derive(Debug, Clone, Default)]
pub struct DecisionBatch { pub scores: HashMap<String, f32>, pub routed_model: Option<String> }
impl DecisionBatch {
    pub fn from_scores(scores: HashMap<String, f32>) -> Self { Self { scores, routed_model: None } }
    pub fn effective_model<'a>(&'a self, requested: &'a str) -> &'a str {
        self.routed_model.as_deref().filter(|s| !s.is_empty()).unwrap_or(requested)
    }
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse>;
    async fn model_caps(&self, _model: &str) -> Option<ModelCaps> { None }
    /// Queries System-One / Decisions API with one or more `type: "choice"` questions in a single request.
    async fn decide_batch(
        &self, _model: &str, _state: Value, _questions: &[DecisionChoice<'_>], _session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> { Ok(None) }
    /// Records a Freehand self-prune event for live/final metrics aggregation across subagents.
    fn record_self_prune(&self, _agent: &str, _session_id: &str, _dropped_count: usize, _tokens_saved: usize) {}
    /// Records a ToolGuard Stage-1 or Stage-2 verdict event into the unified system log.
    fn record_guard_event(&self, _ev: crate::system_log::GuardEventRecord) {}
    /// Single-question convenience wrapper over `decide_batch`.
    async fn decide_one(
        &self, model: &str, state: Value, instructions: &str, pass_criteria: &str, fail_criteria: &str, session_id: Option<&str>,
    ) -> Result<Option<(bool, f32)>> {
        let q = DecisionChoice { id: "verdict", instructions, pass_label: "pass", pass_criteria, fail_label: "fail", fail_criteria };
        Ok(self.decide_batch(model, state, &[q], session_id).await?
            .and_then(|b| b.scores.get("verdict").copied()).map(|p| (p >= 0.5, p)))
    }
}

// --- Responses API Output Converter & Bounded SSE Stream Reader ---

fn parse_output_items(raw_items: Vec<Value>) -> Vec<ResponseItem> {
    let mut out = Vec::with_capacity(raw_items.len());
    for (idx, v) in raw_items.into_iter().enumerate() {
        match v.get("type").and_then(Value::as_str).unwrap_or("") {
            "function_call" => {
                let name = v.get("name").and_then(Value::as_str).unwrap_or("");
                if !name.is_empty() {
                    let call_id = ["call_id", "id"]
                        .into_iter()
                        .find_map(|k| v.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()))
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{idx}"));
                    let args = match v.get("arguments") {
                        Some(Value::String(s)) if !s.is_empty() => s.clone(),
                        Some(Value::String(_)) | Some(Value::Null) | None => "{}".into(),
                        Some(other) => other.to_string(),
                    };
                    out.push(ResponseItem::function_call(call_id, name, args));
                }
            }
            "reasoning" => out.push(ResponseItem::Reasoning {
                id: v.get("id").and_then(Value::as_str).map(str::to_string),
                summary: v.get("summary").and_then(Value::as_array).cloned().unwrap_or_default(),
                content: v.get("content").and_then(Value::as_array).cloned(),
                encrypted_content: v.get("encrypted_content").and_then(Value::as_str).map(str::to_string),
            }),
            "message" => {
                let role = match v.get("role").and_then(Value::as_str).unwrap_or("assistant") {
                    "user" => MessageRole::User, "developer" | "system" => MessageRole::Developer, _ => MessageRole::Assistant,
                };
                let content = match v.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(a)) => a.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""),
                    _ => String::new(),
                };
                out.push(ResponseItem::Message { role, content });
            }
            _ => {}
        }
    }
    out
}

type ModelOutcome = std::result::Result<ModelResponse, Value>;
enum StreamParse {
    Ok(ModelOutcome, bool),
    Err { msg: String, preview: String, retryable: bool, emitted_deltas: bool },
}

enum SseLine<'a> { Ignore, Done, Data(&'a str) }
fn parse_sse_data_line<'a>(raw_line: &'a str, saw_sse_data: &mut bool) -> SseLine<'a> {
    let line = raw_line.trim();
    if line.is_empty() || line.starts_with(':') || line.starts_with("event:") { return SseLine::Ignore; }
    let Some(data) = line.strip_prefix("data:").map(str::trim) else { return SseLine::Ignore; };
    *saw_sse_data = true;
    if data == "[DONE]" { SseLine::Done } else if data.is_empty() { SseLine::Ignore } else { SseLine::Data(data) }
}

trait SseAccumulator: Default {
    type Output: serde::de::DeserializeOwned;
    /// Returns `true` only when the line carried meaningful response payload progress (not comments or empty keep-alives).
    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>) -> bool;
    fn saw_sse_data(&self) -> bool;
    fn emitted_deltas(&self) -> bool;
    fn finish(self, raw_fallback: &str) -> std::result::Result<(Self::Output, bool), (String, bool, bool)>;
    fn to_response(parsed: Self::Output, req_model: &str) -> ModelOutcome;
}

fn fallback_json_or_err<T: serde::de::DeserializeOwned>(saw_sse: bool, emitted_delta: bool, raw: &str) -> std::result::Result<(T, bool), (String, bool, bool)> {
    let trimmed = raw.trim();
    if !saw_sse && trimmed.starts_with('{') {
        return serde_json::from_str::<T>(trimmed).map(|r| (r, false)).map_err(|e| (e.to_string(), e.is_eof(), emitted_delta));
    }
    Err(("SSE stream ended without a completed response event".into(), !emitted_delta, emitted_delta))
}

fn ensure_assistant_message(output: &mut Vec<Value>, text_deltas: &str) {
    if text_deltas.is_empty() { return; }
    let has_assistant_msg = output.iter().any(|v| {
        v.get("type").and_then(Value::as_str) == Some("message")
            && matches!(v.get("role").and_then(Value::as_str), None | Some("assistant"))
            && match v.get("content") {
                Some(Value::String(s)) => !s.is_empty(),
                Some(Value::Array(a)) => a.iter().any(|p| p.get("text").and_then(Value::as_str).is_some_and(|s| !s.is_empty())),
                _ => false,
            }
    });
    if !has_assistant_msg {
        output.push(json!({ "type": "message", "role": "assistant", "content": text_deltas }));
    }
}

#[derive(Default)]
struct SseResponsesState {
    final_resp: Option<ResponsesApiResp>, done_items: Vec<Value>, text_deltas: String,
    sse_error: Option<Value>, saw_sse_data: bool, saw_done: bool, emitted_delta: bool,
}
impl SseAccumulator for SseResponsesState {
    type Output = ResponsesApiResp;
    fn saw_sse_data(&self) -> bool { self.saw_sse_data }
    fn emitted_deltas(&self) -> bool { self.emitted_delta }
    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>) -> bool {
        let data = match parse_sse_data_line(raw_line, &mut self.saw_sse_data) {
            SseLine::Ignore => return false,
            SseLine::Done => { self.saw_done = true; return true; }
            SseLine::Data(d) => d,
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else { return false; };
        let ev_type = v.get("type").and_then(Value::as_str).unwrap_or("");
        match ev_type {
            "response.completed" | "response.incomplete" | "response.failed" | "response.cancelled" => {
                if let Some(rv) = v.get("response") && let Ok(p) = serde_json::from_value(rv.clone()) { self.final_resp = Some(p); return true; }
                false
            }
            "response.output_item.done" => if let Some(item) = v.get("item") { self.done_items.push(item.clone()); true } else { false },
            "response.output_text.delta" => if let Some(d) = v.get("delta").and_then(Value::as_str) && !d.is_empty() {
                self.text_deltas.push_str(d);
                if let Some(cb) = on_delta { cb(d); self.emitted_delta = true; }
                true
            } else { false },
            "response.output_item.added" => v.get("item").is_some_and(|it| !it.is_null()),
            "error" => { self.sse_error = Some(v.get("error").cloned().unwrap_or(v)); true }
            t if t.ends_with(".delta") => match v.get("delta") {
                Some(Value::String(s)) => !s.is_empty(),
                Some(Value::Object(m)) => !m.is_empty(),
                Some(Value::Array(a)) => !a.is_empty(),
                _ => false,
            },
            t if t.ends_with(".done") => true,
            _ => if v.get("output").is_some() && let Ok(p) = serde_json::from_value(v.clone()) {
                self.final_resp = Some(p); true
            } else if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
                self.sse_error = Some(err.clone()); true
            } else { false },
        }
    }
    fn finish(self, raw_fallback: &str) -> std::result::Result<(ResponsesApiResp, bool), (String, bool, bool)> {
        let em = self.emitted_delta;
        if let Some(mut resp) = self.final_resp {
            if resp.output.is_empty() && !self.done_items.is_empty() { resp.output = self.done_items; }
            ensure_assistant_message(&mut resp.output, &self.text_deltas);
            if resp.error.is_none() { resp.error = self.sse_error; }
            return Ok((resp, em));
        }
        if let Some(err) = self.sse_error {
            return Ok((ResponsesApiResp { status: Some("failed".into()), error: Some(err), ..Default::default() }, em));
        }
        if self.saw_done && (!self.done_items.is_empty() || !self.text_deltas.is_empty()) {
            let mut output = self.done_items;
            ensure_assistant_message(&mut output, &self.text_deltas);
            return Ok((ResponsesApiResp { output, status: Some("completed".into()), ..Default::default() }, em));
        }
        fallback_json_or_err(self.saw_sse_data, em, raw_fallback)
    }
    fn to_response(parsed: ResponsesApiResp, req_model: &str) -> ModelOutcome {
        if let Some(err) = parsed.error.filter(|e| !e.is_null()) { return Err(err); }
        if let Some(st) = parsed.status.as_deref().filter(|s| matches!(*s, "failed" | "cancelled")) {
            return Err(json!({ "status": st, "message": format!("Responses API returned status '{st}' without error details") }));
        }
        let incomplete = parsed.incomplete_details.as_ref().and_then(|d| d.get("reason")).and_then(Value::as_str)
            .map(str::to_string).or_else(|| (parsed.status.as_deref() == Some("incomplete")).then(|| "incomplete".into()));
        Ok(usage_to_model_response(parse_output_items(parsed.output), parsed.usage, parsed.model, req_model, incomplete))
    }
}

#[derive(Default)]
struct SseChatState {
    text_deltas: String, reasoning_deltas: String, tool_calls: BTreeMap<usize, ChatRespToolCall>,
    usage: Option<WireUsage>, model: Option<String>, finish_reason: Option<String>,
    sse_error: Option<Value>, saw_sse_data: bool, saw_choice: bool, saw_done: bool, emitted_delta: bool,
}
impl SseAccumulator for SseChatState {
    type Output = ChatCompletionsResp;
    fn saw_sse_data(&self) -> bool { self.saw_sse_data }
    fn emitted_deltas(&self) -> bool { self.emitted_delta }
    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>) -> bool {
        let data = match parse_sse_data_line(raw_line, &mut self.saw_sse_data) {
            SseLine::Ignore => return false,
            SseLine::Done => { self.saw_done = true; return true; }
            SseLine::Data(d) => d,
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else { return false; };
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) { self.sse_error = Some(err.clone()); return true; }
        let mut progress = false;
        if let Some(m) = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) { self.model = Some(m.into()); }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) && let Ok(u) = serde_json::from_value(u.clone()) { self.usage = Some(u); progress = true; }
        let Some(choices) = v.get("choices").and_then(Value::as_array) else { return progress; };
        if !choices.is_empty() { self.saw_choice = true; }
        for choice in choices {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                self.finish_reason = Some(fr.into());
                progress = true;
            }
            let Some(delta) = choice.get("delta")
                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                .or_else(|| choice.get("message").filter(|v| v.is_object()))
            else { continue; };
            if let Some(rc) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(Value::as_str) && !rc.is_empty() {
                self.reasoning_deltas.push_str(rc);
                progress = true;
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) && !c.is_empty() {
                self.text_deltas.push_str(c);
                if let Some(cb) = on_delta { cb(c); self.emitted_delta = true; }
                progress = true;
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let id_opt = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty());
                    let name_opt = tc.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).filter(|s| !s.is_empty());
                    let idx = if let Some(i) = tc.get("index").and_then(Value::as_u64) {
                        i as usize
                    } else if let Some(id) = id_opt {
                        self.tool_calls.iter().find_map(|(&k, v)| (v.id == id).then_some(k))
                            .unwrap_or_else(|| self.tool_calls.keys().next_back().map_or(0, |k| k.saturating_add(1)))
                    } else if name_opt.is_none() && let Some(&last_k) = self.tool_calls.keys().next_back() {
                        last_k
                    } else {
                        self.tool_calls.keys().next_back().map_or(0, |k| k.saturating_add(1))
                    };
                    if !self.tool_calls.contains_key(&idx) && self.tool_calls.len() >= MAX_SSE_TOOL_CALLS {
                        continue;
                    }
                    let slot = self.tool_calls.entry(idx).or_default();
                    let same_id = id_opt.is_some_and(|id| !slot.id.is_empty() && slot.id == id);
                    if let Some(id) = id_opt { slot.id = id.into(); progress = true; }
                    if let Some(f) = tc.get("function") {
                        if let Some(n) = name_opt {
                            if !(same_id && slot.function.name == n) {
                                slot.function.name.push_str(n);
                            }
                            progress = true;
                        }
                        if let Some(a_val) = f.get("arguments") {
                            match a_val {
                                Value::String(a) if !a.is_empty() => { slot.function.arguments.push_str(a); progress = true; }
                                Value::Object(_) | Value::Array(_) => { slot.function.arguments = a_val.to_string(); progress = true; }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        progress
    }
    fn finish(self, raw_fallback: &str) -> std::result::Result<(ChatCompletionsResp, bool), (String, bool, bool)> {
        let em = self.emitted_delta;
        if let Some(err) = self.sse_error {
            return Ok((ChatCompletionsResp { usage: self.usage, model: self.model, error: Some(err), ..Default::default() }, em));
        }
        if self.finish_reason.as_deref() == Some("error") {
            return Err(("SSE stream ended with finish_reason=error".into(), !em, em));
        }
        if self.saw_sse_data && (self.saw_done || self.finish_reason.is_some()) {
            let has_output = !self.text_deltas.is_empty()
                || !self.reasoning_deltas.is_empty()
                || self.tool_calls.values().any(|tc| !tc.function.name.is_empty());
            if !self.saw_choice || !has_output {
                return Err(("SSE stream ended with empty choices/zero output".into(), !em, em));
            }
            let msg = ChatMessageResp {
                content: (!self.text_deltas.is_empty()).then_some(self.text_deltas),
                reasoning_content: (!self.reasoning_deltas.is_empty()).then_some(self.reasoning_deltas),
                reasoning: None, tool_calls: self.tool_calls.into_values().collect(),
            };
            let choice = ChatChoice { message: Some(msg), delta: None, finish_reason: self.finish_reason.or_else(|| Some("stop".into())) };
            return Ok((ChatCompletionsResp { choices: vec![choice], usage: self.usage, model: self.model, error: None }, em));
        }
        fallback_json_or_err(self.saw_sse_data, em, raw_fallback)
    }
    fn to_response(parsed: ChatCompletionsResp, req_model: &str) -> ModelOutcome {
        if let Some(err) = parsed.error.filter(|e| !e.is_null()) { return Err(err); }
        let Some(c) = parsed.choices.into_iter().next() else {
            return Err(json!({ "type": "server_error", "message": "chat completion response had empty choices" }));
        };
        let finish_reason = c.finish_reason.filter(|s| !s.is_empty());
        if finish_reason.as_deref() == Some("error") {
            return Err(json!({ "type": "server_error", "message": "chat completion ended with finish_reason=error" }));
        }
        let msg = c.message.or(c.delta).unwrap_or_default();
        let reasoning_text = msg.reasoning_content.filter(|s| !s.is_empty()).or_else(|| msg.reasoning.filter(|s| !s.is_empty()));
        let content = msg.content.unwrap_or_default();
        let tool_calls = msg.tool_calls;
        let mut output = Vec::with_capacity(tool_calls.len() + 2);
        if let Some(rt) = reasoning_text {
            output.push(ResponseItem::Reasoning {
                id: None, summary: Vec::new(), content: Some(vec![json!({ "type": "reasoning_text", "text": rt })]), encrypted_content: None,
            });
        }
        if !content.is_empty() || tool_calls.is_empty() { output.push(ResponseItem::assistant(content)); }
        for (idx, tc) in tool_calls.into_iter().enumerate() {
            if !tc.function.name.is_empty() {
                output.push(ResponseItem::FunctionCall {
                    call_id: if tc.id.is_empty() { format!("call_{idx}") } else { tc.id },
                    name: tc.function.name,
                    arguments: if tc.function.arguments.is_empty() { "{}".into() } else { tc.function.arguments },
                });
            }
        }
        let incomplete = matches!(finish_reason.as_deref(), Some("length" | "max_tokens")).then(|| "max_output_tokens".into());
        Ok(usage_to_model_response(output, parsed.usage, parsed.model, req_model, incomplete))
    }
}

async fn read_streaming_payload<S: SseAccumulator>(
    resp: reqwest::Response, req_model: &str, on_delta: Option<&TextDeltaCallback>,
) -> Result<StreamParse> {
    read_streaming_payload_with_timeout::<S>(resp, req_model, on_delta, STREAM_IDLE_DATA_TIMEOUT).await
}

async fn read_streaming_payload_with_timeout<S: SseAccumulator>(
    mut resp: reqwest::Response, req_model: &str, on_delta: Option<&TextDeltaCallback>, idle_timeout: Duration,
) -> Result<StreamParse> {
    let is_sse = resp.headers().get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok()).is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
    let mut total_bytes = 0usize;
    let mut idle_deadline = tokio::time::Instant::now() + idle_timeout;
    let parsed = if !is_sse {
        let mut buf = Vec::new();
        loop {
            match tokio::time::timeout_at(idle_deadline, resp.chunk()).await {
                Err(_) => return Ok(StreamParse::Err {
                    msg: format!("response body idle for {}s", idle_timeout.as_secs()),
                    preview: String::from_utf8_lossy(&buf[..buf.len().min(240)]).into_owned(),
                    retryable: true, emitted_deltas: false,
                }),
                Ok(Err(e)) => return Ok(StreamParse::Err {
                    msg: format!("response body read error: {e}"),
                    preview: String::from_utf8_lossy(&buf[..buf.len().min(240)]).into_owned(),
                    retryable: true, emitted_deltas: false,
                }),
                Ok(Ok(None)) => break,
                Ok(Ok(Some(chunk))) => {
                    if !chunk.is_empty() { idle_deadline = tokio::time::Instant::now() + idle_timeout; }
                    total_bytes = total_bytes.saturating_add(chunk.len());
                    if total_bytes > MAX_RESPONSE_BODY_BYTES { return Err(anyhow!("response body exceeded {} MiB limit", MAX_RESPONSE_BODY_BYTES / (1024 * 1024))); }
                    buf.extend_from_slice(&chunk);
                }
            }
        }
        let raw = String::from_utf8_lossy(&buf).into_owned();
        if raw.trim().starts_with('{') {
            serde_json::from_str::<S::Output>(raw.trim()).map(|r| (r, false)).map_err(|e| (e.to_string(), e.is_eof(), false, raw))
        } else {
            let mut acc = S::default();
            for line in raw.lines() { acc.ingest_line(line, on_delta); }
            acc.finish(&raw).map_err(|(m, retry, em)| (m, retry, em, raw))
        }
    } else {
        let (mut acc, mut line_buf, mut preview, mut non_sse_buf) = (S::default(), Vec::with_capacity(4096), String::new(), Vec::new());
        loop {
            let chunk = match tokio::time::timeout_at(idle_deadline, resp.chunk()).await {
                Err(_) => {
                    let em = acc.emitted_deltas();
                    return Ok(StreamParse::Err {
                        msg: format!("SSE stream produced no data events for {}s", idle_timeout.as_secs()),
                        preview, retryable: !em, emitted_deltas: em,
                    });
                }
                Ok(Err(e)) => {
                    let em = acc.emitted_deltas();
                    return Ok(StreamParse::Err {
                        msg: format!("SSE stream read error: {e}"),
                        preview, retryable: !em, emitted_deltas: em,
                    });
                }
                Ok(Ok(None)) => break,
                Ok(Ok(Some(c))) => c,
            };
            total_bytes = total_bytes.saturating_add(chunk.len());
            if total_bytes > MAX_RESPONSE_BODY_BYTES { return Err(anyhow!("SSE stream exceeded {} MiB limit", MAX_RESPONSE_BODY_BYTES / (1024 * 1024))); }
            if preview.len() < 240 {
                let take = chunk.len().min(240 - preview.len());
                preview.push_str(&String::from_utf8_lossy(&chunk[..take]));
            }
            if !acc.saw_sse_data() {
                non_sse_buf.extend_from_slice(&chunk);
            }
            for &b in &chunk {
                if b == b'\n' {
                    if acc.ingest_line(&String::from_utf8_lossy(&line_buf), on_delta) {
                        idle_deadline = tokio::time::Instant::now() + idle_timeout;
                    }
                    line_buf.clear();
                } else {
                    line_buf.push(b);
                }
            }
            if acc.saw_sse_data() && !non_sse_buf.is_empty() {
                non_sse_buf.clear();
                non_sse_buf.shrink_to_fit();
            }
        }
        if !line_buf.is_empty() { acc.ingest_line(&String::from_utf8_lossy(&line_buf), on_delta); }
        let raw_fallback = if !acc.saw_sse_data() {
            String::from_utf8_lossy(&non_sse_buf).into_owned()
        } else {
            String::new()
        };
        acc.finish(&raw_fallback).map_err(|(m, retry, em)| (m, retry, em, preview))
    };
    Ok(match parsed {
        Ok((out, em)) => StreamParse::Ok(S::to_response(out, req_model), em),
        Err((msg, retryable, emitted_deltas, preview)) => StreamParse::Err { msg, preview, retryable, emitted_deltas },
    })
}

fn json_error_rejects_param(body: &str, param: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(body) else { return false };
    if v.pointer("/error/param").and_then(Value::as_str).is_some_and(|p| p.eq_ignore_ascii_case(param)) { return true; }
    let Some(msg) = v.pointer("/error/message").and_then(Value::as_str).or_else(|| v.get("message").and_then(Value::as_str)) else { return false };
    let lo = msg.to_ascii_lowercase();
    if param == "cache_control" { return lo.contains("cache_control"); }
    let bytes = lo.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    lo.match_indices(param).any(|(s, _)| {
        let e = s + param.len();
        (s == 0 || !is_ident(bytes[s - 1])) && (e == bytes.len() || !is_ident(bytes[e]))
    })
}

fn json_error_rejects_tool_choice_required(body: &str) -> bool {
    if json_error_rejects_param(body, "tool_choice") { return true; }
    let Ok(v) = serde_json::from_str::<Value>(body) else { return false };
    if v.get("detail").and_then(Value::as_array).is_some_and(|arr| {
        arr.iter().any(|item| item.get("loc").and_then(Value::as_array).is_some_and(|loc| {
            loc.iter().any(|seg| seg.as_str().is_some_and(|s| s.eq_ignore_ascii_case("tool_choice")))
        }))
    }) { return true; }
    let Some(msg) = v.pointer("/error/message").and_then(Value::as_str).or_else(|| v.get("message").and_then(Value::as_str)) else { return false };
    let lo = msg.to_ascii_lowercase();
    lo.contains("tool choice")
        && (lo.contains("required") || lo.contains("thinking") || lo.contains("reasoning") || lo.contains("not supported") || lo.contains("unsupported") || lo.contains("auto"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbeddedErrorRetry {
    NonRetryable,
    Transient(Option<u16>),
    RateLimit,
}

fn classify_embedded_error(err_val: &Value) -> EmbeddedErrorRetry {
    let obj = err_val.get("error").filter(|v| v.is_object()).unwrap_or(err_val);
    let check_num = |c: u64| match c {
        429 => Some(EmbeddedErrorRetry::RateLimit),
        408 | 500..=599 => Some(EmbeddedErrorRetry::Transient(u16::try_from(c).ok())),
        _ => None,
    };
    let check_str = |s: &str| {
        let t = s.trim();
        if let Ok(c) = t.parse::<u64>() { return check_num(c); }
        match t.to_ascii_lowercase().as_str() {
            "rate_limit_exceeded" => Some(EmbeddedErrorRetry::RateLimit),
            "server_error" | "overloaded" | "timeout" => Some(EmbeddedErrorRetry::Transient(None)),
            _ => None,
        }
    };
    for field in ["code", "status", "type"] {
        match obj.get(field) {
            Some(Value::Number(n)) => if let Some(r) = n.as_u64().and_then(check_num) { return r; }
            Some(Value::String(s)) => if let Some(r) = check_str(s) { return r; }
            _ => {}
        }
    }
    EmbeddedErrorRetry::NonRetryable
}

/// Fail-closed check for HTTP 200 embedded provider errors: returns `true` only for explicit retryable codes/types.
pub fn is_retryable_embedded_error(err_val: &Value) -> bool {
    classify_embedded_error(err_val) != EmbeddedErrorRetry::NonRetryable
}

fn routed_via_header(resp: &reqwest::Response) -> Option<String> {
    resp.headers().get("x-routed-via").and_then(|v| v.to_str().ok()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}
fn strip_any<'a>(s: &'a str, suffixes: &[&str]) -> Option<&'a str> { suffixes.iter().find_map(|suf| s.strip_suffix(suf)) }

// --- ProviderClient ---

pub struct ProviderClient {
    http: Client,
    credential: ProviderCredential,
    endpoint: String,
    provider_label: Option<&'static str>,
    decisions_override: Option<String>,
    caps_cache: OnceCell<HashMap<String, ModelCaps>>,
    cache_ctrl_unsupported: Mutex<HashSet<String>>,
    stream_unsupported: Mutex<HashSet<String>>,
    stream_options_unsupported: Mutex<HashSet<String>>,
    tool_choice_required_unsupported: Mutex<HashSet<String>>,
    decision_cooldown: Mutex<Option<(u8, Instant)>>,
    decision_inflight: OnceCell<tokio::sync::Semaphore>,
}
impl ProviderClient {
    pub fn new(api_key: impl Into<String>) -> Self { Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL) }
    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self::with_credential(ProviderCredential::api_key(api_key), endpoint)
    }
    pub fn with_credential(credential: ProviderCredential, endpoint: impl Into<String>) -> Self {
        Self {
            http: crate::fs_util::shared_http().clone(), credential, endpoint: endpoint.into(),
            provider_label: None, decisions_override: None, caps_cache: OnceCell::new(),
            cache_ctrl_unsupported: Mutex::default(), stream_unsupported: Mutex::default(),
            stream_options_unsupported: Mutex::default(), tool_choice_required_unsupported: Mutex::default(),
            decision_cooldown: Mutex::default(), decision_inflight: OnceCell::new(),
        }
    }
    pub fn with_provider_label(mut self, label: &'static str) -> Self { self.provider_label = Some(label); self }
    pub fn with_decisions_endpoint(mut self, url: impl Into<String>) -> Self { self.decisions_override = Some(url.into()); self }
    fn is_opencode(&self) -> bool { self.provider_label == Some("OpenCode") || is_opencode_url(&self.endpoint) }
    fn is_opencode_oauth(&self) -> bool { self.is_opencode() && self.credential.is_oauth() }
    fn is_freellmapi(&self) -> bool { self.provider_label == Some("FreeLLMApi") }
    fn provider_name(&self) -> &'static str { self.provider_label.unwrap_or_else(|| if self.is_opencode() { "OpenCode" } else { "OpenRouter" }) }
    fn credential_is_empty(&self) -> bool { matches!(&self.credential, ProviderCredential::ApiKey(k) if k.trim().is_empty()) }
    fn empty_key_error(&self) -> anyhow::Error {
        let prov = if self.is_freellmapi() { "freellmapi" } else if self.is_opencode() { "opencode" } else { "openrouter" };
        anyhow!("{} is empty", UserSettings::provider_env_var(prov))
    }
    fn inference_endpoint(&self) -> String {
        if !self.is_freellmapi() || self.endpoint.ends_with("/chat/completions") { return self.endpoint.clone(); }
        self.endpoint.strip_suffix("/responses")
            .map_or_else(|| format!("{}/v1/chat/completions", self.endpoint.trim_end_matches('/')), |p| format!("{p}/chat/completions"))
    }
    pub fn models_endpoint(&self) -> String {
        let ep = self.endpoint.trim_end_matches('/');
        if self.is_opencode() {
            return strip_any(ep, &["/openai/v1/responses", "/openai/v1/chat/completions"])
                .map_or_else(|| DEFAULT_OPENCODE_MODELS_URL.into(), |p| format!("{p}/v1/models"));
        }
        strip_any(ep, &["/responses", "/chat/completions"])
            .map_or_else(|| DEFAULT_OPENROUTER_MODELS_URL.into(), |p| format!("{p}/models"))
    }
    pub fn decisions_endpoint(&self) -> String {
        if let Some(ov) = &self.decisions_override { return ov.clone(); }
        let ep = self.endpoint.trim_end_matches('/');
        if self.is_freellmapi() {
            let base = strip_any(ep, &["/v1/responses", "/v1/chat/completions", "/v1"]).unwrap_or(ep);
            return format!("{base}/v1/decisions");
        }
        if self.is_opencode() {
            if let Some(base) = strip_any(ep, &["/openai/v1/responses", "/openai/v1/chat/completions"]) {
                return format!("{base}/systemone/v1/systemone");
            }
            if let Some(base) = strip_any(ep, &["/v1/responses", "/v1/chat/completions"]) {
                return format!("{base}/v1/decisions");
            }
            return DEFAULT_OPENCODE_DECISIONS_URL.into();
        }
        strip_any(ep, &["/v1/responses", "/v1/chat/completions"])
            .map_or_else(|| DEFAULT_OPENROUTER_DECISIONS_URL.into(), |p| format!("{p}/v1/decisions"))
    }
    fn post_req(&self, url: &str, session_id: Option<&str>, bearer: &str) -> reqwest::RequestBuilder {
        let ck = session_id.map(compact_cache_key);
        let hsid = session_id.map(|s| {
            if s.len() <= 256 && is_safe_header_token(s) { s } else { ck.as_deref().unwrap_or(s) }
        });
        let mut r = self.http.post(url)
            .header("Authorization", format!("Bearer {bearer}"))
            .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi")
            .header("X-Title", "Mochi")
            .header("Content-Type", "application/json");
        if let Some(sid) = hsid {
            r = r.header("x-session-id", sid);
            if self.is_opencode() { r = r.header("x-session-affinity", sid); }
        }
        r
    }
    fn check_decision_cooldown(&self) -> Result<()> {
        let now = Instant::now();
        let mut g = self.decision_cooldown.lock();
        if let Some((fails, until)) = *g
            && fails >= DECISION_COOLDOWN_FAILURES
        {
            if now < until {
                let rem = until.saturating_duration_since(now).as_secs().max(1);
                return Err(anyhow!(
                    "{} Decisions temporarily in cooldown after repeated failures ({rem}s remaining)",
                    self.provider_name()
                ));
            }
            *g = Some((DECISION_COOLDOWN_FAILURES.saturating_sub(1), now));
        }
        Ok(())
    }
    fn record_decision_outage_failure(&self) {
        let now = Instant::now();
        let mut g = self.decision_cooldown.lock();
        let fails = g.map_or(0, |(c, _)| c).saturating_add(1);
        let until = if fails >= DECISION_COOLDOWN_FAILURES { now + DECISION_COOLDOWN_DURATION } else { now };
        *g = Some((fails, until));
    }
    fn reset_decision_cooldown(&self) {
        *self.decision_cooldown.lock() = None;
    }
    async fn load_catalog(&self) -> &HashMap<String, ModelCaps> {
        self.caps_cache.get_or_init(|| async {
            if self.is_freellmapi() { return HashMap::new(); }
            crate::models_cache::load_or_fetch_catalog(&self.http, &self.models_endpoint()).await
        }).await
    }
    /// Enables prompt `cache_control: {"type": "ephemeral"}` across OpenRouter cache-capable
    /// models and OpenCode OAuth subscriptions, relying on HTTP 400 auto-downgrade if rejected.
    pub fn should_send_cache_control(&self, model: &str, caps: Option<ModelCaps>) -> bool {
        if self.is_freellmapi() || (self.is_opencode() && !self.credential.is_oauth())
            || self.cache_ctrl_unsupported.lock().contains(model)
        {
            return false;
        }
        self.is_opencode_oauth()
            || caps.is_none_or(|c| c.supports_cache_write || c.supports_cache_read || model.ends_with(":free"))
    }
    async fn decision_semaphore(&self) -> &tokio::sync::Semaphore {
        let cap = if self.is_freellmapi() { 2 } else { 4 };
        self.decision_inflight.get_or_init(|| async move { tokio::sync::Semaphore::new(cap) }).await
    }
    async fn send_decision_post(&self, ep: &str, session_id: Option<&str>, bearer: &str, payload: &Value, label: &str) -> Result<reqwest::Response> {
        send_with_retries(
            || self.post_req(ep, session_id, bearer).json(payload).timeout(DECISION_REQ_TIMEOUT),
            label,
            DECISION_RETRY_BACKOFFS_SECS,
        ).await.inspect_err(|e| {
            if !e.is::<NonRetryableHttpError>() { self.record_decision_outage_failure(); }
        })
    }
    async fn decide_batch_chunk(
        &self, model: &str, state: &Value, questions: &[DecisionChoice<'_>], session_id: Option<&str>, ep: &str, bearer: &str,
    ) -> Result<Option<DecisionBatch>> {
        // Bound in-flight Decisions requests across all concurrent callers/batches (prevents burst 503s
        // on upstream Decision endpoints) and re-check cooldown once permitted so queued callers fail fast.
        let _permit = self.decision_semaphore().await.acquire().await.map_err(|_| anyhow!("decision concurrency semaphore closed"))?;
        self.check_decision_cooldown()?;
        let qmap: serde_json::Map<String, Value> = questions.iter().map(|q| (q.id.to_string(), choice_question_json(q))).collect();
        let payload = json!({ "model": model, "state": state, "questions": qmap });
        let label = format!("{} Decisions ({model})", self.provider_name());
        let mut resp = self.send_decision_post(ep, session_id, bearer, &payload, &label).await?;
        if matches!(resp.status().as_u16(), 401 | 403) && self.credential.is_oauth() {
            let refreshed = self.credential.force_refresh_if_unchanged(bearer).await?;
            resp = self.send_decision_post(ep, session_id, &refreshed, &payload, &label).await?;
        }
        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_bounded_error_text(resp).await;
            if self.is_freellmapi() && matches!(status.as_u16(), 404 | 422) {
                return Ok(None);
            }
            if status.is_server_error() { self.record_decision_outage_failure(); }
            return Err(anyhow!("{} Decisions HTTP {status} for {model}: {body}", self.provider_name()));
        }
        let routed_hdr = routed_via_header(&resp);
        let val: Value = read_bounded_json(resp, MAX_API_JSON_BYTES, &format!("{} Decisions", self.provider_name()))
            .await
            .inspect_err(|_| self.record_decision_outage_failure())?;
        let routed_model = routed_hdr.or_else(|| val.get("model").and_then(Value::as_str).map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")).map(str::to_string));
        let mut out = HashMap::with_capacity(questions.len());
        for q in questions {
            let (id, pl) = (q.id, q.pass_label);
            let p = [
                format!("/answers/{id}/probabilities/{pl}"), format!("/results/{id}/probabilities/{pl}"),
                format!("/answers/{id}/noul"), format!("/answers/{id}/probabilities/true"),
            ].iter().find_map(|ptr| val.pointer(ptr).and_then(Value::as_f64));
            if let Some(v) = p { out.insert(id.to_string(), v as f32); }
        }
        let missing: Vec<&str> = questions.iter().map(|q| q.id).filter(|id| !out.contains_key(*id)).collect();
        if !missing.is_empty() || out.len() != questions.len() {
            return Err(anyhow!("missing decision choice answers for [{}] in {val}", missing.join(", ")));
        }
        self.reset_decision_cooldown();
        Ok(Some(DecisionBatch { scores: out, routed_model }))
    }
}

/// Preserves both head (~60%) and tail (~40%) of an oversized string cleanly on UTF-8 char boundaries.
pub fn compact_middle_str(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars || max_chars < 40 { return s.to_string(); }
    let keep = max_chars.saturating_sub(28);
    let head_n = (keep * 3) / 5;
    let tail_n = keep.saturating_sub(head_n);
    let head: String = s.chars().take(head_n).collect();
    let tail: String = s.chars().skip(total.saturating_sub(tail_n)).collect();
    format!("{head}\n...[omitted {} chars]...\n{tail}", total.saturating_sub(head_n + tail_n))
}
fn json_str_bytes(s: &str) -> usize { serde_json::to_string(s).map_or(s.len() + 2, |j| j.len()) }
fn compact_middle_to_json_bytes(s: &str, max_json_bytes: usize) -> String {
    if json_str_bytes(s) <= max_json_bytes { return s.to_string(); }
    let chars: Vec<char> = s.chars().collect();
    if max_json_bytes <= 44 {
        let mut out = String::new();
        for ch in chars {
            out.push(ch);
            if json_str_bytes(&out) > max_json_bytes { out.pop(); break; }
        }
        return out;
    }
    let (mut lo, mut hi) = (40usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand = compact_middle_str(s, mid);
        if json_str_bytes(&cand) <= max_json_bytes { lo = mid; } else { hi = mid - 1; }
    }
    let cand = compact_middle_str(s, lo);
    if json_str_bytes(&cand) <= max_json_bytes { return cand; }
    let mut out = String::new();
    for ch in chars {
        out.push(ch);
        if json_str_bytes(&out) > max_json_bytes { out.pop(); break; }
    }
    out
}
fn is_protected_key(k: &str) -> bool {
    matches!(k, "user_messages" | "prohibitions" | "probe_constraints" | "reason")
}
fn find_longest_string_mut<'a>(
    v: &'a mut Value, respect_protected: bool, in_protected: bool, min_json_bytes: usize, best: &mut Option<(usize, &'a mut String)>,
) {
    match v {
        Value::String(s) => {
            let jb = json_str_bytes(s);
            if (!respect_protected || !in_protected) && jb > min_json_bytes && best.as_ref().is_none_or(|(n, _)| jb > *n) {
                *best = Some((jb, s));
            }
        }
        Value::Array(arr) => for item in arr { find_longest_string_mut(item, respect_protected, in_protected, min_json_bytes, best); },
        Value::Object(map) => for (k, val) in map.iter_mut() {
            find_longest_string_mut(val, respect_protected, in_protected || is_protected_key(k), min_json_bytes, best);
        },
        _ => {}
    }
}
fn trim_largest_array(v: &mut Value, respect_protected: bool, in_protected: bool) -> bool {
    fn find<'a>(v: &'a mut Value, respect_protected: bool, in_protected: bool, best: &mut Option<(usize, &'a mut Vec<Value>)>) {
        match v {
            Value::Array(arr) => {
                if (!respect_protected || !in_protected) && arr.len() > 3 {
                    let sz = serde_json::to_vec(arr).map_or(0, |b| b.len());
                    if best.as_ref().is_none_or(|(n, _)| sz > *n) { *best = Some((sz, arr)); }
                } else {
                    for it in arr { find(it, respect_protected, in_protected, best); }
                }
            }
            Value::Object(map) => for (k, val) in map.iter_mut() { find(val, respect_protected, in_protected || is_protected_key(k), best); },
            _ => {}
        }
    }
    let mut best = None;
    find(v, respect_protected, in_protected, &mut best);
    let Some((_, arr)) = best else { return false };
    let n = arr.len();
    let keep = (n / 2).max(2);
    let head = keep.div_ceil(2);
    let tail = keep - head;
    let omitted = n - head - tail;
    let tail_items: Vec<Value> = arr.drain(n - tail..).collect();
    arr.truncate(head);
    arr.push(Value::String(format!("...[{omitted} items omitted]...")));
    arr.extend(tail_items);
    true
}
fn trim_largest_object(v: &mut Value, respect_protected: bool, in_protected: bool) -> bool {
    fn find<'a>(
        v: &'a mut Value, depth: usize, respect_protected: bool, in_protected: bool,
        best: &mut Option<(usize, &'a mut serde_json::Map<String, Value>)>,
    ) {
        match v {
            Value::Object(map) => {
                if depth > 0 && (!respect_protected || !in_protected) && map.len() > 8 {
                    let sz = serde_json::to_vec(map).map_or(0, |b| b.len());
                    if best.as_ref().is_none_or(|(n, _)| sz > *n) { *best = Some((sz, map)); }
                } else {
                    for (k, val) in map.iter_mut() {
                        find(val, depth + 1, respect_protected, in_protected || is_protected_key(k), best);
                    }
                }
            }
            Value::Array(arr) => {
                for it in arr { find(it, depth + 1, respect_protected, in_protected, best); }
            }
            _ => {}
        }
    }
    let mut best = None;
    find(v, 0, respect_protected, in_protected, &mut best);
    let Some((_, map)) = best else { return false };
    let keys: Vec<String> = map.keys().cloned().collect();
    let n = keys.len();
    let keep = (n / 2).max(4);
    let head = keep.div_ceil(2);
    let tail = keep - head;
    let omitted = n.saturating_sub(head + tail);
    if omitted == 0 { return false; }
    for k in &keys[head..n - tail] { map.remove(k); }
    map.insert("_omitted_keys".into(), Value::String(format!("...[{omitted} keys omitted]...")));
    true
}
fn json_serialized_len(v: &Value) -> usize { serde_json::to_vec(v).map_or(0, |b| b.len()) }
fn is_proposed_key(k: &str) -> bool { k.starts_with("proposed_") }
fn shrink_strings_to_budget(v: &mut Value, max_bytes: usize, respect_protected: bool, floors: &[usize]) {
    for &floor in floors {
        for _ in 0..4096 {
            let len = json_serialized_len(v);
            if len <= max_bytes { return; }
            let mut best = None;
            find_longest_string_mut(v, respect_protected, false, floor, &mut best);
            let Some((jb, target)) = best else { break };
            let cut = (len - max_bytes).min((jb / 3).max(64));
            let next_b = jb.saturating_sub(cut).max(floor);
            let compacted = compact_middle_to_json_bytes(target, next_b);
            if json_str_bytes(&compacted) >= jb { break; }
            *target = compacted;
        }
    }
}
fn shrink_value_to_bytes(val: &mut Value, max_bytes: usize) {
    if json_serialized_len(val) <= max_bytes { return; }
    if let Value::String(s) = val {
        *s = compact_middle_to_json_bytes(s, max_bytes);
        return;
    }
    shrink_strings_to_budget(val, max_bytes, false, &[120, 44, 16]);
    for _ in 0..128 {
        if json_serialized_len(val) <= max_bytes { return; }
        if !trim_largest_array(val, false, false) { break; }
    }
    if json_serialized_len(val) > max_bytes && let Value::Array(arr) = val {
        while arr.len() > 1 && serde_json::to_vec(arr).map_or(0, |b| b.len()) > max_bytes {
            arr.pop();
        }
        if let Some(Value::String(s)) = arr.first_mut() && json_str_bytes(s) + 2 > max_bytes {
            *s = compact_middle_to_json_bytes(s, max_bytes.saturating_sub(2));
        }
    }
}
fn cap_oversized_user_messages(out: &mut Value, max_bytes: usize) {
    let um_cap = (max_bytes / 2).max(64);
    if let Some(map) = out.as_object_mut()
        && let Some(um) = map.get_mut("user_messages")
        && json_serialized_len(um) > um_cap
    {
        shrink_value_to_bytes(um, um_cap);
    }
}
fn drop_largest_key(v: &mut Value, respect_protected: bool) -> bool {
    let Some(map) = v.as_object_mut() else { return false };
    if map.len() <= 1 { return false; }
    if map.contains_key("context") { map.remove("context"); return true; }
    let victim = map.iter()
        .filter(|(k, _)| !is_proposed_key(k) && (!respect_protected || !is_protected_key(k)))
        .max_by_key(|(_, val)| json_serialized_len(val))
        .map(|(k, _)| k.clone());
    if let Some(k) = victim { map.remove(&k); true } else { false }
}
/// Deterministically compacts `state` until its serialized JSON fits `max_bytes`, protecting
/// `proposed_*` keys from ever being dropped and keeping `user_messages`/`prohibitions`/`probe_constraints`/`reason`
/// intact unless oversized relative to the budget.
pub fn compact_json_state_to_bytes(state: &Value, max_bytes: usize) -> Value {
    if json_serialized_len(state) <= max_bytes { return state.clone(); }
    let mut out = state.clone();
    // If `user_messages` alone consumes >50% of budget and even dropping `context` would not fit,
    // cap `user_messages` first so proposed action payloads are never pulverized to 64B stubs.
    let needs_early_um_cap = out.as_object().is_some_and(|map| {
        map.get("user_messages").is_some_and(|um| json_serialized_len(um) > (max_bytes / 2).max(64))
            && json_serialized_len(&out).saturating_sub(map.get("context").map_or(0, json_serialized_len)) > max_bytes
    });
    if needs_early_um_cap {
        cap_oversized_user_messages(&mut out, max_bytes);
        if json_serialized_len(&out) <= max_bytes { return out; }
    }
    // Phase 1: shrink non-protected string leaves (120B floor, then 64B floor) — zero wasted passes.
    shrink_strings_to_budget(&mut out, max_bytes, true, &[120, 64]);
    if json_serialized_len(&out) <= max_bytes { return out; }
    // Phase 2: trim large non-protected arrays (head+tail), drop `context`, cap oversized `user_messages`,
    // then drop largest non-protected non-`proposed_*` top-level keys.
    for _ in 0..128 {
        if json_serialized_len(&out) <= max_bytes { return out; }
        if !trim_largest_array(&mut out, true, false) { break; }
    }
    if json_serialized_len(&out) > max_bytes && let Some(map) = out.as_object_mut() {
        map.remove("context");
    }
    if json_serialized_len(&out) > max_bytes {
        cap_oversized_user_messages(&mut out, max_bytes);
    }
    for _ in 0..32 {
        if json_serialized_len(&out) <= max_bytes { return out; }
        if !drop_largest_key(&mut out, true) { break; }
    }
    // Phase 3 (last resort): shrink protected strings, trim protected arrays & nested objects,
    // and drop non-`proposed_*` keys until `<= max_bytes`.
    shrink_strings_to_budget(&mut out, max_bytes, false, &[120, 44, 16]);
    for _ in 0..128 {
        if json_serialized_len(&out) <= max_bytes { return out; }
        if !trim_largest_array(&mut out, false, false) && !trim_largest_object(&mut out, false, false) { break; }
    }
    for _ in 0..32 {
        if json_serialized_len(&out) <= max_bytes { return out; }
        if !drop_largest_key(&mut out, false) { break; }
    }
    if json_serialized_len(&out) > max_bytes && let Some(map) = out.as_object_mut() {
        let proposed_keys: Vec<String> = map.keys().filter(|k| is_proposed_key(k)).cloned().collect();
        for k in proposed_keys {
            let total = serde_json::to_vec(&*map).map_or(0, |b| b.len());
            if total <= max_bytes { break; }
            let val_len = map.get(&k).map_or(0, json_serialized_len);
            let other_len = total.saturating_sub(val_len);
            let target = max_bytes.saturating_sub(other_len).max(16);
            if let Some(slot) = map.get_mut(&k) {
                let raw = serde_json::to_string(slot).unwrap_or_default();
                *slot = Value::String(compact_middle_to_json_bytes(&raw, target));
            }
        }
    }
    if json_serialized_len(&out) > max_bytes && max_bytes >= 24 {
        let raw = serde_json::to_string(&out).unwrap_or_default();
        return json!({ "s": compact_middle_to_json_bytes(&raw, max_bytes - 10) });
    }
    out
}
fn choice_question_json(q: &DecisionChoice<'_>) -> Value {
    let mut crit = serde_json::Map::new();
    crit.insert(q.pass_label.into(), Value::String(q.pass_criteria.into()));
    crit.insert(q.fail_label.into(), Value::String(q.fail_criteria.into()));
    json!({ "type": "choice", "instructions": q.instructions, "criteria": Value::Object(crit) })
}
fn question_json_bytes(q: &DecisionChoice<'_>) -> usize {
    serde_json::to_vec(&json!({ q.id: choice_question_json(q) })).map_or(512, |b| b.len())
}
fn pack_decision_chunks<'a>(questions: &'a [DecisionChoice<'a>], state_bytes: usize, max_total_bytes: Option<usize>) -> Vec<&'a [DecisionChoice<'a>]> {
    let Some(limit) = max_total_bytes else { return questions.chunks(MAX_DECISION_QUESTIONS_PER_REQ).collect(); };
    let (mut chunks, mut start) = (Vec::new(), 0usize);
    while start < questions.len() {
        let (mut end, mut q_bytes) = (start, 0usize);
        while end < questions.len() && (end - start) < MAX_DECISION_QUESTIONS_PER_REQ {
            let next_b = question_json_bytes(&questions[end]);
            if end > start && state_bytes + 96 + q_bytes + next_b > limit { break; }
            q_bytes += next_b;
            end += 1;
        }
        chunks.push(&questions[start..end]);
        start = end;
    }
    chunks
}

#[async_trait]
impl LlmClient for ProviderClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        validate_model_id(req.model)?;
        if self.credential_is_empty() { return Err(self.empty_key_error()); }
        let caps = self.model_caps(req.model).await;
        let mut send_cc = self.should_send_cache_control(req.model, caps);
        let mut use_stream = !self.stream_unsupported.lock().contains(req.model);
        let mut use_stream_options = !self.stream_options_unsupported.lock().contains(req.model);
        let mut use_required_choice = req.tool_choice == Some(ToolChoice::Required)
            && !self.tool_choice_required_unsupported.lock().contains(req.model);
        let (mut body_retries, mut rl_embedded_retries, mut oauth_refreshed) = (0usize, 0usize, false);
        let (cache_key, use_chat, url) = (req.session_id.map(compact_cache_key), self.is_freellmapi(), self.inference_endpoint());
        let chat_input = use_chat.then(|| prepare_freellmapi_chat_input(&req));
        let label = format!("{} ({})", self.provider_name(), req.model);
        let mut last_err: Option<anyhow::Error> = None;

        for _ in 0..18 {
            let bearer = self.credential.bearer().await?;
            let eff_choice = match req.tool_choice {
                Some(ToolChoice::Required) if !use_required_choice => Some(ToolChoice::Auto),
                other => other,
            };
            let resp = send_with_retries(|| {
                let mut rb = self.post_req(&url, req.session_id, &bearer);
                if self.is_freellmapi() && !req.tools.is_empty() { rb = rb.header("X-FreeLLM-Task-Type", "code"); }
                if let Some(chat_items) = &chat_input {
                    // Include a non-callable dummy tool + `tool_choice: none` on tool-free turns to keep tool-capable routing.
                    let (wire_tools, wire_choice) = if !req.tools.is_empty() {
                        (req.tools, eff_choice.as_ref().map(chat_tool_choice_json))
                    } else {
                        (freellmapi_dummy_tools(), Some(Value::String("none".into())))
                    };
                    rb.json(&ChatCompletionsReq {
                        model: req.model, messages: build_chat_messages(chat_items),
                        tools: Some(wire_tools.iter().map(chat_tool_json).collect()), tool_choice: wire_choice,
                        parallel_tool_calls: (!req.tools.is_empty()).then_some(true),
                        max_tokens: req.max_output_tokens, stream: use_stream,
                        stream_options: (use_stream && use_stream_options).then_some(StreamOptions { include_usage: true }),
                        prompt_cache_key: cache_key.as_deref(),
                    })
                } else {
                    rb.json(&ResponsesApiReq {
                        model: req.model, instructions: req.instructions, input: req.input,
                        tools: (!req.tools.is_empty()).then_some(req.tools),
                        tool_choice: (!req.tools.is_empty()).then_some(eff_choice.as_ref()).flatten(),
                        parallel_tool_calls: (!req.tools.is_empty()).then_some(true),
                        max_output_tokens: req.max_output_tokens, store: false, stream: use_stream,
                        cache_control: send_cc.then_some(CacheControl { r#type: "ephemeral" }),
                        prompt_cache_key: cache_key.as_deref(),
                    })
                }
            }, &label, &RETRY_BACKOFFS_SECS).await?;

            let status = resp.status();
            if !status.is_success() {
                let body = read_bounded_error_text(resp).await;
                if matches!(status.as_u16(), 401 | 403) && self.credential.is_oauth() && !oauth_refreshed {
                    oauth_refreshed = true;
                    self.credential.force_refresh_if_unchanged(&bearer).await?;
                    continue;
                }
                if matches!(status.as_u16(), 400 | 422) && use_required_choice && json_error_rejects_tool_choice_required(&body) {
                    self.tool_choice_required_unsupported.lock().insert(req.model.into());
                    use_required_choice = false;
                    last_err = Some(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
                    continue;
                }
                if status.as_u16() == 400 && use_chat && use_stream && use_stream_options && json_error_rejects_param(&body, "stream_options") {
                    self.stream_options_unsupported.lock().insert(req.model.into());
                    use_stream_options = false;
                    last_err = Some(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
                    continue;
                }
                if status.as_u16() == 400 && use_stream && json_error_rejects_param(&body, "stream") {
                    self.stream_unsupported.lock().insert(req.model.into());
                    use_stream = false;
                    last_err = Some(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
                    continue;
                }
                if status.as_u16() == 400 && send_cc && json_error_rejects_param(&body, "cache_control") {
                    self.cache_ctrl_unsupported.lock().insert(req.model.into());
                    send_cc = false;
                    last_err = Some(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
                    continue;
                }
                return Err(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
            }

            let routed_via = routed_via_header(&resp);
            let parsed = if use_chat {
                read_streaming_payload::<SseChatState>(resp, req.model, req.on_text_delta.as_ref()).await
            } else {
                read_streaming_payload::<SseResponsesState>(resp, req.model, req.on_text_delta.as_ref()).await
            };
            let (model_res, emitted_deltas) = match parsed {
                Ok(StreamParse::Ok(res, em)) => (res, em),
                Ok(StreamParse::Err { msg, preview, retryable, emitted_deltas }) => {
                    let kind = if use_chat { "Chat" } else { "Responses" };
                    let short: String = preview.chars().take(200).collect();
                    let err = anyhow!("parse {} {kind} payload: {msg} (body: {short})", self.provider_name());
                    if retryable && !emitted_deltas && body_retries < 5 {
                        const BODY_BACKOFFS: [u64; 5] = [2, 4, 8, 12, 16];
                        let delay = BODY_BACKOFFS[body_retries.min(BODY_BACKOFFS.len() - 1)];
                        body_retries += 1;
                        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::HttpRetry {
                            label: format!("{} {kind} stream ({})", self.provider_name(), req.model),
                            attempt: body_retries, status: None, delay_ms: delay * 1000,
                            detail: msg.chars().take(160).collect(),
                        });
                        last_err = Some(err);
                        tokio::time::sleep(Duration::from_secs(delay)).await;
                        continue;
                    }
                    return Err(err);
                }
                Err(e) => return Err(anyhow!("read {} response body: {e}", self.provider_name())),
            };
            let mut model_resp = match model_res {
                Ok(r) => r,
                Err(err_val) => {
                    if use_required_choice && !emitted_deltas && json_error_rejects_tool_choice_required(&err_val.to_string()) {
                        self.tool_choice_required_unsupported.lock().insert(req.model.into());
                        use_required_choice = false;
                        last_err = Some(anyhow!("{} 200 error body for {}: {err_val}", self.provider_name(), req.model));
                        continue;
                    }
                    match classify_embedded_error(&err_val) {
                    EmbeddedErrorRetry::RateLimit if !emitted_deltas && rl_embedded_retries < RATE_LIMIT_BACKOFFS_SECS.len() => {
                        let delay = compute_retry_sleep(Duration::from_secs(RATE_LIMIT_BACKOFFS_SECS[rl_embedded_retries]), false);
                        rl_embedded_retries += 1;
                        let detail: String = err_val.to_string().chars().take(160).collect();
                        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::HttpRetry {
                            label: label.clone(), attempt: rl_embedded_retries, status: Some(429),
                            delay_ms: delay.as_millis() as u64, detail,
                        });
                        last_err = Some(anyhow!("{} 200 error body for {}: {err_val}", self.provider_name(), req.model));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    EmbeddedErrorRetry::Transient(status_opt) if !emitted_deltas && body_retries < 3 => {
                        body_retries += 1;
                        let delay = compute_retry_sleep(Duration::from_secs(body_retries as u64 * 2), false);
                        let detail: String = err_val.to_string().chars().take(160).collect();
                        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::HttpRetry {
                            label: label.clone(), attempt: body_retries, status: status_opt,
                            delay_ms: delay.as_millis() as u64, detail,
                        });
                        last_err = Some(anyhow!("{} 200 error body for {}: {err_val}", self.provider_name(), req.model));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    _ => return Err(anyhow!("{} 200 error body for {}: {err_val}", self.provider_name(), req.model)),
                }},
            };
            if model_resp.routed_model.is_none() { model_resp.routed_model = routed_via; }
            if !emitted_deltas && let Some(cb) = &req.on_text_delta {
                let fallback_txt = model_resp.output_text();
                if !fallback_txt.is_empty() { cb(&fallback_txt); }
            }
            return Ok(model_resp);
        }
        Err(last_err.unwrap_or_else(|| anyhow!("{} request to {} exhausted retries", self.provider_name(), req.model)))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.load_catalog().await.get(model).copied() }

    async fn decide_batch(
        &self, model: &str, state: Value, questions: &[DecisionChoice<'_>], session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> {
        validate_model_id(model)?;
        if self.credential_is_empty() { return Err(self.empty_key_error()); }
        if questions.is_empty() { return Ok(Some(DecisionBatch::default())); }
        self.check_decision_cooldown()?;
        let (ep, bearer) = (self.decisions_endpoint(), self.credential.bearer().await?);
        let byte_limit = self.is_freellmapi().then_some(MAX_FREELLMAPI_DECISION_BYTES);
        let state = if let Some(limit) = byte_limit {
            let max_q = questions.iter().map(question_json_bytes).max().unwrap_or(512);
            let total_q: usize = questions.iter().map(question_json_bytes).sum();
            let state_budget = if questions.len() <= MAX_DECISION_QUESTIONS_PER_REQ
                && limit.saturating_sub(total_q.saturating_add(160)) >= 2_048
            {
                limit.saturating_sub(total_q.saturating_add(160))
            } else {
                limit.saturating_sub(max_q.saturating_add(160)).max(1_024)
            }.min(limit);
            compact_json_state_to_bytes(&state, state_budget)
        } else { state };
        let state_bytes = serde_json::to_vec(&state).map_or(0, |b| b.len());
        let chunks = pack_decision_chunks(questions, state_bytes, byte_limit);
        if chunks.len() == 1 {
            return self.decide_batch_chunk(model, &state, chunks[0], session_id, &ep, &bearer).await;
        }
        let futs = chunks.into_iter().map(|chunk| self.decide_batch_chunk(model, &state, chunk, session_id, &ep, &bearer));
        let (mut merged, mut routed_model) = (HashMap::with_capacity(questions.len()), None);
        for part_opt in try_join_all(futs).await? {
            let Some(part) = part_opt else { return Ok(None); };
            if routed_model.is_none() { routed_model = part.routed_model; }
            merged.extend(part.scores);
        }
        Ok(Some(DecisionBatch { scores: merged, routed_model }))
    }
}

// --- Test-Only Mock Client (Excluded from Release Builds) ---

#[cfg(any(test, feature = "test-support"))]
mod mock {
    use super::*;
    use std::collections::VecDeque;

    type GuardMapResult = std::result::Result<Option<HashMap<String, f32>>, String>;

    #[derive(Debug, Clone)]
    pub struct RecordedCall {
        pub model: String, pub instructions: Option<String>, pub input: Vec<ResponseItem>,
        pub tools: Vec<ToolDefinition>, pub tool_choice: Option<ToolChoice>,
        pub max_output_tokens: Option<u32>, pub session_id: Option<String>,
    }
    #[derive(Debug, Clone)]
    pub struct MockReply(pub Vec<ResponseItem>);
    impl From<&str> for MockReply { fn from(s: &str) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
    impl From<String> for MockReply { fn from(s: String) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
    impl From<ResponseItem> for MockReply { fn from(it: ResponseItem) -> Self { Self(vec![it]) } }
    impl From<Vec<ResponseItem>> for MockReply { fn from(its: Vec<ResponseItem>) -> Self { Self(its) } }

    pub struct MockLlmClient {
        responses: Mutex<VecDeque<MockReply>>,
        responses_for: Mutex<HashMap<String, VecDeque<MockReply>>>,
        incomplete_reasons: Mutex<VecDeque<Option<String>>>,
        decisions: Mutex<VecDeque<(bool, f32)>>,
        guard_maps: Mutex<VecDeque<GuardMapResult>>,
        guard_maps_for: Mutex<HashMap<String, VecDeque<GuardMapResult>>>,
        default_guard_score: Mutex<Option<f32>>,
        calls: Mutex<Vec<RecordedCall>>,
        decision_states: Mutex<Vec<(Option<String>, Value)>>,
    }
    impl MockLlmClient {
        pub fn new<I: IntoIterator<Item = R>, R: Into<MockReply>>(responses: I) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().map(Into::into).collect()),
                responses_for: Mutex::default(),
                incomplete_reasons: Mutex::default(),
                decisions: Mutex::default(), guard_maps: Mutex::default(),
                guard_maps_for: Mutex::default(), default_guard_score: Mutex::new(Some(0.95)),
                calls: Mutex::default(), decision_states: Mutex::default(),
            }
        }
        pub fn with_responses_for<I: IntoIterator<Item = R>, R: Into<MockReply>>(
            self, session_substr: impl Into<String>, responses: I,
        ) -> Self {
            self.responses_for.lock().insert(session_substr.into(), responses.into_iter().map(Into::into).collect()); self
        }
        pub fn with_incomplete_reasons<I: IntoIterator<Item = Option<String>>>(self, items: I) -> Self {
            *self.incomplete_reasons.lock() = items.into_iter().collect(); self
        }
        pub fn with_decisions<I: IntoIterator<Item = (bool, f32)>>(self, items: I) -> Self {
            *self.decisions.lock() = items.into_iter().collect(); self
        }
        pub fn with_guard_maps<I: IntoIterator<Item = std::result::Result<Option<HashMap<String, f32>>, String>>>(self, items: I) -> Self {
            *self.guard_maps.lock() = items.into_iter().collect(); self
        }
        pub fn with_guard_maps_for<I: IntoIterator<Item = std::result::Result<Option<HashMap<String, f32>>, String>>>(
            self, session_substr: impl Into<String>, items: I,
        ) -> Self {
            self.guard_maps_for.lock().insert(session_substr.into(), items.into_iter().collect()); self
        }
        pub fn with_default_guard_score(self, score: Option<f32>) -> Self {
            *self.default_guard_score.lock() = score; self
        }
        pub fn recorded_calls(&self) -> Vec<RecordedCall> { self.calls.lock().clone() }
        pub fn recorded_decision_states(&self) -> Vec<(Option<String>, Value)> { self.decision_states.lock().clone() }
    }
    #[async_trait]
    impl LlmClient for MockLlmClient {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            validate_model_id(req.model)?;
            self.calls.lock().push(RecordedCall {
                model: req.model.into(), instructions: req.instructions.map(str::to_string),
                input: req.input.to_vec(), tools: req.tools.to_vec(), tool_choice: req.tool_choice,
                max_output_tokens: req.max_output_tokens, session_id: req.session_id.map(str::to_string),
            });
            let next = if let Some(sid) = req.session_id {
                let mut by_session = self.responses_for.lock();
                if let Some((sub, q)) = by_session.iter_mut().find(|(sub, _)| sid.contains(sub.as_str())) {
                    q.pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted for session '{sub}'"))?
                } else {
                    drop(by_session);
                    self.responses.lock().pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?
                }
            } else {
                self.responses.lock().pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?
            };
            let incomplete_reason = self.incomplete_reasons.lock().pop_front().flatten();
            let input_tokens = req.input.iter().map(|m| m.estimated_tokens() as u32).sum();
            let output_tokens = next.0.iter().map(|m| m.estimated_tokens() as u32).sum();
            Ok(ModelResponse { output: next.0, input_tokens, output_tokens, model: req.model.into(), incomplete_reason, ..Default::default() })
        }
        async fn decide_batch(
            &self, _model: &str, state: Value, questions: &[DecisionChoice<'_>], session_id: Option<&str>,
        ) -> Result<Option<DecisionBatch>> {
            self.decision_states.lock().push((session_id.map(str::to_string), state));
            let uniform = |p: f32| DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), p)).collect());
            if let Some(sid) = session_id && sid.contains(":tool_guard:") {
                for (sub, q) in self.guard_maps_for.lock().iter_mut() {
                    if sid.contains(sub.as_str()) && let Some(next) = q.pop_front() {
                        return next.map(|o| o.map(DecisionBatch::from_scores)).map_err(|e| anyhow!(e));
                    }
                }
                if let Some(next) = self.guard_maps.lock().pop_front() {
                    return next.map(|o| o.map(DecisionBatch::from_scores)).map_err(|e| anyhow!(e));
                }
                return Ok((*self.default_guard_score.lock()).map(uniform));
            }
            Ok(self.decisions.lock().pop_front().map(|(_, p)| uniform(p)))
        }
    }
}
#[cfg(any(test, feature = "test-support"))]
pub use mock::{MockLlmClient, MockReply, RecordedCall};

fn is_safe_header_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| (0x21..=0x7E).contains(&b))
}

pub fn compact_cache_key(session_id: &str) -> String {
    if session_id.len() <= 64 && is_safe_header_token(session_id) { session_id.to_string() }
    else { format!("mochi-{}", &blake3::hash(session_id.as_bytes()).to_hex()[..32]) }
}

#[cfg(test)]
mod sse_idle_timeout_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_sse_server(chunks: Vec<(u64, &'static str)>, repeat_last: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let Ok((mut sock, _)) = listener.accept().await else { return };
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            if sock.write_all(hdr.as_bytes()).await.is_err() { return; }
            for (delay_ms, body) in &chunks {
                if *delay_ms > 0 { tokio::time::sleep(Duration::from_millis(*delay_ms)).await; }
                let frame = format!("{:x}\r\n{body}\r\n", body.len());
                if sock.write_all(frame.as_bytes()).await.is_err() { return; }
            }
            if repeat_last && let Some((delay_ms, body)) = chunks.last() {
                for _ in 0..80 {
                    tokio::time::sleep(Duration::from_millis((*delay_ms).max(15))).await;
                    let frame = format!("{:x}\r\n{body}\r\n", body.len());
                    if sock.write_all(frame.as_bytes()).await.is_err() { return; }
                }
            }
            let _ = sock.write_all(b"0\r\n\r\n").await;
        });
        format!("http://{addr}/stream")
    }

    #[tokio::test]
    async fn sse_keepalive_comments_and_empty_deltas_trip_idle_data_timeout() {
        let url = spawn_sse_server(
            vec![
                (15, ": OPENROUTER PROCESSING\n\n"),
                (15, "data: {\"choices\":[{\"delta\":{}}]}\n\n"),
            ],
            true,
        ).await;
        let resp = Client::new().get(&url).send().await.expect("send");
        let t0 = std::time::Instant::now();
        let parsed = read_streaming_payload_with_timeout::<SseChatState>(
            resp, "test/model", None, Duration::from_millis(140),
        ).await.expect("parse result");
        let elapsed = t0.elapsed();
        assert!(elapsed < Duration::from_millis(900), "idle timeout must abort keepalive hang quickly, took {elapsed:?}");
        match parsed {
            StreamParse::Err { msg, retryable, emitted_deltas, .. } => {
                assert!(msg.contains("no data events"), "unexpected msg: {msg}");
                assert!(retryable, "idle keepalive hang before text deltas must be retryable");
                assert!(!emitted_deltas);
            }
            StreamParse::Ok(..) => panic!("keepalive-only stream must not succeed"),
        }
    }

    #[tokio::test]
    async fn sse_real_reasoning_and_content_deltas_reset_idle_deadline_and_complete() {
        let url = spawn_sse_server(
            vec![
                (45, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step1 \"}}]}\n\n"),
                (45, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step2\"}}]}\n\n"),
                (45, "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n"),
                (45, "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n"),
                (10, "data: [DONE]\n\n"),
            ],
            false,
        ).await;
        let resp = Client::new().get(&url).send().await.expect("send");
        let parsed = read_streaming_payload_with_timeout::<SseChatState>(
            resp, "test/model", None, Duration::from_millis(130),
        ).await.expect("parse result");
        match parsed {
            StreamParse::Ok(Ok(model_resp), emitted) => {
                assert!(!emitted, "emitted_delta must stay false when on_delta callback is None");
                assert_eq!(model_resp.output_text(), "hello");
                assert!(model_resp.output.iter().any(|i| matches!(i, ResponseItem::Reasoning { content: Some(c), .. } if {
                    let s = serde_json::to_string(c).unwrap_or_default();
                    s.contains("step1") && s.contains("step2")
                })));
            }
            StreamParse::Ok(Err(e), _) => panic!("unexpected embedded error: {e}"),
            StreamParse::Err { msg, .. } => panic!("active SSE deltas must reset idle timeout and succeed, got: {msg}"),
        }
    }

    #[tokio::test]
    async fn sse_responses_reasoning_delta_resets_idle_and_synthesizes_text_deltas() {
        let url = spawn_sse_server(
            vec![
                (45, "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"reasoning\"}}\n\n"),
                (45, "data: {\"type\":\"response.reasoning.delta\",\"delta\":\"thinking step 1\"}\n\n"),
                (45, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"final answer\"}\n\n"),
                (45, "data: {\"type\":\"response.output_text.done\"}\n\n"),
                (10, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"),
            ],
            false,
        ).await;
        let resp = Client::new().get(&url).send().await.expect("send");
        let parsed = read_streaming_payload_with_timeout::<SseResponsesState>(
            resp, "test/model", None, Duration::from_millis(130),
        ).await.expect("parse result");
        match parsed {
            StreamParse::Ok(Ok(model_resp), emitted) => {
                assert!(!emitted, "emitted_delta must stay false when on_delta is None");
                assert_eq!(model_resp.output_text(), "final answer");
            }
            StreamParse::Ok(Err(e), _) => panic!("unexpected embedded error: {e}"),
            StreamParse::Err { msg, .. } => panic!("reasoning.delta / output_item.added / *.done must reset idle timeout, got: {msg}"),
        }
    }
}
