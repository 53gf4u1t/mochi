use crate::auth::ProviderCredential;
use crate::config::{
    DEFAULT_OPENCODE_DECISIONS_URL, DEFAULT_OPENCODE_MODELS_URL,
    DEFAULT_OPENROUTER_DECISIONS_URL, DEFAULT_OPENROUTER_MODELS_URL, DEFAULT_OPENROUTER_URL,
    UserSettings, is_opencode_url, validate_model_id,
};
use crate::http_retry::{send_with_retries, RETRY_BACKOFFS_SECS};
pub use crate::openai_types::{
    ItemMeta, MessageRole, ModelCaps, ModelResponse, ParsedMessageFooter, ResourceMeter,
    ResponseItem, ResponseRequest, TextDeltaCallback, ToolChoice, ToolDefinition, TranscriptRecord,
    format_bubble_timestamp, format_utc_datetime, now_unix_ms, split_message_meta_footer,
    stamp_message_with_meta,
};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use futures::future::join_all;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(any(test, feature = "test-support"))]
use std::collections::VecDeque;
use std::{
    collections::{HashMap, HashSet},
    sync::{Mutex, OnceLock},
    time::Duration,
};
use tokio::sync::OnceCell;

const MAX_RESPONSE_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Serialize)]
struct CacheControl {
    r#type: &'static str,
}

// --- OpenAI Responses API Wire Types ---

#[derive(Serialize)]
struct ResponsesApiReq<'a> {
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
    input: &'a [ResponseItem],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [ToolDefinition]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    temperature: f32,
    store: bool,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<&'a str>,
}

#[derive(Deserialize)]
struct ResponsesApiResp {
    #[serde(default)]
    output: Vec<Value>,
    #[serde(default)]
    usage: Option<ResponsesUsage>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    incomplete_details: Option<IncompleteDetails>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize, Default)]
struct IncompleteDetails {
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
    #[serde(default)]
    input_tokens_details: Option<CachedTokensDetails>,
    #[serde(default)]
    output_tokens_details: Option<ReasoningTokensDetails>,
    #[serde(default)]
    cost: Option<f64>,
}

#[derive(Deserialize, Default, Clone)]
struct CachedTokensDetails {
    #[serde(default)]
    cached_tokens: u32,
}

#[derive(Deserialize, Default, Clone)]
struct ReasoningTokensDetails {
    #[serde(default)]
    reasoning_tokens: u32,
}

// --- FreeLLMApi Chat Completions Wire Types (FreeLLMApi's /v1/responses shim drops KV caching) ---

#[derive(Serialize)]
struct ChatCompletionsReq<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ChatToolDefinition<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ChatToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    temperature: f32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<&'a str>,
}

#[derive(Serialize)]
struct ChatToolDefinition<'a> {
    r#type: &'a str,
    function: ChatFunctionDef<'a>,
}

#[derive(Serialize)]
struct ChatFunctionDef<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    description: &'a str,
    parameters: &'a Value,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    strict: bool,
}

impl<'a> From<&'a ToolDefinition> for ChatToolDefinition<'a> {
    fn from(t: &'a ToolDefinition) -> Self {
        Self {
            r#type: &t.kind,
            function: ChatFunctionDef {
                name: &t.name,
                description: &t.description,
                parameters: &t.parameters,
                strict: t.strict,
            },
        }
    }
}

enum ChatToolChoice<'a> {
    Auto,
    None,
    Named(&'a str),
}

impl<'a> From<&'a ToolChoice> for ChatToolChoice<'a> {
    fn from(tc: &'a ToolChoice) -> Self {
        match tc {
            ToolChoice::Auto => Self::Auto,
            ToolChoice::None => Self::None,
            ToolChoice::Named(name) => Self::Named(name),
        }
    }
}

impl Serialize for ChatToolChoice<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::None => s.serialize_str("none"),
            Self::Named(name) => {
                serde_json::json!({ "type": "function", "function": { "name": name } }).serialize(s)
            }
        }
    }
}

#[derive(Serialize)]
struct ChatReqToolCall<'a> {
    id: &'a str,
    r#type: &'static str,
    function: ChatReqToolCallFn<'a>,
}

#[derive(Serialize)]
struct ChatReqToolCallFn<'a> {
    name: &'a str,
    arguments: &'a str,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChatReqToolCall<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
}

#[derive(Deserialize)]
struct ChatCompletionsResp {
    #[serde(default)]
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize, Default)]
struct ChatChoice {
    #[serde(default)]
    message: Option<ChatMessageResp>,
    #[serde(default)]
    delta: Option<ChatMessageResp>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default, Clone)]
struct ChatRespToolCall {
    #[serde(default)]
    id: String,
    #[serde(default)]
    function: ChatRespToolCallFn,
}

#[derive(Deserialize, Default, Clone)]
struct ChatRespToolCallFn {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: String,
}

#[derive(Deserialize, Default)]
struct ChatMessageResp {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ChatRespToolCall>,
}

#[derive(Deserialize, Default, Clone)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    #[serde(default)]
    prompt_tokens_details: Option<CachedTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<ReasoningTokensDetails>,
    #[serde(default)]
    cost: Option<f64>,
}

fn extract_reasoning_text(summary: &[Value], content: Option<&[Value]>) -> Option<String> {
    let join_blocks = |items: &[Value]| -> String {
        items
            .iter()
            .filter_map(|v| {
                v.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| v.as_str())
                    .filter(|s| !s.is_empty())
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    if let Some(blocks) = content {
        let txt = join_blocks(blocks);
        if !txt.trim().is_empty() {
            return Some(txt);
        }
    }
    let sum = join_blocks(summary);
    (!sum.trim().is_empty()).then_some(sum)
}

fn append_reasoning(dst: &mut Option<String>, next: String) {
    match dst {
        Some(existing) => {
            existing.push('\n');
            existing.push_str(&next);
        }
        None => *dst = Some(next),
    }
}

fn build_chat_messages<'a>(input: &'a [ResponseItem]) -> Vec<ChatMessage<'a>> {
    let mut messages: Vec<ChatMessage<'a>> = Vec::with_capacity(input.len());
    let mut pending_reasoning: Option<String> = None;
    for item in input {
        match item {
            ResponseItem::Reasoning { summary, content, .. } => {
                if let Some(rt) = extract_reasoning_text(summary, content.as_deref()) {
                    append_reasoning(&mut pending_reasoning, rt);
                }
            }
            ResponseItem::Message { role, content } => {
                let (role_str, reasoning_content) = match role {
                    MessageRole::User => {
                        pending_reasoning = None;
                        ("user", None)
                    }
                    MessageRole::Assistant => ("assistant", pending_reasoning.take()),
                    MessageRole::Developer => {
                        pending_reasoning = None;
                        ("system", None)
                    }
                };
                messages.push(ChatMessage {
                    role: role_str,
                    content: Some(content.as_str()),
                    reasoning_content,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
            ResponseItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let tc = ChatReqToolCall {
                    id: call_id,
                    r#type: "function",
                    function: ChatReqToolCallFn { name, arguments },
                };
                if let Some(prev) = messages.last_mut()
                    && prev.role == "assistant"
                {
                    if let Some(rt) = pending_reasoning.take() {
                        append_reasoning(&mut prev.reasoning_content, rt);
                    }
                    prev.tool_calls.get_or_insert_with(Vec::new).push(tc);
                } else {
                    messages.push(ChatMessage {
                        role: "assistant",
                        content: None,
                        reasoning_content: pending_reasoning.take(),
                        tool_calls: Some(vec![tc]),
                        tool_call_id: None,
                    });
                }
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                pending_reasoning = None;
                messages.push(ChatMessage {
                    role: "tool",
                    content: Some(output.as_str()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: Some(call_id),
                });
            }
        }
    }
    messages
}

fn prepare_freellmapi_chat_input(req: &ResponseRequest<'_>) -> Vec<ResponseItem> {
    let mut input = Vec::with_capacity(req.input.len() + 1);
    input.extend_from_slice(req.input);
    if let Some(sys_text) = req.instructions.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(ResponseItem::Message {
            role: MessageRole::Developer,
            content,
        }) = input.first_mut()
        {
            if content.trim() != sys_text {
                *content = format!("{sys_text}\n\n{content}");
            }
        } else {
            input.insert(
                0,
                ResponseItem::Message {
                    role: MessageRole::Developer,
                    content: sys_text.to_string(),
                },
            );
        }
    }
    input
}

fn chat_resp_to_model_response(
    parsed: ChatCompletionsResp,
    req_model: &str,
) -> std::result::Result<ModelResponse, Value> {
    if let Some(err_val) = parsed.error {
        return Err(err_val);
    }
    let usage = parsed.usage.unwrap_or_default();
    let (content, reasoning_text, tool_calls, finish_reason) = match parsed.choices.into_iter().next() {
        Some(c) => {
            let msg = c.message.or(c.delta).unwrap_or_default();
            let rc = msg
                .reasoning_content
                .filter(|s| !s.is_empty())
                .or_else(|| msg.reasoning.filter(|s| !s.is_empty()));
            (msg.content.unwrap_or_default(), rc, msg.tool_calls, c.finish_reason)
        }
        None => (String::new(), None, Vec::new(), None),
    };
    let mut output = Vec::with_capacity(tool_calls.len() + 2);
    if let Some(rt) = reasoning_text {
        output.push(ResponseItem::Reasoning {
            id: None,
            summary: Vec::new(),
            content: Some(vec![serde_json::json!({ "type": "reasoning_text", "text": rt })]),
            encrypted_content: None,
        });
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(ResponseItem::Message {
            role: MessageRole::Assistant,
            content,
        });
    }
    for (idx, tc) in tool_calls.into_iter().enumerate() {
        if !tc.function.name.is_empty() {
            output.push(ResponseItem::FunctionCall {
                call_id: if tc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id
                },
                name: tc.function.name,
                arguments: if tc.function.arguments.is_empty() {
                    "{}".into()
                } else {
                    tc.function.arguments
                },
            });
        }
    }
    Ok(ModelResponse {
        output,
        input_tokens: usage.prompt_tokens,
        cached_tokens: usage
            .prompt_tokens_details
            .map(|d| d.cached_tokens)
            .unwrap_or(0),
        output_tokens: usage.completion_tokens,
        reasoning_tokens: usage
            .completion_tokens_details
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0),
        cost_usd: usage.cost.unwrap_or(0.0),
        model: parsed.model.unwrap_or_else(|| req_model.to_string()),
        routed_model: None,
        incomplete_reason: (finish_reason.as_deref() == Some("length"))
            .then(|| "max_output_tokens".into()),
    })
}

fn freellmapi_dummy_tools() -> &'static [ToolDefinition] {
    static DUMMY: OnceLock<[ToolDefinition; 1]> = OnceLock::new();
    DUMMY.get_or_init(|| {
        [ToolDefinition {
            kind: "function".into(),
            name: "never_call_this_tool".into(),
            description: "Placeholder tool schema to enforce tool-capable model routing. Do not call.".into(),
            parameters: serde_json::json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            strict: false,
        }]
    })
}

// --- Client Trait ---

/// One binary semantic classification question evaluated via System-One / Decisions `type: "choice"`.
/// Using explicit competing semantic labels (`pass_label` vs `fail_label`) avoids System-1 `noul`
/// acquiescence bias and returns calibrated `probabilities[pass_label] ∈ [0.0, 1.0]`.
#[derive(Debug, Clone, Copy)]
pub struct DecisionChoice<'a> {
    pub id: &'a str,
    pub instructions: &'a str,
    pub pass_label: &'a str,
    pub pass_criteria: &'a str,
    pub fail_label: &'a str,
    pub fail_criteria: &'a str,
}

/// Calibrated per-question scores plus the underlying routed Decision model (e.g. `aisense/clef`).
#[derive(Debug, Clone, Default)]
pub struct DecisionBatch {
    pub scores: HashMap<String, f32>,
    pub routed_model: Option<String>,
}

impl DecisionBatch {
    pub fn from_scores(scores: HashMap<String, f32>) -> Self {
        Self { scores, routed_model: None }
    }
    pub fn effective_model<'a>(&'a self, requested: &'a str) -> &'a str {
        self.routed_model
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(requested)
    }
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse>;

    async fn model_caps(&self, _model: &str) -> Option<ModelCaps> {
        None
    }

    async fn model_context_window(&self, model: &str) -> Option<usize> {
        self.model_caps(model)
            .await
            .map(|c| c.context_length)
            .filter(|&n| n > 0)
    }

    /// Queries System-One / Decisions API with one or more `type: "choice"` questions in a single request.
    /// Returns per-question `probabilities[pass_label]` (`0.0..=1.0`) plus the underlying routed model.
    async fn decide_batch(
        &self,
        _model: &str,
        _state: Value,
        _questions: &[DecisionChoice<'_>],
        _session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> {
        Ok(None)
    }

    /// Records a Freehand self-prune event for live/final metrics aggregation across subagents.
    fn record_self_prune(&self) {}

    /// Records a ToolGuard Stage-1 or Stage-2 verdict event into the unified system log.
    fn record_guard_event(&self, _ev: crate::system_log::GuardEventRecord) {}

    /// Single-question convenience wrapper over `decide_batch`.
    async fn decide_one(
        &self,
        model: &str,
        state: Value,
        instructions: &str,
        pass_criteria: &str,
        fail_criteria: &str,
        session_id: Option<&str>,
    ) -> Result<Option<(bool, f32)>> {
        let q = DecisionChoice {
            id: "verdict",
            instructions,
            pass_label: "pass",
            pass_criteria,
            fail_label: "fail",
            fail_criteria,
        };
        Ok(self
            .decide_batch(model, state, &[q], session_id)
            .await?
            .and_then(|b| b.scores.get("verdict").copied())
            .map(|p| (p >= 0.5, p)))
    }
}

// --- Responses API Output Converter ---

fn parse_output_items(raw_items: Vec<Value>) -> Vec<ResponseItem> {
    let mut out = Vec::with_capacity(raw_items.len());
    for v in raw_items {
        match v.get("type").and_then(Value::as_str).unwrap_or("") {
            "function_call" => {
                let call_id = v
                    .get("call_id")
                    .or_else(|| v.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_string();
                let name = v
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".into(),
                };
                if !name.is_empty() {
                    out.push(ResponseItem::FunctionCall {
                        call_id,
                        name,
                        arguments,
                    });
                }
            }
            "reasoning" => out.push(ResponseItem::Reasoning {
                id: v.get("id").and_then(Value::as_str).map(str::to_string),
                summary: v
                    .get("summary")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                content: v.get("content").and_then(Value::as_array).cloned(),
                encrypted_content: v
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            }),
            "message" => {
                let role = match v.get("role").and_then(Value::as_str).unwrap_or("assistant") {
                    "user" => MessageRole::User,
                    "developer" | "system" => MessageRole::Developer,
                    _ => MessageRole::Assistant,
                };
                let content = match v.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => String::new(),
                };
                out.push(ResponseItem::Message { role, content });
            }
            _ => {}
        }
    }
    out
}

fn responses_resp_to_model_response(
    parsed: ResponsesApiResp,
    req_model: &str,
) -> std::result::Result<ModelResponse, Value> {
    if let Some(err_val) = parsed.error {
        return Err(err_val);
    }
    let usage = parsed.usage.unwrap_or_default();
    let incomplete_reason = parsed
        .incomplete_details
        .and_then(|d| d.reason)
        .or_else(|| (parsed.status.as_deref() == Some("incomplete")).then(|| "incomplete".into()));
    Ok(ModelResponse {
        output: parse_output_items(parsed.output),
        input_tokens: usage.input_tokens,
        cached_tokens: usage
            .input_tokens_details
            .map(|d| d.cached_tokens)
            .unwrap_or(0),
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage
            .output_tokens_details
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0),
        cost_usd: usage.cost.unwrap_or(0.0),
        model: parsed.model.unwrap_or_else(|| req_model.to_string()),
        routed_model: None,
        incomplete_reason,
    })
}

// --- Bounded Responses API SSE / JSON Stream Reader ---

trait SseAccumulator: Default {
    type Output: serde::de::DeserializeOwned;
    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>);
    fn finish(self, raw_fallback: &str) -> std::result::Result<(Self::Output, bool), String>;
}

fn parse_sse_data_line<'a>(raw_line: &'a str, saw_sse_data: &mut bool) -> Option<&'a str> {
    let line = raw_line.trim();
    if line.is_empty() || line.starts_with(':') || line.starts_with("event:") {
        return None;
    }
    let data = line.strip_prefix("data:").map(str::trim)?;
    *saw_sse_data = true;
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    Some(data)
}

#[derive(Default)]
struct SseResponsesState {
    final_resp: Option<ResponsesApiResp>,
    done_items: Vec<Value>,
    text_deltas: String,
    sse_error: Option<Value>,
    saw_sse_data: bool,
    emitted_delta: bool,
}

impl SseAccumulator for SseResponsesState {
    type Output = ResponsesApiResp;

    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>) {
        let Some(data) = parse_sse_data_line(raw_line, &mut self.saw_sse_data) else {
            return;
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        match v.get("type").and_then(Value::as_str).unwrap_or("") {
            "response.completed" | "response.incomplete" | "response.failed" => {
                if let Some(resp_val) = v.get("response")
                    && let Ok(parsed) = serde_json::from_value::<ResponsesApiResp>(resp_val.clone())
                {
                    self.final_resp = Some(parsed);
                }
            }
            "response.output_item.done" => {
                if let Some(item) = v.get("item") {
                    self.done_items.push(item.clone());
                }
            }
            "response.output_text.delta" => {
                if let Some(d) = v.get("delta").and_then(Value::as_str)
                    && !d.is_empty()
                {
                    self.text_deltas.push_str(d);
                    self.emitted_delta = true;
                    if let Some(cb) = on_delta {
                        cb(d);
                    }
                }
            }
            "error" => self.sse_error = Some(v.get("error").cloned().unwrap_or(v)),
            _ => {
                if v.get("output").is_some()
                    && let Ok(parsed) = serde_json::from_value::<ResponsesApiResp>(v.clone())
                {
                    self.final_resp = Some(parsed);
                } else if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
                    self.sse_error = Some(err.clone());
                }
            }
        }
    }

    fn finish(self, raw_fallback: &str) -> std::result::Result<(ResponsesApiResp, bool), String> {
        let emitted = self.emitted_delta;
        if let Some(mut resp) = self.final_resp {
            if resp.output.is_empty() && !self.done_items.is_empty() {
                resp.output = self.done_items;
            }
            if resp.error.is_none() {
                resp.error = self.sse_error;
            }
            return Ok((resp, emitted));
        }
        if let Some(err) = self.sse_error {
            return Ok((
                ResponsesApiResp {
                    output: Vec::new(),
                    usage: None,
                    model: None,
                    status: Some("failed".into()),
                    incomplete_details: None,
                    error: Some(err),
                },
                emitted,
            ));
        }
        if !self.done_items.is_empty() || !self.text_deltas.is_empty() {
            let output = if !self.done_items.is_empty() {
                self.done_items
            } else {
                vec![
                    serde_json::json!({ "type": "message", "role": "assistant", "content": self.text_deltas }),
                ]
            };
            return Ok((
                ResponsesApiResp {
                    output,
                    usage: None,
                    model: None,
                    status: Some("completed".into()),
                    incomplete_details: None,
                    error: None,
                },
                emitted,
            ));
        }
        let trimmed = raw_fallback.trim();
        if !self.saw_sse_data && trimmed.starts_with('{') {
            return serde_json::from_str::<ResponsesApiResp>(trimmed)
                .map(|r| (r, false))
                .map_err(|e| e.to_string());
        }
        Err("SSE stream ended without a completed response event".into())
    }
}

#[derive(Default)]
struct SseChatState {
    text_deltas: String,
    reasoning_deltas: String,
    tool_calls: Vec<ChatRespToolCall>,
    usage: Option<ChatUsage>,
    model: Option<String>,
    finish_reason: Option<String>,
    sse_error: Option<Value>,
    saw_sse_data: bool,
    emitted_delta: bool,
}

impl SseAccumulator for SseChatState {
    type Output = ChatCompletionsResp;

    fn ingest_line(&mut self, raw_line: &str, on_delta: Option<&TextDeltaCallback>) {
        let Some(data) = parse_sse_data_line(raw_line, &mut self.saw_sse_data) else {
            return;
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            self.sse_error = Some(err.clone());
            return;
        }
        if let Some(m) = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.model = Some(m.to_string());
        }
        if let Some(u_val) = v.get("usage").filter(|u| !u.is_null())
            && let Ok(u) = serde_json::from_value::<ChatUsage>(u_val.clone())
        {
            self.usage = Some(u);
        }
        if let Some(choices) = v.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    self.finish_reason = Some(fr.to_string());
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(rc) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                        && !rc.is_empty()
                    {
                        self.reasoning_deltas.push_str(rc);
                    }
                    if let Some(content) = delta.get("content").and_then(Value::as_str)
                        && !content.is_empty()
                    {
                        self.text_deltas.push_str(content);
                        self.emitted_delta = true;
                        if let Some(cb) = on_delta {
                            cb(content);
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if self.tool_calls.len() <= idx {
                                self.tool_calls
                                    .resize_with(idx + 1, ChatRespToolCall::default);
                            }
                            let slot = &mut self.tool_calls[idx];
                            if let Some(id) = tc.get("id").and_then(Value::as_str)
                                && !id.is_empty()
                            {
                                slot.id = id.to_string();
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(n) = f.get("name").and_then(Value::as_str) {
                                    slot.function.name.push_str(n);
                                }
                                if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                                    slot.function.arguments.push_str(a);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish(self, raw_fallback: &str) -> std::result::Result<(ChatCompletionsResp, bool), String> {
        let emitted = self.emitted_delta;
        if let Some(err) = self.sse_error {
            return Ok((
                ChatCompletionsResp {
                    choices: Vec::new(),
                    usage: self.usage,
                    model: self.model,
                    error: Some(err),
                },
                emitted,
            ));
        }
        if self.saw_sse_data {
            return Ok((
                ChatCompletionsResp {
                    choices: vec![ChatChoice {
                        message: Some(ChatMessageResp {
                            content: (!self.text_deltas.is_empty()).then_some(self.text_deltas),
                            reasoning_content: (!self.reasoning_deltas.is_empty())
                                .then_some(self.reasoning_deltas),
                            reasoning: None,
                            tool_calls: self.tool_calls,
                        }),
                        delta: None,
                        finish_reason: self.finish_reason.or_else(|| Some("stop".into())),
                    }],
                    usage: self.usage,
                    model: self.model,
                    error: None,
                },
                emitted,
            ));
        }
        let trimmed = raw_fallback.trim();
        if trimmed.starts_with('{') {
            return serde_json::from_str::<ChatCompletionsResp>(trimmed)
                .map(|r| (r, false))
                .map_err(|e| e.to_string());
        }
        Err("SSE stream ended without a completed response event".into())
    }
}

async fn read_streaming_payload<S: SseAccumulator>(
    mut resp: reqwest::Response,
    on_delta: Option<&TextDeltaCallback>,
) -> Result<std::result::Result<(S::Output, bool), (String, String)>> {
    let is_sse = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
    let mut total_bytes = 0usize;

    if !is_sse {
        let mut buf = Vec::new();
        while let Some(chunk) = resp.chunk().await? {
            total_bytes = total_bytes.saturating_add(chunk.len());
            if total_bytes > MAX_RESPONSE_BODY_BYTES {
                return Err(anyhow!(
                    "response body exceeded {} MiB limit",
                    MAX_RESPONSE_BODY_BYTES / (1024 * 1024)
                ));
            }
            buf.extend_from_slice(&chunk);
        }
        let raw = String::from_utf8_lossy(&buf).into_owned();
        let trimmed = raw.trim();
        if trimmed.starts_with('{') {
            return Ok(serde_json::from_str::<S::Output>(trimmed)
                .map(|r| (r, false))
                .map_err(|e| (e.to_string(), raw)));
        }
        let mut acc = S::default();
        for line in raw.lines() {
            acc.ingest_line(line, on_delta);
        }
        return Ok(acc.finish(&raw).map_err(|e| (e, raw)));
    }

    let mut acc = S::default();
    let mut line_buf = Vec::with_capacity(4096);
    let mut preview = String::new();
    while let Some(chunk) = resp.chunk().await? {
        total_bytes = total_bytes.saturating_add(chunk.len());
        if total_bytes > MAX_RESPONSE_BODY_BYTES {
            return Err(anyhow!(
                "SSE stream exceeded {} MiB limit",
                MAX_RESPONSE_BODY_BYTES / (1024 * 1024)
            ));
        }
        if preview.len() < 240 {
            let take = chunk.len().min(240 - preview.len());
            preview.push_str(&String::from_utf8_lossy(&chunk[..take]));
        }
        for &b in &chunk {
            if b == b'\n' {
                acc.ingest_line(&String::from_utf8_lossy(&line_buf), on_delta);
                line_buf.clear();
            } else {
                line_buf.push(b);
            }
        }
    }
    if !line_buf.is_empty() {
        acc.ingest_line(&String::from_utf8_lossy(&line_buf), on_delta);
    }
    Ok(acc.finish(&preview).map_err(|e| (e, preview)))
}

// --- ProviderClient (Responses API Only) ---

pub struct ProviderClient {
    http: Client,
    credential: ProviderCredential,
    endpoint: String,
    provider_label: Option<&'static str>,
    decisions_override: Option<String>,
    caps_cache: OnceCell<HashMap<String, ModelCaps>>,
    cache_ctrl_unsupported: Mutex<HashSet<String>>,
    stream_unsupported: Mutex<HashSet<String>>,
}

impl ProviderClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL)
    }

    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self::with_credential(ProviderCredential::api_key(api_key), endpoint)
    }

    pub fn with_credential(credential: ProviderCredential, endpoint: impl Into<String>) -> Self {
        Self {
            http: crate::fs_util::shared_http().clone(),
            credential,
            endpoint: endpoint.into(),
            provider_label: None,
            decisions_override: None,
            caps_cache: OnceCell::new(),
            cache_ctrl_unsupported: Mutex::new(HashSet::new()),
            stream_unsupported: Mutex::new(HashSet::new()),
        }
    }

    pub fn credential(&self) -> &ProviderCredential {
        &self.credential
    }

    pub fn with_provider_label(mut self, label: &'static str) -> Self {
        self.provider_label = Some(label);
        self
    }

    pub fn with_decisions_endpoint(mut self, url: impl Into<String>) -> Self {
        self.decisions_override = Some(url.into());
        self
    }

    fn is_opencode(&self) -> bool {
        self.provider_label == Some("OpenCode") || is_opencode_url(&self.endpoint)
    }

    fn is_opencode_oauth(&self) -> bool {
        self.is_opencode() && self.credential.is_oauth()
    }

    fn is_freellmapi(&self) -> bool {
        self.provider_label == Some("FreeLLMApi")
    }

    fn provider_name(&self) -> &'static str {
        if let Some(lbl) = self.provider_label {
            return lbl;
        }
        if self.is_opencode() {
            "OpenCode"
        } else {
            "OpenRouter"
        }
    }

    fn inference_endpoint(&self) -> String {
        if self.is_freellmapi() {
            if let Some(prefix) = self.endpoint.strip_suffix("/responses") {
                return format!("{prefix}/chat/completions");
            }
            if self.endpoint.ends_with("/chat/completions") {
                return self.endpoint.clone();
            }
            return format!("{}/v1/chat/completions", self.endpoint.trim_end_matches('/'));
        }
        self.endpoint.clone()
    }

    pub fn models_endpoint(&self) -> String {
        if self.is_opencode() {
            return DEFAULT_OPENCODE_MODELS_URL.into();
        }
        for suffix in ["/responses", "/chat/completions"] {
            if let Some(p) = self.endpoint.strip_suffix(suffix) {
                return format!("{p}/models");
            }
        }
        DEFAULT_OPENROUTER_MODELS_URL.into()
    }

    pub fn decisions_endpoint(&self) -> String {
        if let Some(ov) = &self.decisions_override {
            return ov.clone();
        }
        if self.is_freellmapi() {
            for suffix in ["/v1/responses", "/v1/chat/completions"] {
                if let Some(p) = self.endpoint.strip_suffix(suffix) {
                    return format!("{p}/v1/decisions");
                }
            }
            return format!("{}/v1/decisions", self.endpoint.trim_end_matches('/'));
        }
        if self.is_opencode() {
            return DEFAULT_OPENCODE_DECISIONS_URL.into();
        }
        if let Some(p) = self.endpoint.strip_suffix("/v1/responses") {
            return format!("{p}/alpha/decisions");
        }
        DEFAULT_OPENROUTER_DECISIONS_URL.into()
    }

    fn post_req(
        &self,
        url: &str,
        session_id: Option<&str>,
        bearer: &str,
    ) -> reqwest::RequestBuilder {
        let ck = session_id.map(compact_cache_key);
        let hsid = session_id.map(|s| {
            if s.len() <= 256 {
                s
            } else {
                ck.as_deref().unwrap_or(s)
            }
        });
        let mut r = self
            .http
            .post(url)
            .header("Authorization", format!("Bearer {bearer}"))
            .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi")
            .header("X-Title", "Mochi")
            .header("Content-Type", "application/json");
        if let Some(sid) = hsid {
            r = r.header("x-session-id", sid);
            if self.is_opencode() {
                // Sticky per-session KV-cache affinity on OpenCode's inference gateway.
                r = r.header("x-session-affinity", sid);
            }
        }
        r
    }

    fn credential_is_empty(&self) -> bool {
        matches!(&self.credential, ProviderCredential::ApiKey(k) if k.trim().is_empty())
    }

    fn empty_key_error(&self) -> anyhow::Error {
        let prov = if self.is_freellmapi() {
            "freellmapi"
        } else if self.is_opencode() {
            "opencode"
        } else {
            "openrouter"
        };
        anyhow!("{} is empty", UserSettings::provider_env_var(prov))
    }

    async fn load_catalog(&self) -> &HashMap<String, ModelCaps> {
        self.caps_cache
            .get_or_init(|| async {
                if self.is_freellmapi() {
                    return HashMap::new();
                }
                crate::models_cache::load_or_fetch_catalog(&self.http, &self.models_endpoint())
                    .await
            })
            .await
    }

    /// Enables prompt `cache_control: {"type": "ephemeral"}` across OpenRouter cache-capable
    /// models and OpenCode OAuth subscriptions, relying on HTTP 400 auto-downgrade if rejected.
    pub fn should_send_cache_control(&self, model: &str, caps: Option<ModelCaps>) -> bool {
        if self.is_freellmapi()
            || (self.is_opencode() && !self.credential.is_oauth())
            || self.cache_ctrl_unsupported.lock().unwrap().contains(model)
        {
            return false;
        }
        if self.is_opencode_oauth() {
            return true;
        }
        match caps {
            Some(c) => c.supports_cache_write || c.supports_cache_read || model.ends_with(":free"),
            None => true,
        }
    }

    async fn decide_batch_chunk(
        &self,
        model: &str,
        state: &Value,
        questions: &[DecisionChoice<'_>],
        session_id: Option<&str>,
        ep: &str,
        bearer: &str,
    ) -> Result<Option<DecisionBatch>> {
        let qmap: serde_json::Map<String, Value> = questions
            .iter()
            .map(|q| {
                let mut crit = serde_json::Map::new();
                crit.insert(q.pass_label.to_string(), Value::String(q.pass_criteria.to_string()));
                crit.insert(q.fail_label.to_string(), Value::String(q.fail_criteria.to_string()));
                (
                    q.id.to_string(),
                    serde_json::json!({
                        "type": "choice",
                        "instructions": q.instructions,
                        "criteria": Value::Object(crit),
                    }),
                )
            })
            .collect();
        let payload = serde_json::json!({ "model": model, "state": state, "questions": qmap });
        let mut resp = send_with_retries(
            || self.post_req(ep, session_id, bearer).json(&payload),
            &format!("{} Decisions ({model})", self.provider_name()),
            &RETRY_BACKOFFS_SECS,
        )
        .await?;
        if matches!(resp.status().as_u16(), 401 | 403) && self.credential.is_oauth() {
            let refreshed = self.credential.force_refresh().await?;
            resp = send_with_retries(
                || self.post_req(ep, session_id, &refreshed).json(&payload),
                &format!("{} Decisions ({model})", self.provider_name()),
                &RETRY_BACKOFFS_SECS,
            )
            .await?;
        }
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if self.is_freellmapi() {
                let lo = body.to_ascii_lowercase();
                if status.as_u16() == 404
                    || lo.contains("no decision model")
                    || lo.contains("no enabled")
                    || lo.contains("not enabled")
                {
                    return Ok(None);
                }
            }
            return Err(anyhow!(
                "{} Decisions HTTP {status} for {model}: {body}",
                self.provider_name()
            ));
        }
        let routed_hdr = resp
            .headers()
            .get("x-routed-via")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let val: Value = resp
            .json()
            .await
            .with_context(|| format!("parse {} Decisions JSON", self.provider_name()))?;
        let routed_model = routed_hdr.or_else(|| {
            val.get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
                .map(str::to_string)
        });
        let mut out = HashMap::with_capacity(questions.len());
        for q in questions {
            let id = q.id;
            let pl = q.pass_label;
            let p = val
                .pointer(&format!("/answers/{id}/probabilities/{pl}"))
                .or_else(|| val.pointer(&format!("/results/{id}/probabilities/{pl}")))
                .or_else(|| val.pointer(&format!("/answers/{id}/noul")))
                .or_else(|| val.pointer(&format!("/answers/{id}/probabilities/true")))
                .and_then(Value::as_f64);
            if let Some(v) = p {
                out.insert(id.to_string(), v as f32);
            }
        }
        if out.is_empty() {
            return Err(anyhow!("missing decision choice answers in {val}"));
        }
        Ok(Some(DecisionBatch { scores: out, routed_model }))
    }
}

/// Maximum questions per Decisions API request (`aisense` / Decision endpoints accept 1..=4).
const MAX_DECISION_QUESTIONS_PER_REQ: usize = 4;
/// Conservative byte ceiling for FreeLLMApi Decisions payloads (aisense enforces 8,192 bytes total).
const MAX_FREELLMAPI_DECISION_BYTES: usize = 7_600;

/// Preserves both head (~60%) and tail (~40%) of an oversized string cleanly on UTF-8 char boundaries.
pub fn compact_middle_str(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars || max_chars < 40 {
        return s.to_string();
    }
    let marker_budget = 28;
    let keep = max_chars.saturating_sub(marker_budget);
    let head_n = (keep * 3) / 5;
    let tail_n = keep.saturating_sub(head_n);
    let head: String = s.chars().take(head_n).collect();
    let tail: String = s.chars().skip(total.saturating_sub(tail_n)).collect();
    let omitted = total.saturating_sub(head_n + tail_n);
    format!("{head}\n...[omitted {omitted} chars]...\n{tail}")
}

fn find_longest_string_mut<'a>(
    v: &'a mut Value,
    respect_protected: bool,
    in_protected: bool,
    min_bytes: usize,
    best: &mut Option<(usize, &'a mut String)>,
) {
    match v {
        Value::String(s) => {
            if (!respect_protected || !in_protected)
                && s.len() > min_bytes
                && best.as_ref().is_none_or(|(n, _)| s.len() > *n)
            {
                *best = Some((s.len(), s));
            }
        }
        Value::Array(arr) => {
            for item in arr {
                find_longest_string_mut(item, respect_protected, in_protected, min_bytes, best);
            }
        }
        Value::Object(map) => {
            for (k, val) in map.iter_mut() {
                let prot = in_protected
                    || matches!(
                        k.as_str(),
                        "prohibitions" | "probe_constraints" | "probe_prohibitions" | "reason"
                    );
                find_longest_string_mut(val, respect_protected, prot, min_bytes, best);
            }
        }
        _ => {}
    }
}

/// Deterministically shrinks the longest non-protected string leaves in `state` until its serialized
/// JSON fits within `max_bytes`, preserving JSON validity, keys, prohibitions, headers, and tails.
pub fn compact_json_state_to_bytes(state: &Value, max_bytes: usize) -> Value {
    let cur = serde_json::to_vec(state).map(|b| b.len()).unwrap_or(0);
    if cur <= max_bytes {
        return state.clone();
    }
    let mut out = state.clone();
    for pass in 0..24 {
        let len = serde_json::to_vec(&out).map(|b| b.len()).unwrap_or(0);
        if len <= max_bytes {
            break;
        }
        let excess = len - max_bytes;
        let respect_protected = pass < 16;
        let min_bytes = if respect_protected { 240 } else { 160 };
        let mut best: Option<(usize, &mut String)> = None;
        find_longest_string_mut(&mut out, respect_protected, false, min_bytes, &mut best);
        let Some((s_bytes, target)) = best else {
            if respect_protected {
                continue;
            }
            break;
        };
        let char_count = target.chars().count();
        let cut_bytes = excess.max(s_bytes / 3);
        let new_chars = char_count
            .saturating_sub(cut_bytes.min(char_count.saturating_sub(160)))
            .max(160);
        if new_chars >= char_count {
            break;
        }
        *target = compact_middle_str(target, new_chars);
    }
    out
}

fn question_json_bytes(q: &DecisionChoice<'_>) -> usize {
    let entry = serde_json::json!({
        q.id: {
            "type": "choice",
            "instructions": q.instructions,
            "criteria": {
                q.pass_label: q.pass_criteria,
                q.fail_label: q.fail_criteria,
            }
        }
    });
    serde_json::to_vec(&entry).map(|b| b.len()).unwrap_or(512)
}

fn pack_decision_chunks<'a>(
    questions: &'a [DecisionChoice<'a>],
    state_bytes: usize,
    max_total_bytes: Option<usize>,
) -> Vec<&'a [DecisionChoice<'a>]> {
    let Some(limit) = max_total_bytes else {
        return questions.chunks(MAX_DECISION_QUESTIONS_PER_REQ).collect();
    };
    let overhead = 96usize;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < questions.len() {
        let mut end = start;
        let mut q_bytes = 0usize;
        while end < questions.len() && (end - start) < MAX_DECISION_QUESTIONS_PER_REQ {
            let next_b = question_json_bytes(&questions[end]);
            if end > start && state_bytes + overhead + q_bytes + next_b > limit {
                break;
            }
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
        if self.credential_is_empty() {
            return Err(self.empty_key_error());
        }

        let caps = self.model_caps(req.model).await;
        let mut send_cc = self.should_send_cache_control(req.model, caps);
        let mut use_stream = !self.stream_unsupported.lock().unwrap().contains(req.model);
        let mut body_retries = 0usize;
        let mut oauth_refreshed = false;

        let cache_key = req.session_id.map(compact_cache_key);
        let use_chat = self.is_freellmapi();
        let url = self.inference_endpoint();
        let chat_input = use_chat.then(|| prepare_freellmapi_chat_input(&req));

        for _ in 0..8 {
            let bearer = self.credential.bearer().await?;
            let resp = send_with_retries(
                || {
                    let mut rb = self.post_req(&url, req.session_id, &bearer);
                    if self.is_freellmapi() && !req.tools.is_empty() {
                        rb = rb.header("X-FreeLLM-Task-Type", "code");
                    }
                    if let Some(chat_items) = &chat_input {
                        // FreeLLMApi only enforces `supports_tools == true` when `tools` is non-empty,
                        // so include a non-callable dummy tool + `tool_choice: none` on tool-free turns.
                        let (wire_tools, wire_choice) = if !req.tools.is_empty() {
                            (req.tools, req.tool_choice.as_ref().map(ChatToolChoice::from))
                        } else {
                            (freellmapi_dummy_tools(), Some(ChatToolChoice::None))
                        };
                        let chat_tools: Vec<ChatToolDefinition<'_>> =
                            wire_tools.iter().map(ChatToolDefinition::from).collect();
                        rb.json(&ChatCompletionsReq {
                            model: req.model,
                            messages: build_chat_messages(chat_items),
                            tools: Some(chat_tools),
                            tool_choice: wire_choice,
                            max_tokens: req.max_output_tokens,
                            temperature: 0.2,
                            stream: use_stream,
                            prompt_cache_key: cache_key.as_deref(),
                        })
                    } else {
                        rb.json(&ResponsesApiReq {
                            model: req.model,
                            instructions: req.instructions,
                            input: req.input,
                            tools: (!req.tools.is_empty()).then_some(req.tools),
                            tool_choice: (!req.tools.is_empty())
                                .then_some(req.tool_choice.as_ref())
                                .flatten(),
                            max_output_tokens: req.max_output_tokens,
                            temperature: 0.2,
                            store: false,
                            stream: use_stream,
                            cache_control: send_cc.then_some(CacheControl {
                                r#type: "ephemeral",
                            }),
                            prompt_cache_key: cache_key.as_deref(),
                        })
                    }
                },
                &format!("{} ({})", self.provider_name(), req.model),
                &RETRY_BACKOFFS_SECS,
            )
            .await?;

            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                let lo = body.to_ascii_lowercase();
                if matches!(status.as_u16(), 401 | 403)
                    && self.credential.is_oauth()
                    && !oauth_refreshed
                {
                    oauth_refreshed = true;
                    self.credential.force_refresh().await?;
                    continue;
                }
                if status.as_u16() == 400 && use_stream && lo.contains("stream") {
                    self.stream_unsupported
                        .lock()
                        .unwrap()
                        .insert(req.model.to_string());
                    use_stream = false;
                    continue;
                }
                if status.as_u16() == 400 && send_cc && lo.contains("cache_control") {
                    self.cache_ctrl_unsupported
                        .lock()
                        .unwrap()
                        .insert(req.model.to_string());
                    send_cc = false;
                    continue;
                }
                return Err(anyhow!(
                    "{} HTTP {status} for {}: {body}",
                    self.provider_name(),
                    req.model
                ));
            }

            let routed_via = resp
                .headers()
                .get("x-routed-via")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let parsed_outcome = if use_chat {
                read_streaming_payload::<SseChatState>(resp, req.on_text_delta.as_ref())
                    .await
                    .map(|r| r.map(|(p, em)| (chat_resp_to_model_response(p, req.model), em)))
            } else {
                read_streaming_payload::<SseResponsesState>(resp, req.on_text_delta.as_ref())
                    .await
                    .map(|r| r.map(|(p, em)| (responses_resp_to_model_response(p, req.model), em)))
            };

            let (model_res, emitted_deltas) = match parsed_outcome {
                Ok(Ok(pair)) => pair,
                Ok(Err(_)) | Err(_) if body_retries < 5 => {
                    const BODY_BACKOFFS: [u64; 5] = [2, 4, 8, 12, 16];
                    let delay = BODY_BACKOFFS[body_retries.min(BODY_BACKOFFS.len() - 1)];
                    body_retries += 1;
                    tokio::time::sleep(Duration::from_secs(delay)).await;
                    continue;
                }
                Ok(Err((e, raw_preview))) => {
                    let kind = if use_chat { "Chat" } else { "Responses" };
                    let preview: String = raw_preview.chars().take(200).collect();
                    return Err(anyhow!(
                        "parse {} {kind} payload: {e} (body: {preview})",
                        self.provider_name()
                    ));
                }
                Err(e) => return Err(anyhow!("read {} response body: {e}", self.provider_name())),
            };

            let mut model_resp = match model_res {
                Ok(r) => r,
                Err(_) if body_retries < 3 => {
                    body_retries += 1;
                    tokio::time::sleep(Duration::from_secs(body_retries as u64 * 2)).await;
                    continue;
                }
                Err(err_val) => {
                    return Err(anyhow!(
                        "{} 200 error body for {}: {err_val}",
                        self.provider_name(),
                        req.model
                    ));
                }
            };
            if model_resp.routed_model.is_none() {
                model_resp.routed_model = routed_via;
            }

            if !emitted_deltas && let Some(cb) = &req.on_text_delta {
                let fallback_txt = model_resp.output_text();
                if !fallback_txt.is_empty() {
                    cb(&fallback_txt);
                }
            }
            return Ok(model_resp);
        }

        Err(anyhow!(
            "{} request to {} failed after schema fallback",
            self.provider_name(),
            req.model
        ))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        self.load_catalog().await.get(model).copied()
    }

    async fn decide_batch(
        &self,
        model: &str,
        state: Value,
        questions: &[DecisionChoice<'_>],
        session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> {
        validate_model_id(model)?;
        if self.credential_is_empty() {
            return Err(self.empty_key_error());
        }
        if questions.is_empty() {
            return Ok(Some(DecisionBatch::default()));
        }
        let ep = self.decisions_endpoint();
        let bearer = self.credential.bearer().await?;
        let byte_limit = self.is_freellmapi().then_some(MAX_FREELLMAPI_DECISION_BYTES);
        let state = if let Some(limit) = byte_limit {
            let max_single_q = questions
                .iter()
                .map(question_json_bytes)
                .max()
                .unwrap_or(512);
            let max_state_bytes = limit.saturating_sub(max_single_q + 160).max(1_024);
            compact_json_state_to_bytes(&state, max_state_bytes)
        } else {
            state
        };
        let state_bytes = serde_json::to_vec(&state).map(|b| b.len()).unwrap_or(0);
        let chunks = pack_decision_chunks(questions, state_bytes, byte_limit);
        if chunks.len() == 1 {
            return self
                .decide_batch_chunk(model, &state, chunks[0], session_id, &ep, &bearer)
                .await;
        }
        let futs = chunks
            .into_iter()
            .map(|chunk| self.decide_batch_chunk(model, &state, chunk, session_id, &ep, &bearer));
        let results = join_all(futs).await;
        let mut merged = HashMap::with_capacity(questions.len());
        let mut routed_model = None;
        for res in results {
            let Some(part) = res? else {
                return Ok(None);
            };
            if routed_model.is_none() {
                routed_model = part.routed_model;
            }
            merged.extend(part.scores);
        }
        Ok(Some(DecisionBatch { scores: merged, routed_model }))
    }
}

// --- Test-Only Mock Client (Excluded from Release Builds) ---

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub model: String,
    pub instructions: Option<String>,
    pub input: Vec<ResponseItem>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>,
    pub session_id: Option<String>,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)]
pub struct MockReply(pub Vec<ResponseItem>);

#[cfg(any(test, feature = "test-support"))]
impl From<&str> for MockReply {
    fn from(s: &str) -> Self {
        Self(vec![ResponseItem::assistant(s)])
    }
}

#[cfg(any(test, feature = "test-support"))]
impl From<String> for MockReply {
    fn from(s: String) -> Self {
        Self(vec![ResponseItem::assistant(s)])
    }
}

#[cfg(any(test, feature = "test-support"))]
impl From<ResponseItem> for MockReply {
    fn from(it: ResponseItem) -> Self {
        Self(vec![it])
    }
}

#[cfg(any(test, feature = "test-support"))]
impl From<Vec<ResponseItem>> for MockReply {
    fn from(its: Vec<ResponseItem>) -> Self {
        Self(its)
    }
}

#[cfg(any(test, feature = "test-support"))]
type GuardMapResult = std::result::Result<Option<HashMap<String, f32>>, String>;

#[cfg(any(test, feature = "test-support"))]
pub struct MockLlmClient {
    responses: Mutex<VecDeque<MockReply>>,
    decisions: Mutex<VecDeque<(bool, f32)>>,
    guard_maps: Mutex<VecDeque<GuardMapResult>>,
    guard_maps_for: Mutex<HashMap<String, VecDeque<GuardMapResult>>>,
    default_guard_score: Mutex<Option<f32>>,
    calls: Mutex<Vec<RecordedCall>>,
}

#[cfg(any(test, feature = "test-support"))]
impl MockLlmClient {
    pub fn new<I, R>(responses: I) -> Self
    where
        I: IntoIterator<Item = R>,
        R: Into<MockReply>,
    {
        Self {
            responses: Mutex::new(responses.into_iter().map(Into::into).collect()),
            decisions: Mutex::new(VecDeque::new()),
            guard_maps: Mutex::new(VecDeque::new()),
            guard_maps_for: Mutex::new(HashMap::new()),
            default_guard_score: Mutex::new(Some(0.95)),
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn with_decisions<I: IntoIterator<Item = (bool, f32)>>(self, items: I) -> Self {
        *self.decisions.lock().unwrap() = items.into_iter().collect();
        self
    }

    /// Queues exact per-failure-mode probability maps (or `Ok(None)` / `Err(msg)`) for `:tool_guard:` calls.
    pub fn with_guard_maps<I: IntoIterator<Item = Result<Option<HashMap<String, f32>>, String>>>(
        self,
        items: I,
    ) -> Self {
        *self.guard_maps.lock().unwrap() = items.into_iter().collect();
        self
    }

    /// Queues per-tool-guard responses scoped to `:tool_guard:` session IDs containing `session_substr`.
    pub fn with_guard_maps_for<I: IntoIterator<Item = Result<Option<HashMap<String, f32>>, String>>>(
        self,
        session_substr: impl Into<String>,
        items: I,
    ) -> Self {
        self.guard_maps_for
            .lock()
            .unwrap()
            .insert(session_substr.into(), items.into_iter().collect());
        self
    }

    /// Overrides the fallback Noul score for `:tool_guard:` calls (`None` forces LLM `record_guard_verdict` fallback).
    pub fn with_default_guard_score(self, score: Option<f32>) -> Self {
        *self.default_guard_score.lock().unwrap() = score;
        self
    }

    pub fn recorded_calls(&self) -> Vec<RecordedCall> {
        self.calls.lock().unwrap().clone()
    }
}

#[cfg(any(test, feature = "test-support"))]
#[async_trait]
impl LlmClient for MockLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        validate_model_id(req.model)?;
        self.calls.lock().unwrap().push(RecordedCall {
            model: req.model.to_string(),
            instructions: req.instructions.map(str::to_string),
            input: req.input.to_vec(),
            tools: req.tools.to_vec(),
            tool_choice: req.tool_choice.clone(),
            max_output_tokens: req.max_output_tokens,
            session_id: req.session_id.map(str::to_string),
        });
        let next = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?;
        let input_tokens = req.input.iter().map(|m| m.estimated_tokens() as u32).sum();
        let output_tokens = next.0.iter().map(|m| m.estimated_tokens() as u32).sum();
        Ok(ModelResponse {
            output: next.0,
            input_tokens,
            cached_tokens: 0,
            output_tokens,
            reasoning_tokens: 0,
            cost_usd: 0.0,
            model: req.model.to_string(),
            routed_model: None,
            incomplete_reason: None,
        })
    }

    async fn decide_batch(
        &self,
        _model: &str,
        _state: Value,
        questions: &[DecisionChoice<'_>],
        session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> {
        let is_guard = session_id.is_some_and(|s| s.contains(":tool_guard:"));
        if is_guard {
            if let Some(sid) = session_id {
                let mut scoped = self.guard_maps_for.lock().unwrap();
                for (sub, q) in scoped.iter_mut() {
                    if sid.contains(sub.as_str())
                        && let Some(next) = q.pop_front()
                    {
                        return next.map(|o| o.map(DecisionBatch::from_scores)).map_err(|e| anyhow!(e));
                    }
                }
            }
            if let Some(next) = self.guard_maps.lock().unwrap().pop_front() {
                return next.map(|o| o.map(DecisionBatch::from_scores)).map_err(|e| anyhow!(e));
            }
            if let Some(p) = *self.default_guard_score.lock().unwrap() {
                return Ok(Some(DecisionBatch::from_scores(
                    questions.iter().map(|q| (q.id.to_string(), p)).collect(),
                )));
            }
            return Ok(None);
        }
        Ok(self.decisions.lock().unwrap().pop_front().map(|(_, p)| {
            DecisionBatch::from_scores(
                questions
                    .iter()
                    .map(|q| (q.id.to_string(), p))
                    .collect(),
            )
        }))
    }
}

pub fn compact_cache_key(session_id: &str) -> String {
    if session_id.len() <= 64 {
        session_id.to_string()
    } else {
        format!(
            "mochi-{}",
            &blake3::hash(session_id.as_bytes()).to_hex()[..32]
        )
    }
}
