use crate::config::{DEFAULT_OPENROUTER_URL, validate_model_id};
pub use crate::openai_types::{
    MessageRole, ModelCaps, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest,
    ToolChoice, ToolDefinition,
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::OnceCell;

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse>;
    async fn model_caps(&self, _model: &str) -> Option<ModelCaps> { None }
    async fn model_context_window(&self, model: &str) -> Option<usize> {
        self.model_caps(model).await.map(|c| c.context_length).filter(|&n| n > 0)
    }
    /// Queries OpenRouter's System-One Decisions API (`POST /api/alpha/decisions`, `type: "noul"`).
    /// Returns `Ok(Some((passed, probability)))` when supported, or `Ok(None)` to use the LLM fallback.
    async fn decide_noul(&self, _model: &str, _state: Value, _instructions: &str, _true_crit: &str, _false_crit: &str) -> Result<Option<(bool, f32)>> {
        Ok(None)
    }
}

pub struct OpenRouterClient {
    http: Client, api_key: String, endpoint: String,
    caps_cache: OnceCell<HashMap<String, ModelCaps>>, cache_ctrl_unsupported: Mutex<HashSet<String>>,
}

impl OpenRouterClient {
    pub fn new(api_key: impl Into<String>) -> Self { Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL) }
    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        let http = Client::builder().timeout(std::time::Duration::from_secs(120)).build().unwrap_or_default();
        Self { http, api_key: api_key.into(), endpoint: endpoint.into(), caps_cache: OnceCell::new(), cache_ctrl_unsupported: Mutex::new(HashSet::new()) }
    }
    fn models_endpoint(&self) -> String {
        for suffix in ["/responses", "/chat/completions"] { if let Some(p) = self.endpoint.strip_suffix(suffix) { return format!("{p}/models"); } }
        "https://openrouter.ai/api/v1/models".into()
    }
    fn decisions_endpoint(&self) -> String {
        for suffix in ["/v1/responses", "/v1/chat/completions"] { if let Some(p) = self.endpoint.strip_suffix(suffix) { return format!("{p}/alpha/decisions"); } }
        "https://openrouter.ai/api/alpha/decisions".into()
    }

    async fn load_catalog(&self) -> &HashMap<String, ModelCaps> {
        self.caps_cache.get_or_init(|| async {
            let mut out = HashMap::new();
            if let Ok(resp) = self.http.get(self.models_endpoint()).timeout(Duration::from_secs(5)).send().await
                && resp.status().is_success()
                && let Ok(parsed) = resp.json::<OpenRouterModelsResp>().await
            {
                for m in parsed.data {
                    let pricing = m.pricing.unwrap_or_default();
                    let (p_in, p_cr) = (parse_price(pricing.prompt.as_deref()), parse_price(pricing.input_cache_read.as_deref()));
                    let cache_read_ratio = match (p_in, p_cr) {
                        (Some(i), Some(c)) if i > 0.0 && c > 0.0 => ((c / i) as f32).clamp(0.05, 0.95), _ => 0.15,
                    };
                    out.insert(m.id, ModelCaps {
                        context_length: m.context_length.unwrap_or(0),
                        supports_cache_write: parse_price(pricing.input_cache_write.as_deref()).is_some_and(|v| v > 0.0),
                        supports_cache_read: p_cr.is_some_and(|v| v > 0.0),
                        supports_tools: m.supported_parameters.iter().any(|p| p == "tools"),
                        cache_read_ratio,
                    });
                }
            }
            out
        }).await
    }

    /// Dynamically enables top-level `cache_control: {"type": "ephemeral"}` from `/api/v1/models`
    /// (`pricing.input_cache_write > 0`) for ALL explicit-cache models, with runtime 400 downgrade.
    pub fn should_send_cache_control(&self, model: &str, caps: Option<ModelCaps>) -> bool {
        if self.cache_ctrl_unsupported.lock().unwrap().contains(model) { return false; }
        match caps { Some(c) => c.supports_cache_write, None => model.starts_with("anthropic/") || model.starts_with("qwen/") }
    }
}
fn parse_price(raw: Option<&str>) -> Option<f64> { raw.and_then(|s| s.parse::<f64>().ok()) }

#[derive(Deserialize)]
struct OpenRouterModelsResp { #[serde(default)] data: Vec<OpenRouterModelInfo> }
#[derive(Deserialize)]
struct OpenRouterModelInfo {
    id: String, #[serde(default)] context_length: Option<usize>,
    #[serde(default)] pricing: Option<OpenRouterPricing>, #[serde(default)] supported_parameters: Vec<String>,
}
#[derive(Deserialize, Default)]
struct OpenRouterPricing { #[serde(default)] prompt: Option<String>, #[serde(default)] input_cache_read: Option<String>, #[serde(default)] input_cache_write: Option<String> }

#[derive(Serialize)] struct CacheControl { r#type: &'static str }
#[derive(Serialize)]
struct ResponsesApiReq<'a> {
    model: &'a str, #[serde(skip_serializing_if = "Option::is_none")] instructions: Option<&'a str>,
    input: &'a [ResponseItem], #[serde(skip_serializing_if = "Option::is_none")] tools: Option<&'a [ToolDefinition]>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")] max_output_tokens: Option<u32>,
    temperature: f32, store: bool, #[serde(skip_serializing_if = "Option::is_none")] cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")] prompt_cache_key: Option<&'a str>,
}
#[derive(Deserialize)] struct ResponsesApiResp { #[serde(default)] output: Vec<Value>, #[serde(default)] usage: Option<ResponsesUsage>, #[serde(default)] model: Option<String> }
#[derive(Deserialize, Default)] struct ResponsesUsage { #[serde(default)] input_tokens: u32, #[serde(default)] output_tokens: u32, #[serde(default)] input_tokens_details: Option<InputTokensDetails>, #[serde(default)] cost: Option<f64> }
#[derive(Deserialize, Default)] struct InputTokensDetails { #[serde(default)] cached_tokens: u32 }

fn parse_output_items(raw_items: Vec<Value>) -> Vec<ResponseItem> {
    let mut out = Vec::with_capacity(raw_items.len());
    for v in raw_items {
        match v.get("type").and_then(Value::as_str).unwrap_or("") {
            "function_call" => {
                let call_id = v.get("call_id").or_else(|| v.get("id")).and_then(Value::as_str).unwrap_or("call_0").to_string();
                let name = v.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                let arguments = match v.get("arguments") { Some(Value::String(s)) => s.clone(), Some(other) => other.to_string(), None => "{}".into() };
                if !name.is_empty() { out.push(ResponseItem::FunctionCall { call_id, name, arguments }); }
            }
            "reasoning" => out.push(ResponseItem::Reasoning {
                id: v.get("id").and_then(Value::as_str).map(str::to_string),
                summary: v.get("summary").and_then(Value::as_array).cloned().unwrap_or_default(),
                content: v.get("content").and_then(Value::as_array).cloned(),
                encrypted_content: v.get("encrypted_content").and_then(Value::as_str).map(str::to_string),
            }),
            "message" => {
                let role = match v.get("role").and_then(Value::as_str).unwrap_or("assistant") { "user" => MessageRole::User, "developer" | "system" => MessageRole::Developer, _ => MessageRole::Assistant };
                let content = match v.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(arr)) => arr.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""),
                    _ => String::new(),
                };
                out.push(ResponseItem::Message { role, content });
            }
            _ => {}
        }
    }
    out
}

#[async_trait]
impl LlmClient for OpenRouterClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        validate_model_id(req.model)?;
        if self.api_key.trim().is_empty() { return Err(anyhow!("OPENROUTER_API_KEY is empty")); }
        let caps = self.model_caps(req.model).await;
        let mut send_cc = self.should_send_cache_control(req.model, caps);
        let mut tc_override: Option<ToolChoice> = None;
        let backoffs = [1_u64, 2_u64, 4_u64];
        for attempt in 0..=backoffs.len() {
            let payload = ResponsesApiReq {
                model: req.model, instructions: req.instructions, input: req.input,
                tools: (!req.tools.is_empty()).then_some(req.tools),
                tool_choice: (!req.tools.is_empty()).then_some(tc_override.as_ref().or(req.tool_choice.as_ref())).flatten(),
                max_output_tokens: req.max_output_tokens, temperature: 0.2, store: false,
                cache_control: send_cc.then_some(CacheControl { r#type: "ephemeral" }),
                prompt_cache_key: req.session_id,
            };
            let mut http_req = self.http.post(&self.endpoint)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi")
                .header("X-Title", "Mochi");
            if let Some(sid) = req.session_id { http_req = http_req.header("x-session-id", sid); }
            let resp = http_req.json(&payload).send().await.with_context(|| format!("OpenRouter Responses request to {}", self.endpoint))?;
            let status = resp.status();
            if status.as_u16() == 429 && attempt < backoffs.len() { tokio::time::sleep(Duration::from_secs(backoffs[attempt])).await; continue; }
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                let lo = body.to_ascii_lowercase();
                if status.as_u16() == 400 && send_cc && lo.contains("cache_control") { self.cache_ctrl_unsupported.lock().unwrap().insert(req.model.to_string()); send_cc = false; continue; }
                if status.as_u16() == 400 && tc_override.is_none() && lo.contains("tool_choice") { tc_override = Some(ToolChoice::Auto); continue; }
                return Err(anyhow!("OpenRouter HTTP {status} for {}: {body}", req.model));
            }
            let parsed: ResponsesApiResp = resp.json().await.context("parse OpenRouter Responses JSON")?;
            let usage = parsed.usage.unwrap_or_default();
            return Ok(ModelResponse {
                output: parse_output_items(parsed.output), input_tokens: usage.input_tokens,
                cached_tokens: usage.input_tokens_details.map(|d| d.cached_tokens).unwrap_or(0),
                output_tokens: usage.output_tokens, cost_usd: usage.cost.unwrap_or(0.0),
                model: parsed.model.unwrap_or_else(|| req.model.to_string()),
            });
        }
        Err(anyhow!("OpenRouter rate-limited (HTTP 429) after retries"))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.load_catalog().await.get(model).copied() }

    async fn decide_noul(&self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str) -> Result<Option<(bool, f32)>> {
        validate_model_id(model)?;
        if self.api_key.trim().is_empty() { return Err(anyhow!("OPENROUTER_API_KEY is empty")); }
        let payload = serde_json::json!({
            "model": model, "state": state,
            "questions": { "verdict": { "type": "noul", "instructions": instructions, "criteria": { "true": true_crit, "false": false_crit } } }
        });
        let resp = self.http.post(self.decisions_endpoint())
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi").header("X-Title", "Mochi")
            .json(&payload).send().await.context("OpenRouter Decisions API request")?;
        if !resp.status().is_success() {
            return Err(anyhow!("OpenRouter Decisions HTTP {} for {model}: {}", resp.status(), resp.text().await.unwrap_or_default()));
        }
        let val: Value = resp.json().await.context("parse OpenRouter Decisions JSON")?;
        let prob = val.pointer("/answers/verdict/noul").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing answers.verdict.noul in {val}"))? as f32;
        Ok(Some((prob >= 0.5, prob)))
    }
}

#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub model: String, pub instructions: Option<String>, pub input: Vec<ResponseItem>,
    pub tools: Vec<ToolDefinition>, pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>, pub session_id: Option<String>,
}

#[derive(Debug, Clone)] pub struct MockReply(pub Vec<ResponseItem>);
impl From<&str> for MockReply { fn from(s: &str) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
impl From<String> for MockReply { fn from(s: String) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
impl From<ResponseItem> for MockReply { fn from(it: ResponseItem) -> Self { Self(vec![it]) } }
impl From<Vec<ResponseItem>> for MockReply { fn from(its: Vec<ResponseItem>) -> Self { Self(its) } }

pub struct MockLlmClient { responses: Mutex<VecDeque<MockReply>>, decisions: Mutex<VecDeque<(bool, f32)>>, calls: Mutex<Vec<RecordedCall>> }

impl MockLlmClient {
    pub fn new<I, R>(responses: I) -> Self where I: IntoIterator<Item = R>, R: Into<MockReply> {
        Self { responses: Mutex::new(responses.into_iter().map(Into::into).collect()), decisions: Mutex::new(VecDeque::new()), calls: Mutex::new(Vec::new()) }
    }
    pub fn with_decisions<I: IntoIterator<Item = (bool, f32)>>(self, items: I) -> Self {
        *self.decisions.lock().unwrap() = items.into_iter().collect(); self
    }
    pub fn recorded_calls(&self) -> Vec<RecordedCall> { self.calls.lock().unwrap().clone() }
}

#[async_trait]
impl LlmClient for MockLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        validate_model_id(req.model)?;
        self.calls.lock().unwrap().push(RecordedCall {
            model: req.model.to_string(), instructions: req.instructions.map(str::to_string),
            input: req.input.to_vec(), tools: req.tools.to_vec(), tool_choice: req.tool_choice.clone(),
            max_output_tokens: req.max_output_tokens, session_id: req.session_id.map(str::to_string),
        });
        let next = self.responses.lock().unwrap().pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?;
        let input_tokens = req.input.iter().map(|m| m.estimated_tokens() as u32).sum();
        let output_tokens = next.0.iter().map(|m| m.estimated_tokens() as u32).sum();
        Ok(ModelResponse { output: next.0, input_tokens, cached_tokens: 0, output_tokens, cost_usd: 0.0, model: req.model.to_string() })
    }
    async fn decide_noul(&self, _model: &str, _state: Value, _instructions: &str, _t: &str, _f: &str) -> Result<Option<(bool, f32)>> {
        Ok(self.decisions.lock().unwrap().pop_front())
    }
}
