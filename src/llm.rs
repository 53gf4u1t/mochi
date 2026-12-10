use crate::config::{DEFAULT_OPENROUTER_URL, validate_model_id};
pub use crate::openai_types::{
    ChatMessage, ChatRequest, ChatResponse, FunctionCall, FunctionDef, ModelCaps, ResourceMeter,
    Role, ToolCall, ToolChoice, ToolDefinition,
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::OnceCell;

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn chat(&self, req: ChatRequest<'_>) -> Result<ChatResponse>;
    async fn model_caps(&self, _model: &str) -> Option<ModelCaps> { None }
    async fn model_context_window(&self, model: &str) -> Option<usize> {
        self.model_caps(model).await.map(|c| c.context_length).filter(|&n| n > 0)
    }
}

pub struct OpenRouterClient {
    http: Client,
    api_key: String,
    endpoint: String,
    caps_cache: OnceCell<HashMap<String, ModelCaps>>,
    cache_ctrl_unsupported: Mutex<HashSet<String>>,
}

impl OpenRouterClient {
    pub fn new(api_key: impl Into<String>) -> Self { Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL) }
    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            http: Client::new(), api_key: api_key.into(), endpoint: endpoint.into(),
            caps_cache: OnceCell::new(), cache_ctrl_unsupported: Mutex::new(HashSet::new()),
        }
    }

    fn models_endpoint(&self) -> String {
        self.endpoint.strip_suffix("/chat/completions")
            .map(|p| format!("{p}/models"))
            .unwrap_or_else(|| "https://openrouter.ai/api/v1/models".into())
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
                    let caps = ModelCaps {
                        context_length: m.context_length.unwrap_or(0),
                        supports_cache_write: parse_pos_price(pricing.input_cache_write.as_deref()),
                        supports_cache_read: parse_pos_price(pricing.input_cache_read.as_deref()),
                        supports_tools: m.supported_parameters.iter().any(|p| p == "tools"),
                    };
                    out.insert(m.id, caps);
                }
            }
            out
        }).await
    }

    /// Decides whether to send OpenRouter's top-level `cache_control: {"type": "ephemeral"}`
    /// dynamically from `/api/v1/models` (`pricing.input_cache_write > 0`) for ALL explicit-cache
    /// models (Anthropic, Qwen, Gemini explicit, Bedrock, etc.), with offline fallback and
    /// runtime downgrade if an upstream rejects `cache_control`.
    pub fn should_send_cache_control(&self, model: &str, caps: Option<ModelCaps>) -> bool {
        if self.cache_ctrl_unsupported.lock().unwrap().contains(model) { return false; }
        match caps {
            Some(c) => c.supports_cache_write,
            None => model.starts_with("anthropic/") || model.starts_with("qwen/"),
        }
    }
}

fn parse_pos_price(raw: Option<&str>) -> bool {
    raw.and_then(|s| s.parse::<f64>().ok()).is_some_and(|v| v > 0.0)
}

#[derive(Deserialize)]
struct OpenRouterModelsResp { #[serde(default)] data: Vec<OpenRouterModelInfo> }
#[derive(Deserialize)]
struct OpenRouterModelInfo {
    id: String,
    #[serde(default)] context_length: Option<usize>,
    #[serde(default)] pricing: Option<OpenRouterPricing>,
    #[serde(default)] supported_parameters: Vec<String>,
}
#[derive(Deserialize, Default)]
struct OpenRouterPricing {
    #[serde(default)] input_cache_read: Option<String>,
    #[serde(default)] input_cache_write: Option<String>,
}

#[derive(Serialize)]
struct CacheControl { r#type: &'static str }

#[derive(Serialize)]
struct OpenRouterReq<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")] tools: Option<&'a [ToolDefinition]>,
    #[serde(skip_serializing_if = "Option::is_none")] tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")] max_tokens: Option<u32>,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")] cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")] prompt_cache_key: Option<&'a str>,
}

#[derive(Deserialize)]
struct OpenRouterResp {
    choices: Vec<OpenRouterChoice>,
    #[serde(default)] usage: Option<OpenRouterUsage>,
    #[serde(default)] model: Option<String>,
}
#[derive(Deserialize)]
struct OpenRouterChoice { message: OpenRouterMsg }
#[derive(Deserialize)]
struct OpenRouterMsg {
    #[serde(default)] content: Option<String>,
    #[serde(default)] tool_calls: Option<Vec<ToolCall>>,
}
#[derive(Deserialize, Default)]
struct OpenRouterUsage {
    #[serde(default)] prompt_tokens: u32,
    #[serde(default)] completion_tokens: u32,
    #[serde(default)] prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)] cost: Option<f64>,
}
#[derive(Deserialize, Default)]
struct PromptTokensDetails { #[serde(default)] cached_tokens: u32 }

#[async_trait]
impl LlmClient for OpenRouterClient {
    async fn chat(&self, req: ChatRequest<'_>) -> Result<ChatResponse> {
        validate_model_id(req.model)?;
        if self.api_key.trim().is_empty() { return Err(anyhow!("OPENROUTER_API_KEY is empty")); }
        let caps = self.model_caps(req.model).await;
        let mut send_cc = self.should_send_cache_control(req.model, caps);
        let backoffs = [1_u64, 2_u64];

        for attempt in 0..=backoffs.len() {
            let payload = OpenRouterReq {
                model: req.model,
                messages: req.messages,
                tools: (!req.tools.is_empty()).then_some(req.tools),
                tool_choice: (!req.tools.is_empty()).then_some(req.tool_choice.as_ref()).flatten(),
                max_tokens: req.max_tokens,
                temperature: 0.2,
                cache_control: send_cc.then_some(CacheControl { r#type: "ephemeral" }),
                prompt_cache_key: req.session_id,
            };
            let mut http_req = self.http.post(&self.endpoint)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi")
                .header("X-Title", "Mochi");
            if let Some(sid) = req.session_id { http_req = http_req.header("x-session-id", sid); }
            let resp = http_req.json(&payload).send().await
                .with_context(|| format!("OpenRouter request to {}", self.endpoint))?;

            let status = resp.status();
            if status.as_u16() == 429 && attempt < backoffs.len() {
                tokio::time::sleep(Duration::from_secs(backoffs[attempt])).await;
                continue;
            }
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                if status.as_u16() == 400 && send_cc && body.to_ascii_lowercase().contains("cache_control") {
                    self.cache_ctrl_unsupported.lock().unwrap().insert(req.model.to_string());
                    send_cc = false;
                    continue;
                }
                return Err(anyhow!("OpenRouter HTTP {status} for {}: {body}", req.model));
            }
            let parsed: OpenRouterResp = resp.json().await.context("parse OpenRouter JSON")?;
            let msg = parsed.choices.into_iter().next().map(|c| c.message);
            let content = msg.as_ref().and_then(|m| m.content.clone()).unwrap_or_default();
            let tool_calls = msg.and_then(|m| m.tool_calls).unwrap_or_default();
            let usage = parsed.usage.unwrap_or_default();
            let cached_tokens = usage.prompt_tokens_details.map(|d| d.cached_tokens).unwrap_or(0);
            return Ok(ChatResponse {
                content, tool_calls, prompt_tokens: usage.prompt_tokens, cached_tokens,
                completion_tokens: usage.completion_tokens, cost_usd: usage.cost.unwrap_or(0.0),
                model: parsed.model.unwrap_or_else(|| req.model.to_string()),
            });
        }
        Err(anyhow!("OpenRouter rate-limited (HTTP 429) after retries"))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        self.load_catalog().await.get(model).copied()
    }
}

#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: Option<ToolChoice>,
    pub max_tokens: Option<u32>,
    pub session_id: Option<String>,
}

#[derive(Debug, Clone)]
pub enum MockReply {
    Text(String),
    ToolCalls(Vec<ToolCall>),
}

impl From<&str> for MockReply { fn from(s: &str) -> Self { Self::Text(s.to_string()) } }
impl From<String> for MockReply { fn from(s: String) -> Self { Self::Text(s) } }
impl From<ToolCall> for MockReply { fn from(tc: ToolCall) -> Self { Self::ToolCalls(vec![tc]) } }
impl From<Vec<ToolCall>> for MockReply { fn from(tcs: Vec<ToolCall>) -> Self { Self::ToolCalls(tcs) } }

pub struct MockLlmClient { responses: Mutex<VecDeque<MockReply>>, calls: Mutex<Vec<RecordedCall>> }

impl MockLlmClient {
    pub fn new<I, R>(responses: I) -> Self where I: IntoIterator<Item = R>, R: Into<MockReply> {
        Self { responses: Mutex::new(responses.into_iter().map(Into::into).collect()), calls: Mutex::new(Vec::new()) }
    }
    pub fn recorded_calls(&self) -> Vec<RecordedCall> { self.calls.lock().unwrap().clone() }
}

#[async_trait]
impl LlmClient for MockLlmClient {
    async fn chat(&self, req: ChatRequest<'_>) -> Result<ChatResponse> {
        validate_model_id(req.model)?;
        self.calls.lock().unwrap().push(RecordedCall {
            model: req.model.to_string(), messages: req.messages.to_vec(), tools: req.tools.to_vec(),
            tool_choice: req.tool_choice.clone(), max_tokens: req.max_tokens, session_id: req.session_id.map(str::to_string),
        });
        let next = self.responses.lock().unwrap().pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?;
        let (content, tool_calls) = match next {
            MockReply::Text(s) => (s, Vec::new()),
            MockReply::ToolCalls(tcs) => (String::new(), tcs),
        };
        let prompt_tokens = req.messages.iter().map(|m| m.estimated_tokens() as u32).sum();
        Ok(ChatResponse {
            prompt_tokens, cached_tokens: 0, completion_tokens: (content.len() / 4) as u32,
            cost_usd: 0.0, content, tool_calls, model: req.model.to_string(),
        })
    }
}
