use crate::config::{DEFAULT_OPENROUTER_URL, validate_model_id};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::OnceCell;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role { System, User, Assistant }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage { pub role: Role, pub content: String }

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self { Self { role: Role::System, content: content.into() } }
    pub fn user(content: impl Into<String>) -> Self { Self { role: Role::User, content: content.into() } }
    pub fn assistant(content: impl Into<String>) -> Self { Self { role: Role::Assistant, content: content.into() } }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub model: String,
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn chat(&self, model: &str, messages: &[ChatMessage], max_tokens: Option<u32>) -> Result<ChatResponse>;
    async fn model_context_window(&self, _model: &str) -> Option<usize> { None }
}

pub struct OpenRouterClient {
    http: Client,
    api_key: String,
    endpoint: String,
    model_ctx_cache: OnceCell<HashMap<String, usize>>,
}

impl OpenRouterClient {
    pub fn new(api_key: impl Into<String>) -> Self { Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL) }
    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self { http: Client::new(), api_key: api_key.into(), endpoint: endpoint.into(), model_ctx_cache: OnceCell::new() }
    }

    fn models_endpoint(&self) -> String {
        if let Some(prefix) = self.endpoint.strip_suffix("/chat/completions") {
            format!("{prefix}/models")
        } else {
            "https://openrouter.ai/api/v1/models".into()
        }
    }
}

#[derive(Deserialize)]
struct OpenRouterModelsResp { #[serde(default)] data: Vec<OpenRouterModelInfo> }
#[derive(Deserialize)]
struct OpenRouterModelInfo { id: String, #[serde(default)] context_length: Option<usize> }

#[derive(Serialize)]
struct CacheControl { r#type: &'static str }

#[derive(Serialize)]
struct OpenRouterReq<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")] max_tokens: Option<u32>,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")] cache_control: Option<CacheControl>,
}

/// Anthropic Claude models on OpenRouter require explicit `cache_control`; other providers
/// (OpenAI, Gemini, DeepSeek, Qwen, Nvidia) perform automatic implicit prefix caching.
pub fn needs_explicit_cache_control(model: &str) -> bool {
    model.starts_with("anthropic/")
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
struct OpenRouterMsg { #[serde(default)] content: Option<String> }
#[derive(Deserialize, Default)]
struct OpenRouterUsage {
    #[serde(default)] prompt_tokens: u32,
    #[serde(default)] completion_tokens: u32,
    #[serde(default)] cost: Option<f64>,
}

#[async_trait]
impl LlmClient for OpenRouterClient {
    async fn chat(&self, model: &str, messages: &[ChatMessage], max_tokens: Option<u32>) -> Result<ChatResponse> {
        validate_model_id(model)?;
        if self.api_key.trim().is_empty() {
            return Err(anyhow!("OPENROUTER_API_KEY is empty"));
        }
        let cache_control = needs_explicit_cache_control(model).then_some(CacheControl { r#type: "ephemeral" });
        let payload = OpenRouterReq { model, messages, max_tokens, temperature: 0.2, cache_control };
        let backoffs = [1_u64, 2_u64];
        for attempt in 0..=backoffs.len() {
            let resp = self.http.post(&self.endpoint)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi")
                .header("X-Title", "Mochi")
                .json(&payload)
                .send()
                .await
                .with_context(|| format!("OpenRouter request to {}", self.endpoint))?;

            let status = resp.status();
            if status.as_u16() == 429 && attempt < backoffs.len() {
                tokio::time::sleep(Duration::from_secs(backoffs[attempt])).await;
                continue;
            }
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                return Err(anyhow!("OpenRouter HTTP {status} for {model}: {body}"));
            }
            let parsed: OpenRouterResp = resp.json().await.context("parse OpenRouter JSON")?;
            let content = parsed.choices.into_iter().next().and_then(|c| c.message.content).unwrap_or_default();
            let usage = parsed.usage.unwrap_or_default();
            return Ok(ChatResponse {
                content,
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                cost_usd: usage.cost.unwrap_or(0.0),
                model: parsed.model.unwrap_or_else(|| model.to_string()),
            });
        }
        Err(anyhow!("OpenRouter rate-limited (HTTP 429) after retries"))
    }

    async fn model_context_window(&self, model: &str) -> Option<usize> {
        let map = self.model_ctx_cache.get_or_init(|| async {
            let mut out = HashMap::new();
            if let Ok(resp) = self.http.get(self.models_endpoint()).timeout(Duration::from_secs(5)).send().await
                && resp.status().is_success()
                && let Ok(parsed) = resp.json::<OpenRouterModelsResp>().await
            {
                for m in parsed.data {
                    if let Some(ctx) = m.context_length && ctx > 0 { out.insert(m.id, ctx); }
                }
            }
            out
        }).await;
        map.get(model).copied()
    }
}

#[derive(Debug, Clone)]
pub struct RecordedCall { pub model: String, pub messages: Vec<ChatMessage>, pub max_tokens: Option<u32> }

pub struct MockLlmClient { responses: Mutex<VecDeque<String>>, calls: Mutex<Vec<RecordedCall>> }

impl MockLlmClient {
    pub fn new(responses: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { responses: Mutex::new(responses.into_iter().map(Into::into).collect()), calls: Mutex::new(Vec::new()) }
    }
    pub fn recorded_calls(&self) -> Vec<RecordedCall> { self.calls.lock().unwrap().clone() }
}

#[async_trait]
impl LlmClient for MockLlmClient {
    async fn chat(&self, model: &str, messages: &[ChatMessage], max_tokens: Option<u32>) -> Result<ChatResponse> {
        validate_model_id(model)?;
        self.calls.lock().unwrap().push(RecordedCall { model: model.to_string(), messages: messages.to_vec(), max_tokens });
        let content = self.responses.lock().unwrap().pop_front().ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?;
        Ok(ChatResponse {
            prompt_tokens: messages.iter().map(|m| (m.content.len() / 4) as u32).sum(),
            completion_tokens: (content.len() / 4) as u32,
            cost_usd: 0.0, content, model: model.to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ResourceMeter {
    pub turn: usize,
    pub max_turns: usize,
    pub context_tokens: usize,
    pub context_limit: usize,
    pub cost_usd: f64,
    started_at: Instant,
}

impl ResourceMeter {
    pub fn new(max_turns: usize, context_limit: usize) -> Self {
        Self { turn: 0, max_turns, context_tokens: 0, context_limit: context_limit.max(1), cost_usd: 0.0, started_at: Instant::now() }
    }
    pub fn add_cost(&mut self, usd: f64) {
        if usd.is_finite() && usd > 0.0 { self.cost_usd += usd; }
    }
    pub fn format(&self) -> String {
        let pct = (self.context_tokens as f64 / self.context_limit as f64) * 100.0;
        let elapsed = self.started_at.elapsed().as_secs_f64();
        format!(
            "[Turn {}/{} | Context {}/{} ({:.1}%) | Cost ${:.4} | Time {:.1}s]",
            self.turn, self.max_turns, format_commas(self.context_tokens), format_commas(self.context_limit), pct, self.cost_usd, elapsed
        )
    }
}

fn format_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 { out.push(','); }
        out.push(ch);
    }
    out.chars().rev().collect()
}
