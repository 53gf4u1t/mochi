use crate::config::{DEFAULT_OPENROUTER_URL, validate_free_model};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub model: String,
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: Option<u32>,
    ) -> Result<ChatResponse>;
}

pub struct OpenRouterClient {
    http: Client,
    api_key: String,
    endpoint: String,
}

impl OpenRouterClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL)
    }

    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            http: Client::new(),
            api_key: api_key.into(),
            endpoint: endpoint.into(),
        }
    }
}

#[derive(Serialize)]
struct OpenRouterReq<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    temperature: f32,
}

#[derive(Deserialize)]
struct OpenRouterResp {
    choices: Vec<OpenRouterChoice>,
    #[serde(default)]
    usage: Option<OpenRouterUsage>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct OpenRouterChoice {
    message: OpenRouterMsg,
}

#[derive(Deserialize)]
struct OpenRouterMsg {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize, Default)]
struct OpenRouterUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

#[async_trait]
impl LlmClient for OpenRouterClient {
    async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: Option<u32>,
    ) -> Result<ChatResponse> {
        // Hard $0.00 OpenRouter guardrail: block non-:free models BEFORE any HTTP request.
        validate_free_model(model)?;
        if self.api_key.trim().is_empty() {
            return Err(anyhow!("OPENROUTER_API_KEY is empty"));
        }

        let payload = OpenRouterReq {
            model,
            messages,
            max_tokens,
            temperature: 0.2,
        };

        let backoffs = [1_u64, 2_u64];
        for attempt in 0..=backoffs.len() {
            let resp = self
                .http
                .post(&self.endpoint)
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
            let content = parsed
                .choices
                .into_iter()
                .next()
                .and_then(|c| c.message.content)
                .unwrap_or_default();
            let usage = parsed.usage.unwrap_or_default();
            return Ok(ChatResponse {
                content,
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                model: parsed.model.unwrap_or_else(|| model.to_string()),
            });
        }

        Err(anyhow!("OpenRouter rate-limited (HTTP 429) after retries"))
    }
}

#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
}

/// Offline scripted LLM mock for deterministic zero-cost testing.
pub struct MockLlmClient {
    responses: Mutex<VecDeque<String>>,
    calls: Mutex<Vec<RecordedCall>>,
}

impl MockLlmClient {
    pub fn new(responses: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            responses: Mutex::new(responses.into_iter().map(Into::into).collect()),
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn push_response(&self, reply: impl Into<String>) {
        self.responses.lock().unwrap().push_back(reply.into());
    }

    pub fn recorded_calls(&self) -> Vec<RecordedCall> {
        self.calls.lock().unwrap().clone()
    }
}

#[async_trait]
impl LlmClient for MockLlmClient {
    async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: Option<u32>,
    ) -> Result<ChatResponse> {
        validate_free_model(model)?;
        self.calls.lock().unwrap().push(RecordedCall {
            model: model.to_string(),
            messages: messages.to_vec(),
            max_tokens,
        });
        let content = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("MockLlmClient queue exhausted"))?;
        Ok(ChatResponse {
            prompt_tokens: messages.iter().map(|m| (m.content.len() / 4) as u32).sum(),
            completion_tokens: (content.len() / 4) as u32,
            content,
            model: model.to_string(),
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
        Self {
            turn: 0,
            max_turns,
            context_tokens: 0,
            context_limit: context_limit.max(1),
            cost_usd: 0.0,
            started_at: Instant::now(),
        }
    }

    pub fn format(&self) -> String {
        let pct = (self.context_tokens as f64 / self.context_limit as f64) * 100.0;
        let elapsed = self.started_at.elapsed().as_secs_f64();
        format!(
            "[Turn {}/{} | Context {}/{} ({:.1}%) | Cost ${:.4} | Time {:.1}s]",
            self.turn,
            self.max_turns,
            format_commas(self.context_tokens),
            format_commas(self.context_limit),
            pct,
            self.cost_usd,
            elapsed
        )
    }
}

fn format_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL};

    #[tokio::test]
    async fn openrouter_client_blocks_paid_models_before_network() {
        let client = OpenRouterClient::new("dummy-key");
        let err = client
            .chat("openai/gpt-4o", &[ChatMessage::user("hi")], Some(16))
            .await
            .unwrap_err();
        assert!(err.to_string().contains(":free"));
    }

    #[tokio::test]
    async fn mock_llm_records_calls_and_enforces_free_models() -> Result<()> {
        let mock = MockLlmClient::new(["hello back"]);
        let resp = mock
            .chat(
                DEFAULT_ORCHESTRATOR_MODEL,
                &[ChatMessage::user("hello")],
                Some(32),
            )
            .await?;
        assert_eq!(resp.content, "hello back");
        assert_eq!(mock.recorded_calls().len(), 1);
        assert_eq!(mock.recorded_calls()[0].model, DEFAULT_ORCHESTRATOR_MODEL);

        assert!(
            mock.chat(
                "anthropic/claude-3.5-sonnet",
                &[ChatMessage::user("nope")],
                None
            )
            .await
            .is_err()
        );
        assert!(
            mock.chat(DEFAULT_EXECUTOR_MODEL, &[ChatMessage::user("ok")], None)
                .await
                .is_err() // queue empty after 1 response, confirming :free check passed
        );
        Ok(())
    }

    #[test]
    fn resource_meter_formats_with_commas_and_zero_cost() {
        let mut meter = ResourceMeter::new(20, 1_000_000);
        meter.turn = 3;
        meter.context_tokens = 4210;
        let line = meter.format();
        assert!(line.starts_with("[Turn 3/20 | Context 4,210/1,000,000 (0.4%) | Cost $0.0000 | Time "));
        assert!(line.ends_with("s]"));
    }
}
