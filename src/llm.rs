use crate::auth::{AuthMaterial, ProviderCredential};
use crate::config::{DEFAULT_OPENCODE_DECISIONS_URL, DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENROUTER_DECISIONS_URL, DEFAULT_OPENROUTER_MODELS_URL, DEFAULT_OPENROUTER_URL, validate_model_id};
use crate::http_retry::{RETRY_BACKOFFS_SECS, send_with_retries};
pub use crate::openai_types::{
    MessageRole, ModelCaps, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest,
    ToolChoice, ToolDefinition,
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(any(test, feature = "test-support"))]
use std::collections::VecDeque;
use std::{collections::{HashMap, HashSet}, sync::Mutex};
use tokio::sync::OnceCell;

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse>;
    async fn model_caps(&self, _model: &str) -> Option<ModelCaps> { None }
    async fn model_context_window(&self, model: &str) -> Option<usize> {
        self.model_caps(model).await.map(|c| c.context_length).filter(|&n| n > 0)
    }
    /// Queries System-One / Decisions API with one or more `noul` questions in a single request.
    async fn decide_noul_batch(&self, _model: &str, _state: Value, _questions: &[(&str, &str, &str, &str)], _session_id: Option<&str>) -> Result<Option<HashMap<String, f32>>> {
        Ok(None)
    }
    /// Single-question convenience wrapper over `decide_noul_batch`.
    async fn decide_noul(&self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str, session_id: Option<&str>) -> Result<Option<(bool, f32)>> {
        Ok(self.decide_noul_batch(model, state, &[("verdict", instructions, true_crit, false_crit)], session_id).await?.and_then(|m| m.get("verdict").copied()).map(|p| (p >= 0.5, p)))
    }
}

pub struct ProviderClient {
    http: Client, credential: ProviderCredential, endpoint: String, decisions_override: Option<String>,
    caps_cache: OnceCell<HashMap<String, ModelCaps>>, cache_ctrl_unsupported: Mutex<HashSet<String>>,
}

impl ProviderClient {
    pub fn new(api_key: impl Into<String>) -> Self { Self::with_endpoint(api_key, DEFAULT_OPENROUTER_URL) }
    pub fn with_endpoint(api_key: impl Into<String>, endpoint: impl Into<String>) -> Self { Self::with_credential(ProviderCredential::api_key(api_key), endpoint) }
    pub fn with_credential(credential: ProviderCredential, endpoint: impl Into<String>) -> Self {
        Self { http: crate::fs_util::shared_http().clone(), credential, endpoint: endpoint.into(), decisions_override: None, caps_cache: OnceCell::new(), cache_ctrl_unsupported: Mutex::new(HashSet::new()) }
    }
    pub fn credential(&self) -> &ProviderCredential { &self.credential }
    pub fn with_decisions_endpoint(mut self, url: impl Into<String>) -> Self { self.decisions_override = Some(url.into()); self }
    fn is_opencode(&self) -> bool {
        url::Url::parse(&self.endpoint)
            .ok()
            .and_then(|u| u.host_str().map(|h| h.eq_ignore_ascii_case("opencode.ai") || h.to_ascii_lowercase().ends_with(".opencode.ai")))
            .unwrap_or(false)
    }
    fn provider_name(&self) -> &'static str { if self.is_opencode() { "OpenCode" } else { "OpenRouter" } }
    pub fn models_endpoint(&self) -> String {
        if self.is_opencode() { return DEFAULT_OPENCODE_MODELS_URL.into(); }
        for suffix in ["/responses", "/chat/completions"] { if let Some(p) = self.endpoint.strip_suffix(suffix) { return format!("{p}/models"); } }
        DEFAULT_OPENROUTER_MODELS_URL.into()
    }
    pub fn decisions_endpoint(&self) -> String {
        if let Some(ov) = &self.decisions_override { return ov.clone(); }
        if self.is_opencode() { return DEFAULT_OPENCODE_DECISIONS_URL.into(); }
        for suffix in ["/v1/responses", "/v1/chat/completions"] { if let Some(p) = self.endpoint.strip_suffix(suffix) { return format!("{p}/alpha/decisions"); } }
        DEFAULT_OPENROUTER_DECISIONS_URL.into()
    }

    fn post_req(&self, url: &str, session_id: Option<&str>, auth: &AuthMaterial) -> reqwest::RequestBuilder {
        let ck = session_id.map(compact_cache_key);
        let hsid = session_id.map(|s| if s.len() <= 256 { s } else { ck.as_deref().unwrap_or(s) });
        let mut r = self.http.post(url).header("Authorization", format!("Bearer {}", auth.bearer)).header("HTTP-Referer", "https://github.com/53gf4u1t/mochi").header("X-Title", "Mochi");
        if let Some(org) = &auth.oauth_org_id { r = r.header("x-opencode-org-id", org); }
        if let Some(sid) = hsid { r = r.header("x-session-id", sid); }
        r
    }
    fn credential_is_empty(&self) -> bool { matches!(&self.credential, ProviderCredential::ApiKey(k) if k.trim().is_empty()) }
    fn empty_key_error(&self) -> anyhow::Error { anyhow!("{} is empty", if self.is_opencode() { "OPENCODE_API_KEY" } else { "OPENROUTER_API_KEY" }) }
    async fn load_catalog(&self) -> &HashMap<String, ModelCaps> { self.caps_cache.get_or_init(|| async { crate::models_cache::load_or_fetch_catalog(&self.http, &self.models_endpoint()).await }).await }

    /// Enables top-level `cache_control: {"type": "ephemeral"}` across explicit-cache, cache-read,
    /// and `:free` models, relying on the runtime HTTP 400 auto-downgrade if an endpoint rejects it.
    pub fn should_send_cache_control(&self, model: &str, caps: Option<ModelCaps>) -> bool {
        if self.is_opencode() || self.cache_ctrl_unsupported.lock().unwrap().contains(model) { return false; }
        match caps {
            Some(c) => c.supports_cache_write || c.supports_cache_read || model.ends_with(":free"),
            None => model.starts_with("anthropic/") || model.starts_with("qwen/") || model.ends_with(":free"),
        }
    }
}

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
#[derive(Deserialize)] struct ResponsesApiResp { #[serde(default)] output: Vec<Value>, #[serde(default)] usage: Option<ResponsesUsage>, #[serde(default)] model: Option<String>, #[serde(default)] status: Option<String>, #[serde(default)] incomplete_details: Option<IncompleteDetails>, #[serde(default)] error: Option<Value> }
#[derive(Deserialize, Default)] struct IncompleteDetails { #[serde(default)] reason: Option<String> }
#[derive(Deserialize, Default)] struct ResponsesUsage { #[serde(default)] input_tokens: u32, #[serde(default)] output_tokens: u32, #[serde(default)] input_tokens_details: Option<InputTokensDetails>, #[serde(default)] output_tokens_details: Option<OutputTokensDetails>, #[serde(default)] cost: Option<f64> }
#[derive(Deserialize, Default)] struct InputTokensDetails { #[serde(default)] cached_tokens: u32 }
#[derive(Deserialize, Default)] struct OutputTokensDetails { #[serde(default)] reasoning_tokens: u32 }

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
impl LlmClient for ProviderClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        validate_model_id(req.model)?;
        if self.credential_is_empty() { return Err(self.empty_key_error()); }
        let caps = self.model_caps(req.model).await;
        let mut send_cc = self.should_send_cache_control(req.model, caps);
        let mut tc_override: Option<ToolChoice> = None;
        let mut body_retries = 0usize;
        let cache_key = req.session_id.map(compact_cache_key);
        let mut oauth_refreshed = false;
        for _ in 0..6 {
            let payload = ResponsesApiReq {
                model: req.model, instructions: req.instructions, input: req.input,
                tools: (!req.tools.is_empty()).then_some(req.tools),
                tool_choice: (!req.tools.is_empty()).then_some(tc_override.as_ref().or(req.tool_choice.as_ref())).flatten(),
                max_output_tokens: req.max_output_tokens, temperature: 0.2, store: false,
                cache_control: send_cc.then_some(CacheControl { r#type: "ephemeral" }),
                prompt_cache_key: cache_key.as_deref(),
            };
            let auth = self.credential.material().await?;
            let resp = send_with_retries(|| self.post_req(&self.endpoint, req.session_id, &auth).json(&payload), &format!("{} ({})", self.provider_name(), req.model), &RETRY_BACKOFFS_SECS).await?;
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                let lo = body.to_ascii_lowercase();
                if (status.as_u16() == 401 || status.as_u16() == 403) && self.credential.is_oauth() && !oauth_refreshed { oauth_refreshed = true; self.credential.force_refresh().await?; continue; }
                if status.as_u16() == 400 && send_cc && lo.contains("cache_control") { self.cache_ctrl_unsupported.lock().unwrap().insert(req.model.to_string()); send_cc = false; continue; }
                if status.as_u16() == 400 && tc_override.is_none() && lo.contains("tool_choice") { tc_override = Some(ToolChoice::Auto); continue; }
                return Err(anyhow!("{} HTTP {status} for {}: {body}", self.provider_name(), req.model));
            }
            let raw_body = match resp.text().await {
                Ok(t) => t,
                Err(_) if body_retries < 3 => { body_retries += 1; tokio::time::sleep(std::time::Duration::from_secs(body_retries as u64 * 2)).await; continue; }
                Err(e) => return Err(anyhow!("read {} response body: {e}", self.provider_name())),
            };
            let parsed: ResponsesApiResp = match serde_json::from_str(&raw_body) {
                Ok(p) => p,
                Err(_) if body_retries < 3 => { body_retries += 1; tokio::time::sleep(std::time::Duration::from_secs(body_retries as u64 * 2)).await; continue; }
                Err(e) => {
                    let preview: String = raw_body.chars().take(200).collect();
                    return Err(anyhow!("parse {} Responses JSON: {e} (body: {preview})", self.provider_name()));
                }
            };
            if let Some(err_val) = parsed.error {
                if body_retries < 3 { body_retries += 1; tokio::time::sleep(std::time::Duration::from_secs(body_retries as u64 * 2)).await; continue; }
                return Err(anyhow!("{} 200 error body for {}: {err_val}", self.provider_name(), req.model));
            }
            let usage = parsed.usage.unwrap_or_default();
            let incomplete_reason = parsed.incomplete_details.and_then(|d| d.reason)
                .or_else(|| (parsed.status.as_deref() == Some("incomplete")).then(|| "incomplete".into()));
            return Ok(ModelResponse {
                output: parse_output_items(parsed.output), input_tokens: usage.input_tokens,
                cached_tokens: usage.input_tokens_details.map(|d| d.cached_tokens).unwrap_or(0),
                output_tokens: usage.output_tokens,
                reasoning_tokens: usage.output_tokens_details.map(|d| d.reasoning_tokens).unwrap_or(0),
                cost_usd: usage.cost.unwrap_or(0.0),
                model: parsed.model.unwrap_or_else(|| req.model.to_string()), incomplete_reason,
            });
        }
        Err(anyhow!("{} request to {} failed after schema fallback", self.provider_name(), req.model))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.load_catalog().await.get(model).copied() }

    async fn decide_noul_batch(&self, model: &str, state: Value, questions: &[(&str, &str, &str, &str)], session_id: Option<&str>) -> Result<Option<HashMap<String, f32>>> {
        validate_model_id(model)?;
        if self.credential_is_empty() { return Err(self.empty_key_error()); }
        let qmap: serde_json::Map<String, Value> = questions.iter().map(|(k, ins, t, f)| ((*k).to_string(), serde_json::json!({ "type": "noul", "instructions": ins, "criteria": { "true": t, "false": f } }))).collect();
        let payload = serde_json::json!({ "model": model, "state": state, "questions": qmap });
        let ep = self.decisions_endpoint();
        let auth = self.credential.material().await?;
        let mut resp = send_with_retries(|| self.post_req(&ep, session_id, &auth).json(&payload), &format!("{} Decisions ({model})", self.provider_name()), &RETRY_BACKOFFS_SECS).await?;
        if (resp.status().as_u16() == 401 || resp.status().as_u16() == 403) && self.credential.is_oauth() {
            self.credential.force_refresh().await?;
            let auth = self.credential.material().await?;
            resp = send_with_retries(|| self.post_req(&ep, session_id, &auth).json(&payload), &format!("{} Decisions ({model})", self.provider_name()), &RETRY_BACKOFFS_SECS).await?;
        }
        if !resp.status().is_success() { return Err(anyhow!("{} Decisions HTTP {} for {model}: {}", self.provider_name(), resp.status(), resp.text().await.unwrap_or_default())); }
        let val: Value = resp.json().await.with_context(|| format!("parse {} Decisions JSON", self.provider_name()))?;
        let mut out = HashMap::with_capacity(questions.len());
        for (k, _, _, _) in questions {
            let p = val.pointer(&format!("/answers/{k}/noul")).or_else(|| val.pointer(&format!("/results/{k}/probabilities/true"))).or_else(|| val.pointer(&format!("/answers/{k}/probabilities/true"))).or_else(|| val.pointer(&format!("/questions/{k}/true"))).and_then(Value::as_f64);
            if let Some(v) = p { out.insert((*k).to_string(), v as f32); }
        }
        if out.is_empty() { return Err(anyhow!("missing noul answers in {val}")); }
        Ok(Some(out))
    }
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub model: String, pub instructions: Option<String>, pub input: Vec<ResponseItem>,
    pub tools: Vec<ToolDefinition>, pub tool_choice: Option<ToolChoice>,
    pub max_output_tokens: Option<u32>, pub session_id: Option<String>,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)] pub struct MockReply(pub Vec<ResponseItem>);
#[cfg(any(test, feature = "test-support"))]
impl From<&str> for MockReply { fn from(s: &str) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
#[cfg(any(test, feature = "test-support"))]
impl From<String> for MockReply { fn from(s: String) -> Self { Self(vec![ResponseItem::assistant(s)]) } }
#[cfg(any(test, feature = "test-support"))]
impl From<ResponseItem> for MockReply { fn from(it: ResponseItem) -> Self { Self(vec![it]) } }
#[cfg(any(test, feature = "test-support"))]
impl From<Vec<ResponseItem>> for MockReply { fn from(its: Vec<ResponseItem>) -> Self { Self(its) } }

#[cfg(any(test, feature = "test-support"))]
pub struct MockLlmClient { responses: Mutex<VecDeque<MockReply>>, decisions: Mutex<VecDeque<(bool, f32)>>, calls: Mutex<Vec<RecordedCall>> }

#[cfg(any(test, feature = "test-support"))]
impl MockLlmClient {
    pub fn new<I, R>(responses: I) -> Self where I: IntoIterator<Item = R>, R: Into<MockReply> {
        Self { responses: Mutex::new(responses.into_iter().map(Into::into).collect()), decisions: Mutex::new(VecDeque::new()), calls: Mutex::new(Vec::new()) }
    }
    pub fn with_decisions<I: IntoIterator<Item = (bool, f32)>>(self, items: I) -> Self {
        *self.decisions.lock().unwrap() = items.into_iter().collect(); self
    }
    pub fn recorded_calls(&self) -> Vec<RecordedCall> { self.calls.lock().unwrap().clone() }
}

#[cfg(any(test, feature = "test-support"))]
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
        Ok(ModelResponse { output: next.0, input_tokens, cached_tokens: 0, output_tokens, reasoning_tokens: 0, cost_usd: 0.0, model: req.model.to_string(), incomplete_reason: None })
    }
    async fn decide_noul_batch(&self, _model: &str, _state: Value, questions: &[(&str, &str, &str, &str)], _session_id: Option<&str>) -> Result<Option<HashMap<String, f32>>> {
        Ok(self.decisions.lock().unwrap().pop_front().map(|(_, p)| questions.iter().map(|(k, ..)| ((*k).to_string(), p)).collect()))
    }
}

pub fn compact_cache_key(session_id: &str) -> String {
    if session_id.len() <= 64 { session_id.to_string() } else { format!("mochi-{}", &blake3::hash(session_id.as_bytes()).to_hex()[..32]) }
}
