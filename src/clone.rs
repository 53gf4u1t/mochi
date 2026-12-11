use crate::clone_data::record_escalation_verdict;
use crate::config::DeciderKind;
use crate::embedder::Embedder;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::{JudgeOutcome, SubjectiveEvaluator};
use crate::prompts::extract_json_value;
use crate::rag::{RagStore, SimilarExample};
use crate::tools::verdict_decider_tools;
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;

#[async_trait]
pub trait CloneBackend: Send + Sync {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String>;
    async fn predict_multimodal(&self, system_prompt: &str, user_prompt: &str, _image_urls: &[String]) -> Result<String> {
        self.predict(system_prompt, user_prompt).await
    }
}

pub struct OptiqCloneClient { http: Client, endpoint: String, model: String, adapter: Option<String> }

impl OptiqCloneClient {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, adapter: Option<String>) -> Self {
        Self { http: Client::new(), endpoint: endpoint.into(), model: model.into(), adapter }
    }
}

#[derive(Serialize)]
struct CloneChatReq<'a> {
    model: &'a str, messages: Vec<Value>, temperature: f32, max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")] adapter: Option<&'a str>,
}
#[derive(Deserialize)] struct CloneChatResp { choices: Vec<CloneChoice> }
#[derive(Deserialize)] struct CloneChoice { message: CloneMessage }
#[derive(Deserialize)] struct CloneMessage { content: String }

#[async_trait]
impl CloneBackend for OptiqCloneClient {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String> {
        self.predict_multimodal(system_prompt, user_prompt, &[]).await
    }

    async fn predict_multimodal(&self, system_prompt: &str, user_prompt: &str, image_urls: &[String]) -> Result<String> {
        let user_content = if image_urls.is_empty() {
            Value::String(user_prompt.to_string())
        } else {
            let mut parts = vec![json!({"type": "text", "text": user_prompt})];
            for url in image_urls { parts.push(json!({"type": "image_url", "image_url": {"url": url}})); }
            Value::Array(parts)
        };
        let req = CloneChatReq {
            model: &self.model,
            messages: vec![json!({"role": "system", "content": system_prompt}), json!({"role": "user", "content": user_content})],
            temperature: 0.1, max_tokens: 1024, adapter: self.adapter.as_deref(),
        };
        let resp = self.http.post(&self.endpoint).json(&req).send().await.with_context(|| format!("connect to clone server at {}", self.endpoint))?;
        if !resp.status().is_success() { return Err(anyhow!("clone server returned {}: {}", resp.status(), resp.text().await.unwrap_or_default())); }
        let parsed: CloneChatResp = resp.json().await?;
        parsed.choices.into_iter().next().map(|c| c.message.content).ok_or_else(|| anyhow!("clone server returned no choices"))
    }
}

#[derive(Debug, Clone)]
pub enum ConfidenceDecision {
    TrustedVerdict { passed: bool, reasoning: String, confidence: f32, nearest: Vec<SimilarExample> },
    LowStakeVerdict { passed: bool, reasoning: String },
    EscalateToUser { question: String, confidence: f32, nearest: Vec<SimilarExample>, clone_guess: Option<String> },
}

#[derive(Debug, Deserialize)]
struct CloneVerdictJson { passed: bool, reasoning: String }

struct RagInner<E: Embedder> { store: RagStore, embedder: E }

struct DeciderCfg { llm: Arc<dyn LlmClient>, model: String, kind: DeciderKind, fallback_llm: String }

pub struct CloneJudge<E: Embedder, B: CloneBackend> {
    rag: Mutex<RagInner<E>>, backend: B, persona: String,
    confidence_threshold: f32, decider: Option<DeciderCfg>,
}

impl<E: Embedder, B: CloneBackend> CloneJudge<E, B> {
    pub fn new(store: RagStore, embedder: E, backend: B, persona: impl Into<String>, confidence_threshold: f32) -> Self {
        Self { rag: Mutex::new(RagInner { store, embedder }), backend, persona: persona.into(), confidence_threshold, decider: None }
    }
    pub fn with_decider(mut self, llm: Arc<dyn LlmClient>, model: impl Into<String>, kind: DeciderKind, fallback_llm: impl Into<String>) -> Self {
        self.decider = Some(DeciderCfg { llm, model: model.into(), kind, fallback_llm: fallback_llm.into() }); self
    }
    async fn classify(&self, rubric: &str, raw: &str) -> (bool, String) {
        if let Some(d) = &self.decider
            && let Ok(res) = decide_verdict(d.llm.as_ref(), &d.model, d.kind, &d.fallback_llm, rubric, raw, "clone").await
        { return res; }
        parse_clone_verdict(raw)
    }

    pub async fn judge(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<ConfidenceDecision> {
        let images = extract_image_urls(adapter_output);
        let user = format!("Rubric: {rubric}\nContext: {context}\nAdapter Output: {adapter_output}");
        let query = if context.is_empty() { rubric.to_string() } else { format!("{rubric}\nContext: {context}") };
        // Low-stake: inject Persona + RAG few-shot examples, but skip confidence gating and trust Clone directly.
        if !high_stake {
            let nearest = { let inner = self.rag.lock().await; inner.store.search(&inner.embedder, &query, 3)? };
            let system = format!(
                "You are the user's taste Clone judging a deliverable. Inside <think>...</think> predict the user's reasoning first, then give the user's honest PASS/FAIL verdict and why.\nPersona:\n{}{}",
                self.persona, format_rag_few_shot(&nearest)
            );
            let raw = self.backend.predict_multimodal(&system, &user, &images).await?;
            let (passed, reasoning) = self.classify(rubric, &raw).await;
            return Ok(ConfidenceDecision::LowStakeVerdict { passed, reasoning });
        }

        // High-stake: compute RAG confidence; escalate when uncertain, trust Clone when confident.
        let (confidence, nearest) = {
            let inner = self.rag.lock().await;
            inner.store.confidence_score(&inner.embedder, &query, 3)?
        };
        let system = format!(
            "You are the user's taste Clone judging a deliverable. Inside <think>...</think> predict the user's reasoning first, then give the user's honest PASS/FAIL verdict and why.\nPersona:\n{}{}",
            self.persona, format_rag_few_shot(&nearest)
        );
        if confidence < self.confidence_threshold {
            let clone_guess = match self.backend.predict_multimodal(&system, &user, &images).await {
                Ok(raw) if !raw.trim().is_empty() => {
                    let (p, r) = self.classify(rubric, &raw).await;
                    Some(format!("{}: {r}", if p { "PASS" } else { "FAIL" }))
                }
                _ => None,
            };
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!("Unseen/uncertain high-stake taste check (RAG confidence {:.2} < {:.2}): {}. Verdict & reasoning?", confidence, self.confidence_threshold, rubric),
                confidence, nearest, clone_guess,
            });
        }

        let raw = self.backend.predict_multimodal(&system, &user, &images).await?;
        if raw.trim().is_empty() {
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!("Clone returned empty verdict on high-stake check (RAG confidence {:.2}): {}. Verdict & reasoning?", confidence, rubric),
                confidence, nearest, clone_guess: None,
            });
        }
        let (passed, reasoning) = self.classify(rubric, &raw).await;
        Ok(ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, nearest })
    }

    pub async fn record_user_verdict(&self, prompt: &str, verdict: &str, reasoning: &str, training_jsonl_path: impl AsRef<Path>) -> Result<i64> {
        let passed = verdict.trim().eq_ignore_ascii_case("PASS");
        let mut inner = self.rag.lock().await;
        let RagInner { store, embedder } = &mut *inner;
        record_escalation_verdict(Some((store, embedder)), training_jsonl_path.as_ref(), "global", "judge", prompt, passed, reasoning)
    }
}

#[async_trait]
impl<E: Embedder + 'static, B: CloneBackend + 'static> SubjectiveEvaluator for CloneJudge<E, B> {
    async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<JudgeOutcome> {
        match self.judge(rubric, context, adapter_output, high_stake).await? {
            ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, .. } => Ok(JudgeOutcome {
                passed, escalated: false, confidence: Some(confidence), summary: format!("Clone trusted (conf {confidence:.2}): {reasoning}"),
            }),
            ConfidenceDecision::LowStakeVerdict { passed, reasoning } => Ok(JudgeOutcome {
                passed, escalated: false, confidence: None, summary: format!("Low-stake Clone verdict: {reasoning}"),
            }),
            ConfidenceDecision::EscalateToUser { question, confidence, .. } => Ok(JudgeOutcome {
                passed: false, escalated: true, confidence: Some(confidence), summary: question,
            }),
        }
    }
}

pub async fn decide_verdict(
    llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str,
    rubric: &str, response_text: &str, respondent: &str,
) -> Result<(bool, String)> {
    let state_text = format!("Rubric: {rubric}\nRespondent ({respondent}) reply:\n{response_text}");
    if kind == DeciderKind::Decision && let Ok(Some((passed, prob))) = llm.decide_noul(
        model, Value::String(state_text.clone()), "Does the respondent approve (PASS) the deliverable against the rubric?",
        "The respondent approves, passes, or accepts the deliverable", "The respondent rejects, fails, dislikes, or requests changes to the deliverable",
    ).await {
        return Ok((passed, format!("p={prob:.2}: {}", response_text.trim().chars().take(180).collect::<String>())));
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm.respond(ResponseRequest::new(llm_model, &input)
        .with_instructions("Classify whether the respondent's reply approves (PASS) or rejects/requests changes (FAIL) for the rubric. Call `decide_verdict`.")
        .with_tools(&tools, ToolChoice::Named("decide_verdict".into())).with_max_output_tokens(256)).await?;
    let text = resp.output_text();
    Ok(parse_clone_verdict(resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text)))
}

/// Extracts `data:image/...` URIs and existing local image paths (as base64 data URIs) from Adapter output JSON.
pub fn extract_image_urls(val: &Value) -> Vec<String> { let mut out = Vec::new(); collect_images(val, &mut out); out }

fn collect_images(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            if s.starts_with("data:image/") { out.push(s.clone()); return; }
            let p = Path::new(s);
            let mime = match p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
                Some("png") => Some("image/png"), Some("jpg" | "jpeg") => Some("image/jpeg"),
                Some("webp") => Some("image/webp"), Some("gif") => Some("image/gif"), _ => None,
            };
            if let Some(m) = mime && p.is_file() && let Ok(bytes) = std::fs::read(p) {
                out.push(format!("data:{m};base64,{}", encode_base64(&bytes)));
            }
        }
        Value::Array(arr) => for item in arr { collect_images(item, out); },
        Value::Object(map) => for v in map.values() { collect_images(v, out); },
        _ => {}
    }
}

fn encode_base64(input: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for c in input.chunks(3) {
        let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | (*c.get(2).unwrap_or(&0) as u32);
        out.push(T[((n >> 18) & 63) as usize] as char); out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn format_rag_few_shot(nearest: &[SimilarExample]) -> String {
    let relevant: Vec<&SimilarExample> = nearest.iter().filter(|h| h.similarity >= 0.50).take(3).collect();
    if relevant.is_empty() { return String::new(); }
    let mut out = String::from("\nVerified User Precedents:\n");
    for h in relevant { out.push_str(&format!("- (sim {:.2}) \"{}\" => {} ({})\n", h.similarity, h.example.prompt, h.example.verdict, h.example.reasoning)); }
    out
}

pub fn parse_clone_verdict(raw: &str) -> (bool, String) {
    if let Ok(val) = extract_json_value(raw) && let Ok(parsed) = serde_json::from_value::<CloneVerdictJson>(val) {
        return (parsed.passed, parsed.reasoning);
    }
    let upper = raw.trim().to_uppercase();
    let negative = upper.contains("NOT PASS") || upper.contains("DOES NOT PASS") || upper.contains("FAIL");
    (!negative && upper.contains("PASS"), raw.trim().to_string())
}
