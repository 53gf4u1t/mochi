use crate::clone_data::record_escalation_verdict;
use crate::embedder::Embedder;
use crate::probe::{JudgeOutcome, SubjectiveEvaluator};
use crate::prompts::extract_json_value;
use crate::rag::{RagStore, SimilarExample};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use tokio::sync::Mutex;

#[async_trait]
pub trait CloneBackend: Send + Sync {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String>;
}

pub struct OptiqCloneClient {
    http: Client,
    endpoint: String,
    model: String,
    adapter: Option<String>,
}

impl OptiqCloneClient {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, adapter: Option<String>) -> Self {
        Self { http: Client::new(), endpoint: endpoint.into(), model: model.into(), adapter }
    }
}

#[derive(Serialize)]
struct CloneChatReq<'a> {
    model: &'a str,
    messages: Vec<CloneMsg<'a>>,
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    adapter: Option<&'a str>,
}
#[derive(Serialize)]
struct CloneMsg<'a> { role: &'a str, content: &'a str }
#[derive(Deserialize)]
struct CloneChatResp { choices: Vec<CloneChoice> }
#[derive(Deserialize)]
struct CloneChoice { message: CloneMessage }
#[derive(Deserialize)]
struct CloneMessage { content: String }

#[async_trait]
impl CloneBackend for OptiqCloneClient {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String> {
        let req = CloneChatReq {
            model: &self.model,
            messages: vec![
                CloneMsg { role: "system", content: system_prompt },
                CloneMsg { role: "user", content: user_prompt },
            ],
            temperature: 0.1,
            max_tokens: 1024,
            adapter: self.adapter.as_deref(),
        };
        let resp = self
            .http
            .post(&self.endpoint)
            .json(&req)
            .send()
            .await
            .with_context(|| format!("connect to clone server at {}", self.endpoint))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("clone server returned {status}: {body}"));
        }
        let parsed: CloneChatResp = resp.json().await?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| anyhow!("clone server returned no choices"))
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

pub struct CloneJudge<E: Embedder, B: CloneBackend> {
    rag: Mutex<RagInner<E>>,
    backend: B,
    persona: String,
    confidence_threshold: f32,
}

impl<E: Embedder, B: CloneBackend> CloneJudge<E, B> {
    pub fn new(store: RagStore, embedder: E, backend: B, persona: impl Into<String>, confidence_threshold: f32) -> Self {
        Self { rag: Mutex::new(RagInner { store, embedder }), backend, persona: persona.into(), confidence_threshold }
    }

    pub async fn judge(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<ConfidenceDecision> {
        let user = format!("Rubric: {rubric}\nContext: {context}\nAdapter Output: {adapter_output}");
        // Low-stake: skip RAG confidence computation completely and trust the Clone's guess directly.
        if !high_stake {
            let system = format!(
                "You are the user's taste Clone judging a deliverable. Inside <think>...</think> predict the user's reasoning first, then respond with JSON {{\"passed\": bool, \"reasoning\": string}}.\nPersona:\n{}",
                self.persona
            );
            let raw = self.backend.predict(&system, &user).await?;
            let (passed, reasoning) = parse_clone_verdict(&raw);
            return Ok(ConfidenceDecision::LowStakeVerdict { passed, reasoning });
        }

        // High-stake: compute RAG confidence; escalate when uncertain, trust Clone when confident.
        let query = if context.is_empty() { rubric.to_string() } else { format!("{rubric}\nContext: {context}") };
        let (confidence, nearest) = {
            let inner = self.rag.lock().await;
            inner.store.confidence_score(&inner.embedder, &query, 3)?
        };
        let few_shot = format_rag_few_shot(&nearest);
        let system = format!(
            "You are the user's taste Clone judging a deliverable. Inside <think>...</think> predict the user's reasoning first, then respond with JSON {{\"passed\": bool, \"reasoning\": string}}.\nPersona:\n{}{}",
            self.persona, few_shot
        );

        if confidence < self.confidence_threshold {
            let clone_guess = match self.backend.predict(&system, &user).await {
                Ok(raw) if !raw.trim().is_empty() => {
                    let (p, r) = parse_clone_verdict(&raw);
                    Some(format!("{}: {r}", if p { "PASS" } else { "FAIL" }))
                }
                _ => None,
            };
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!(
                    "Unseen/uncertain high-stake taste check (RAG confidence {:.2} < {:.2}): {}. Verdict & reasoning?",
                    confidence, self.confidence_threshold, rubric
                ),
                confidence,
                nearest,
                clone_guess,
            });
        }

        let raw = self.backend.predict(&system, &user).await?;
        if raw.trim().is_empty() {
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!("Clone returned empty verdict on high-stake check (RAG confidence {:.2}): {}. Verdict & reasoning?", confidence, rubric),
                confidence,
                nearest,
                clone_guess: None,
            });
        }
        let (passed, reasoning) = parse_clone_verdict(&raw);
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

fn format_rag_few_shot(nearest: &[SimilarExample]) -> String {
    let relevant: Vec<&SimilarExample> = nearest.iter().filter(|h| h.similarity >= 0.50).take(3).collect();
    if relevant.is_empty() { return String::new(); }
    let mut out = String::from("\nVerified User Precedents:\n");
    for h in relevant {
        out.push_str(&format!("- (sim {:.2}) \"{}\" => {} ({})\n", h.similarity, h.example.prompt, h.example.verdict, h.example.reasoning));
    }
    out
}

pub fn parse_clone_verdict(raw: &str) -> (bool, String) {
    if let Ok(val) = extract_json_value(raw)
        && let Ok(parsed) = serde_json::from_value::<CloneVerdictJson>(val)
    {
        return (parsed.passed, parsed.reasoning);
    }
    let upper = raw.trim().to_uppercase();
    let negative = upper.contains("NOT PASS") || upper.contains("DOES NOT PASS") || upper.contains("FAIL");
    (!negative && upper.contains("PASS"), raw.trim().to_string())
}
