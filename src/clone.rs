use crate::clone_data::record_escalation_verdict;
use crate::config::{DeciderKind, UserSettings};
use crate::embedder::Embedder;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::media::{ingest_images_from_json, read_verified_local_image_data_url, resolve_media_to_base64, resolve_media_to_data_url};
use crate::probe::{JudgeOutcome, SubjectiveEvaluator};
use crate::prompts::{extract_json_value, strip_think_tags};
use crate::rag::{RagStore, SimilarExample};
use crate::tools::verdict_decider_tools;
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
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
        Self { http: crate::fs_util::shared_http().clone(), endpoint: endpoint.into(), model: model.into(), adapter }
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

struct DeciderCfg { llm: Arc<dyn LlmClient>, model: String, kind: DeciderKind, fallback_llm: String, session_id: String }

pub struct CloneJudge<E: Embedder, B: CloneBackend> {
    rag: Mutex<RagInner<E>>, backend: B, persona: String,
    confidence_threshold: f32, decider: Option<DeciderCfg>, media_root: PathBuf,
}

impl<E: Embedder, B: CloneBackend> CloneJudge<E, B> {
    pub fn new(store: RagStore, embedder: E, backend: B, persona: impl Into<String>, confidence_threshold: f32) -> Self {
        Self { rag: Mutex::new(RagInner { store, embedder }), backend, persona: persona.into(), confidence_threshold, decider: None, media_root: UserSettings::data_dir() }
    }
    pub fn with_media_root(mut self, root: impl Into<PathBuf>) -> Self { self.media_root = root.into(); self }
    pub fn with_decider(mut self, llm: Arc<dyn LlmClient>, model: impl Into<String>, kind: DeciderKind, fallback_llm: impl Into<String>) -> Self {
        self.decider = Some(DeciderCfg { llm, model: model.into(), kind, fallback_llm: fallback_llm.into(), session_id: "mochi:global:default:clone_verdict:judge".into() }); self
    }
    pub fn with_session_id(mut self, sid: impl Into<String>) -> Self { if let Some(d) = &mut self.decider { d.session_id = sid.into(); } self }
    async fn classify(&self, rubric: &str, raw: &str) -> (bool, String) {
        if let Some(d) = &self.decider {
            match decide_verdict(d.llm.as_ref(), &d.model, d.kind, &d.fallback_llm, rubric, raw, "clone", Some(&d.session_id)).await {
                Ok(res) => return res,
                Err(e) => {
                    let (passed, reason) = parse_clone_verdict(raw);
                    return (passed, format!("{reason} [decider fallback: {e}]"));
                }
            }
        }
        parse_clone_verdict(raw)
    }

    pub async fn judge(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<ConfidenceDecision> {
        let media_paths = ingest_images_from_json(&self.media_root, adapter_output);
        self.judge_with_media(rubric, context, adapter_output, high_stake, &media_paths).await
    }

    async fn judge_with_media(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool, media_paths: &[String]) -> Result<ConfidenceDecision> {
        let image_b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&self.media_root, m)).collect();
        let mut images: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_data_url(&self.media_root, m)).collect();
        if images.is_empty() { images = extract_image_urls(adapter_output); }
        let user = format!("Rubric: {rubric}\nContext: {context}\nAdapter Output: {adapter_output}");
        let query = if context.is_empty() { rubric.to_string() } else { format!("{rubric}\nContext: {context}") };

        // Unified path for ALL Judge calls: retrieve multimodal RAG precedents + Persona; stake ONLY gates escalation.
        let (confidence, nearest) = {
            let inner = self.rag.lock().await;
            inner.store.confidence_score_multimodal(&inner.embedder, &query, &image_b64s, 3)?
        };
        let system = format!(
            "You are the user's taste Clone judging a deliverable. Predict the user's reasoning inside <think>...</think>, then give an honest PASS or FAIL verdict and short reason.{}{}",
            crate::prompts::persona_block(&self.persona), format_rag_few_shot(&nearest)
        );
        // Attach up to 2 persisted precedent screenshots alongside the deliverable for visual comparison.
        let mut all_images: Vec<String> = nearest.iter().filter(|h| h.similarity >= 0.50)
            .flat_map(|h| h.example.media_paths.iter()).take(2)
            .filter_map(|m| resolve_media_to_data_url(&self.media_root, m)).collect();
        all_images.extend(images);

        if high_stake && confidence < self.confidence_threshold {
            let clone_guess = match self.backend.predict_multimodal(&system, &user, &all_images).await {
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

        let raw = self.backend.predict_multimodal(&system, &user, &all_images).await?;
        if high_stake && raw.trim().is_empty() {
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!("Clone returned empty verdict on high-stake check (RAG confidence {:.2}): {}. Verdict & reasoning?", confidence, rubric),
                confidence, nearest, clone_guess: None,
            });
        }
        let (passed, reasoning) = self.classify(rubric, &raw).await;
        if high_stake { Ok(ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, nearest }) }
        else { Ok(ConfidenceDecision::LowStakeVerdict { passed, reasoning }) }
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
        let media_paths = ingest_images_from_json(&self.media_root, adapter_output);
        match self.judge_with_media(rubric, context, adapter_output, high_stake, &media_paths).await? {
            ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, .. } => Ok(JudgeOutcome {
                passed, escalated: false, confidence: Some(confidence), summary: format!("Clone trusted (conf {confidence:.2}): {reasoning}"), media_paths,
            }),
            ConfidenceDecision::LowStakeVerdict { passed, reasoning } => Ok(JudgeOutcome {
                passed, escalated: false, confidence: None, summary: format!("Low-stake Clone verdict: {reasoning}"), media_paths,
            }),
            ConfidenceDecision::EscalateToUser { question, confidence, .. } => Ok(JudgeOutcome {
                passed: false, escalated: true, confidence: Some(confidence), summary: question, media_paths,
            }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn decide_verdict(
    llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str,
    rubric: &str, response_text: &str, respondent: &str, session_id: Option<&str>,
) -> Result<(bool, String)> {
    let sid = session_id.unwrap_or("mochi:global:default:clone_verdict:default");
    let state_text = format!("Rubric: {rubric}\nRespondent ({respondent}) reply:\n{response_text}");
    if kind == DeciderKind::Decision && let Ok(Some((passed, prob))) = llm.decide_noul(
        model, Value::String(state_text.clone()), "Does the respondent approve (PASS) the deliverable against the rubric?",
        "The respondent approves, passes, or accepts the deliverable", "The respondent rejects, fails, dislikes, or requests changes to the deliverable", Some(sid),
    ).await {
        return Ok((passed, format!("p={prob:.2}: {}", response_text.trim().chars().take(180).collect::<String>())));
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm.respond(ResponseRequest::new(llm_model, &input)
        .with_instructions("Classify whether the respondent approves (PASS) or rejects/requests changes (FAIL) for the rubric. Call `decide_verdict`.")
        .with_tools(&tools, ToolChoice::Named("decide_verdict".into())).with_max_output_tokens(256).with_session_id(sid)).await?;
    let text = resp.output_text();
    Ok(parse_clone_verdict(resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text)))
}

/// Extracts `data:image/...` URIs and existing local image paths (as base64 data URIs) from Adapter output JSON.
pub fn extract_image_urls(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    collect_image_urls(val, &mut out);
    out
}

fn collect_image_urls(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            let t = s.trim();
            if t.starts_with("data:image/") { out.push(t.to_string()); }
            else if let Some(u) = resolve_media_to_data_url(&UserSettings::data_dir(), t)
                && (u.starts_with("data:image/") || u.starts_with("http"))
            { out.push(u); }
            else if let Some(u) = read_verified_local_image_data_url(t) {
                out.push(u);
            }
        }
        Value::Array(arr) => for item in arr { collect_image_urls(item, out); },
        Value::Object(map) => for v in map.values() { collect_image_urls(v, out); },
        _ => {}
    }
}

fn format_rag_few_shot(nearest: &[SimilarExample]) -> String {
    use std::fmt::Write as _;
    let relevant: Vec<&SimilarExample> = nearest.iter().filter(|h| h.similarity >= 0.50).take(3).collect();
    if relevant.is_empty() { return String::new(); }
    let mut out = String::from("\nVerified User Precedents:\n");
    for h in relevant { let _ = writeln!(out, "- (sim {:.2}) \"{}\" => {} ({})", h.similarity, h.example.prompt, h.example.verdict, h.example.reasoning); }
    out
}

pub fn parse_clone_verdict(raw: &str) -> (bool, String) {
    if let Ok(val) = extract_json_value(raw) && let Ok(parsed) = serde_json::from_value::<CloneVerdictJson>(val) {
        return (parsed.passed, parsed.reasoning);
    }
    static NEG_RE: OnceLock<Regex> = OnceLock::new();
    static POS_RE: OnceLock<Regex> = OnceLock::new();
    let neg_re = NEG_RE.get_or_init(|| Regex::new(r"(?i)\b(not\s+pass|does\s+not\s+pass|fail(?:ed|s)?|reject(?:ed|s)?)\b").unwrap());
    let pos_re = POS_RE.get_or_init(|| Regex::new(r"(?i)\bpass(?:ed|es)?\b").unwrap());
    // Strip internal <think>...</think> reasoning BEFORE matching verdict keywords!
    let visible = strip_think_tags(raw);
    let cleaned = visible.trim();
    let passed = !neg_re.is_match(cleaned) && pos_re.is_match(cleaned);
    (passed, cleaned.to_string())
}
