use crate::{
    cache::{CacheEntry, SpecCache, now_unix_secs},
    clone_data::record_escalation_verdict_with_media,
    config::{DeciderKind, MochiConfig, UserSettings, load_persona},
    embedder::{DEFAULT_EMBED_DIM, Embedder},
    llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    media::{ingest_images_from_json, read_verified_local_image_data_url, resolve_media_to_base64, resolve_media_to_data_url, walk_json_strings},
    probe::{JudgeOutcome, SubjectiveEvaluator},
    prompts::{extract_json_value, strip_think_tags},
    rag::{RagStore, SimilarExample},
    ragd::SharedEmbedder,
    tools::verdict_decider_tools,
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fmt::Write as _, path::{Path, PathBuf}, sync::{Arc, Mutex as StdMutex, OnceLock}};
use tokio::sync::Mutex;

pub type SharedRag = Arc<StdMutex<Option<(RagStore, SharedEmbedder)>>>;

#[derive(Debug, Clone)]
pub struct RagRecord {
    pub project: String,
    pub chat_id: String,
    pub prompt: String,
    pub verdict: String,
    pub reasoning: String,
    pub source: String,
    pub media_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeEscalation {
    pub probe_name: String,
    pub request_id: String,
    pub question: String,
    pub rubric: String,
    pub cache_key: Option<String>,
    pub media_paths: Vec<String>,
}

pub fn effective_embed_dim(settings: &UserSettings) -> usize {
    DEFAULT_EMBED_DIM.min(settings.embed_dim.max(32))
}

pub fn open_rag_store(cfg: &MochiConfig, settings: &UserSettings) -> Result<(RagStore, SharedEmbedder)> {
    let emb = SharedEmbedder::default_shared(effective_embed_dim(settings));
    let store = RagStore::open_with_index_path(cfg.rag_db_path(), cfg.rag_index_path(), emb.dim())?;
    Ok((store, emb))
}

pub fn build_clone_judge(cfg: &MochiConfig, settings: &UserSettings, decider_llm: Option<Arc<dyn LlmClient>>, tag: &str) -> Result<CloneJudge<SharedEmbedder, OptiqCloneClient>> {
    let (store, emb) = open_rag_store(cfg, settings)?;
    let client = OptiqCloneClient::new(cfg.clone_url.clone(), cfg.clone_model.clone(), cfg.clone_adapter.clone());
    let mut judge = CloneJudge::new(store, emb, client, load_persona(&cfg.persona_path), cfg.confidence_threshold);
    if let Some(llm) = decider_llm {
        judge = judge.with_decider(llm, cfg.decider_model.clone(), cfg.decider_kind, cfg.executor_model.clone())
            .with_session_id(cfg.session_id("clone_verdict", tag));
    }
    Ok(judge)
}

/// Real-time RAG indexing helper (intended for `spawn_blocking` so TUI stays smooth).
pub fn index_rag_realtime(rag: &SharedRag, cfg: &MochiConfig, settings: &UserSettings, rec: &RagRecord) -> bool {
    let Ok(mut guard) = rag.lock() else { return false };
    if guard.is_none() && let Ok(pair) = open_rag_store(cfg, settings) { *guard = Some(pair); }
    let Some((store, emb)) = guard.as_mut() else { return false };
    let data_dir = UserSettings::data_dir();
    let b64s: Vec<String> = rec.media_paths.iter().filter_map(|m| resolve_media_to_base64(&data_dir, m)).collect();
    store.add_message_multimodal(emb, &rec.project, &rec.chat_id, &rec.prompt, &rec.verdict, &rec.reasoning, &rec.source, &rec.media_paths, &b64s).is_ok()
}

struct LazySubjectiveJudge {
    cfg: MochiConfig,
    settings: UserSettings,
    llm: Arc<dyn LlmClient>,
    inner: tokio::sync::OnceCell<Option<Arc<dyn SubjectiveEvaluator>>>,
}

#[async_trait]
impl SubjectiveEvaluator for LazySubjectiveJudge {
    async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<JudgeOutcome> {
        let judge = self.inner.get_or_init(|| async {
            build_clone_judge(&self.cfg, &self.settings, Some(Arc::clone(&self.llm)), "judge")
                .ok().map(|j| Arc::new(j) as Arc<dyn SubjectiveEvaluator>)
        }).await;
        match judge {
            Some(j) => j.evaluate(rubric, context, adapter_output, high_stake).await,
            None => anyhow::bail!("Subjective judge unavailable (multimodal embedding model or RAG store not ready)"),
        }
    }
}

/// Lazily initializes `SharedEmbedder` + `RagStore` only if a Probe invokes a subjective Judge check.
pub fn build_subjective_judge(cfg: &MochiConfig, settings: &UserSettings, llm: Arc<dyn LlmClient>) -> Option<Arc<dyn SubjectiveEvaluator>> {
    Some(Arc::new(LazySubjectiveJudge { cfg: cfg.clone(), settings: settings.clone(), llm, inner: tokio::sync::OnceCell::new() }))
}

/// Resolves a subjective Judge escalation: classifies verdict via Decider, caches in SpecCache,
/// records training sample + RAG entry, and returns `(passed, resume_note, summary)`.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_judge_escalation(
    config: &MochiConfig,
    settings: &UserSettings,
    llm: &dyn LlmClient,
    shared_rag: &SharedRag,
    conv_id: &str,
    esc: &JudgeEscalation,
    resolution: &str,
    reasoning: &str,
) -> (bool, String, String) {
    let combined = if reasoning == resolution || reasoning.trim().is_empty() {
        resolution.to_string()
    } else {
        format!("{resolution}\nReasoning: {reasoning}")
    };
    let esc_sid = config.session_id("clone_verdict", &format!("esc-{}", esc.request_id));
    let (passed, why) = decide_verdict(llm, &config.decider_model, config.decider_kind, &config.executor_model, &esc.rubric, &combined, "user", Some(&esc_sid))
        .await
        .unwrap_or_else(|_| parse_clone_verdict(&combined));
    let v = if passed { "PASS" } else { "FAIL" }.to_string();
    let _ = record_escalation_verdict_with_media(None, &config.training_jsonl_path(), &config.project_name, conv_id, &esc.rubric, passed, &why, &esc.media_paths);
    if let Some(key_hash) = &esc.cache_key && let Ok(cache) = SpecCache::open(&config.cache_dir) {
        let _ = cache.put(&CacheEntry {
            key_hash: key_hash.clone(),
            passed,
            summary: format!("User verdict ({v}): {why}"),
            judge_confidence: Some(1.0),
            cached_at_unix: now_unix_secs(),
        });
    }
    let rec = RagRecord {
        project: config.project_name.clone(),
        chat_id: conv_id.into(),
        prompt: esc.rubric.clone(),
        verdict: v.clone(),
        reasoning: why.clone(),
        source: "judge_verdict".into(),
        media_paths: esc.media_paths.clone(),
    };
    let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(shared_rag));
    let _ = tokio::task::spawn_blocking(move || { index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec); }).await;
    let note = format!(
        "User judged '{}/{}' as {v}: {why} (cached in SpecCache). Run `mochi probe run` first; if all probes pass, call `done`.",
        esc.probe_name, esc.request_id
    );
    let summary = format!("Judge verdict classified as {v} via {}, indexed into RAG, and cached.", config.decider_model);
    (passed, note, summary)
}

#[async_trait]
pub trait CloneBackend: Send + Sync {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String>;
    async fn predict_multimodal(&self, system_prompt: &str, user_prompt: &str, _image_urls: &[String]) -> Result<String> { self.predict(system_prompt, user_prompt).await }
}

pub struct OptiqCloneClient { http: Client, endpoint: String, model: String, adapter: Option<String> }
impl OptiqCloneClient {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, adapter: Option<String>) -> Self { Self { http: crate::fs_util::shared_http().clone(), endpoint: endpoint.into(), model: model.into(), adapter } }
}
#[derive(Serialize)]
struct CloneChatReq<'a> { model: &'a str, messages: Vec<Value>, temperature: f32, max_tokens: u32, #[serde(skip_serializing_if = "Option::is_none")] adapter: Option<&'a str> }
#[derive(Deserialize)] struct CloneChatResp { choices: Vec<CloneChoice> }
#[derive(Deserialize)] struct CloneChoice { message: CloneMessage }
#[derive(Deserialize)] struct CloneMessage { content: String }
#[async_trait]
impl CloneBackend for OptiqCloneClient {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String> { self.predict_multimodal(system_prompt, user_prompt, &[]).await }
    async fn predict_multimodal(&self, system_prompt: &str, user_prompt: &str, image_urls: &[String]) -> Result<String> {
        let user_content = if image_urls.is_empty() { Value::String(user_prompt.to_string()) } else {
            let mut parts = vec![json!({"type": "text", "text": user_prompt})];
            parts.extend(image_urls.iter().map(|url| json!({"type": "image_url", "image_url": {"url": url}})));
            Value::Array(parts)
        };
        let req = CloneChatReq { model: &self.model, temperature: 0.1, max_tokens: 4096, adapter: self.adapter.as_deref(), messages: vec![json!({"role": "system", "content": system_prompt}), json!({"role": "user", "content": user_content})] };
        let resp = crate::http_retry::send_with_retries(
            || self.http.post(&self.endpoint).timeout(std::time::Duration::from_secs(60)).json(&req),
            "clone server", &[1, 2],
        ).await.with_context(|| format!("connect to clone server at {}", self.endpoint))?;
        if !resp.status().is_success() { return Err(anyhow!("clone server returned {}: {}", resp.status(), crate::http_retry::read_bounded_error_text(resp).await)); }
        crate::http_retry::read_bounded_json::<CloneChatResp>(resp, crate::http_retry::MAX_API_JSON_BYTES, "clone server").await?.choices.into_iter().next().map(|c| c.message.content).ok_or_else(|| anyhow!("clone server returned no choices"))
    }
}

#[derive(Debug, Clone)]
pub enum ConfidenceDecision {
    TrustedVerdict { passed: bool, reasoning: String, confidence: f32, nearest: Vec<SimilarExample> },
    LowStakeVerdict { passed: bool, reasoning: String },
    EscalateToUser { question: String, confidence: f32, nearest: Vec<SimilarExample>, clone_guess: Option<String> },
}
#[derive(Debug, Deserialize)] struct CloneVerdictJson { passed: bool, reasoning: String }
struct RagInner<E: Embedder> { store: RagStore, embedder: E }
struct DeciderCfg { llm: Arc<dyn LlmClient>, model: String, kind: DeciderKind, fallback_llm: String, session_id: String }
pub struct CloneJudge<E: Embedder, B: CloneBackend> { rag: Mutex<RagInner<E>>, backend: B, persona: String, confidence_threshold: f32, decider: Option<DeciderCfg>, media_root: PathBuf }
impl<E: Embedder, B: CloneBackend> CloneJudge<E, B> {
    pub fn new(store: RagStore, embedder: E, backend: B, persona: impl Into<String>, confidence_threshold: f32) -> Self { Self { rag: Mutex::new(RagInner { store, embedder }), backend, persona: persona.into(), confidence_threshold, decider: None, media_root: UserSettings::data_dir() } }
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_media_root(mut self, root: impl Into<PathBuf>) -> Self { self.media_root = root.into(); self }
    pub fn with_decider(mut self, llm: Arc<dyn LlmClient>, model: impl Into<String>, kind: DeciderKind, fallback_llm: impl Into<String>) -> Self { self.decider = Some(DeciderCfg { llm, model: model.into(), kind, fallback_llm: fallback_llm.into(), session_id: "mochi:global:default:clone_verdict:judge".into() }); self }
    pub fn with_session_id(mut self, sid: impl Into<String>) -> Self { if let Some(d) = &mut self.decider { d.session_id = sid.into(); } self }
    async fn classify(&self, rubric: &str, raw: &str) -> (bool, String) {
        if let Some(d) = &self.decider { return match decide_verdict(d.llm.as_ref(), &d.model, d.kind, &d.fallback_llm, rubric, raw, "clone", Some(&d.session_id)).await { Ok(res) => res, Err(e) => { let (p, r) = parse_clone_verdict(raw); (p, format!("{r} [decider fallback: {e}]")) } }; }
        parse_clone_verdict(raw)
    }
    pub async fn judge(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<ConfidenceDecision> { self.judge_with_media(rubric, context, adapter_output, high_stake, &ingest_images_from_json(&self.media_root, adapter_output)).await }
    async fn judge_with_media(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool, media_paths: &[String]) -> Result<ConfidenceDecision> {
        let image_b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&self.media_root, m)).collect();
        let mut images: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_data_url(&self.media_root, m)).collect();
        if images.is_empty() { images = extract_image_urls_in(&self.media_root, adapter_output); }
        let user = format!("Rubric: {rubric}\nContext: {context}\nAdapter Output: {adapter_output}");
        let query = if context.is_empty() { rubric.to_string() } else { format!("{rubric}\nContext: {context}") };
        let (confidence, nearest) = { let inner = self.rag.lock().await; inner.store.confidence_score_multimodal(&inner.embedder, &query, &image_b64s, 3)? };
        let system = format!("You are the user's taste Clone judging a deliverable. Predict the user's reasoning inside <think>...</think>, then give an honest PASS or FAIL verdict and short reason.{}{}", crate::prompts::persona_block(&self.persona), format_rag_few_shot(&nearest));
        let mut all_images: Vec<String> = nearest.iter().filter(|h| h.similarity >= 0.50).flat_map(|h| h.example.media_paths.iter()).take(2).filter_map(|m| resolve_media_to_data_url(&self.media_root, m)).collect();
        all_images.extend(images);
        if high_stake && confidence < self.confidence_threshold {
            let clone_guess = match self.backend.predict_multimodal(&system, &user, &all_images).await {
                Ok(raw) if !raw.trim().is_empty() => { let (p, r) = self.classify(rubric, &raw).await; Some(format!("{}: {r}", if p { "PASS" } else { "FAIL" })) }
                _ => None,
            };
            return Ok(ConfidenceDecision::EscalateToUser { question: format!("Unseen/uncertain high-stake taste check (RAG confidence {:.2} < {:.2}): {}. Verdict & reasoning?", confidence, self.confidence_threshold, rubric), confidence, nearest, clone_guess });
        }
        let raw = self.backend.predict_multimodal(&system, &user, &all_images).await?;
        if high_stake && raw.trim().is_empty() {
            return Ok(ConfidenceDecision::EscalateToUser { question: format!("Clone returned empty verdict on high-stake check (RAG confidence {confidence:.2}): {rubric}. Verdict & reasoning?"), confidence, nearest, clone_guess: None });
        }
        let (passed, reasoning) = self.classify(rubric, &raw).await;
        Ok(if high_stake { ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, nearest } } else { ConfidenceDecision::LowStakeVerdict { passed, reasoning } })
    }
}

#[async_trait]
impl<E: Embedder + 'static, B: CloneBackend + 'static> SubjectiveEvaluator for CloneJudge<E, B> {
    async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<JudgeOutcome> {
        let media_paths = ingest_images_from_json(&self.media_root, adapter_output);
        let (passed, escalated, confidence, summary) = match self.judge_with_media(rubric, context, adapter_output, high_stake, &media_paths).await? {
            ConfidenceDecision::TrustedVerdict { passed, reasoning, confidence, .. } => (passed, false, Some(confidence), format!("Clone trusted (conf {confidence:.2}): {reasoning}")),
            ConfidenceDecision::LowStakeVerdict { passed, reasoning } => (passed, false, None, format!("Low-stake Clone verdict: {reasoning}")),
            ConfidenceDecision::EscalateToUser { question, confidence, .. } => (false, true, Some(confidence), question),
        };
        Ok(JudgeOutcome { passed, escalated, confidence, summary, media_paths })
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn decide_binary(
    llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str,
    state_text: String, instructions: &str, true_crit: &str, false_crit: &str, session_id: &str,
) -> Result<(bool, String)> {
    let mut fallback_note = None::<String>;
    if kind == DeciderKind::Decision {
        match llm.decide_one(model, json!({ "context": state_text }), instructions, true_crit, false_crit, Some(session_id)).await {
            Ok(Some((passed, prob))) => return Ok((passed, format!("p={prob:.2}"))),
            Ok(None) => {}
            Err(e) => { fallback_note = Some(e.to_string()); }
        }
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm.respond(
        ResponseRequest::new(llm_model, &input)
            .with_instructions(&format!("{instructions} Call `decide_verdict`."))
            .with_tools(&tools, ToolChoice::Auto)
            .with_session_id(session_id),
    ).await?;
    if resp.incomplete_reason.is_some() {
        return Ok((false, format!("fail-closed: decide_verdict truncated ({})", resp.incomplete_reason.as_deref().unwrap_or("incomplete"))));
    }
    let text = resp.output_text();
    let parsed = resp.function_calls().first().and_then(|(_, _, a)| extract_json_value(a).ok())
        .or_else(|| extract_json_value(&text).ok());
    if let Some(v) = parsed && let Some(p) = v.get("passed").and_then(Value::as_bool) {
        let mut why = v.get("reasoning").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if let Some(fb) = fallback_note { why.push_str(&format!(" [fallback: {fb}]")); }
        return Ok((p, why));
    }
    let raw = resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text);
    Ok((false, format!("fail-closed: malformed decide_verdict output: {}", raw.chars().take(120).collect::<String>())))
}

#[allow(clippy::too_many_arguments)]
pub async fn decide_verdict(llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str, rubric: &str, response_text: &str, respondent: &str, session_id: Option<&str>) -> Result<(bool, String)> {
    let (passed, detail) = decide_binary(
        llm, model, kind, fallback_llm,
        format!("Rubric: {rubric}\nRespondent ({respondent}) reply:\n{response_text}"),
        "Does the respondent approve (PASS) the deliverable against the rubric?",
        "The respondent approves, passes, or accepts the deliverable",
        "The respondent rejects, fails, dislikes, or requests changes to the deliverable",
        session_id.unwrap_or("mochi:global:default:clone_verdict:default"),
    ).await?;
    Ok((passed, format!("{detail}: {}", response_text.trim().chars().take(180).collect::<String>())))
}

#[cfg(any(test, feature = "test-support"))]
pub fn extract_image_urls(val: &Value) -> Vec<String> { extract_image_urls_in(&UserSettings::data_dir(), val) }
pub fn extract_image_urls_in(root: &Path, val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    walk_json_strings(val, &mut |t| {
        if t.starts_with("data:image/") { out.push(t.to_string()); }
        else if let Some(u) = resolve_media_to_data_url(root, t) && (u.starts_with("data:image/") || u.starts_with("http")) { out.push(u); }
        else if let Some(u) = read_verified_local_image_data_url(t) { out.push(u); }
    });
    out
}
fn format_rag_few_shot(nearest: &[SimilarExample]) -> String {
    let mut it = nearest.iter().filter(|h| h.similarity >= 0.50).take(3).peekable();
    if it.peek().is_none() { return String::new(); }
    let mut out = String::from("\nVerified User Precedents:\n");
    for h in it { let _ = writeln!(out, "- (sim {:.2}) \"{}\" => {} ({})", h.similarity, h.example.prompt, h.example.verdict, h.example.reasoning); }
    out
}
pub fn parse_clone_verdict(raw: &str) -> (bool, String) {
    if let Ok(val) = extract_json_value(raw) && let Ok(parsed) = serde_json::from_value::<CloneVerdictJson>(val) { return (parsed.passed, parsed.reasoning); }
    static NEG_RE: OnceLock<Regex> = OnceLock::new(); static POS_RE: OnceLock<Regex> = OnceLock::new();
    let neg_re = NEG_RE.get_or_init(|| Regex::new(r"(?i)\b(not\s+pass|does\s+not\s+pass|fail(?:ed|s)?|reject(?:ed|s)?)\b").unwrap());
    let pos_re = POS_RE.get_or_init(|| Regex::new(r"(?i)\bpass(?:ed|es)?\b").unwrap());
    let visible = strip_think_tags(raw); let cleaned = visible.trim();
    (!neg_re.is_match(cleaned) && pos_re.is_match(cleaned), cleaned.to_string())
}
