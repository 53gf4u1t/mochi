use crate::{config::UserSettings, embedder::Embedder, media::{resolve_media_abs_path, resolve_media_to_base64}, rag::RagStore};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs::{self, File, OpenOptions}, io::{BufRead, BufReader, Write}, path::Path};

const SFT_SYSTEM_PROMPT: &str = "You are the user's personal taste Clone. Inside <think>...</think>, predict how the user thinks and why; then state their response or verdict from a 1st-person perspective.";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetBreakdown { pub total: usize, pub companion_qa: usize, pub escalation_verdict: usize, pub contradiction_resolution: usize, pub with_causal_think: usize }

pub fn format_causal_answer(thinking: &str, final_answer: &str) -> String {
    format!("<think>\n{}\n</think>\n{}", if thinking.trim().is_empty() { "Consistent with stated preferences." } else { thinking.trim() }, final_answer.trim())
}
pub fn format_question_with_options(question: &str, options: &[String]) -> String {
    if options.is_empty() { return question.to_string(); }
    format!("{question}\nOptions:{}", options.iter().enumerate().map(|(i, o)| format!("\n[{}] {o}", i + 1)).collect::<String>())
}

struct TurnData<'a> { source: &'a str, project: &'a str, chat_id: &'a str, sft_user: &'a str, sft_final: &'a str, thinking: &'a str, rag_prompt: &'a str, rag_verdict: &'a str, media_paths: &'a [String] }
fn record_turn(rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: &Path, t: TurnData<'_>) -> Result<i64> {
    if let Some(parent) = jsonl_path.parent() { fs::create_dir_all(parent)?; }
    let data_dir = (!t.media_paths.is_empty()).then(UserSettings::data_dir);
    let user_msg: Value = if let Some(dd) = &data_dir {
        let mut parts: Vec<Value> = t.media_paths.iter().map(|m| json!({"type": "image_url", "image_url": {"url": resolve_media_abs_path(dd, m).map_or_else(|| m.clone(), |p| p.display().to_string())}})).collect();
        parts.push(json!({"type": "text", "text": t.sft_user})); Value::Array(parts)
    } else { Value::String(t.sft_user.to_string()) };
    let line = serde_json::to_string(&json!({
        "source": t.source, "project": t.project, "chat_id": t.chat_id, "media": t.media_paths,
        "messages": [{"role": "system", "content": SFT_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}, {"role": "assistant", "content": format_causal_answer(t.thinking, t.sft_final)}]
    }))?;
    let lock = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(jsonl_path.with_extension("lock"))?;
    lock.lock()?;
    let write_res = (|| -> Result<()> { let mut f = OpenOptions::new().create(true).append(true).open(jsonl_path)?; writeln!(f, "{line}")?; f.flush()?; Ok(()) })();
    let _ = lock.unlock(); write_res?;
    if let Some((store, embedder)) = rag {
        let b64s: Vec<String> = data_dir.as_ref().map_or_else(Vec::new, |dd| t.media_paths.iter().filter_map(|m| resolve_media_to_base64(dd, m)).collect());
        return store.add_message_multimodal(embedder, t.project, t.chat_id, t.rag_prompt, t.rag_verdict, t.thinking, t.source, t.media_paths, &b64s);
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
pub fn record_qa_turn_with_media(rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: &Path, project: &str, chat_id: &str, question: &str, options: &[String], response: &str, note_or_rationale: &str, media_paths: &[String]) -> Result<()> {
    let prompt = format_question_with_options(question, options);
    record_turn(rag, jsonl_path, TurnData { source: "companion_qa", project, chat_id, sft_user: &prompt, sft_final: response, thinking: note_or_rationale, rag_prompt: question, rag_verdict: response, media_paths })?;
    Ok(())
}
pub fn record_escalation_verdict(rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: &Path, project: &str, chat_id: &str, rubric_prompt: &str, passed: bool, reasoning: &str) -> Result<i64> {
    record_escalation_verdict_with_media(rag, jsonl_path, project, chat_id, rubric_prompt, passed, reasoning, &[])
}
#[allow(clippy::too_many_arguments)]
pub fn record_escalation_verdict_with_media(rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: &Path, project: &str, chat_id: &str, rubric_prompt: &str, passed: bool, reasoning: &str, media_paths: &[String]) -> Result<i64> {
    let final_json = json!({"passed": passed, "reasoning": reasoning}).to_string();
    record_turn(rag, jsonl_path, TurnData { source: "escalation_verdict", project, chat_id, sft_user: rubric_prompt, sft_final: &final_json, thinking: reasoning, rag_prompt: rubric_prompt, rag_verdict: if passed { "PASS" } else { "FAIL" }, media_paths })
}
#[allow(clippy::too_many_arguments)]
pub fn record_contradiction_resolution(rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: &Path, project: &str, chat_id: &str, question: &str, contradiction: &str, resolution: &str, reasoning: &str) -> Result<()> {
    let user_prompt = format!("Escalated Ambiguity/Contradiction: {question}\nDetails: {contradiction}");
    record_turn(rag, jsonl_path, TurnData { source: "contradiction_resolution", project, chat_id, sft_user: &user_prompt, sft_final: resolution, thinking: reasoning, rag_prompt: &user_prompt, rag_verdict: resolution, media_paths: &[] })?;
    Ok(())
}

pub fn dataset_breakdown(jsonl_path: &Path) -> Result<DatasetBreakdown> {
    let mut bd = DatasetBreakdown::default();
    if !jsonl_path.exists() { return Ok(bd); }
    for line in BufReader::new(File::open(jsonl_path)?).lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue; };
        bd.total += 1;
        match v.get("source").and_then(|s| s.as_str()).unwrap_or("") {
            "companion_qa" | "orchestrator_qa" => bd.companion_qa += 1,
            "escalation_verdict" => bd.escalation_verdict += 1,
            "contradiction_resolution" => bd.contradiction_resolution += 1, _ => {}
        }
        if v.get("messages").and_then(|m| m.as_array()).and_then(|a| a.last()).and_then(|m| m.get("content")).and_then(|c| c.as_str())
            .is_some_and(|c| c.contains("<think>") && c.contains("</think>")) { bd.with_causal_think += 1; }
    }
    Ok(bd)
}
