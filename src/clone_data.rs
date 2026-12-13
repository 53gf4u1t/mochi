use crate::config::UserSettings;
use crate::embedder::Embedder;
use crate::media::{resolve_media_abs_path, resolve_media_to_base64};
use crate::rag::RagStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

const SFT_SYSTEM_PROMPT: &str =
    "You are the user's personal taste Clone. Inside <think>...</think>, predict how the user thinks and why; then state their response or verdict from a 1st-person perspective.";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetBreakdown {
    pub total: usize,
    pub companion_qa: usize,
    pub escalation_verdict: usize,
    pub contradiction_resolution: usize,
    pub with_causal_think: usize,
}

/// Formats causal-chain assistant target so SFT predicts the user's thinking/note FIRST
/// before committing to the final option, verdict, or resolution.
pub fn format_causal_answer(thinking: &str, final_answer: &str) -> String {
    let thought = if thinking.trim().is_empty() {
        "Consistent with stated preferences."
    } else {
        thinking.trim()
    };
    format!("<think>\n{thought}\n</think>\n{}", final_answer.trim())
}

pub fn format_question_with_options(question: &str, options: &[String]) -> String {
    if options.is_empty() {
        return question.to_string();
    }
    let mut out = format!("{question}\nOptions:");
    for (idx, opt) in options.iter().enumerate() {
        out.push_str(&format!("\n[{}] {opt}", idx + 1));
    }
    out
}

fn append_sft_record_with_media(
    jsonl_path: &Path,
    source: &str,
    project: &str,
    chat_id: &str,
    user_content: &str,
    assistant_content: &str,
    media_paths: &[String],
) -> Result<()> {
    if let Some(parent) = jsonl_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let data_dir = UserSettings::data_dir();
    let user_msg_content: serde_json::Value = if media_paths.is_empty() {
        serde_json::Value::String(user_content.to_string())
    } else {
        let mut parts: Vec<serde_json::Value> = media_paths.iter().map(|m| {
            let url = resolve_media_abs_path(&data_dir, m)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| m.clone());
            serde_json::json!({"type": "image_url", "image_url": {"url": url}})
        }).collect();
        parts.push(serde_json::json!({"type": "text", "text": user_content}));
        serde_json::Value::Array(parts)
    };
    let rec = serde_json::json!({
        "source": source,
        "project": project,
        "chat_id": chat_id,
        "media": media_paths,
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg_content},
            {"role": "assistant", "content": assistant_content}
        ]
    });
    let line = serde_json::to_string(&rec)?;
    let lock_path = jsonl_path.with_extension("lock");
    let lock_file = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(&lock_path)?;
    lock_file.lock()?;
    let write_res = (|| -> Result<()> {
        let mut f = OpenOptions::new().create(true).append(true).open(jsonl_path)?;
        writeln!(f, "{line}")?;
        f.flush()?;
        Ok(())
    })();
    let _ = lock_file.unlock();
    write_res
}

#[allow(clippy::too_many_arguments)]
pub fn record_qa_turn(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path, project: &str, chat_id: &str,
    question: &str, options: &[String], response: &str, note_or_rationale: &str,
) -> Result<()> {
    record_qa_turn_with_media(rag, jsonl_path, project, chat_id, question, options, response, note_or_rationale, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn record_qa_turn_with_media(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path, project: &str, chat_id: &str,
    question: &str, options: &[String], response: &str, note_or_rationale: &str, media_paths: &[String],
) -> Result<()> {
    let prompt = format_question_with_options(question, options);
    let target = format_causal_answer(note_or_rationale, response);
    append_sft_record_with_media(jsonl_path, "companion_qa", project, chat_id, &prompt, &target, media_paths)?;
    if let Some((store, embedder)) = rag {
        let data_dir = UserSettings::data_dir();
        let b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&data_dir, m)).collect();
        store.add_message_multimodal(embedder, project, chat_id, question, response, note_or_rationale, "companion_qa", media_paths, &b64s)?;
    }
    Ok(())
}

pub fn record_escalation_verdict(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path, project: &str, chat_id: &str, rubric_prompt: &str, passed: bool, reasoning: &str,
) -> Result<i64> {
    record_escalation_verdict_with_media(rag, jsonl_path, project, chat_id, rubric_prompt, passed, reasoning, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn record_escalation_verdict_with_media(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path, project: &str, chat_id: &str, rubric_prompt: &str, passed: bool, reasoning: &str, media_paths: &[String],
) -> Result<i64> {
    let verdict = if passed { "PASS" } else { "FAIL" };
    let final_json = serde_json::json!({"passed": passed, "reasoning": reasoning}).to_string();
    let target = format_causal_answer(reasoning, &final_json);
    append_sft_record_with_media(jsonl_path, "escalation_verdict", project, chat_id, rubric_prompt, &target, media_paths)?;
    if let Some((store, embedder)) = rag {
        let data_dir = UserSettings::data_dir();
        let b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&data_dir, m)).collect();
        return store.add_message_multimodal(embedder, project, chat_id, rubric_prompt, verdict, reasoning, "escalation_verdict", media_paths, &b64s);
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
pub fn record_contradiction_resolution(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path, project: &str, chat_id: &str, question: &str, contradiction: &str, resolution: &str, reasoning: &str,
) -> Result<()> {
    let user_prompt = format!("Escalated Ambiguity/Contradiction: {question}\nDetails: {contradiction}");
    let target = format_causal_answer(reasoning, resolution);
    append_sft_record_with_media(jsonl_path, "contradiction_resolution", project, chat_id, &user_prompt, &target, &[])?;
    if let Some((store, embedder)) = rag {
        store.add_message(embedder, project, chat_id, &user_prompt, resolution, reasoning, "contradiction_resolution")?;
    }
    Ok(())
}

pub fn dataset_breakdown(jsonl_path: &Path) -> Result<DatasetBreakdown> {
    let mut bd = DatasetBreakdown::default();
    if !jsonl_path.exists() {
        return Ok(bd);
    }
    let reader = BufReader::new(File::open(jsonl_path)?);
    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue; };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else { continue; };
        bd.total += 1;
        match v.get("source").and_then(|s| s.as_str()).unwrap_or("") {
            "companion_qa" | "orchestrator_qa" => bd.companion_qa += 1,
            "escalation_verdict" => bd.escalation_verdict += 1,
            "contradiction_resolution" => bd.contradiction_resolution += 1,
            _ => {}
        }
        if v.get("messages")
            .and_then(|m| m.as_array())
            .and_then(|arr| arr.last())
            .and_then(|msg| msg.get("content"))
            .and_then(|c| c.as_str())
            .is_some_and(|c| c.contains("<think>") && c.contains("</think>"))
        {
            bd.with_causal_think += 1;
        }
    }
    Ok(bd)
}
