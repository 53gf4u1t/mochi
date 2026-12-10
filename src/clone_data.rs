use crate::embedder::Embedder;
use crate::rag::RagStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const SFT_SYSTEM_PROMPT: &str =
    "You are the user's personal taste Clone. Inside <think>...</think>, predict how the user thinks and why; then state their response or verdict from a 1st-person perspective.";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetBreakdown {
    pub total: usize,
    pub orchestrator_qa: usize,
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

fn append_sft_record(
    jsonl_path: &Path,
    source: &str,
    project: &str,
    chat_id: &str,
    user_content: &str,
    assistant_content: &str,
) -> Result<()> {
    if let Some(parent) = jsonl_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let rec = serde_json::json!({
        "source": source,
        "project": project,
        "chat_id": chat_id,
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    });
    let mut f = OpenOptions::new().create(true).append(true).open(jsonl_path)?;
    writeln!(f, "{}", serde_json::to_string(&rec)?)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn record_qa_turn(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path,
    project: &str,
    chat_id: &str,
    question: &str,
    options: &[String],
    response: &str,
    note_or_rationale: &str,
) -> Result<()> {
    let prompt = format_question_with_options(question, options);
    let target = format_causal_answer(note_or_rationale, response);
    append_sft_record(jsonl_path, "orchestrator_qa", project, chat_id, &prompt, &target)?;
    if let Some((store, embedder)) = rag {
        store.add_message(embedder, project, chat_id, question, response, note_or_rationale, "orchestrator_qa")?;
    }
    Ok(())
}

pub fn record_escalation_verdict(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path,
    project: &str,
    chat_id: &str,
    rubric_prompt: &str,
    passed: bool,
    reasoning: &str,
) -> Result<i64> {
    let verdict = if passed { "PASS" } else { "FAIL" };
    let final_json = serde_json::json!({"passed": passed, "reasoning": reasoning}).to_string();
    let target = format_causal_answer(reasoning, &final_json);
    append_sft_record(jsonl_path, "escalation_verdict", project, chat_id, rubric_prompt, &target)?;
    if let Some((store, embedder)) = rag {
        return store.add_message(embedder, project, chat_id, rubric_prompt, verdict, reasoning, "escalation_verdict");
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
pub fn record_contradiction_resolution(
    rag: Option<(&mut RagStore, &dyn Embedder)>,
    jsonl_path: &Path,
    project: &str,
    chat_id: &str,
    question: &str,
    contradiction: &str,
    resolution: &str,
    reasoning: &str,
) -> Result<()> {
    let user_prompt = format!("Escalated Ambiguity/Contradiction: {question}\nDetails: {contradiction}");
    let target = format_causal_answer(reasoning, resolution);
    append_sft_record(jsonl_path, "contradiction_resolution", project, chat_id, &user_prompt, &target)?;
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
    let raw = fs::read_to_string(jsonl_path)?;
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue; };
        bd.total += 1;
        match v.get("source").and_then(|s| s.as_str()).unwrap_or("") {
            "orchestrator_qa" => bd.orchestrator_qa += 1,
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
