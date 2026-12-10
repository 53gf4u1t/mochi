use crate::clone::CloneBackend;
use crate::clone_data::record_qa_turn;
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::embedder::Embedder;
use crate::ledger::{LivingLedger, Requirement, RequirementStatus};
use crate::llm::{ChatMessage, LlmClient};
use crate::prompts::{
    extract_json_value, orchestrator_draft_prompt, orchestrator_refine_prompt,
};
use crate::rag::RagStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String,
    pub options: Vec<String>,
    pub multi_select: bool,
    pub note_prompt: String,
    pub clone_prediction: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserAnswer {
    pub selected: Vec<String>,
    pub custom: Option<String>,
    pub note: Option<String>,
}

impl UserAnswer {
    pub fn from_choice(choice: impl Into<String>, note: Option<String>) -> Self {
        Self { selected: vec![choice.into()], custom: None, note: note.filter(|n| !n.trim().is_empty()) }
    }

    pub fn formatted_response(&self) -> String {
        let mut parts = self.selected.clone();
        if let Some(c) = &self.custom && !c.trim().is_empty() {
            parts.push(c.trim().to_string());
        }
        if parts.is_empty() { "(no selection)".to_string() } else { parts.join("; ") }
    }

    pub fn thinking_text<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.note.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(fallback)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub turn_no: usize,
    pub question: String,
    pub response: String,
    pub note: Option<String>,
    pub message_for_specifier: String,
}

#[derive(Debug, Deserialize)]
struct LedgerUpdateJson {
    id: String, summary: String,
    #[serde(default)] rationale: String,
    #[serde(default)] context: String,
    #[serde(default)] high_stake: bool,
}

#[derive(Debug, Deserialize)]
struct OrchestratorReplyJson {
    question: String,
    #[serde(default)] options: Vec<String>,
    #[serde(default)] multi_select: bool,
    #[serde(default = "default_note_prompt")] note_prompt: String,
    #[serde(default)] ledger_updates: Vec<LedgerUpdateJson>,
}

const ORCH_REQUEST_TOKEN_BUDGET: usize = 120_000;
fn default_note_prompt() -> String { "Why this choice? (optional deeper reasoning/motivation for <think>)".into() }

pub struct Orchestrator {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    pub ledger: LivingLedger,
    persona: String,
    history: Vec<ChatMessage>,
    turns_summarized: usize,
}

impl Orchestrator {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, project_goal: impl Into<String>) -> Self {
        let persona = load_persona(&config.persona_path);
        let goal_in = project_goal.into();
        if config.conversation_id.is_some() {
            for d in [config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] {
                let _ = fs::create_dir_all(d);
            }
        }
        let ledger = match LivingLedger::load(config.ledger_path()) {
            Ok(mut l) if !l.project_goal.is_empty() || !l.requirements.is_empty() => {
                if l.project_goal.is_empty() && !goal_in.is_empty() { l.project_goal = goal_in; }
                l
            }
            _ => LivingLedger::new(goal_in),
        };
        let history = load_history_file(&config.orchestrator_transcript_path());
        let turns_summarized = history.iter().filter(|m| matches!(m.role, crate::llm::Role::User)).count();
        Self { config, llm, clone, ledger, persona, history, turns_summarized }
    }

    pub fn history(&self) -> &[ChatMessage] { &self.history }

    pub fn save_history(&self) -> Result<()> {
        let path = self.config.orchestrator_transcript_path();
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        let mut buf = String::new();
        for m in &self.history { buf.push_str(&serde_json::to_string(m)?); buf.push('\n'); }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, buf)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub async fn draft_personalized_question(&mut self, user_message: &str) -> Result<ClarifyingQuestion> {
        self.history.push(ChatMessage::user(user_message));
        self.draft_next_question(user_message).await
    }

    /// Drafts the next clarifying question using the full append-only history (preserving prompt cache prefix).
    /// Truncates oldest messages ONLY from the outgoing request when exceeding ORCH_REQUEST_TOKEN_BUDGET.
    pub async fn draft_next_question(&mut self, latest_user_text: &str) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.orchestrator_model)?;
        let sys_msg = ChatMessage::system(orchestrator_draft_prompt(&self.persona));
        let ledger_msg = ChatMessage::user(format!("Current Ledger:\n{}", self.ledger.to_specifier_prompt()));
        let mut used = (sys_msg.content.len() + ledger_msg.content.len()).div_ceil(4) + 16;
        let mut start = self.history.len();
        for (i, m) in self.history.iter().enumerate().rev() {
            let cost = m.content.len().div_ceil(4) + 8;
            if used + cost > ORCH_REQUEST_TOKEN_BUDGET && start < self.history.len() { break; }
            used += cost; start = i;
        }
        let mut messages = Vec::with_capacity(self.history.len() - start + 2);
        messages.push(sys_msg);
        messages.extend(self.history[start..].iter().cloned());
        messages.push(ledger_msg);

        let draft_resp = self.llm.chat(&self.config.orchestrator_model, &messages, Some(1536)).await?;
        let mut parsed_draft = extract_json_value(&draft_resp.content).ok()
            .and_then(|v| serde_json::from_value::<OrchestratorReplyJson>(v).ok())
            .unwrap_or_else(|| OrchestratorReplyJson { question: draft_resp.content.trim().to_string(), options: Vec::new(), multi_select: false, note_prompt: default_note_prompt(), ledger_updates: Vec::new() });
        self.apply_ledger_updates(&mut parsed_draft);

        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!("Answer in 1st person as the user based on their preferences.\nPersona:\n{}", self.persona);
            clone.predict(&sys, &parsed_draft.question).await.ok()
        } else { None };

        let final_reply = if let Some(pred) = &clone_prediction {
            let refine_msgs = vec![
                ChatMessage::system(orchestrator_refine_prompt(&self.persona)),
                ChatMessage::user(format!("User message: {latest_user_text}\nDrafted question: {}\nDrafted options: {:?}\nClone probable prediction (NEVER ground truth): {pred}\nCurrent Ledger:\n{}", parsed_draft.question, parsed_draft.options, self.ledger.to_specifier_prompt())),
            ];
            if let Ok(r2) = self.llm.chat(&self.config.orchestrator_model, &refine_msgs, Some(1536)).await
                && let Ok(val) = extract_json_value(&r2.content)
                && let Ok(mut refined) = serde_json::from_value::<OrchestratorReplyJson>(val)
            { self.apply_ledger_updates(&mut refined); refined } else { parsed_draft }
        } else { parsed_draft };

        self.history.push(ChatMessage::assistant(&final_reply.question));
        let _ = self.save_history();
        Ok(ClarifyingQuestion { question: final_reply.question, options: final_reply.options, multi_select: final_reply.multi_select, note_prompt: final_reply.note_prompt, clone_prediction })
    }

    fn apply_ledger_updates(&mut self, reply: &mut OrchestratorReplyJson) {
        for upd in reply.ledger_updates.drain(..) {
            self.ledger.upsert(Requirement {
                id: upd.id, summary: upd.summary, rationale: upd.rationale,
                context: upd.context, high_stake: upd.high_stake, status: RequirementStatus::Pending, probe_name: None,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ingest_user_answer(
        &mut self,
        req_id: &str,
        question: &ClarifyingQuestion,
        answer: &UserAnswer,
        rationale: &str,
        high_stake: bool,
        rag: Option<(&mut RagStore, &dyn Embedder)>,
        jsonl_path: Option<&Path>,
        project: &str,
        chat_id: &str,
    ) -> Result<TurnSummary> {
        let response = answer.formatted_response();
        let thinking = answer.thinking_text(rationale);
        self.turns_summarized += 1;
        let user_turn_msg = if let Some(note) = &answer.note {
            format!("{response} [Note: {note}]")
        } else { response.clone() };
        self.history.push(ChatMessage::user(user_turn_msg));
        let _ = self.save_history();

        self.ledger.upsert(Requirement {
            id: req_id.to_string(), summary: response.clone(), rationale: thinking.to_string(),
            context: question.question.clone(), high_stake, status: RequirementStatus::Pending, probe_name: None,
        });
        self.ledger.save(self.config.ledger_path())?;

        if let Some(path) = jsonl_path {
            record_qa_turn(rag, path, project, chat_id, &question.question, &question.options, &response, thinking)?;
        } else if let Some((store, emb)) = rag {
            store.add_message(emb, project, chat_id, &question.question, &response, thinking, "orchestrator_qa")?;
        }

        let note_line = answer.note.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("(none)");
        let message_for_specifier = format!(
            "Orchestrator-User Turn #{turn} Summary:\n\
             - Req ID: {req_id} (high_stake={high_stake})\n\
             - Question: {}\n\
             - User Choice/Response: {response}\n\
             - User Note/Thinking: {note_line}\n\
             - Ledger Snapshot:\n{}",
            question.question, self.ledger.to_specifier_prompt(), turn = self.turns_summarized
        );
        Ok(TurnSummary {
            turn_no: self.turns_summarized, question: question.question.clone(),
            response, note: answer.note.clone(), message_for_specifier,
        })
    }

    pub fn ledger_snapshot(&self) -> LivingLedger { self.ledger.clone() }
}

pub fn load_history_file(path: &Path) -> Vec<ChatMessage> {
    let Ok(raw) = fs::read_to_string(path) else { return Vec::new(); };
    raw.lines().filter_map(|l| serde_json::from_str::<ChatMessage>(l.trim()).ok()).collect()
}
