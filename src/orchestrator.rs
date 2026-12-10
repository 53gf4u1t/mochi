use crate::clone::CloneBackend;
use crate::clone_data::record_qa_turn;
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::embedder::Embedder;
use crate::llm::{ChatMessage, LlmClient, Role};
use crate::prompts::{extract_json_value, orchestrator_system_prompt, strip_think_tags};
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
        if let Some(c) = &self.custom && !c.trim().is_empty() { parts.push(c.trim().to_string()); }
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
struct OrchestratorReplyJson {
    question: String,
    #[serde(default)] options: Vec<String>,
    #[serde(default)] multi_select: bool,
    #[serde(default = "default_note_prompt")] note_prompt: String,
}

fn default_note_prompt() -> String { "Why this choice? (optional deeper reasoning/motivation for <think>)".into() }
pub const CLONE_TOOL_PREFIX: &str = "[AskQuestion#";
pub const USER_ANSWER_PREFIX: &str = "[AskQuestion -> User answer]: ";

pub struct Orchestrator {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    project_goal: String,
    persona: String,
    history: Vec<ChatMessage>,
    turns_summarized: usize,
    ask_call_index: usize,
}

impl Orchestrator {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, project_goal: impl Into<String>) -> Self {
        let persona = load_persona(&config.persona_path);
        if config.conversation_id.is_some() {
            for d in [config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] { let _ = fs::create_dir_all(d); }
        }
        let history = load_history_file(&config.orchestrator_transcript_path());
        let turns_summarized = history.iter().filter(|m| matches!(m.role, Role::User) && m.content.starts_with(USER_ANSWER_PREFIX)).count();
        let mut ask_call_index = history.iter().filter(|m| matches!(m.role, Role::Assistant)).count();
        if !ask_call_index.is_multiple_of(2) { ask_call_index += 1; }
        Self { config, llm, clone, project_goal: project_goal.into(), persona, history, turns_summarized, ask_call_index }
    }

    pub fn history(&self) -> &[ChatMessage] { &self.history }
    pub fn ask_call_index(&self) -> usize { self.ask_call_index }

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
        if self.project_goal.is_empty() { self.project_goal = user_message.trim().to_string(); }
        self.history.push(ChatMessage::user(user_message));
        self.draft_next_question().await
    }

    /// Single-thread, KV-cache-hot two-beat AskQuestion loop:
    /// even index (`#0,#2,...`) queries User Clone and appends prediction as tool output;
    /// odd index (`#1,#3,...`) continues the exact same history to refine for the real User.
    pub async fn draft_next_question(&mut self) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.orchestrator_model)?;
        let model_ctx = self.llm.model_context_window(&self.config.orchestrator_model).await;
        let budget = self.config.effective_context_budget(model_ctx);
        let sys_msg = ChatMessage::system(orchestrator_system_prompt(&self.persona));
        if !self.ask_call_index.is_multiple_of(2) { self.ask_call_index += 1; }

        let even_idx = self.ask_call_index;
        let req1 = self.build_request_messages(&sys_msg, budget);
        let draft_resp = self.llm.chat(&self.config.orchestrator_model, &req1, Some(1536)).await?;
        let draft_clean = clean_assistant_reply(&draft_resp.content);
        let parsed_draft = parse_reply(&draft_clean);

        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!("Answer in 1st person as the user based on their preferences.\nPersona:\n{}", self.persona);
            clone.predict(&sys, &parsed_draft.question).await.ok()
        } else { None };

        let final_reply = if let Some(pred) = &clone_prediction {
            self.history.push(ChatMessage::assistant(&draft_clean));
            self.history.push(ChatMessage::user(format!(
                "{CLONE_TOOL_PREFIX}{even_idx} -> Clone prediction (PROBABLE guess, NEVER ground truth)]: {pred}\n\
                 Refine your question, recommended options, and reasoning `note_prompt` for the real user and call `AskQuestion` again."
            )));
            self.ask_call_index += 1;
            let req2 = self.build_request_messages(&sys_msg, budget);
            let refined = match self.llm.chat(&self.config.orchestrator_model, &req2, Some(1536)).await {
                Ok(r2) => { let c2 = clean_assistant_reply(&r2.content); self.history.push(ChatMessage::assistant(&c2)); parse_reply(&c2) }
                Err(_) => { self.history.push(ChatMessage::assistant(&draft_clean)); parsed_draft }
            };
            self.ask_call_index += 1;
            refined
        } else {
            self.history.push(ChatMessage::assistant(&draft_clean));
            self.ask_call_index += 2;
            parsed_draft
        };

        let _ = self.save_history();
        Ok(ClarifyingQuestion {
            question: final_reply.question, options: final_reply.options,
            multi_select: final_reply.multi_select, note_prompt: final_reply.note_prompt, clone_prediction,
        })
    }

    fn build_request_messages(&self, sys_msg: &ChatMessage, budget: usize) -> Vec<ChatMessage> {
        let mut used = sys_msg.content.len().div_ceil(4) + 8;
        let mut start = self.history.len();
        for (i, m) in self.history.iter().enumerate().rev() {
            let cost = m.content.len().div_ceil(4) + 8;
            if used + cost > budget && start < self.history.len() { break; }
            used += cost;
            start = i;
        }
        let mut messages = Vec::with_capacity(self.history.len() - start + 1);
        messages.push(sys_msg.clone());
        messages.extend(self.history[start..].iter().cloned());
        messages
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
            format!("{USER_ANSWER_PREFIX}{response}\n[User Reasoning (<think>)]: {note}")
        } else { format!("{USER_ANSWER_PREFIX}{response}") };
        self.history.push(ChatMessage::user(user_turn_msg));
        let _ = self.save_history();

        if let Some(path) = jsonl_path {
            record_qa_turn(rag, path, project, chat_id, &question.question, &question.options, &response, thinking)?;
        } else if let Some((store, emb)) = rag {
            store.add_message(emb, project, chat_id, &question.question, &response, thinking, "orchestrator_qa")?;
        }

        let note_line = answer.note.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("(none)");
        let goal_line = if self.project_goal.is_empty() { "(ongoing)" } else { self.project_goal.as_str() };
        let message_for_specifier = format!(
            "Orchestrator-User Turn #{turn} Summary:\n\
             - Project Goal: {goal_line}\n\
             - Suggested ID: {req_id} (high_stake={high_stake})\n\
             - Question: {}\n\
             - User Choice/Response: {response}\n\
             - User Reasoning (<think> Note): {note_line}",
            question.question, turn = self.turns_summarized
        );
        Ok(TurnSummary { turn_no: self.turns_summarized, question: question.question.clone(), response, note: answer.note.clone(), message_for_specifier })
    }
}

fn clean_assistant_reply(raw: &str) -> String {
    let stripped = strip_think_tags(raw);
    let trimmed = stripped.trim();
    if trimmed.is_empty() { raw.trim().to_string() } else { trimmed.to_string() }
}

fn parse_reply(raw: &str) -> OrchestratorReplyJson {
    extract_json_value(raw).ok()
        .and_then(|v| serde_json::from_value::<OrchestratorReplyJson>(v).ok())
        .unwrap_or_else(|| OrchestratorReplyJson { question: raw.trim().to_string(), options: Vec::new(), multi_select: false, note_prompt: default_note_prompt() })
}

pub fn load_history_file(path: &Path) -> Vec<ChatMessage> {
    let Ok(raw) = fs::read_to_string(path) else { return Vec::new(); };
    raw.lines().filter_map(|l| serde_json::from_str::<ChatMessage>(l.trim()).ok()).collect()
}
