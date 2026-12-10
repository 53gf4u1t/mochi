use crate::clone::CloneBackend;
use crate::clone_data::{format_question_with_options, record_qa_turn};
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::embedder::Embedder;
use crate::llm::{ChatMessage, ChatRequest, ChatResponse, LlmClient, Role, ToolCall, ToolChoice};
use crate::prompts::{extract_json_value, orchestrator_system_prompt, strip_think_tags};
use crate::rag::RagStore;
use crate::tools::orchestrator_tools;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String, pub options: Vec<String>, pub multi_select: bool,
    pub note_prompt: String, pub clone_prediction: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserAnswer { pub selected: Vec<String>, pub custom: Option<String>, pub note: Option<String> }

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
    pub turn_no: usize, pub question: String, pub response: String,
    pub note: Option<String>, pub message_for_specifier: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct AskQuestionArgs {
    question: String, #[serde(default)] options: Vec<String>,
    #[serde(default)] multi_select: bool, #[serde(default = "default_note_prompt")] note_prompt: String,
}

fn default_note_prompt() -> String { "Why does that feel better to you? (optional reasoning for <think>)".into() }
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
    pending_tool_call_id: Option<String>,
}

impl Orchestrator {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, project_goal: impl Into<String>) -> Self {
        let persona = load_persona(&config.persona_path);
        if config.conversation_id.is_some() {
            for d in [config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] { let _ = fs::create_dir_all(d); }
        }
        let history = load_history_file(&config.orchestrator_transcript_path());
        let turns_summarized = history.iter().filter(|m| m.role == Role::Tool && m.content_str().starts_with(USER_ANSWER_PREFIX)).count();
        let mut ask_call_index = history.iter().filter(|m| m.role == Role::Assistant).count();
        if !ask_call_index.is_multiple_of(2) { ask_call_index += 1; }
        let pending_tool_call_id = history.last()
            .filter(|m| m.role == Role::Assistant)
            .and_then(|m| m.tool_calls.as_ref()?.first().map(|c| c.id.clone()));
        Self { config, llm, clone, project_goal: project_goal.into(), persona, history, turns_summarized, ask_call_index, pending_tool_call_id }
    }

    pub fn history(&self) -> &[ChatMessage] { &self.history }
    pub fn ask_call_index(&self) -> usize { self.ask_call_index }

    fn session_id(&self) -> String {
        let pid = self.config.project_id.as_deref().unwrap_or(&self.config.project_name);
        let cid = self.config.conversation_id.as_deref().unwrap_or("default");
        format!("mochi:{pid}:{cid}:orchestrator")
    }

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

    /// Single-thread, KV-cache-hot OpenAI native tool-calling loop:
    /// even `ask_question` (`#0,#2,...`) queries User Clone (with formatted options matching SFT 1:1)
    /// and returns Clone's reply as a native `role: "tool"` message;
    /// odd `ask_question` (`#1,#3,...`) continues the exact same history for the real User.
    pub async fn draft_next_question(&mut self) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.orchestrator_model)?;
        let model_ctx = self.llm.model_context_window(&self.config.orchestrator_model).await;
        let budget = self.config.effective_context_budget(model_ctx);
        let sys_msg = ChatMessage::system(orchestrator_system_prompt(&self.persona));
        let tools = orchestrator_tools();
        let sid = self.session_id();
        if !self.ask_call_index.is_multiple_of(2) { self.ask_call_index += 1; }

        let even_idx = self.ask_call_index;
        let req1_msgs = self.build_request_messages(&sys_msg, budget);
        let draft_resp = self.llm.chat(
            ChatRequest::new(&self.config.orchestrator_model, &req1_msgs).with_tools(&tools, ToolChoice::Named("ask_question".into())).with_max_tokens(1536).with_session_id(&sid),
        ).await?;
        let (call_id1, parsed_draft, asst_msg1) = decode_ask_response(&draft_resp, even_idx);

        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!("Answer in 1st person as the user based on their preferences.\nPersona:\n{}", self.persona);
            clone.predict(&sys, &format_question_with_options(&parsed_draft.question, &parsed_draft.options)).await.ok()
        } else { None };

        let final_reply = if let Some(pred) = &clone_prediction {
            self.history.push(asst_msg1.clone());
            self.history.push(ChatMessage::tool(&call_id1, "ask_question", format!(
                "{CLONE_TOOL_PREFIX}{even_idx} -> Clone prediction (PROBABLE guess, NEVER ground truth)]: {pred}\n\
                 Refine your question, recommended options, and reasoning `note_prompt` for the real user and call `ask_question` again."
            )));
            self.ask_call_index += 1;
            let odd_idx = self.ask_call_index;
            let req2_msgs = self.build_request_messages(&sys_msg, budget);
            let refined = match self.llm.chat(
                ChatRequest::new(&self.config.orchestrator_model, &req2_msgs).with_tools(&tools, ToolChoice::Named("ask_question".into())).with_max_tokens(1536).with_session_id(&sid),
            ).await {
                Ok(r2) => { let (cid2, args2, am2) = decode_ask_response(&r2, odd_idx); self.history.push(am2); self.pending_tool_call_id = Some(cid2); args2 }
                Err(_) => {
                    let fid = format!("ask_{odd_idx}");
                    let tc = ToolCall::function(&fid, "ask_question", serde_json::to_string(&parsed_draft).unwrap_or_default());
                    self.history.push(ChatMessage::assistant_tool_calls(None, vec![tc]));
                    self.pending_tool_call_id = Some(fid);
                    parsed_draft
                }
            };
            self.ask_call_index += 1;
            refined
        } else {
            self.history.push(asst_msg1); self.pending_tool_call_id = Some(call_id1); self.ask_call_index += 2; parsed_draft
        };

        let _ = self.save_history();
        Ok(ClarifyingQuestion {
            question: final_reply.question, options: final_reply.options,
            multi_select: final_reply.multi_select, note_prompt: final_reply.note_prompt, clone_prediction,
        })
    }

    fn build_request_messages(&self, sys_msg: &ChatMessage, budget: usize) -> Vec<ChatMessage> {
        let mut used = sys_msg.estimated_tokens();
        let mut start = self.history.len();
        for (i, m) in self.history.iter().enumerate().rev() {
            let cost = m.estimated_tokens();
            if used + cost > budget && start < self.history.len() { break; }
            used += cost;
            start = i;
        }
        while start < self.history.len() && self.history[start].role == Role::Tool { start += 1; }
        let mut messages = Vec::with_capacity(self.history.len() - start + 1);
        messages.push(sys_msg.clone());
        messages.extend(self.history[start..].iter().cloned());
        messages
    }

    pub async fn ingest_user_answer(
        &mut self,
        question: &ClarifyingQuestion,
        answer: &UserAnswer,
        rag: Option<(&mut RagStore, &dyn Embedder)>,
        jsonl_path: Option<&Path>,
        project: &str,
        chat_id: &str,
    ) -> Result<TurnSummary> {
        let response = answer.formatted_response();
        let thinking = answer.thinking_text("");
        self.turns_summarized += 1;
        let user_turn_msg = if let Some(note) = &answer.note {
            format!("{USER_ANSWER_PREFIX}{response}\n[User Reasoning (<think>)]: {note}")
        } else { format!("{USER_ANSWER_PREFIX}{response}") };
        if let Some(tc_id) = self.pending_tool_call_id.take() {
            self.history.push(ChatMessage::tool(tc_id, "ask_question", user_turn_msg));
        } else {
            self.history.push(ChatMessage::user(user_turn_msg));
        }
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
             - Question: {}\n\
             - User Choice/Response: {response}\n\
             - User Reasoning (<think> Note): {note_line}",
            question.question, turn = self.turns_summarized
        );
        Ok(TurnSummary { turn_no: self.turns_summarized, question: question.question.clone(), response, note: answer.note.clone(), message_for_specifier })
    }
}

fn decode_ask_response(resp: &ChatResponse, idx: usize) -> (String, AskQuestionArgs, ChatMessage) {
    if let Some(tc) = resp.tool_calls.first() {
        let args = extract_json_value(&tc.function.arguments).ok()
            .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
            .unwrap_or_else(|| AskQuestionArgs { question: tc.function.arguments.trim().to_string(), options: Vec::new(), multi_select: false, note_prompt: default_note_prompt() });
        return (tc.id.clone(), args, ChatMessage::assistant_tool_calls(None, vec![tc.clone()]));
    }
    let cleaned = strip_think_tags(&resp.content);
    let args = extract_json_value(&cleaned).ok()
        .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
        .unwrap_or_else(|| AskQuestionArgs { question: cleaned.trim().to_string(), options: Vec::new(), multi_select: false, note_prompt: default_note_prompt() });
    let id = format!("ask_{idx}");
    let tc = ToolCall::function(&id, "ask_question", serde_json::to_string(&args).unwrap_or_default());
    (id, args, ChatMessage::assistant_tool_calls(None, vec![tc]))
}

pub fn load_history_file(path: &Path) -> Vec<ChatMessage> {
    let Ok(raw) = fs::read_to_string(path) else { return Vec::new(); };
    raw.lines().filter_map(|l| serde_json::from_str::<ChatMessage>(l.trim()).ok()).collect()
}
