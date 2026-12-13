use crate::{
    clone::CloneBackend,
    clone_data::{format_question_with_options, record_qa_turn_with_media},
    config::{MochiConfig, UserSettings, load_persona, validate_model_id},
    embedder::Embedder,
    ext_router::AgentRole,
    ext_runtime::AgentExtensions,
    llm::{LlmClient, ModelResponse, ResponseItem, ResponseRequest, ToolChoice},
    media::{ingest_image_ref, resolve_media_to_base64},
    prompts::{companion_system_prompt, extract_json_value, strip_think_tags},
    rag::RagStore,
    research::{FACT_TOOL_PREFIX, ProjectFactAgent},
    tools::companion_tools,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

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
        Self {
            selected: vec![choice.into()],
            custom: None,
            note: note.filter(|n| !n.trim().is_empty()),
        }
    }
    pub fn formatted_response(&self) -> String {
        let mut parts = self.selected.clone();
        if let Some(c) = &self.custom
            && !c.trim().is_empty()
        {
            parts.push(c.trim().to_string());
        }
        if parts.is_empty() {
            "(no selection)".to_string()
        } else {
            parts.join("; ")
        }
    }
    pub fn thinking_text<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub turn_no: usize,
    pub question: String,
    pub response: String,
    pub note: Option<String>,
    pub message_for_specifier: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_paths: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AskQuestionArgs {
    question: String,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    multi_select: bool,
    #[serde(default = "default_note_prompt")]
    note_prompt: String,
}

fn default_note_prompt() -> String {
    "Why does that feel better to you? (optional reasoning for <think>)".into()
}
#[derive(Debug, Clone, Default)]
pub struct CompanionTurnOutcome {
    pub reply: Option<String>,
    pub forwarded_requirements: Vec<String>,
    pub question: Option<ClarifyingQuestion>,
}

pub const CLONE_TOOL_PREFIX: &str = "[AskQuestion#";
pub const USER_ANSWER_PREFIX: &str = "[AskQuestion -> User answer]: ";
pub const FORWARD_TOOL_PREFIX: &str = "[SpecifierForward]: ";
pub const SKIPPED_QUESTION_PREFIX: &str = "[User sent a new ";
pub const ACK_ONLY_INSTRUCTION: &str = "[System: Only acknowledge this user request briefly (1-2 sentences); the system already sent it directly to SpecifierOrchestrator.]";

pub(crate) fn parse_clarifying_question(
    arguments: &str,
    clone_prediction: Option<String>,
) -> Option<ClarifyingQuestion> {
    let val = extract_json_value(arguments).ok()?;
    let args = serde_json::from_value::<AskQuestionArgs>(val).ok()?;
    if args.question.trim().is_empty() {
        return None;
    }
    Some(ClarifyingQuestion {
        question: args.question,
        options: args.options,
        multi_select: args.multi_select,
        note_prompt: args.note_prompt,
        clone_prediction,
    })
}

fn wrap_think_stripping_delta(
    cb: crate::llm::TextDeltaCallback,
) -> crate::llm::TextDeltaCallback {
    let filter_state = std::sync::Mutex::new((false, String::new()));
    Arc::new(move |chunk: &str| {
        let Ok(mut st) = filter_state.lock() else {
            return;
        };
        let (in_think, pending) = &mut *st;
        pending.push_str(chunk);
        loop {
            if *in_think {
                if let Some(end) = pending.find("</think>") {
                    pending.drain(..end + "</think>".len());
                    *in_think = false;
                } else {
                    let keep = pending.len().min("</think>".len());
                    let drain_to = pending.len() - keep;
                    if drain_to > 0 && pending.is_char_boundary(drain_to) {
                        pending.drain(..drain_to);
                    }
                    break;
                }
            } else if let Some(start) = pending.find("<think>") {
                let visible: String = pending.drain(..start).collect();
                if !visible.is_empty() {
                    cb(&visible);
                }
                pending.drain(..("<think>".len()));
                *in_think = true;
            } else if pending.len() > "<think>".len() {
                let mut cut = pending.len() - "<think>".len();
                while cut > 0 && !pending.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut > 0 {
                    let visible: String = pending.drain(..cut).collect();
                    cb(&visible);
                }
                break;
            } else {
                break;
            }
        }
    })
}

pub struct Companion {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    persona: String,
    history: Vec<ResponseItem>,
    turns_summarized: usize,
    ask_call_index: usize,
    pending_call_id: Option<String>,
    fact_agent: Option<ProjectFactAgent>,
    ingested_attachments: HashSet<PathBuf>,
}

impl Companion {
    pub fn new(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        clone: Option<Arc<dyn CloneBackend>>,
    ) -> Self {
        let persona = load_persona(&config.persona_path);
        if config.conversation_id.is_some() {
            for d in [
                config.project_scratchpad_dir(),
                config.conv_scratchpad_dir(),
                config.conv_assets_dir(),
            ] {
                let _ = fs::create_dir_all(d);
            }
        }
        let history = load_history_file(&config.companion_transcript_path());
        let turns_summarized = history.iter().filter(|m| matches!(m, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(USER_ANSWER_PREFIX))).count();
        let mut ask_call_index = history
            .iter()
            .filter(
                |m| matches!(m, ResponseItem::FunctionCall { name, .. } if name == "ask_question"),
            )
            .count();
        if !ask_call_index.is_multiple_of(2) {
            ask_call_index += 1;
        }
        let pending_call_id = history.last().and_then(|m| match m {
            ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => {
                Some(call_id.clone())
            }
            _ => None,
        });
        Self {
            config,
            llm,
            clone,
            persona,
            history,
            turns_summarized,
            ask_call_index,
            pending_call_id,
            fact_agent: None,
            ingested_attachments: HashSet::new(),
        }
    }
    pub fn history(&self) -> &[ResponseItem] {
        &self.history
    }
    pub fn ask_call_index(&self) -> usize {
        self.ask_call_index
    }
    /// True once at least one engineering requirement has been forwarded to Specifier in this
    /// conversation (or recorded in `LivingLedger`), preventing stray non-task Q&A answers
    /// (e.g. `"I'm not sure yet"`) from waking Specifier prematurely.
    pub fn has_active_requirement(&self) -> bool {
        self.history.iter().any(|it| {
            matches!(it, ResponseItem::FunctionCall { name, .. } if name == "forward_to_specifier")
        }) || crate::ledger::LivingLedger::load(self.config.ledger_path())
            .is_ok_and(|l| !l.requirements.is_empty())
    }
    fn session_id(&self) -> String {
        self.config.session_id("companion", "main")
    }
    pub fn save_history(&self) -> Result<()> {
        let mut buf = String::new();
        for item in &self.history {
            buf.push_str(&serde_json::to_string(item)?);
            buf.push('\n');
        }
        crate::fs_util::atomic_write(self.config.companion_transcript_path(), buf)
    }

    /// Routes a free-form user message cleanly:
    /// - Simple interactions (greetings, thanks, quick chat) -> direct plain-language reply, zero tools.
    /// - Codebase/project/web questions -> queries persistent Freehand `ProjectFactAgent` and replies directly.
    /// - Engineering requirements/steering -> calls `forward_to_specifier` (triggering `on_forward` immediately),
    ///   then either replies briefly or emits an `ask_question` refined through the two-beat Clone loop.
    pub async fn handle_user_message(&mut self, user_message: &str) -> Result<CompanionTurnOutcome> {
        self.handle_user_message_streaming(user_message, None, None)
            .await
    }

    pub async fn handle_user_message_streaming(
        &mut self,
        user_message: &str,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_forward: Option<Arc<dyn Fn(String) + Send + Sync>>,
    ) -> Result<CompanionTurnOutcome> {
        validate_model_id(&self.config.companion_model)?;
        let had_prior_spec_forward = self.history.iter().any(|it| {
            matches!(it, ResponseItem::FunctionCall { name, .. } if name == "forward_to_specifier")
        });
        if let Some(cid) = self.pending_call_id.take() {
            self.history.push(ResponseItem::function_call_output(
                cid,
                "[User sent a new message before answering]",
            ));
        }
        self.history.push(ResponseItem::user(user_message));
        let _ = self.save_history();

        let model_ctx = self
            .llm
            .model_context_window(&self.config.companion_model)
            .await;
        let budget = self.config.effective_context_budget(model_ctx);
        let ext = AgentExtensions::load_for_config(&self.config, AgentRole::Companion);
        let (instructions, tools) = ext
            .augment(companion_system_prompt(&self.persona), companion_tools())
            .await;
        let sid = self.session_id();
        let mut seen_facts = HashSet::new();
        let mut forwarded_requirements = Vec::new();

        for _round in 0..6usize {
            let input = self.build_input_window(&instructions, budget);
            let mut req = ResponseRequest::new(&self.config.companion_model, &input)
                .with_instructions(&instructions)
                .with_tools(&tools, ToolChoice::Auto)
                .with_session_id(&sid);
            if let Some(cb) = &on_delta {
                req = req.with_on_text_delta(wrap_think_stripping_delta(Arc::clone(cb)));
            }
            let resp = self.llm.respond(req).await?;
            let calls: Vec<(String, String, String)> = resp
                .function_calls()
                .into_iter()
                .map(|(id, n, a)| (id.to_string(), n.to_string(), a.to_string()))
                .collect();

            if calls.is_empty() {
                let cleaned = strip_think_tags(&resp.output_text()).trim().to_string();
                let reply = if cleaned.is_empty() {
                    if !forwarded_requirements.is_empty() {
                        Some("Got it — builders are on it.".into())
                    } else {
                        None
                    }
                } else {
                    Some(cleaned)
                };
                if let Some(r) = &reply {
                    self.history.push(ResponseItem::assistant(r));
                }
                let _ = self.save_history();
                return Ok(CompanionTurnOutcome {
                    reply,
                    forwarded_requirements,
                    question: None,
                });
            }

            let ask_call = calls.iter().find(|(_, n, _)| n == "ask_question").cloned();
            let non_ask_calls: Vec<(String, String, String)> = calls
                .into_iter()
                .filter(|(_, n, _)| n != "ask_question")
                .collect();

            if !non_ask_calls.is_empty() {
                // Preserve Reasoning + FunctionCall items from this turn once.
                self.history.extend(
                    resp.output
                        .iter()
                        .filter(|it| {
                            matches!(
                                it,
                                ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }
                            )
                        })
                        .cloned(),
                );
                for (cid, name, raw_args) in non_ask_calls {
                    let out = self
                        .exec_companion_side_call(
                            &ext,
                            &name,
                            &raw_args,
                            user_message,
                            &mut seen_facts,
                            &mut forwarded_requirements,
                            had_prior_spec_forward,
                            on_forward.as_ref(),
                        )
                        .await;
                    self.history
                        .push(ResponseItem::function_call_output(cid, out));
                }
                if let Some((ask_cid, _, ask_raw)) = ask_call {
                    if !self.ask_call_index.is_multiple_of(2) {
                        self.ask_call_index += 1;
                    }
                    let even_idx = self.ask_call_index;
                    let parsed_draft = parse_ask_args(&ask_raw);
                    let q = self
                        .complete_ask_question_two_beat(
                            ask_cid,
                            parsed_draft,
                            Vec::new(),
                            even_idx,
                            &instructions,
                            &tools,
                            budget,
                            &sid,
                        )
                        .await;
                    return Ok(CompanionTurnOutcome {
                        reply: None,
                        forwarded_requirements,
                        question: Some(q),
                    });
                }
                let _ = self.save_history();
                continue;
            }

            // Pure `ask_question` call on this round.
            if !self.ask_call_index.is_multiple_of(2) {
                self.ask_call_index += 1;
            }
            let even_idx = self.ask_call_index;
            let (call_id1, parsed_draft, out_items1) = decode_ask_response(&resp, even_idx);
            let q = self
                .complete_ask_question_two_beat(
                    call_id1,
                    parsed_draft,
                    out_items1,
                    even_idx,
                    &instructions,
                    &tools,
                    budget,
                    &sid,
                )
                .await;
            return Ok(CompanionTurnOutcome {
                reply: None,
                forwarded_requirements,
                question: Some(q),
            });
        }

        let fallback = if !forwarded_requirements.is_empty() {
            "Got it — builders are on it.".to_string()
        } else {
            "I finished checking that—let me know what you'd like to do next.".to_string()
        };
        self.history.push(ResponseItem::assistant(&fallback));
        let _ = self.save_history();
        Ok(CompanionTurnOutcome {
            reply: Some(fallback),
            forwarded_requirements,
            question: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn exec_companion_side_call(
        &mut self,
        ext: &AgentExtensions,
        name: &str,
        raw_args: &str,
        user_message: &str,
        seen_facts: &mut HashSet<String>,
        forwarded_requirements: &mut Vec<String>,
        had_prior_spec_forward: bool,
        on_forward: Option<&Arc<dyn Fn(String) + Send + Sync>>,
    ) -> String {
        if let Some(ext_out) = ext.try_handle_call(name, raw_args).await {
            return ext_out;
        }
        if name == "forward_to_specifier" {
            let req = extract_json_value(raw_args)
                .ok()
                .and_then(|v| {
                    v.get("requirement")
                        .and_then(|s| s.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| user_message.trim().to_string());
            let is_first_req = !had_prior_spec_forward && forwarded_requirements.is_empty();
            let formatted = if is_first_req {
                format!("User Request (Turn #0):\n{req}")
            } else {
                format!("User Request Addition:\n{req}")
            };
            forwarded_requirements.push(formatted.clone());
            if let Some(cb) = on_forward {
                cb(formatted);
            }
            return format!(
                "{FORWARD_TOOL_PREFIX}Forwarded to Specifier: {req}\n(Builders are now working on this in the background. Reply briefly in 1-2 sentences or call `ask_question` to clarify.)"
            );
        }
        let q = extract_json_value(raw_args)
            .ok()
            .and_then(|v| {
                v.get("question")
                    .and_then(|s| s.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| raw_args.to_string());
        if !seen_facts.insert(q.trim().to_ascii_lowercase()) {
            format!(
                "{FACT_TOOL_PREFIX}Already answered above. Reply directly to the user in plain language now."
            )
        } else {
            let agent = self
                .fact_agent
                .get_or_insert_with(|| ProjectFactAgent::new(&self.config, Arc::clone(&self.llm)));
            format!(
                "{FACT_TOOL_PREFIX}{}\n(Answer received — share this in plain, jargon-free language unless a different follow-up is genuinely needed.)",
                agent
                    .ask(&q)
                    .await
                    .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn complete_ask_question_two_beat(
        &mut self,
        call_id1: String,
        parsed_draft: AskQuestionArgs,
        out_items1: Vec<ResponseItem>,
        even_idx: usize,
        instructions: &str,
        tools: &[crate::openai_types::ToolDefinition],
        budget: usize,
        sid: &str,
    ) -> ClarifyingQuestion {
        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!(
                "Answer in 1st person as the user based on their preferences.\nPersona:\n{}",
                self.persona
            );
            clone
                .predict(
                    &sys,
                    &format_question_with_options(&parsed_draft.question, &parsed_draft.options),
                )
                .await
                .ok()
        } else {
            None
        };

        let final_reply = if let Some(pred) = &clone_prediction {
            self.history.extend(out_items1);
            self.history.push(ResponseItem::function_call_output(&call_id1, format!(
                "{CLONE_TOOL_PREFIX}{even_idx} -> Clone prediction (PROBABLE guess, NEVER ground truth)]: {pred}\n\
                 Refine your question, recommended options, and reasoning `note_prompt` for the real user and call `ask_question` again."
            )));
            self.ask_call_index += 1;
            let odd_idx = self.ask_call_index;
            let input2 = self.build_input_window(instructions, budget);
            let refined = match self
                .llm
                .respond(
                    ResponseRequest::new(&self.config.companion_model, &input2)
                        .with_instructions(instructions)
                        .with_tools(tools, ToolChoice::Named("ask_question".into()))
                        .with_session_id(sid),
                )
                .await
            {
                Ok(r2) => {
                    let (cid2, args2, out2) = decode_ask_response(&r2, odd_idx);
                    self.history.extend(out2);
                    self.pending_call_id = Some(cid2);
                    args2
                }
                Err(_) => {
                    let fid = format!("ask_{odd_idx}");
                    self.history.push(ResponseItem::function_call(
                        &fid,
                        "ask_question",
                        serde_json::to_string(&parsed_draft).unwrap_or_default(),
                    ));
                    self.pending_call_id = Some(fid);
                    parsed_draft
                }
            };
            self.ask_call_index += 1;
            refined
        } else {
            self.history.extend(out_items1);
            self.pending_call_id = Some(call_id1);
            self.ask_call_index += 2;
            parsed_draft
        };

        let _ = self.save_history();
        ClarifyingQuestion {
            question: final_reply.question,
            options: final_reply.options,
            multi_select: final_reply.multi_select,
            note_prompt: final_reply.note_prompt,
            clone_prediction,
        }
    }

    /// Form 2 (Direct Acknowledgment helper kept for backward-compatible callers/tests):
    /// stores the clean user message (NEVER injecting system notes into persisted history).
    pub async fn acknowledge_user_request(&mut self, user_message: &str) -> Result<String> {
        self.acknowledge_user_request_streaming(user_message, None)
            .await
    }

    pub async fn acknowledge_user_request_streaming(
        &mut self,
        user_message: &str,
        on_delta: Option<crate::llm::TextDeltaCallback>,
    ) -> Result<String> {
        validate_model_id(&self.config.companion_model)?;
        if let Some(cid) = self.pending_call_id.take() {
            self.history.push(ResponseItem::function_call_output(
                cid,
                "[User sent a new request instead of answering]",
            ));
        }
        self.history.push(ResponseItem::user(user_message));
        let model_ctx = self
            .llm
            .model_context_window(&self.config.companion_model)
            .await;
        let budget = self.config.effective_context_budget(model_ctx);
        let ext = AgentExtensions::load_for_config(&self.config, AgentRole::Companion);
        let (base_instructions, tools) = ext
            .augment(companion_system_prompt(&self.persona), companion_tools())
            .await;
        let instructions = format!("{base_instructions}\n\n{ACK_ONLY_INSTRUCTION}");
        let (input, sid) = (
            self.build_input_window(&instructions, budget),
            self.session_id(),
        );
        let mut req = ResponseRequest::new(&self.config.companion_model, &input)
            .with_instructions(&instructions)
            .with_tools(&tools, ToolChoice::None)
            .with_session_id(&sid);
        if let Some(cb) = on_delta {
            req = req.with_on_text_delta(wrap_think_stripping_delta(cb));
        }
        let resp = self.llm.respond(req).await?;
        let text = strip_think_tags(&resp.output_text());
        let ack = if text.trim().is_empty() {
            "Acknowledged — forwarded to SpecifierOrchestrator.".to_string()
        } else {
            text.trim().to_string()
        };
        self.history.push(ResponseItem::assistant(&ack));
        let _ = self.save_history();
        Ok(ack)
    }

    pub async fn draft_personalized_question(
        &mut self,
        user_message: &str,
    ) -> Result<ClarifyingQuestion> {
        self.history.push(ResponseItem::user(user_message));
        self.draft_next_question().await
    }

    /// Single-thread, KV-cache-hot OpenAI Responses API two-beat `ask_question` loop:
    /// even calls (`#0,#2,...`) query User Clone (with formatted options matching SFT 1:1) and
    /// append a native `function_call_output`; odd calls (`#1,#3,...`) refine for the real User.
    pub async fn draft_next_question(&mut self) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.companion_model)?;
        let model_ctx = self
            .llm
            .model_context_window(&self.config.companion_model)
            .await;
        let budget = self.config.effective_context_budget(model_ctx);
        let ext = AgentExtensions::load_for_config(&self.config, AgentRole::Companion);
        let (instructions, tools) = ext
            .augment(companion_system_prompt(&self.persona), companion_tools())
            .await;
        let sid = self.session_id();
        if !self.ask_call_index.is_multiple_of(2) {
            self.ask_call_index += 1;
        }

        let even_idx = self.ask_call_index;
        let mut seen_facts = std::collections::HashSet::new();
        let mut draft_resp = None;
        for round in 0..5usize {
            let input = self.build_input_window(&instructions, budget);
            let choice = if round == 4 {
                ToolChoice::Named("ask_question".into())
            } else {
                ToolChoice::Required
            };
            let resp = self
                .llm
                .respond(
                    ResponseRequest::new(&self.config.companion_model, &input)
                        .with_instructions(&instructions)
                        .with_tools(&tools, choice)
                        .with_session_id(&sid),
                )
                .await?;
            let side_calls: Vec<(String, String, String)> = resp
                .function_calls()
                .into_iter()
                .filter(|(_, n, _)| *n == "ask_project_fact" || *n == "read_skill")
                .map(|(id, n, a)| (id.to_string(), n.to_string(), a.to_string()))
                .collect();
            if !side_calls.is_empty() && round < 4 {
                self.history.extend(
                    resp.output
                        .iter()
                        .filter(|it| {
                            matches!(
                                it,
                                ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }
                            )
                        })
                        .cloned(),
                );
                for (cid, name, raw_args) in side_calls {
                    let out = if let Some(ext_out) = ext.try_handle_call(&name, &raw_args).await {
                        ext_out
                    } else {
                        let q = extract_json_value(&raw_args)
                            .ok()
                            .and_then(|v| {
                                v.get("question")
                                    .and_then(|s| s.as_str())
                                    .map(str::to_string)
                            })
                            .unwrap_or(raw_args);
                        if !seen_facts.insert(q.trim().to_ascii_lowercase()) {
                            format!(
                                "{FACT_TOOL_PREFIX}Already answered above. Call `ask_question` now to reply to the user."
                            )
                        } else {
                            let agent = self.fact_agent.get_or_insert_with(|| {
                                ProjectFactAgent::new(&self.config, Arc::clone(&self.llm))
                            });
                            format!(
                                "{FACT_TOOL_PREFIX}{}\n(Answer received — weave this in plain language into `ask_question` now unless a different follow-up is genuinely needed.)",
                                agent
                                    .ask(&q)
                                    .await
                                    .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
                            )
                        }
                    };
                    self.history
                        .push(ResponseItem::function_call_output(cid, out));
                }
                continue;
            }
            draft_resp = Some(resp);
            break;
        }
        let draft_resp = draft_resp.expect("companion loop always yields a draft response");
        let (call_id1, parsed_draft, out_items1) = decode_ask_response(&draft_resp, even_idx);
        Ok(self
            .complete_ask_question_two_beat(
                call_id1,
                parsed_draft,
                out_items1,
                even_idx,
                &instructions,
                &tools,
                budget,
                &sid,
            )
            .await)
    }

    fn build_input_window(&self, instructions: &str, budget: usize) -> Vec<ResponseItem> {
        let mut used = instructions.len().div_ceil(4) + 16;
        let mut start = self.history.len();
        for (i, item) in self.history.iter().enumerate().rev() {
            let cost = item.estimated_tokens();
            if used + cost > budget && start < self.history.len() {
                break;
            }
            used += cost;
            start = i;
        }
        while start < self.history.len() && self.history[start].is_function_call_output() {
            start += 1;
        }
        self.history[start..].to_vec()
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
        let (response, thinking) = (answer.formatted_response(), answer.thinking_text(""));
        self.turns_summarized += 1;
        let user_turn_msg = if let Some(note) = &answer.note {
            format!("{USER_ANSWER_PREFIX}{response}\n[User Reasoning (<think>)]: {note}")
        } else {
            format!("{USER_ANSWER_PREFIX}{response}")
        };
        if let Some(call_id) = self.pending_call_id.take() {
            self.history
                .push(ResponseItem::function_call_output(call_id, user_turn_msg));
        } else {
            self.history.push(ResponseItem::user(user_turn_msg));
        }
        let _ = self.save_history();
        let mut media_paths = Vec::new();
        for entry in fs::read_dir(self.config.conversation_dir.join("attachments"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let p = entry.path();
            if self.ingested_attachments.insert(p.clone())
                && let Some(stored) =
                    ingest_image_ref(&UserSettings::data_dir(), &p.to_string_lossy())
            {
                media_paths.push(stored);
            }
        }
        if let Some(path) = jsonl_path {
            record_qa_turn_with_media(
                rag,
                path,
                project,
                chat_id,
                &question.question,
                &question.options,
                &response,
                thinking,
                &media_paths,
            )?;
        } else if let Some((store, emb)) = rag {
            let b64s: Vec<String> = media_paths
                .iter()
                .filter_map(|m| resolve_media_to_base64(&UserSettings::data_dir(), m))
                .collect();
            store.add_message_multimodal(
                emb,
                project,
                chat_id,
                &question.question,
                &response,
                thinking,
                "companion_qa",
                &media_paths,
                &b64s,
            )?;
        }
        let note_line = answer
            .note
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("(none)");
        let message_for_specifier = format!(
            "Companion-User Turn #{turn}:\n- Question: {}\n- User Choice/Response: {response}\n- User Reasoning (<think> Note): {note_line}",
            question.question,
            turn = self.turns_summarized
        );
        Ok(TurnSummary {
            turn_no: self.turns_summarized,
            question: question.question.clone(),
            response,
            note: answer.note.clone(),
            message_for_specifier,
            media_paths,
        })
    }
}

fn parse_ask_args(args_str: &str) -> AskQuestionArgs {
    extract_json_value(args_str)
        .ok()
        .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
        .unwrap_or_else(|| AskQuestionArgs {
            question: args_str.trim().to_string(),
            options: Vec::new(),
            multi_select: false,
            note_prompt: default_note_prompt(),
        })
}

fn decode_ask_response(
    resp: &ModelResponse,
    idx: usize,
) -> (String, AskQuestionArgs, Vec<ResponseItem>) {
    if let Some((cid, _, args_str)) = resp.function_calls().first() {
        let args = parse_ask_args(args_str);
        let preserved: Vec<ResponseItem> = resp
            .output
            .iter()
            .filter(|it| {
                matches!(
                    it,
                    ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }
                )
            })
            .cloned()
            .collect();
        return ((*cid).to_string(), args, preserved);
    }
    let cleaned = strip_think_tags(&resp.output_text());
    let args = extract_json_value(&cleaned)
        .ok()
        .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
        .unwrap_or_else(|| AskQuestionArgs {
            question: cleaned.trim().to_string(),
            options: Vec::new(),
            multi_select: false,
            note_prompt: default_note_prompt(),
        });
    let id = format!("ask_{idx}");
    let fc = ResponseItem::function_call(
        &id,
        "ask_question",
        serde_json::to_string(&args).unwrap_or_default(),
    );
    (id, args, vec![fc])
}

pub fn load_history_file(path: &Path) -> Vec<ResponseItem> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter_map(|l| serde_json::from_str::<ResponseItem>(l.trim()).ok())
        .collect()
}
