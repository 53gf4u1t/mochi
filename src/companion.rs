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
    scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool},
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
pub const FORWARD_TOOL_PREFIX: &str = "[SpecifierForward]";
pub const SKIPPED_QUESTION_PREFIX: &str = "[User sent a new ";
pub const PENDING_WIRE_NOTE: &str = "[pending]";

/// Returns the still-unanswered `ask_question` call_id (if any) from `history`.
/// A question remains pending until it receives a real user answer (either as its direct
/// `FunctionCallOutput` or as a later chronological `USER_ANSWER_PREFIX` user message after
/// an intervening chat message closed the earlier tool call with `PENDING_WIRE_NOTE`).
pub(crate) fn find_pending_ask_call_id(history: &[ResponseItem]) -> Option<String> {
    let mut pending: Option<String> = None;
    for (i, item) in history.iter().enumerate() {
        match item {
            ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => {
                let is_clone_beat = history.get(i + 1).is_some_and(|n| {
                    matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))
                });
                if !is_clone_beat {
                    pending = Some(call_id.clone());
                }
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                if pending.as_deref() == Some(call_id.as_str()) && output != PENDING_WIRE_NOTE {
                    pending = None;
                }
            }
            ResponseItem::Message {
                role: crate::llm::MessageRole::User,
                content,
            } if content.starts_with(USER_ANSWER_PREFIX) => {
                pending = None;
            }
            _ => {}
        }
    }
    pending
}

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
    metas: Vec<Option<crate::llm::ItemMeta>>,
    turns_summarized: usize,
    ask_call_index: usize,
    pending_call_id: Option<String>,
    fact_agent: Option<ProjectFactAgent>,
    sched: ScheduleManager,
    ingested_attachments: HashSet<PathBuf>,
}

impl Companion {
    pub fn new(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        clone: Option<Arc<dyn CloneBackend>>,
    ) -> Self {
        let sched = ScheduleManager::new(
            config.resolved_data_dir(),
            "companion",
            config.conversation_id.clone(),
            Some(config.workspace_dir.display().to_string()),
            true,
        );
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
        let records = load_history_records(&config.companion_transcript_path());
        let mut history = Vec::with_capacity(records.len());
        let mut metas = Vec::with_capacity(records.len());
        for rec in records {
            history.push(rec.item);
            metas.push(rec.meta);
        }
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
        let pending_call_id = find_pending_ask_call_id(&history);
        Self {
            config,
            llm,
            clone,
            persona,
            history,
            metas,
            turns_summarized,
            ask_call_index,
            pending_call_id,
            fact_agent: None,
            sched,
            ingested_attachments: HashSet::new(),
        }
    }

    pub fn take_fired_schedules(&mut self) -> Vec<ScheduleNotification> {
        self.sched.drain_fired()
    }
    pub fn history(&self) -> &[ResponseItem] {
        &self.history
    }
    pub fn metas(&self) -> &[Option<crate::llm::ItemMeta>] {
        &self.metas
    }
    pub fn ask_call_index(&self) -> usize {
        self.ask_call_index
    }
    fn push_item(&mut self, item: ResponseItem, meta: Option<crate::llm::ItemMeta>) {
        self.history.push(item);
        self.metas.push(meta);
    }
    fn extend_items(
        &mut self,
        items: impl IntoIterator<Item = ResponseItem>,
        meta: Option<crate::llm::ItemMeta>,
    ) {
        for it in items {
            self.history.push(it);
            self.metas.push(meta.clone());
        }
    }
    fn push_user_stamped(&mut self, content: &str, sent_ms: u64) {
        let deliv = crate::llm::now_unix_ms();
        let eff_sent = if sent_ms == 0 { deliv } else { sent_ms };
        let eff_deliv = deliv.max(eff_sent);
        let stamped = crate::llm::stamp_message_with_meta(content, "user", eff_sent, eff_deliv);
        self.push_item(
            ResponseItem::user(stamped),
            Some(crate::llm::ItemMeta::message("user", eff_sent, eff_deliv)),
        );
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
        #[derive(serde::Serialize)]
        struct RecordRef<'a> {
            #[serde(flatten)]
            item: &'a ResponseItem,
            #[serde(skip_serializing_if = "Option::is_none")]
            meta: Option<&'a crate::llm::ItemMeta>,
        }
        let mut buf = String::new();
        for (idx, item) in self.history.iter().enumerate() {
            let meta = self.metas.get(idx).and_then(|m| m.as_ref());
            buf.push_str(&serde_json::to_string(&RecordRef { item, meta })?);
            buf.push('\n');
        }
        crate::fs_util::atomic_write(self.config.companion_transcript_path(), buf)
    }

    /// Closes an open pending `ask_question` with a one-time `PENDING_WIRE_NOTE` output BEFORE
    /// pushing an intervening user message so the prefix stays 100% immutable (KV-cache safe),
    /// while keeping `self.pending_call_id` open for the user to answer later.
    fn persist_pending_note_if_unclosed(&mut self) {
        let Some(cid) = self.pending_call_id.clone() else {
            return;
        };
        let has_output = self.history.iter().any(|it| {
            matches!(it, ResponseItem::FunctionCallOutput { call_id, .. } if call_id == &cid)
        });
        if !has_output {
            self.push_item(
                ResponseItem::function_call_output(cid, PENDING_WIRE_NOTE),
                Some(crate::llm::ItemMeta::now()),
            );
        }
    }

    /// Routes a free-form user message cleanly:
    /// - Simple interactions (greetings, thanks, quick chat) -> direct plain-language reply, zero tools.
    /// - Codebase/project/web questions -> queries persistent Freehand `ProjectFactAgent` and replies directly.
    /// - Engineering requirements/steering -> calls `forward_to_specifier` (triggering `on_forward` immediately),
    ///   then either replies briefly or emits an `ask_question` refined through the two-beat Clone loop.
    pub async fn handle_user_message(
        &mut self,
        user_message: &str,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_forward: Option<Arc<dyn Fn(String) + Send + Sync>>,
    ) -> Result<CompanionTurnOutcome> {
        self.handle_user_message_at(user_message, crate::llm::now_unix_ms(), on_delta, on_forward)
            .await
    }

    pub async fn handle_user_message_at(
        &mut self,
        user_message: &str,
        sent_ms: u64,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_forward: Option<Arc<dyn Fn(String) + Send + Sync>>,
    ) -> Result<CompanionTurnOutcome> {
        validate_model_id(&self.config.companion_model)?;
        let had_prior_spec_forward = self.history.iter().any(|it| {
            matches!(it, ResponseItem::FunctionCall { name, .. } if name == "forward_to_specifier")
        });
        // Persist a 2-token `[pending]` wire closure once so KV-cache never invalidates,
        // while keeping the question alive for the user to answer later.
        self.persist_pending_note_if_unclosed();
        let _ = self.sched.notify_event("user");
        for fired in self.sched.drain_fired() {
            let now = crate::llm::now_unix_ms();
            self.push_item(
                ResponseItem::user(fired.format_message()),
                Some(crate::llm::ItemMeta::message("schedule", now, now)),
            );
        }
        self.push_user_stamped(user_message, sent_ms);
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
        let mut forwarded_requirements = Vec::new();

        let max_rounds = if self.config.max_specifier_turns == 0 {
            usize::MAX
        } else {
            self.config.max_specifier_turns
        };
        for _round in 0..max_rounds {
            let input = self.build_input_window(&instructions, budget);
            let mut req = ResponseRequest::new(&self.config.companion_model, &input)
                .with_instructions(&instructions)
                .with_tools(&tools, ToolChoice::Auto)
                .with_session_id(&sid);
            if let Some(cb) = &on_delta {
                req = req.with_on_text_delta(wrap_think_stripping_delta(Arc::clone(cb)));
            }
            let resp = self.llm.respond(req).await?;
            let eff_model = resp.effective_model(&self.config.companion_model);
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
                    self.push_item(
                        ResponseItem::assistant(r),
                        Some(crate::llm::ItemMeta::assistant("companion", &eff_model)),
                    );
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
                self.extend_items(
                    resp.output
                        .iter()
                        .filter(|it| {
                            matches!(
                                it,
                                ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }
                            )
                        })
                        .cloned(),
                    Some(crate::llm::ItemMeta::assistant("companion", &eff_model)),
                );
                for (cid, name, raw_args) in non_ask_calls {
                    let out = self
                        .exec_companion_side_call(
                            &ext,
                            &name,
                            &raw_args,
                            user_message,
                            &mut forwarded_requirements,
                            had_prior_spec_forward,
                            on_forward.as_ref(),
                        )
                        .await;
                    self.push_item(
                        ResponseItem::function_call_output(cid, out),
                        Some(crate::llm::ItemMeta::now()),
                    );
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
        let fb_model = self.config.companion_model.clone();
        self.push_item(
            ResponseItem::assistant(&fallback),
            Some(crate::llm::ItemMeta::assistant("companion", fb_model)),
        );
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
        forwarded_requirements: &mut Vec<String>,
        had_prior_spec_forward: bool,
        on_forward: Option<&Arc<dyn Fn(String) + Send + Sync>>,
    ) -> String {
        if let Some(ext_out) = ext.try_handle_call(name, raw_args).await {
            return ext_out;
        }
        if is_schedule_tool(name) {
            return self.sched.handle_tool_call(raw_args);
        }
        if name == "manage_extension" {
            let req = extract_json_value(raw_args)
                .ok()
                .and_then(|v| {
                    v.get("request")
                        .and_then(|s| s.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| user_message.trim().to_string());
            let out = crate::ext_maintainer::run_extension_request(
                &self.config,
                Arc::clone(&self.llm),
                &req,
            )
            .await
            .unwrap_or_else(|e| format!("Extension update failed: {e}"));
            return format!("{}{out}", crate::ext_maintainer::EXT_TOOL_PREFIX);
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
            let mut attached: Vec<String> = fs::read_dir(self.config.conversation_dir.join("attachments"))
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .map(|p| p.display().to_string())
                .collect();
            attached.sort();
            let attach_note = if attached.is_empty() {
                String::new()
            } else {
                format!(
                    "\n[Attached reference files on disk (readable by Phase-2/Executor): {}]",
                    attached.join(", ")
                )
            };
            let formatted = if is_first_req {
                format!("User Request (Turn #0):\n{req}{attach_note}")
            } else {
                format!("User Request Addition:\n{req}{attach_note}")
            };
            forwarded_requirements.push(formatted.clone());
            if let Some(cb) = on_forward {
                cb(formatted);
            }
            return format!("{FORWARD_TOOL_PREFIX} ok");
        }
        let q = extract_json_value(raw_args)
            .ok()
            .and_then(|v| {
                v.get("question")
                    .and_then(|s| s.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| raw_args.to_string());
        let agent = self
            .fact_agent
            .get_or_insert_with(|| ProjectFactAgent::new(&self.config, Arc::clone(&self.llm)));
        format!(
            "{FACT_TOOL_PREFIX}{}",
            agent
                .ask(&q)
                .await
                .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
        )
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
                "Answer in 1st person as the user based on their standing preferences.{}",
                crate::prompts::persona_block(&self.persona)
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

        let comp_model = self.config.companion_model.clone();
        let final_reply = if let Some(pred) = &clone_prediction {
            self.extend_items(
                out_items1,
                Some(crate::llm::ItemMeta::assistant("companion", &comp_model)),
            );
            self.push_item(
                ResponseItem::function_call_output(
                    &call_id1,
                    format!("{CLONE_TOOL_PREFIX}{even_idx}]: {pred}"),
                ),
                Some(crate::llm::ItemMeta::now()),
            );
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
                    let eff2 = r2.effective_model(&comp_model);
                    let (cid2, args2, out2) = decode_ask_response(&r2, odd_idx);
                    self.extend_items(out2, Some(crate::llm::ItemMeta::assistant("companion", eff2)));
                    self.pending_call_id = Some(cid2);
                    args2
                }
                Err(_) => {
                    let fid = format!("ask_{odd_idx}");
                    self.push_item(
                        ResponseItem::function_call(
                            &fid,
                            "ask_question",
                            serde_json::to_string(&parsed_draft).unwrap_or_default(),
                        ),
                        Some(crate::llm::ItemMeta::assistant("companion", &comp_model)),
                    );
                    self.pending_call_id = Some(fid);
                    parsed_draft
                }
            };
            self.ask_call_index += 1;
            refined
        } else {
            self.extend_items(
                out_items1,
                Some(crate::llm::ItemMeta::assistant("companion", &comp_model)),
            );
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
        let mut draft_resp = None;
        let max_rounds = if self.config.max_specifier_turns == 0 {
            usize::MAX
        } else {
            self.config.max_specifier_turns
        };
        for round in 0..max_rounds {
            let input = self.build_input_window(&instructions, budget);
            let choice = if round + 1 == max_rounds {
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
                .filter(|(_, n, _)| {
                    matches!(
                        *n,
                        "ask_project_fact"
                            | "read_skill"
                            | "search_extensions"
                            | "manage_extension"
                            | "schedule"
                    )
                })
                .map(|(id, n, a)| (id.to_string(), n.to_string(), a.to_string()))
                .collect();
            if !side_calls.is_empty() && round + 1 < max_rounds {
                let eff_model = resp.effective_model(&self.config.companion_model);
                self.extend_items(
                    resp.output
                        .iter()
                        .filter(|it| {
                            matches!(
                                it,
                                ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }
                            )
                        })
                        .cloned(),
                    Some(crate::llm::ItemMeta::assistant("companion", eff_model)),
                );
                for (cid, name, raw_args) in side_calls {
                    let out = if let Some(ext_out) = ext.try_handle_call(&name, &raw_args).await {
                        ext_out
                    } else if is_schedule_tool(&name) {
                        self.sched.handle_tool_call(&raw_args)
                    } else if name == "manage_extension" {
                        let req = extract_json_value(&raw_args)
                            .ok()
                            .and_then(|v| v.get("request").and_then(|s| s.as_str()).map(str::to_string))
                            .unwrap_or(raw_args);
                        let res = crate::ext_maintainer::run_extension_request(
                            &self.config,
                            Arc::clone(&self.llm),
                            &req,
                        )
                        .await
                        .unwrap_or_else(|e| format!("Extension update failed: {e}"));
                        format!("{}{res}", crate::ext_maintainer::EXT_TOOL_PREFIX)
                    } else {
                        let q = extract_json_value(&raw_args)
                            .ok()
                            .and_then(|v| {
                                v.get("question")
                                    .and_then(|s| s.as_str())
                                    .map(str::to_string)
                            })
                            .unwrap_or(raw_args);
                        let agent = self.fact_agent.get_or_insert_with(|| {
                            ProjectFactAgent::new(&self.config, Arc::clone(&self.llm))
                        });
                        format!(
                            "{FACT_TOOL_PREFIX}{}",
                            agent
                                .ask(&q)
                                .await
                                .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
                        )
                    };
                    self.push_item(
                        ResponseItem::function_call_output(cid, out),
                        Some(crate::llm::ItemMeta::now()),
                    );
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

    /// Builds the Companion wire input within `budget`:
    /// 1. When total tokens exceed `budget`, compacts cleanly in two stages:
    ///    - Strips all first-beat `ask_question` calls sent to User Clone, their Clone prediction
    ///      outputs, and their draft reasoning, keeping ONLY the second (User-facing) `ask_question`
    ///      and User answer for every Q&A turn.
    ///    - Halves Q&A turns (keeping the last half, e.g. 100 -> 50) and keeps ONLY other messages
    ///      (user messages, Companion replies, tool calls) occurring AT OR AFTER the oldest kept Q&A
    ///      turn boundary, preserving exact chronological order.
    /// 2. Projects a non-destructive wire output for any still-pending unanswered `ask_question` that
    ///    has newer messages after it so strict APIs never reject an unclosed mid-history tool call,
    ///    while keeping the question alive in `self.history` for the user to answer later.
    pub fn build_input_window(&self, instructions: &str, budget: usize) -> Vec<ResponseItem> {
        let base_tokens = instructions.len().div_ceil(4) + 16;
        let items = compact_companion_items(&self.history, budget.saturating_sub(base_tokens));
        project_pending_questions_for_wire(items)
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
        let ans_now = crate::llm::now_unix_ms();
        if let Some(call_id) = self.pending_call_id.take() {
            let is_last = matches!(
                self.history.last(),
                Some(ResponseItem::FunctionCall { call_id: last_id, .. }) if last_id == &call_id
            );
            if is_last {
                let stamped = crate::llm::stamp_message_with_meta(&user_turn_msg, "user", ans_now, ans_now);
                self.push_item(
                    ResponseItem::function_call_output(call_id, stamped),
                    Some(crate::llm::ItemMeta::message("user", ans_now, ans_now)),
                );
            } else {
                // Earlier `ask_question` was already closed with `PENDING_WIRE_NOTE` when an
                // intervening chat message arrived; append the answer chronologically at the tail
                // without mutating any prior item (100% KV-cache safe).
                let chrono_msg = if let Some(note) = &answer.note {
                    format!(
                        "{USER_ANSWER_PREFIX}[On \"{}\"]: {response}\n[User Reasoning (<think>)]: {note}",
                        question.question
                    )
                } else {
                    format!(
                        "{USER_ANSWER_PREFIX}[On \"{}\"]: {response}",
                        question.question
                    )
                };
                self.push_user_stamped(&chrono_msg, ans_now);
            }
        } else {
            self.push_user_stamped(&user_turn_msg, ans_now);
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

pub fn load_history_records(path: &Path) -> Vec<crate::llm::TranscriptRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter_map(|l| serde_json::from_str::<crate::llm::TranscriptRecord>(l.trim()).ok())
        .collect()
}

pub fn load_history_file(path: &Path) -> Vec<ResponseItem> {
    load_history_records(path)
        .into_iter()
        .map(|r| r.item)
        .collect()
}

/// Companion context compaction when history exceeds `budget`:
/// 1. Strips all first-beat `ask_question` calls sent to User Clone, their Clone prediction
///    outputs, and their immediately preceding draft reasoning — keeping ONLY the second
///    (User-facing) `ask_question` + User answer for every Q&A turn.
/// 2. If still over budget, halves Q&A turns (keeping only the last half, e.g. 100 -> 50) and
///    keeps ONLY other messages (user messages, Companion replies, tool calls) occurring at or
///    after the oldest kept Q&A turn boundary, preserving exact chronological order.
/// 3. If 0-1 Q&A turns exist and history still exceeds budget, halves by user message boundaries.
pub fn compact_companion_items(history: &[ResponseItem], budget: usize) -> Vec<ResponseItem> {
    let total_tokens = |xs: &[ResponseItem]| -> usize {
        xs.iter().map(ResponseItem::estimated_tokens).sum()
    };
    if total_tokens(history) <= budget {
        return history.to_vec();
    }

    // Step 1: Strip Clone-beat `ask_question` calls, their Clone prediction outputs, and draft reasoning.
    let clone_call_ids: HashSet<&str> = history
        .iter()
        .filter_map(|it| match it {
            ResponseItem::FunctionCallOutput { call_id, output }
                if output.starts_with(CLONE_TOOL_PREFIX) =>
            {
                Some(call_id.as_str())
            }
            _ => None,
        })
        .collect();
    let mut stripped: Vec<ResponseItem> = Vec::with_capacity(history.len());
    for (i, item) in history.iter().enumerate() {
        match item {
            ResponseItem::FunctionCall { call_id, .. }
                if clone_call_ids.contains(call_id.as_str()) =>
            {
                continue;
            }
            ResponseItem::FunctionCallOutput { call_id, .. }
                if clone_call_ids.contains(call_id.as_str()) =>
            {
                continue;
            }
            ResponseItem::Reasoning { .. }
                if matches!(
                    history.get(i + 1),
                    Some(ResponseItem::FunctionCall { call_id, .. })
                        if clone_call_ids.contains(call_id.as_str())
                ) =>
            {
                continue;
            }
            other => stripped.push(other.clone()),
        }
    }

    // Step 2: Halve Q&A turns (keeping last half) + keep only non-Q&A items AT OR AFTER the
    // boundary of the oldest kept Q&A turn, preserving chronological order.
    let mut slice: &[ResponseItem] = &stripped;
    let find_qa_starts = |xs: &[ResponseItem]| -> Vec<usize> {
        let answered_ids: HashSet<&str> = xs
            .iter()
            .filter_map(|it| match it {
                ResponseItem::FunctionCallOutput { call_id, output }
                    if output.starts_with(USER_ANSWER_PREFIX)
                        || output == PENDING_WIRE_NOTE =>
                {
                    Some(call_id.as_str())
                }
                _ => None,
            })
            .collect();
        xs.iter()
            .enumerate()
            .filter_map(|(idx, it)| match it {
                ResponseItem::FunctionCall { call_id, name, .. }
                    if name == "ask_question" && answered_ids.contains(call_id.as_str()) =>
                {
                    Some(idx)
                }
                _ => None,
            })
            .collect()
    };

    while total_tokens(slice) > budget {
        let qa_starts = find_qa_starts(slice);
        if qa_starts.len() >= 2 {
            let keep = qa_starts.len() / 2;
            let boundary = qa_starts[qa_starts.len() - keep];
            slice = &slice[boundary..];
            continue;
        }
        // Fallback for pure chat (0 or 1 Q&A turns): halve by non-orphan message boundaries.
        let msg_starts: Vec<usize> = slice
            .iter()
            .enumerate()
            .filter_map(|(idx, it)| {
                matches!(
                    it,
                    ResponseItem::Message {
                        role: crate::llm::MessageRole::User,
                        ..
                    }
                )
                .then_some(idx)
            })
            .collect();
        if msg_starts.len() >= 2 {
            let keep = msg_starts.len() / 2;
            let boundary = msg_starts[msg_starts.len() - keep];
            slice = &slice[boundary..];
            continue;
        }
        break;
    }

    let mut start = 0usize;
    while start < slice.len() && slice[start].is_function_call_output() {
        start += 1;
    }
    slice[start..].to_vec()
}

/// Projects a non-destructive wire output for any unanswered `ask_question` that sits before later
/// messages so strict API providers never reject an unclosed mid-history tool call, while leaving
/// the real question pending for the user to answer later.
fn project_pending_questions_for_wire(items: Vec<ResponseItem>) -> Vec<ResponseItem> {
    let answered: HashSet<String> = items
        .iter()
        .filter_map(|it| match it {
            ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.clone()),
            _ => None,
        })
        .collect();
    let len = items.len();
    let mut out = Vec::with_capacity(len + 1);
    for (i, item) in items.into_iter().enumerate() {
        let needs_wire_stub = if let ResponseItem::FunctionCall { call_id, name, .. } = &item {
            name == "ask_question" && !answered.contains(call_id) && i + 1 < len
        } else {
            false
        };
        let cid = if needs_wire_stub {
            match &item {
                ResponseItem::FunctionCall { call_id, .. } => Some(call_id.clone()),
                _ => None,
            }
        } else {
            None
        };
        out.push(item);
        if let Some(id) = cid {
            out.push(ResponseItem::function_call_output(id, PENDING_WIRE_NOTE));
        }
    }
    out
}
