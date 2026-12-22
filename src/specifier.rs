//! Unified `Specifier` agent: user alignment, read-only codebase inspection, sequential Probe authoring,
//! and live parallel `ExecutorPool` orchestration.

use crate::{
    agent_bridge::{AgentBridge, BridgeRole},
    agent_runtime::{
        CommonToolOutcome, FreehandDriver, PlanGate, RejectedCallBreaker, StepItem,
        close_skipped_calls, collect_bash_batch, compile_and_validate_probe, dispatch_common_tool,
        drain_web_notifications, flush_breaker_redirect, push_async_wake_event,
        reconcile_ledger_locked, record_bash_batch_results, run_llm_turn, sleep_until_async_event,
    },
    clone::{CloneBackend, JudgeEscalation, SharedRag, resolve_judge_escalation as resolve_judge_esc_inner},
    clone_data::{format_question_with_options, record_qa_turn_with_media},
    config::{MochiConfig, UserSettings, effective_step_limit, load_persona, validate_model_id},
    embedder::Embedder,
    envelope::{Sender, format_executor_message, format_message, parse_envelope},
    executor::ExecutorEvent,
    executor_pool::{ExecutorPool, FinalizeOutcome, PoolEvent, SendOutcome},
    ext_maintainer::{PostTaskEvolutionTrigger, run_extension_request, run_post_task_evolution},
    ext_router::AgentRole, ext_runtime::AgentExtensions,
    hardener::{HardenerSession, HardenerStepsCb, make_baseline_probe_run_handler},
    ledger::{ProbeMeta, load_probe_meta, parse_probe_metadata_comments, save_probe_meta},
    llm::{ItemMeta, LlmClient, MessageRole, ResourceMeter, ResponseItem, TextDeltaCallback, ToolChoice, TranscriptRecord, now_unix_ms},
    media::{ingest_image_ref, resolve_media_to_base64},
    probe_runner::{capture_baseline_rev, snapshot_baseline_copy, verify_probe_baseline},
    prompts::{extract_json_value, specifier_system_prompt},
    rag::RagStore, report::WalkthroughReport, rust_probe::validate_probe_smoke_observed,
    sandbox::{PermissionApprover, SandboxPolicy}, scheduler::ScheduleManager,
    system_log::{self, SystemEventKind, TokenUsageTotals},
    tools::specifier_tools, transcript::Transcript, web_research::{WebResearchManager, WebToolkit},
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::HashSet, fs, path::{Path, PathBuf}, sync::{Arc, Mutex as StdMutex}};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String, pub options: Vec<String>, pub multi_select: bool,
    pub note_prompt: String, pub clone_prediction: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserAnswer { pub selected: Vec<String>, pub custom: Option<String>, pub note: Option<String> }

impl UserAnswer {
    pub fn formatted_response(&self) -> String {
        let mut parts: Vec<String> = self.selected.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        if let Some(c) = self.custom.as_deref().map(str::trim).filter(|s| !s.is_empty()) { parts.push(c.to_string()); }
        if parts.is_empty() { "(no selection)".into() } else { parts.join(", ") }
    }
    pub fn thinking_text(&self, fallback: &str) -> String {
        self.note.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(fallback).to_string()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary { pub turn_no: usize, pub question: String, pub response: String, pub note: Option<String>, pub media_paths: Vec<String> }

#[derive(Debug, Clone)]
pub enum SpecifierEvent {
    Status(String),
    StepsUpdated { target: String, steps: Vec<StepItem> },
    HardenerReply { slug: String, reply: String },
    ProbePublished { probe_name: String, is_update: bool },
    ExecutorEvent { probe_name: String, event: ExecutorEvent },
    ExecutorFinished { probe_name: String, passed: bool, merged: bool, summary: String },
    JudgeEscalated(JudgeEscalation),
    WalkthroughReady(Box<WalkthroughReport>),
}

pub type SpecifierEventCb = Arc<dyn Fn(SpecifierEvent) + Send + Sync>;

#[derive(Debug, Clone, Default)]
pub struct SpecifierTurnOutcome {
    pub assistant_text: String, pub question: Option<ClarifyingQuestion>, pub escalations: Vec<JudgeEscalation>,
    pub walkthrough: Option<WalkthroughReport>, pub probes_total: usize, pub probes_passed: usize,
    pub active_executors: usize, pub turns: usize, pub self_prunes: usize,
}

pub struct Specifier {
    config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>, approver: Option<Arc<dyn PermissionApprover>>,
    headless: bool, persona: String, transcript: Transcript, meter: ResourceMeter,
    plan_gate: PlanGate, hardener: HardenerSession, pool: ExecutorPool,
    web: Option<WebResearchManager>, sched: ScheduleManager, published_probes: HashSet<String>,
    baseline_snapshot: Option<PathBuf>, pending_question_call_id: Option<String>,
    pending_steering_receipts: Vec<String>, pending_escalations: Vec<JudgeEscalation>,
    last_user_goal: String, turns_summarized: usize, ingested_attachments: HashSet<PathBuf>,
    on_event: Option<SpecifierEventCb>,
}

impl Specifier {
    pub fn new(config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>) -> Result<Self> {
        let persona = load_persona(&config.persona_path);
        for d in [config.probes_dir(), config.conv_scratchpad_dir(), config.project_scratchpad_dir(), config.conv_assets_dir()] { let _ = fs::create_dir_all(d); }
        let tpath = config.specifier_transcript_path();
        let full_log = Transcript::full_log_path_for(&tpath).to_string_lossy().into_owned();
        let mut transcript = Transcript::load_or_new(build_specifier_sys(&config, &persona, false, Some(&full_log)), Some(tpath))?;
        let meter = ResourceMeter::new(config.max_specifier_turns, config.effective_context_budget(None)).with_compaction_ratio(0.75);
        let plan_gate = PlanGate::from_transcript("specifier", &config.conv_scratchpad_dir(), "specifier", &transcript);
        let hardener = HardenerSession::new(config.clone(), Arc::clone(&llm), None);
        let pool = ExecutorPool::new(config.clone(), settings.clone(), Arc::clone(&llm), None, 4);
        let web = config.web_research_enabled.then(|| {
            let tk = WebToolkit::new(config.resolved_data_dir(), config.web_search_port, config.web_search_url.clone());
            WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
                .with_config(config.clone()).with_session_prefix(config.session_id("web_research", "specifier")).with_max_steps(config.max_specifier_turns)
        });
        let sched = ScheduleManager::new(config.resolved_data_dir(), "specifier", config.conversation_id.clone(), Some(config.workspace_dir.display().to_string()));
        let published_probes = scan_existing_probe_dirs(&config.probes_dir());
        let pending_question_call_id = find_unanswered_ask_call_id(&transcript.items);
        // Close any non-`ask_question` tool calls interrupted by a prior cancel/crash so the Responses API stays valid.
        for cid in find_dangling_non_ask_call_ids(&transcript.items) {
            let _ = transcript.push(ResponseItem::function_call_output(cid, "Cancelled before tool finished."));
        }
        Ok(Self {
            config, settings, llm, clone: None, approver: None, headless: false, persona, transcript, meter,
            plan_gate, hardener, pool, web, sched, published_probes, baseline_snapshot: None, pending_question_call_id,
            pending_steering_receipts: Vec::new(), pending_escalations: Vec::new(), last_user_goal: String::new(),
            turns_summarized: 0, ingested_attachments: HashSet::new(), on_event: None,
        })
    }

    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        let full_log = self.transcript.full_log_path().map(|p| p.to_string_lossy().into_owned());
        let _ = self.transcript.set_instructions(build_specifier_sys(&self.config, &self.persona, headless, full_log.as_deref()));
        self
    }
    pub fn with_clone(mut self, clone: Arc<dyn CloneBackend>) -> Self { self.clone = Some(clone); self }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self {
        self.approver = Some(Arc::clone(&approver)); self.hardener.set_approver(Arc::clone(&approver)); self.pool.set_approver(approver); self
    }
    pub fn with_shared_usage(mut self, usage: Arc<StdMutex<TokenUsageTotals>>) -> Self { self.pool = self.pool.with_shared_usage(usage); self }
    pub fn with_event_callback(mut self, cb: SpecifierEventCb) -> Self { self.on_event = Some(cb); self }
    pub fn config(&self) -> &MochiConfig { &self.config }
    pub fn settings(&self) -> &UserSettings { &self.settings }
    pub fn history(&self) -> &[ResponseItem] { &self.transcript.items }
    pub fn meter(&self) -> &ResourceMeter { &self.meter }
    pub fn active_executors(&self) -> usize { self.pool.active_count() }
    pub fn probe_counts(&self) -> (usize, usize) { self.pool.probe_counts() }
    pub fn steer_executor(&mut self, probe_name: &str, message: &str) -> Result<SendOutcome> { self.pool.send_message(probe_name, message) }
    pub fn update_runtime(&mut self, config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>) {
        self.config = config.clone(); self.settings = settings.clone(); self.llm = Arc::clone(&llm);
        self.hardener.update_runtime(config.clone(), Arc::clone(&llm)); self.pool.update_runtime(config, settings, llm);
    }
    pub fn shutdown(&mut self) { self.pool.shutdown_all(); self.hardener.reset(); }
    fn emit(&self, ev: SpecifierEvent) { if let Some(cb) = &self.on_event { cb(ev); } }

    /// Processes a user message (and optional attachments). In headless mode, stays in the reactive loop
    /// until all spawned Executors complete, reconcile, and generate the `$0` Walkthrough Report.
    pub async fn run_user_message(&mut self, user_message: &str, attachments: &[PathBuf]) -> Result<SpecifierTurnOutcome> {
        self.run_user_message_streaming(user_message, attachments, None).await
    }
    pub async fn run_user_message_streaming(&mut self, user_message: &str, attachments: &[PathBuf], on_delta: Option<TextDeltaCallback>) -> Result<SpecifierTurnOutcome> {
        self.run_user_message_at(user_message, now_unix_ms(), attachments, on_delta).await
    }
    pub async fn run_user_message_at(&mut self, user_message: &str, sent_ms: u64, attachments: &[PathBuf], on_delta: Option<TextDeltaCallback>) -> Result<SpecifierTurnOutcome> {
        validate_model_id(&self.config.specifier_model)?;
        self.pool.reset_telemetry_window();
        let mut full_msg = user_message.trim().to_string();
        if !attachments.is_empty() {
            let list: Vec<String> = attachments.iter().map(|p| p.display().to_string()).collect();
            if !full_msg.is_empty() { full_msg.push_str("\n\n"); }
            full_msg.push_str(&format!("Attached files: {}", list.join(", ")));
        }
        self.last_user_goal = full_msg.clone();
        system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::UserMessage {
            channel: if self.headless { "headless" } else { "interactive" }.into(), chars: full_msg.len(), attachments: attachments.len(),
        });
        if let Some(dangling) = self.pending_question_call_id.take() {
            let _ = self.transcript.push(ResponseItem::function_call_output(dangling, format!("User replied directly: {full_msg}")));
        }
        self.transcript.sync_meter(&mut self.meter);
        self.transcript.push_user_message(&full_msg, sent_ms, Some(&self.meter.format()))?;
        self.run_loop(on_delta).await
    }

    /// Continues the conversation immediately after `ingest_user_answer(...)`.
    pub async fn continue_after_answer(&mut self, on_delta: Option<TextDeltaCallback>) -> Result<SpecifierTurnOutcome> { self.run_loop(on_delta).await }
    /// Awaits the next background `ExecutorPool` event (for interactive TUI `tokio::select!`).
    pub async fn wait_next_pool_event(&mut self) -> Option<PoolEvent> { self.pool.recv_event().await }

    fn record_verified_walkthrough(&mut self, report: Box<WalkthroughReport>, push_notice: bool) -> Result<WalkthroughReport> {
        if push_notice {
            let card = crate::report::format_chat_completion_card(&report);
            self.transcript.push_system_notice(&format!("All probes verified and merged.\n{card}"), None)?;
        }
        self.emit(SpecifierEvent::WalkthroughReady(report.clone()));
        self.spawn_post_task_evolution(true, report.summary.clone());
        Ok(*report)
    }

    /// Handles a background `PoolEvent` delivered to an idle interactive TUI Specifier.
    /// Delivery receipts (`SteeringDelivered`) are piggybacked onto the next turn without burning an LLM call.
    pub async fn handle_background_event(&mut self, ev: PoolEvent, on_delta: Option<TextDeltaCallback>) -> Result<Option<SpecifierTurnOutcome>> {
        let should_wake = self.ingest_single_pool_event(ev)?;
        for extra in self.pool.drain_events() { let _ = self.ingest_single_pool_event(extra)?; }
        let mut walkthrough = None;
        if self.pool.active_count() == 0 && self.pool.has_unfinalized_pass() {
            match self.pool.finalize_all(&self.last_user_goal.clone()).await? {
                FinalizeOutcome::Verified(report) => walkthrough = Some(self.record_verified_walkthrough(report, true)?),
                FinalizeOutcome::Escalated(esc) => { self.emit(SpecifierEvent::JudgeEscalated(esc.clone())); self.pending_escalations.push(esc); }
                FinalizeOutcome::Unresolved(detail) => self.transcript.push_system_notice(&format!("Cross-probe reconciliation failed:\n{detail}"), None)?,
            }
        }
        if !should_wake && walkthrough.is_none() && self.pending_escalations.is_empty() { return Ok(None); }
        if !self.pending_escalations.is_empty() {
            let escs = std::mem::take(&mut self.pending_escalations);
            return Ok(Some(self.build_outcome(String::new(), None, escs, walkthrough)));
        }
        let mut outcome = self.run_loop(on_delta).await?;
        if outcome.walkthrough.is_none() { outcome.walkthrough = walkthrough; }
        Ok(Some(outcome))
    }

    pub async fn ingest_user_answer(
        &mut self, question: &ClarifyingQuestion, answer: &UserAnswer,
        rag: Option<(&mut RagStore, &dyn Embedder)>, jsonl_path: Option<&Path>, project: &str, chat_id: &str,
    ) -> Result<TurnSummary> {
        let (response, thinking) = (answer.formatted_response(), answer.thinking_text(""));
        self.turns_summarized += 1;
        system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::UserMessage {
            channel: "ask_question_answer".into(), chars: response.len() + thinking.len(), attachments: 0,
        });
        let note_part = answer.note.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(|n| format!("\nUser note: {n}")).unwrap_or_default();
        let (body, ans_now) = (format!("{response}{note_part}"), now_unix_ms());
        if let Some(call_id) = self.pending_question_call_id.take() {
            let rendered = format_message(Sender::User, Some("answer"), &body, None);
            self.transcript.push_with_meta(ResponseItem::function_call_output(call_id, rendered), Some(ItemMeta::message(Sender::User.meta_key(), ans_now, ans_now)))?;
        } else {
            self.transcript.push_user_message(&format!("Answer to \"{}\": {body}", question.question), ans_now, None)?;
        }
        let mut media_paths = Vec::new();
        for entry in fs::read_dir(self.config.conversation_dir.join("attachments")).into_iter().flatten().flatten() {
            let p = entry.path();
            if self.ingested_attachments.insert(p.clone()) && let Some(stored) = ingest_image_ref(&UserSettings::data_dir(), &p.to_string_lossy()) { media_paths.push(stored); }
        }
        if let Some(path) = jsonl_path {
            record_qa_turn_with_media(rag, path, project, chat_id, &question.question, &question.options, &response, &thinking, &media_paths)?;
        } else if let Some((store, emb)) = rag {
            let b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&UserSettings::data_dir(), m)).collect();
            store.add_message_multimodal(emb, project, chat_id, &question.question, &response, &thinking, "specifier_qa", &media_paths, &b64s)?;
        }
        Ok(TurnSummary { turn_no: self.turns_summarized, question: question.question.clone(), response, note: answer.note.clone(), media_paths })
    }

    /// Resolves a user verdict on a high-stake subjective Judge escalation and resumes the paused Executor.
    pub async fn resolve_judge_escalation(&mut self, esc: &JudgeEscalation, resolution: &str, reasoning: &str, shared_rag: &SharedRag, conv_id: &str) -> Result<String> {
        let (_passed, note, summary) = resolve_judge_esc_inner(&self.config, &self.settings, self.llm.as_ref(), shared_rag, conv_id, esc, resolution, reasoning).await;
        let _ = self.pool.send_message(&esc.probe_name, &note)?;
        Ok(summary)
    }

    fn push_executor_inbox(&mut self, probe_name: &str, status: &str, merged_tag: Option<&str>, body: &str) -> Result<()> {
        let now = now_unix_ms();
        self.transcript.push_with_meta(
            ResponseItem::user(format_executor_message(probe_name, status, merged_tag, body)),
            Some(ItemMeta::message(Sender::Executor.meta_key(), now, now).with_event(format!("{probe_name}:{status}"))),
        )
    }

    fn ingest_single_pool_event(&mut self, ev: PoolEvent) -> Result<bool> {
        match ev {
            PoolEvent::StepsUpdated { probe_name, steps } => { self.emit(SpecifierEvent::StepsUpdated { target: format!("executor:{probe_name}"), steps }); Ok(false) }
            PoolEvent::ExecutorEvent { probe_name, event } => { self.emit(SpecifierEvent::ExecutorEvent { probe_name, event }); Ok(false) }
            PoolEvent::SteeringDelivered { probe_name, seq } => {
                self.pending_steering_receipts.push(format!("Delivered steering #{seq} to executor '{probe_name}'."));
                Ok(false)
            }
            PoolEvent::ExecutorFinished { probe_name, passed, merged, conflict, summary, .. } => {
                let status = if passed { "passed" } else { "blocked" };
                let merged_tag = passed.then_some(if merged { "yes" } else { "pending_conflict" });
                let mut body = summary.clone();
                if let Some(c) = conflict { body.push_str(&format!("\nMerge conflict (will reconcile): {c}")); }
                self.push_executor_inbox(&probe_name, status, merged_tag, &body)?;
                self.emit(SpecifierEvent::ExecutorFinished { probe_name, passed, merged, summary });
                Ok(true)
            }
            PoolEvent::ExecutorEscalated { escalation, .. } => {
                self.emit(SpecifierEvent::JudgeEscalated(escalation.clone())); self.pending_escalations.push(escalation); Ok(true)
            }
            PoolEvent::ExecutorFailed { probe_name, error } => {
                self.push_executor_inbox(&probe_name, "failed", None, &error)?;
                self.emit(SpecifierEvent::ExecutorFinished { probe_name, passed: false, merged: false, summary: error });
                Ok(true)
            }
        }
    }

    fn flush_piggybacked_receipts(&mut self) -> Result<()> {
        if self.pending_steering_receipts.is_empty() { return Ok(()); }
        let note = std::mem::take(&mut self.pending_steering_receipts).join("\n");
        self.transcript.push_system_notice(&note, None)
    }

    async fn run_loop(&mut self, on_delta: Option<TextDeltaCallback>) -> Result<SpecifierTurnOutcome> {
        let probes_dir = self.config.probes_dir();
        let ext = AgentExtensions::load_for_config_with_approver(&self.config, AgentRole::Specifier, self.approver.clone());
        let _bridge = AgentBridge::start(
            &self.config, BridgeRole::Specifier { probes_dir: probes_dir.clone() },
            Some(ext.clone()), Some(make_baseline_probe_run_handler(self.config.clone())),
        ).await.ok();

        let ro_paths: Vec<PathBuf> = self.transcript.full_log_path().into_iter().map(Path::to_path_buf).collect();
        let mut policy = SandboxPolicy::from_config(&self.config).with_workspace_readonly(true)
            .with_extra_readonly_paths(ro_paths).with_extensions_from_config(&self.config, false);
        policy.add_allowed_path(probes_dir);
        if let Some(b) = &_bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }

        let (model, ws_dir) = (self.config.specifier_model.clone(), self.config.workspace_dir.clone());
        let mut drv = FreehandDriver::new(&ws_dir, self.config.max_timeout_sec, self.meter.context_limit, 0.75, policy, self.approver.clone(), None);
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &model, false, &mut self.meter).await;

        let (tools, sid, max_steps, spill_dir) = (
            specifier_tools(self.headless, self.config.web_research_enabled), self.config.session_id("specifier", "main"),
            effective_step_limit(self.config.max_specifier_turns), self.config.tool_outputs_dir(),
        );
        let instructions = ext.augment_for_bash(self.transcript.instructions().to_string()).await;
        let (mut breaker, mut parse_errs, mut last_walkthrough) = (RejectedCallBreaker::default(), 0usize, None::<WalkthroughReport>);

        for _ in 0..max_steps {
            for ev in self.pool.drain_events() { let _ = self.ingest_single_pool_event(ev)?; }
            if let Some(w) = &mut self.web { drain_web_notifications(w, &mut self.transcript, Some(&spill_dir))?; }
            for s in self.sched.drain_fired() { self.transcript.push_system_notice(&s.format_message(), None)?; }
            self.flush_piggybacked_receipts()?;

            if !self.pending_escalations.is_empty() {
                let escs = std::mem::take(&mut self.pending_escalations);
                return Ok(self.build_outcome(String::new(), None, escs, last_walkthrough));
            }

            let turn_num = self.meter.turn + 1;
            let turn = run_llm_turn(&drv, &mut self.transcript, &mut self.meter, self.llm.as_ref(), &model, &instructions, &tools, ToolChoice::Auto, &sid, "specifier", turn_num, on_delta.clone()).await?;
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: "specifier".into(), session_id: sid.clone(), turn: turn_num, context_tokens: self.meter.context_tokens, context_limit: self.meter.context_limit,
            });

            let (resp, mut calls) = (turn.resp, turn.calls);
            if calls.is_empty() {
                let txt = resp.output_text().trim().to_string();
                if resp.incomplete_reason.is_some() && txt.is_empty() {
                    parse_errs += 1;
                    if parse_errs > 5 { return Err(anyhow!("Specifier exceeded empty/truncated response retry limit")); }
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push_system_notice("Previous response was truncated. Continue cleanly.", Some(&self.meter.format()))?;
                    continue;
                }
                let has_web_or_sched = self.web.as_ref().is_some_and(|w| w.active_count() > 0) || self.sched.active_count() > 0;
                if self.headless {
                    if self.pool.active_count() > 0 || has_web_or_sched {
                        self.wait_for_any_async_event(&spill_dir).await?;
                        if !self.pending_escalations.is_empty() {
                            let escs = std::mem::take(&mut self.pending_escalations);
                            return Ok(self.build_outcome(txt, None, escs, last_walkthrough));
                        }
                        continue;
                    }
                    if self.pool.has_unfinalized_pass() {
                        match self.pool.finalize_all(&self.last_user_goal.clone()).await? {
                            FinalizeOutcome::Verified(report) => {
                                let rep = self.record_verified_walkthrough(report, true)?;
                                if !txt.is_empty() { return Ok(self.build_outcome(txt, None, Vec::new(), Some(rep))); }
                                last_walkthrough = Some(rep); continue;
                            }
                            FinalizeOutcome::Escalated(esc) => {
                                self.emit(SpecifierEvent::JudgeEscalated(esc.clone()));
                                return Ok(self.build_outcome(txt, None, vec![esc], last_walkthrough));
                            }
                            FinalizeOutcome::Unresolved(detail) => {
                                self.transcript.push_system_notice(&format!("Cross-probe reconciliation failed:\n{detail}"), None)?;
                                continue;
                            }
                        }
                    }
                    return Ok(self.build_outcome(txt, None, Vec::new(), last_walkthrough));
                }
                if txt.is_empty() && has_web_or_sched && let Some(ev) = sleep_until_async_event(self.web.as_mut(), &mut self.sched).await {
                    push_async_wake_event(ev, &mut self.sched, &mut self.transcript, Some(&spill_dir))?;
                    continue;
                }
                if self.pool.active_count() == 0 && self.pool.has_unfinalized_pass()
                    && let FinalizeOutcome::Verified(report) = self.pool.finalize_all(&self.last_user_goal.clone()).await?
                {
                    last_walkthrough = Some(self.record_verified_walkthrough(report, false)?);
                }
                return Ok(self.build_outcome(txt, None, Vec::new(), last_walkthrough));
            }

            parse_errs = 0;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" => 1u8, _ => 2u8 });
            let is_schedule_only_turn = !calls.is_empty() && calls.iter().any(|(_, n, _)| n == "schedule")
                && calls.iter().all(|(_, n, _)| matches!(n.as_str(), "schedule" | "mark_prunable"));
            let (mut pending_redirect, mut idx) = (None::<String>, 0usize);
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let col = match collect_bash_batch(&calls, &mut idx, Some(&self.plan_gate), &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter) {
                        Ok(c) => c,
                        Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), &mut self.transcript); return Err(e); }
                    };
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("Specifier {msg}")); }
                    if !col.batch.is_empty() {
                        let res = drv.exec_bash_batch("specifier", &self.config, &col.batch).await;
                        if let Some(msg) = record_bash_batch_results(col.batch, col.raw_args, res, &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, |_, _, o| o)? {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("Specifier {msg}"));
                        }
                    }
                    continue;
                }
                let (cid, name, raw_args) = &calls[idx]; idx += 1;
                if name == "ask_question" {
                    if self.headless {
                        self.transcript.push_tagged_tool_output(cid, "ask_question is unavailable in headless mode; decide autonomously.", Some(&self.meter))?;
                        continue;
                    }
                    match self.parse_and_predict_question(raw_args).await {
                        Ok(question) => {
                            self.pending_question_call_id = Some(cid.clone());
                            close_skipped_calls(&calls[idx..], "waiting for user answer to ask_question", &mut self.transcript)?;
                            return Ok(self.build_outcome(String::new(), Some(question), Vec::new(), last_walkthrough));
                        }
                        Err(e) => {
                            let aborted = breaker.track_rejection(name, raw_args, &mut pending_redirect);
                            self.transcript.push_tagged_tool_output(cid, &format!("Invalid ask_question args: {e}"), Some(&self.meter))?;
                            if let Some(msg) = aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("Specifier {msg}")); }
                            continue;
                        }
                    }
                }
                match dispatch_common_tool(cid, name, raw_args, Some(&mut self.plan_gate), None, &mut breaker, &mut pending_redirect, self.web.as_mut(), Some(&mut self.sched), &mut self.transcript, &mut self.meter)? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("Specifier {msg}")); }
                    CommonToolOutcome::Handled { .. } => continue,
                    CommonToolOutcome::NotHandled => {}
                }
                let (ok, out) = match name.as_str() {
                    "message_hardener" => self.handle_message_hardener(raw_args).await,
                    "publish_probe" => self.handle_publish_probe(raw_args).await,
                    "remove_probe" => self.handle_remove_probe(raw_args).await,
                    "message_executor" => self.handle_message_executor(raw_args),
                    "check_status" => self.handle_check_status(raw_args),
                    "manage_extension" => self.handle_manage_extension(raw_args).await,
                    _ => (false, format!("Unknown tool `{name}`.")),
                };
                let aborted = if ok { breaker.record_progress(); None } else { breaker.track_rejection(name, raw_args, &mut pending_redirect) };
                self.transcript.sync_meter(&mut self.meter);
                self.transcript.push_tagged_tool_output(cid, &out, Some(&self.meter))?;
                if let Some(msg) = aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("Specifier {msg}")); }
            }
            flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;
            if is_schedule_only_turn && self.sched.active_count() > 0 { self.wait_for_any_async_event(&spill_dir).await?; }
        }
        Ok(self.build_outcome("Specifier reached maximum turn limit.".into(), None, Vec::new(), last_walkthrough))
    }

    async fn wait_for_any_async_event(&mut self, spill_dir: &Path) -> Result<()> {
        loop {
            let has_exec = self.pool.active_count() > 0;
            let has_other = self.web.as_ref().is_some_and(|w| w.active_count() > 0) || self.sched.active_count() > 0;
            match (has_exec, has_other) {
                (true, true) => tokio::select! {
                    ev = self.pool.recv_event() => match ev {
                        Some(e) => if self.ingest_single_pool_event(e)? || self.pool.active_count() == 0 { let _ = self.sched.notify_event("executor"); return Ok(()); },
                        None => return Ok(()),
                    },
                    aev = sleep_until_async_event(self.web.as_mut(), &mut self.sched) => {
                        if let Some(a) = aev { push_async_wake_event(a, &mut self.sched, &mut self.transcript, Some(spill_dir))?; }
                        return Ok(());
                    }
                },
                (true, false) => match self.pool.recv_event().await {
                    Some(e) => if self.ingest_single_pool_event(e)? || self.pool.active_count() == 0 { let _ = self.sched.notify_event("executor"); return Ok(()); },
                    None => return Ok(()),
                },
                (false, true) => {
                    if let Some(a) = sleep_until_async_event(self.web.as_mut(), &mut self.sched).await {
                        push_async_wake_event(a, &mut self.sched, &mut self.transcript, Some(spill_dir))?;
                    }
                    return Ok(());
                }
                (false, false) => return Ok(()),
            }
        }
    }

    async fn parse_and_predict_question(&self, raw_args: &str) -> Result<ClarifyingQuestion> {
        let mut q = parse_clarifying_question_json(raw_args)?;
        if let Some(clone) = &self.clone {
            let sys = format!("Answer in 1st person as the user based on their standing preferences.{}", crate::prompts::persona_block(&self.persona));
            q.clone_prediction = clone.predict(&sys, &format_question_with_options(&q.question, &q.options)).await.ok();
        }
        Ok(q)
    }

    async fn handle_message_hardener(&mut self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `message_hardener`.".into()); };
        let msg = v.get("message").and_then(Value::as_str).unwrap_or("").trim();
        if msg.is_empty() { return (false, "`message` must be non-empty.".into()); }
        let reset = v.get("reset").and_then(Value::as_bool).unwrap_or(false);
        let unpublished = self.unpublished_probe_dirs();
        let preferred_slug = (unpublished.len() == 1).then(|| unpublished[0].clone());
        let cb_clone = self.on_event.clone();
        let on_steps = cb_clone.as_ref().map(|cb| {
            let cb_inner = Arc::clone(cb);
            move |slug: &str, steps: Vec<StepItem>| cb_inner(SpecifierEvent::StepsUpdated { target: format!("hardener:{slug}"), steps })
        });
        let step_ref: Option<HardenerStepsCb<'_>> = on_steps.as_ref().map(|f| f as HardenerStepsCb<'_>);
        self.emit(SpecifierEvent::Status("Consulting Hardener...".into()));
        match self.hardener.send(msg, reset, preferred_slug.as_deref(), step_ref).await {
            Ok((slug, reply)) => { self.emit(SpecifierEvent::HardenerReply { slug, reply: reply.clone() }); (true, format_message(Sender::Hardener, None, &reply, None)) }
            Err(e) => (false, format!("Hardener error: {e:#}")),
        }
    }

    async fn handle_publish_probe(&mut self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `publish_probe`.".into()); };
        let probe_name = v.get("probe_name").and_then(Value::as_str).unwrap_or("").trim();
        if !(2..=64).contains(&probe_name.len()) || !probe_name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return (false, format!("Invalid `probe_name` '{probe_name}': use 2..=64 ASCII [a-zA-Z0-9_-]."));
        }
        let probes_dir = self.config.probes_dir();
        let probe_dir = probes_dir.join(probe_name);
        if !probe_dir.is_dir() { return (false, format!("Probe folder `{}` does not exist.", probe_dir.display())); }
        let (Ok(canon_root), Ok(canon_dir)) = (fs::canonicalize(&probes_dir), fs::canonicalize(&probe_dir)) else {
            return (false, format!("Failed to resolve Probe folder `{}`.", probe_dir.display()));
        };
        if !canon_dir.starts_with(&canon_root) || canon_dir == canon_root { return (false, "Probe folder escapes probes directory.".into()); }

        let (is_new, unpublished) = (!self.published_probes.contains(probe_name), self.unpublished_probe_dirs());
        // Gate 1: Code-enforced sequential 1-Probe-at-a-time authoring.
        if unpublished.len() > 1 {
            return (false, format!("Only one unpublished Probe folder may exist at a time (found: {}). Finish publishing one Probe before creating the next.", unpublished.join(", ")));
        }
        if is_new && unpublished.len() == 1 && unpublished[0] != probe_name {
            return (false, format!("Unpublished Probe `{}` already exists; publish or remove it before publishing `{probe_name}`.", unpublished[0]));
        }
        // Gate 2: Require Hardener review before publishing a brand-new Probe.
        if is_new && self.hardener.turns_since_publish() == 0 {
            return (false, "Consult Hardener via `message_hardener` before publishing a new Probe.".into());
        }
        // Gate 3: Auto-ensure `meta.json`.
        let stake = v.get("stake").and_then(Value::as_u64).map(|n| n.clamp(1, 10) as u8);
        let baseline_already_passing = v.get("baseline_already_passing").and_then(Value::as_bool).unwrap_or(false);
        if let Err(e) = ensure_probe_meta(&probe_dir, probe_name, stake, baseline_already_passing) {
            return (false, format!("Failed to write meta.json: {e:#}"));
        }
        // Gate 4: Mechanical compile + purity + private coverage + adapter portability.
        let (spec, _) = match compile_and_validate_probe(&self.config, &probe_dir, probe_name, "Remove filesystem/process/network/panic usage from `probe.rs` and verify via `mochi probe check`.").await {
            Ok(pair) => pair, Err((_, detail)) => return (false, detail),
        };
        // Gate 5: Mechanical positive `smoke_observed` check.
        if let Some(bin) = spec.probe_binary.as_deref() {
            match validate_probe_smoke_observed(bin, &spec, v.get("smoke_observed"), self.config.sandbox_enabled).await {
                Ok(errs) if !errs.is_empty() => return (false, format!("POSITIVE SMOKE CHECK FAILED:\n- {}\nFix `{}/probe.rs` or `smoke_observed`, verify via `mochi probe check`, then call `publish_probe`.", errs.join("\n- "), probe_dir.display())),
                Err(e) => return (false, format!("POSITIVE SMOKE CHECK ERROR: {e:#}")),
                Ok(_) => {}
            }
        }
        // Gate 6: Mechanical baseline verification (adapter NDJSON health + baseline falsification).
        let baseline_rev = capture_baseline_rev(&self.config.workspace_dir);
        if baseline_rev.is_none() && self.baseline_snapshot.is_none() && self.pool.active_count() == 0 {
            let snap_dst = self.config.conv_scratchpad_dir().join("baseline_snapshot");
            if snapshot_baseline_copy(&self.config.workspace_dir, &snap_dst).is_ok() { self.baseline_snapshot = Some(snap_dst); }
        }
        let scratch = self.config.conv_scratchpad_dir().join("baseline_verify");
        match verify_probe_baseline(&self.config, &spec, &scratch, baseline_rev.as_deref(), self.baseline_snapshot.as_deref()).await {
            Ok(ver) if !ver.protocol_ok => return (false, format!("BASELINE ADAPTER CHECK FAILED (protocol/cleanup error):\n{}", ver.summary)),
            Ok(ver) if !ver.silent_failures.is_empty() => return (false, format!("SILENT CHECK FAILURE on [{}]: `probe.rs --check` exited non-zero without printing a failing diagnostic to stderr.", ver.silent_failures.join(", "))),
            Ok(ver) if !baseline_already_passing && ver.all_deterministic_passed => return (false, format!("BASELINE ALREADY PASSED (0/{} failed) on unmodified workspace! Tighten the Probe so unmodified code fails (or pass `baseline_already_passing: true` only for regression Probes).\n{}", ver.deterministic_total, ver.summary)),
            Ok(_) => {}
            Err(e) => return (false, format!("BASELINE VERIFICATION ERROR: {e:#}")),
        }

        // All mechanical gates passed: update ledger, reset Hardener, and spawn worktree Executor immediately!
        reconcile_ledger_locked(&self.config);
        self.published_probes.insert(probe_name.to_string());
        self.hardener.reset();
        let kickoff = format!("Implement changes for Probe `{probe_name}`.\nTask context: {}", self.last_user_goal.chars().take(1200).collect::<String>());
        match self.pool.spawn_or_update(probe_name, spec, probe_dir, kickoff) {
            Ok(is_update) => {
                system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::ProbeEvent {
                    probe_name: probe_name.into(), phase: if is_update { "updated" } else { "published" }.into(),
                    passed: None, version: None, duration_ms: 0, detail: "executor spawned".into(),
                });
                self.emit(SpecifierEvent::ProbePublished { probe_name: probe_name.to_string(), is_update });
                (true, if is_update { format!("ok: updated '{probe_name}'; executor notified") } else { format!("ok: published '{probe_name}'; executor started") })
            }
            Err(e) => (false, format!("Failed to spawn executor for '{probe_name}': {e:#}")),
        }
    }

    async fn handle_remove_probe(&mut self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `remove_probe`.".into()); };
        let probe_name = v.get("probe_name").and_then(Value::as_str).unwrap_or("").trim();
        if probe_name.is_empty() { return (false, "`probe_name` is required.".into()); }
        match self.pool.remove(probe_name).await {
            Ok(()) => { self.published_probes.remove(probe_name); (true, "ok".into()) }
            Err(e) => (false, format!("remove_probe error: {e:#}")),
        }
    }

    fn handle_message_executor(&mut self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `message_executor`.".into()); };
        let (probe_name, message) = (v.get("probe_name").and_then(Value::as_str).unwrap_or("").trim(), v.get("message").and_then(Value::as_str).unwrap_or("").trim());
        if probe_name.is_empty() || message.is_empty() { return (false, "`probe_name` and `message` are required.".into()); }
        match self.pool.send_message(probe_name, message) {
            Ok(SendOutcome::DeliveredResumed) => (true, format!("ok: delivered (executor '{probe_name}' resumed)")),
            Ok(SendOutcome::Queued { seq }) => (true, format!("ok: queued (steering #{seq}; delivers before executor's next LLM turn)")),
            Err(e) => (false, format!("message_executor error: {e:#}")),
        }
    }

    fn handle_check_status(&mut self, raw_args: &str) -> (bool, String) {
        for ev in self.pool.drain_events() { let _ = self.ingest_single_pool_event(ev); }
        let filter = extract_json_value(raw_args).ok().and_then(|v| v.get("probe_name").and_then(Value::as_str).map(|s| s.trim().to_string())).filter(|s| !s.is_empty());
        let exec_status = self.pool.status_snapshot(filter.as_deref());
        if filter.is_some() { (true, exec_status) } else { (true, format!("{}\nExecutors:\n{exec_status}", self.hardener.status_line())) }
    }

    async fn handle_manage_extension(&self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `manage_extension`.".into()); };
        let prompt = v.get("prompt").and_then(Value::as_str).unwrap_or("").trim();
        if prompt.is_empty() { return (false, "`prompt` is required.".into()); }
        match run_extension_request(&self.config, Arc::clone(&self.llm), prompt).await {
            Ok(summary) => (true, summary), Err(e) => (false, format!("manage_extension error: {e:#}")),
        }
    }

    fn unpublished_probe_dirs(&self) -> Vec<String> {
        let mut dirs: Vec<String> = scan_existing_probe_dirs(&self.config.probes_dir()).into_iter().filter(|n| !self.published_probes.contains(n)).collect();
        dirs.sort(); dirs
    }

    fn spawn_post_task_evolution(&self, probes_passed: bool, summary: String) {
        let trigger = PostTaskEvolutionTrigger::from_conversation(&self.config, probes_passed, summary);
        let (cfg, llm) = (self.config.clone(), Arc::clone(&self.llm));
        tokio::spawn(async move { let _ = run_post_task_evolution(&cfg, llm, trigger).await; });
    }

    fn build_outcome(&self, assistant_text: String, question: Option<ClarifyingQuestion>, escalations: Vec<JudgeEscalation>, walkthrough: Option<WalkthroughReport>) -> SpecifierTurnOutcome {
        let (probes_total, probes_passed) = self.pool.probe_counts();
        SpecifierTurnOutcome {
            assistant_text, question, escalations, walkthrough, probes_total, probes_passed,
            active_executors: self.pool.active_count(), turns: self.meter.turn, self_prunes: self.transcript.self_prune_count,
        }
    }
}

fn build_specifier_sys(config: &MochiConfig, persona: &str, headless: bool, full_log: Option<&str>) -> String {
    specifier_system_prompt(
        persona, &config.workspace_dir.display().to_string(), &config.probes_dir().display().to_string(),
        &config.conv_scratchpad_dir().display().to_string(), &config.project_scratchpad_dir().display().to_string(),
        &config.conv_assets_dir().display().to_string(), &config.extensions_dir().display().to_string(),
        &config.ephemeral_extensions_dir().display().to_string(), config.web_research_enabled, headless, full_log,
    )
}

fn scan_existing_probe_dirs(probes_dir: &Path) -> HashSet<String> {
    fs::read_dir(probes_dir).into_iter().flatten().flatten().filter_map(|ent| {
        let p = ent.path();
        if !p.is_dir() { return None; }
        let name = p.file_name()?.to_str()?;
        (!name.starts_with('.')).then(|| name.to_string())
    }).collect()
}

fn ensure_probe_meta(probe_dir: &Path, probe_name: &str, stake_override: Option<u8>, baseline_already_passing: bool) -> Result<()> {
    let mut meta = load_probe_meta(probe_dir).ok().flatten().unwrap_or_else(|| {
        let rs_src = fs::read_to_string(probe_dir.join("probe.rs")).unwrap_or_default();
        if let Some(first) = parse_probe_metadata_comments(&rs_src, probe_name).0.into_iter().next() {
            ProbeMeta { id: first.id, summary: first.summary, rationale: first.rationale, context: first.context, stake: first.stake, constraints: Vec::new(), baseline_already_passing }
        } else {
            ProbeMeta { id: probe_name.to_string(), summary: format!("Verify {probe_name}"), rationale: String::new(), context: String::new(), stake: crate::probe::DEFAULT_STAKE, constraints: Vec::new(), baseline_already_passing }
        }
    });
    if let Some(s) = stake_override { meta.stake = s; }
    meta.baseline_already_passing = baseline_already_passing;
    save_probe_meta(probe_dir, &meta).context("save probe meta.json")
}

fn parse_clarifying_question_json(raw_args: &str) -> Result<ClarifyingQuestion> {
    let v = extract_json_value(raw_args)?;
    let question = v.get("question").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("non-empty `question` is required"))?.to_string();
    let options: Vec<String> = v.get("options").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect()).unwrap_or_default();
    if options.len() < 2 { anyhow::bail!("at least 2 `options` are required"); }
    let multi_select = v.get("multi_select").and_then(Value::as_bool).unwrap_or(false);
    let note_prompt = v.get("note_prompt").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
        .unwrap_or("Optional reasoning or trade-off note:").to_string();
    Ok(ClarifyingQuestion { question, options, multi_select, note_prompt, clone_prediction: None })
}

fn answered_call_ids(items: &[ResponseItem]) -> HashSet<&str> {
    items.iter().filter_map(|it| match it { ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()), _ => None }).collect()
}
fn find_unanswered_ask_call_id(items: &[ResponseItem]) -> Option<String> {
    let answered = answered_call_ids(items);
    items.iter().rev().find_map(|it| match it {
        ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" && !answered.contains(call_id.as_str()) => Some(call_id.clone()),
        _ => None,
    })
}
fn find_dangling_non_ask_call_ids(items: &[ResponseItem]) -> Vec<String> {
    let answered = answered_call_ids(items);
    items.iter().filter_map(|it| match it {
        ResponseItem::FunctionCall { call_id, name, .. } if name != "ask_question" && !answered.contains(call_id.as_str()) => Some(call_id.clone()),
        _ => None,
    }).collect()
}

pub type VisibleChatMessage = (bool, String, Option<String>);

/// Extracts clean visible user/assistant turns from `specifier.jsonl` for TUI Chat rendering.
pub fn extract_visible_chat_messages(records: &[TranscriptRecord]) -> Vec<VisibleChatMessage> {
    let ask_ids: HashSet<&str> = records.iter().filter_map(|r| match &r.item { ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => Some(call_id.as_str()), _ => None }).collect();
    let answered_ids: HashSet<&str> = records.iter().filter_map(|r| match &r.item { ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()), _ => None }).collect();
    let mut out = Vec::new();
    for rec in records {
        match &rec.item {
            ResponseItem::Message { role: MessageRole::User, content } => {
                if let Some(env) = parse_envelope(content) {
                    if env.from.eq_ignore_ascii_case("user") {
                        let ts = crate::openai_types::format_bubble_timestamp(rec.meta.as_ref(), Some(&env));
                        out.push((true, env.body, ts));
                    }
                } else if rec.meta.as_ref().and_then(|m| m.from.as_deref()).is_none_or(|f| f == "user") {
                    out.push((true, content.clone(), crate::openai_types::format_bubble_timestamp(rec.meta.as_ref(), None)));
                }
            }
            ResponseItem::Message { role: MessageRole::Assistant, content } if !content.trim().is_empty() => {
                out.push((false, content.clone(), crate::openai_types::format_bubble_timestamp(rec.meta.as_ref(), None)));
            }
            ResponseItem::FunctionCall { call_id, name, arguments } if name == "ask_question" && answered_ids.contains(call_id.as_str()) => {
                if let Ok(q) = parse_clarifying_question_json(arguments) {
                    out.push((false, q.question, crate::openai_types::format_bubble_timestamp(rec.meta.as_ref(), None)));
                }
            }
            ResponseItem::FunctionCallOutput { call_id, output } if ask_ids.contains(call_id.as_str()) => {
                let env = parse_envelope(output);
                let body = env.as_ref().map(|e| e.body.as_str()).unwrap_or(output.as_str()).trim();
                if !body.is_empty() && !body.starts_with("User replied directly:") {
                    let ts = crate::openai_types::format_bubble_timestamp(rec.meta.as_ref(), env.as_ref());
                    let display = body.split_once("\nUser note: ").map_or_else(|| body.to_string(), |(a, n)| format!("{a} [Note: {n}]"));
                    out.push((true, display, ts));
                }
            }
            _ => {}
        }
    }
    out
}

/// Loads `specifier.jsonl` and returns visible `(is_user, text, timestamp)` chat bubbles plus any unanswered `ask_question`.
pub fn hydrate_specifier_chat(path: &Path) -> (Vec<VisibleChatMessage>, Option<ClarifyingQuestion>) {
    let Ok(raw) = fs::read_to_string(path) else { return (Vec::new(), None); };
    let records: Vec<TranscriptRecord> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).filter_map(|l| serde_json::from_str(l).ok()).collect();
    let items: Vec<ResponseItem> = records.iter().map(|r| r.item.clone()).collect();
    let pending = find_unanswered_ask_call_id(&items).and_then(|cid| {
        records.iter().rev().find_map(|r| match &r.item {
            ResponseItem::FunctionCall { call_id, name, arguments } if name == "ask_question" && call_id == &cid => parse_clarifying_question_json(arguments).ok(),
            _ => None,
        })
    });
    (extract_visible_chat_messages(&records), pending)
}
