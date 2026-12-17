use crate::{
    agent_bridge::{AgentBridge, ProbeRunHandler},
    agent_runtime::{CommonToolOutcome, ContextGate, PlanGate, RejectedCallBreaker, close_skipped_calls, collect_bash_batch, dispatch_common_tool, flush_breaker_redirect, push_async_wake_event, push_web_notification, record_bash_batch_results, run_llm_turn, sleep_until_async_event},
    cache::SpecCache, circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, SpecifierAdjudicator},
    config::{MochiConfig, UserSettings, load_persona}, envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel},
    ext_router::AgentRole, ext_runtime::AgentExtensions, freehand::FreehandDriver,
    llm::{LlmClient, ResourceMeter, ResponseItem, now_unix_ms},
    probe::{CheckKind, ProbeReport, ProbeSpec, SubjectiveEvaluator}, probe_hub::ProbeHub, probe_runner::ProbeRunner,
    prompts::{executor_system_prompt, extract_json_value}, protocol::EscalationPacket, rust_probe::discover_adapter_in,
    sandbox::{PermissionApprover, SandboxPolicy}, scheduler::{ScheduleManager, is_schedule_tool}, session::SessionStore,
    shell::{MAX_BATCH_CONCURRENCY, default_cmd_timeout, snapshot_probe_hashes}, system_log::{self, SystemEventKind},
    tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_done, guard_submit_appeal}, tools::executor_tools,
    transcript::Transcript, web_research::{WebResearchManager, WebToolkit, is_web_research_tool},
};
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::{collections::HashMap, path::{Path, PathBuf}, sync::Arc};
use tokio::sync::Mutex as AsyncMutex;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash { command: String, #[serde(default = "default_cmd_timeout")] timeout_sec: u64, #[serde(default)] reason: String },
    MarkPrunable { call_ids: Vec<String>, #[serde(default)] note: Option<String>, #[serde(default)] reason: String },
    SubmitAppeal { appeal: Appeal },
    Done { summary: String, #[serde(default)] reason: String },
}

#[derive(Debug, Clone)]
pub enum ExecutorEvent {
    TurnStarted { turn: usize, meter: String },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    ProbeFinished { probe_name: String, passed: bool, cache_hits: usize },
    CircuitTripped { probe_name: String, request_id: String, streak: usize },
    AppealResolved { summary: String },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize, edit_number: usize },
    Compacted { count: usize },
    ParseError { turn: usize, error: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorOutcome {
    Done { summary: String, turns: usize, compactions: usize, self_prunes: usize, tokens_self_pruned: usize },
    EscalatedToUser { kind: String, probe_name: String, request_id: String, question: String, contradiction: String, cache_key: Option<String>, media_paths: Vec<String>, turns: usize },
    MaxTurnsReached { turns: usize },
}

struct JudgeEscalation { probe_name: String, request_id: String, question: String, detail: String, cache_key: Option<String>, media_paths: Vec<String> }
enum DoneGate { Approved, Rejected(String), Escalated(JudgeEscalation, String) }

struct ExecutorProbeState {
    probes: Vec<ProbeSpec>, cb: CircuitBreaker, seen_vers: HashMap<String, u64>,
    last_probes_passed: bool, baseline_dirty: bool, pending_events: Vec<ExecutorEvent>, pending_escalation: Option<JudgeEscalation>,
}

pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, readonly_probe_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: &'a dyn SpecifierAdjudicator, approver: Option<Arc<dyn PermissionApprover>>,
    web: Option<WebResearchManager>, probe_hub: Option<Arc<ProbeHub>>, context_limit: usize, compaction_ratio: f32, custom_compaction: bool,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: &'a dyn SpecifierAdjudicator) -> Self {
        Self { config, llm, probes, readonly_probe_paths: Vec::new(), evaluator, specifier, approver: None, web: None, probe_hub: None, context_limit: config.effective_context_budget(None), compaction_ratio: 0.75, custom_compaction: false }
    }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_probe_hub(mut self, hub: Arc<ProbeHub>) -> Self { self.probe_hub = Some(hub); self }
    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_probe_paths = paths; self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64); self.compaction_ratio = compaction_ratio; self.custom_compaction = true; self
    }
    pub fn with_web_research(mut self, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(UserSettings::data_dir(), self.config.web_search_port, self.config.web_search_url.clone());
        let stem = self.config.transcript_path().file_stem().and_then(|s| s.to_str()).unwrap_or("default").to_string();
        self.web = Some(WebResearchManager::new(llm, self.config.research_model.clone(), tk, Some(self.config.research_dir()))
            .with_config(self.config.clone()).with_session_prefix(self.config.session_id("web_research", &format!("exec-{stem}"))).with_max_steps(self.config.max_specifier_turns));
        self
    }

    pub async fn run(&mut self, initial_prompt: &str, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let (persona, contracts, exec_tpath) = (load_persona(&self.config.persona_path), serde_json::to_string(&self.probes)?, self.config.transcript_path());
        if self.config.conversation_id.is_some() {
            for d in [self.config.project_scratchpad_dir(), self.config.conv_scratchpad_dir(), self.config.conv_assets_dir()] {
                let _ = std::fs::create_dir_all(d);
            }
            if self.config.executor_transcript_override.is_none()
                && let (Some(pid), Some(cid)) = (&self.config.project_id, &self.config.conversation_id)
                && let Some(store) = SessionStore::from_project_data_dir(&self.config.project_data_dir)
            {
                let _ = store.register_subconversation(pid, cid, "executor:default", "executor", "subconversations/executors/default.jsonl");
            }
        }
        let adapters_dir = self.config.adapters_dir();
        let _ = std::fs::create_dir_all(&adapters_dir);
        let full_log_str = Transcript::full_log_path_for(&exec_tpath).to_string_lossy().into_owned();
        let sys = executor_system_prompt(
            &persona, &contracts, &self.config.project_scratchpad_dir().display().to_string(),
            &self.config.conv_scratchpad_dir().display().to_string(), &self.config.conv_assets_dir().display().to_string(),
            &adapters_dir.display().to_string(), &self.config.extensions_dir().display().to_string(),
            &self.config.ephemeral_extensions_dir().display().to_string(), self.config.web_research_enabled,
            self.config.circuit_breaker_threshold, Some(&full_log_str),
        );
        let mut transcript = Transcript::load_or_new(sys, Some(exec_tpath.clone()))?
            .with_reply_channel(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Executor });
        let spec_cache = SpecCache::open(&self.config.cache_dir)?;
        let runner = ProbeRunner::new(spec_cache.clone(), &self.config.workspace_dir)
            .with_adapters_dir(&adapters_dir)
            .with_tool_outputs_dir(self.config.tool_outputs_dir())
            .with_sandbox_enabled(self.config.sandbox_enabled)
            .with_reveal_probe_paths(false);
        let probe_names: Vec<String> = self.probes.iter().map(|p| p.name.clone()).collect();
        let state = Arc::new(AsyncMutex::new(ExecutorProbeState {
            probes: self.probes.clone(),
            cb: CircuitBreaker::new(self.config.circuit_breaker_threshold),
            seen_vers: probe_names.iter().map(|n| (n.clone(), 1)).collect(),
            last_probes_passed: false,
            baseline_dirty: false,
            pending_events: Vec::new(),
            pending_escalation: None,
        }));

        let mut precheck_note = String::new();
        if !transcript.input_items().is_empty() && !self.probes.is_empty() && self.missing_adapters(&self.probes).is_empty()
            && let Ok((summary, all_ok, esc)) = run_probes_into_state(
                &state, &runner, self.evaluator.clone(), self.probe_hub.as_ref(), &probe_names,
                &self.config.ledger_path(), &self.config.probes_dir(), None, false,
            ).await
        {
            drain_state_events(&state, on_event).await;
            if let Some(e) = esc { return Ok(escalated_outcome(e, 0)); }
            if all_ok && self.probe_hub.as_ref().is_none_or(|h| h.all_finalized(&probe_names)) {
                return Ok(done_outcome(format!("Verified via SpecCache/Probes (0 extra LLM turns).\n{summary}"), 0, &transcript));
            }
            precheck_note = format!("\nPre-check probe results (fix failing items only):\n{summary}");
        }

        let ext = AgentExtensions::load_for_config_with_approver(self.config, AgentRole::Executor, self.approver.clone());
        let bridge_handler = make_probe_run_handler(
            Arc::clone(&state), spec_cache, self.config.workspace_dir.clone(), adapters_dir.clone(), self.config.tool_outputs_dir(),
            self.config.sandbox_enabled, self.evaluator.clone(), self.probe_hub.clone(), probe_names.clone(), self.config.ledger_path(), self.config.probes_dir(),
        );
        let _bridge = AgentBridge::start(self.config, Some(ext.clone()), Some(bridge_handler)).await.ok();
        let ro_paths: Vec<PathBuf> = transcript.full_log_path().into_iter().map(Path::to_path_buf).collect();
        let mut policy = SandboxPolicy::from_config(self.config)
            .with_extensions_from_config(self.config, true)
            .with_extra_readonly_paths(ro_paths)
            .with_hidden_paths([self.config.probes_dir()]);
        if let Some(b) = &_bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }
        let mut meter = ResourceMeter::new(self.config.max_executor_turns, self.context_limit).with_compaction_ratio(self.compaction_ratio);
        let mut drv = FreehandDriver::new(
            &self.config.workspace_dir, self.config.max_timeout_sec, self.context_limit, self.compaction_ratio,
            policy, self.approver.clone(), Some(snapshot_probe_hashes(&self.readonly_probe_paths)?),
        ).with_probe_write_guard(self.probe_hub.as_ref().map(|h| h.write_guard()));
        drv.resolve_dynamic_context(self.config, self.llm, &self.config.executor_model, self.custom_compaction, &mut meter).await;
        self.context_limit = drv.context_limit;

        let exec_stem = exec_tpath.file_stem().and_then(|s| s.to_str()).unwrap_or("default");
        let sid = self.config.session_id("executor", exec_stem);
        let mut tools = executor_tools();
        if !self.config.web_research_enabled { tools.retain(|t| !is_web_research_tool(&t.name)); }
        let instructions = ext.augment_for_bash(transcript.instructions().to_string()).await;
        transcript.sync_meter(&mut meter);
        let pre_exec_cue = "Before building, inspect the workspace and extensions, calibrate unaided limits, and stand on specialist tools. Own the underlying problem—aim far above a passable first draft.";
        let prefix = if initial_prompt.trim().is_empty() {
            format!("Workspace: {}\nImplement deliverable + stdio Adapter(s) to pass all read-only Probes.", self.config.workspace_dir.display())
        } else {
            format!("{initial_prompt}\nWorkspace: {}", self.config.workspace_dir.display())
        };
        let kickoff = format!("{prefix}\n{pre_exec_cue}{precheck_note}");
        let ext_hints = ext.task_hints(&format!("{initial_prompt} {contracts}"));
        let kickoff_meta = EnvelopeMeta {
            delta_note: (!ext_hints.trim().is_empty()).then_some(ext_hints),
            meter: Some(meter.format()),
            ..Default::default()
        };
        transcript.push_envelope(Entity::Specifier, EnvelopeEvent::ExecutorKickoff, &kickoff, kickoff_meta, now_unix_ms())?;

        let mut sched = ScheduleManager::new(self.config.resolved_data_dir(), "executor", self.config.conversation_id.clone(), Some(self.config.workspace_dir.display().to_string()), false);
        let max_turns = if self.config.max_executor_turns == 0 { usize::MAX } else { self.config.max_executor_turns };
        let (mut parse_errs, mut consecutive_rejected_done) = (0usize, 0usize);
        let mut receipt = AgentReceipt::default();
        let mut plan_gate = PlanGate::new(GuardAgent::Executor, &self.config.conv_scratchpad_dir(), exec_stem);
        let mut context_gate = ContextGate::new(GuardAgent::Executor);
        let mut breaker = RejectedCallBreaker::default();
        let exec_full_tx = transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();

        for turn in 1..=max_turns {
            if let Some(w) = &mut self.web {
                let spill = self.config.tool_outputs_dir();
                for n in w.drain_completed() {
                    let _ = sched.notify_event("web_research");
                    push_web_notification(&mut transcript, &n, "", Some(&spill))?;
                }
            }
            for s in sched.drain_fired() {
                transcript.push_runtime_notice(EnvelopeEvent::ScheduleFired, &s.format_message(), None)?;
            }
            if let Some(hub) = &self.probe_hub {
                let mut st = state.lock().await;
                let ups = hub.poll_updates(&probe_names, &mut st.seen_vers);
                if !ups.is_empty() {
                    let _ = sched.notify_event("probe_hub");
                    st.last_probes_passed = false;
                    drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                    let note = ProbeHub::apply_updates(&mut st.probes, &ups);
                    drop(st);
                    transcript.push_envelope(Entity::Specifier, EnvelopeEvent::ProbeUpdate, &note, EnvelopeMeta::default(), now_unix_ms())?;
                }
            }
            let has_pending_async = self.web.as_ref().is_some_and(|w| w.active_count() > 0) || sched.active_count() > 0;
            let turn_res = run_llm_turn(&drv, &mut transcript, &mut meter, Some(&mut context_gate), self.llm, &self.config.executor_model, &instructions, &tools, &sid, "executor", "exec", turn, None).await?;
            if let Some(st) = turn_res.pruned {
                on_event(ExecutorEvent::SelfPruned { turn, before_tokens: st.before_tokens, after_tokens: st.after_tokens, edit_number: st.edit_number });
            }
            if let Some(count) = turn_res.compacted { on_event(ExecutorEvent::Compacted { count }); }
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: GuardAgent::Executor.as_str().into(), session_id: sid.clone(), turn, context_tokens: meter.context_tokens, context_limit: meter.context_limit,
            });
            on_event(ExecutorEvent::TurnStarted { turn, meter: meter.format() });
            let (reply, mut calls) = (turn_res.resp, turn_res.calls);
            if calls.is_empty() {
                if has_pending_async && let Some(ev) = sleep_until_async_event(self.web.as_mut(), &mut sched).await {
                    push_async_wake_event(ev, &mut sched, &mut transcript, Some(&self.config.tool_outputs_dir()))?;
                    continue;
                }
                parse_errs += 1;
                on_event(ExecutorEvent::ParseError { turn, error: reply.incomplete_reason.clone().unwrap_or_else(|| "no tool call returned".into()) });
                if parse_errs > 5 { return Err(anyhow!("Executor exceeded parse retry limit: no tool call")); }
                transcript.sync_meter(&mut meter);
                let passed_now = state.lock().await.last_probes_passed;
                let hint = if reply.incomplete_reason.as_deref() == Some("max_output_tokens") {
                    "Previous response hit max_output_tokens mid-reasoning; keep reasoning concise and emit a tool call now."
                } else if passed_now {
                    "All Probes already passed — call `done(summary)` now."
                } else if plan_gate.version() == 0 {
                    "Submit your structured execution plan via `plan` first — do not emit plain text without a tool call."
                } else {
                    "Respond with a tool call (`plan`, `bash`, `mark_prunable`, `submit_appeal`, or `done`) — do not emit plain text without a tool call."
                };
                transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(meter.format()))?;
                continue;
            }
            parse_errs = 0;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" => 1u8, "submit_appeal" => 3u8, "done" => 4u8, _ => 2u8 });

            let only_async = calls.iter().all(|(_, n, _)| is_web_research_tool(n) || is_schedule_tool(n));
            let mut async_dispatched = false;
            let mut pending_redirect: Option<String> = None;
            let budget = meter.format();
            let mut idx = 0usize;
            while idx < calls.len() {
                let gctx = build_exec_guard_ctx(&state, &contracts, &exec_full_tx, &receipt, plan_gate.needs_turn2_revision()).await;
                if calls[idx].1 == "bash" {
                    let col = collect_bash_batch(&calls, &mut idx, self.llm, Some(&plan_gate), Some(&context_gate), &mut breaker, &mut pending_redirect, &mut transcript, &mut meter, &budget)?;
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                    if !col.batch.is_empty() {
                        let single_cmd = col.batch.len() == 1;
                        state.lock().await.last_probes_passed = false;
                        let bash_res = drv.exec_guarded_bash_batch(GuardAgent::Executor, self.config, self.llm, &gctx, &mut receipt, &col.batch).await;
                        let ab = record_bash_batch_results(
                            col.batch, col.raw_args, bash_res, Some(&mut plan_gate), &mut breaker,
                            &mut pending_redirect, &mut transcript, &mut meter, &budget,
                            |_, res_opt, out| {
                                if let Some(res) = res_opt {
                                    consecutive_rejected_done = 0;
                                    on_event(ExecutorEvent::BashExecuted { command: res.command.clone(), exit_code: res.exit_code, timed_out: res.timed_out });
                                }
                                out
                            },
                        )?;
                        if let Some(msg) = ab { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                        drain_state_events(&state, on_event).await;
                        let esc = {
                            let mut st = state.lock().await;
                            if !single_cmd { st.last_probes_passed = false; }
                            if st.baseline_dirty {
                                st.baseline_dirty = false;
                                if let Ok(snap) = snapshot_probe_hashes(&self.readonly_probe_paths) { drv.baseline_hashes = Some(snap); }
                            }
                            st.pending_escalation.take()
                        };
                        if let Some(e) = esc {
                            on_event(ExecutorEvent::AppealResolved { summary: format!("Judge escalated '{}/{}' to user", e.probe_name, e.request_id) });
                            close_skipped_calls(&calls[idx..], "escalated to user for Judge verdict", &mut transcript)?;
                            return Ok(escalated_outcome(e, turn));
                        }
                    }
                    continue;
                }
                let (call_id, name, args) = &calls[idx];
                idx += 1;
                match dispatch_common_tool(
                    GuardAgent::Executor, self.config, self.llm, &gctx, call_id, name, args,
                    Some(&mut plan_gate), Some(&mut context_gate), &mut breaker, &mut pending_redirect, Some(&mut receipt),
                    self.web.as_mut(), Some(&mut sched), &mut transcript, &mut meter,
                ).await? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                    CommonToolOutcome::Handled { async_dispatched: d } => { async_dispatched |= d; continue; }
                    CommonToolOutcome::NotHandled => {}
                }
                if name == "submit_appeal" {
                    let v = extract_json_value(args).unwrap_or_else(|_| serde_json::json!({}));
                    let gv = guard_submit_appeal(self.config, self.llm, &gctx, &v).await;
                    if !gv.passed {
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                            transcript.sync_meter(&mut meter);
                            transcript.push(ResponseItem::function_call_output(call_id, format!("{}\n{}", gv.feedback, meter.format())))?;
                            close_skipped_calls(&calls[idx..], &msg, &mut transcript)?;
                            return Err(anyhow!("Executor {msg}"));
                        }
                        transcript.sync_meter(&mut meter);
                        transcript.push(ResponseItem::function_call_output(call_id, format!("{}\n{}", gv.feedback, meter.format())))?;
                        continue;
                    }
                    let Ok(pkt) = EscalationPacket::parse_and_validate_stage1(&v) else {
                        transcript.sync_meter(&mut meter);
                        transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid SBAR EscalationPacket.\n{}", meter.format())))?;
                        continue;
                    };
                    let appeal = Appeal::from_escalation_packet(pkt);
                    consecutive_rejected_done = 0;
                    breaker.record_progress();
                    receipt.appeal_count += 1;
                    let res = state.lock().await.cb.adjudicate_appeal(&appeal, self.specifier).await?;
                    if let AppealResolution::EscalateToUser { question, contradiction } = &res {
                        on_event(ExecutorEvent::AppealResolved { summary: format!("Escalated to user: {question}") });
                        transcript.push(ResponseItem::function_call_output(call_id, format!("Escalated to user: {question}")))?;
                        close_skipped_calls(&calls[idx..], "appeal escalated to user", &mut transcript)?;
                        return Ok(ExecutorOutcome::EscalatedToUser {
                            kind: "contradiction".into(), probe_name: appeal.probe_name, request_id: appeal.request_id,
                            question: question.clone(), contradiction: contradiction.clone(), cache_key: None, media_paths: vec![], turns: turn,
                        });
                    }
                    let mut st = state.lock().await;
                    let fb = format_appeal_feedback(&mut st.probes, &appeal, &res, on_event);
                    if matches!(res, AppealResolution::ProbeFixed { .. }) {
                        drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                        st.last_probes_passed = false;
                    }
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{fb}\n{}", meter.format())))?;
                    continue;
                }
                let action = match decode_executor_call(name, args) {
                    Ok(a) => a,
                    Err(err) => {
                        on_event(ExecutorEvent::ParseError { turn, error: err.to_string() });
                        transcript.sync_meter(&mut meter);
                        transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid tool args ({err}).\n{}", meter.format())))?;
                        continue;
                    }
                };
                let (feedback, done_rejected) = match action {
                    ExecutorAction::Done { summary, reason } => match self.try_finalize_done(&runner, &state, &probe_names, &mut drv, on_event).await {
                        Ok(DoneGate::Approved) => {
                            let git_st = std::process::Command::new("git").arg("-C").arg(&self.config.workspace_dir).args(["status", "--short"])
                                .output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
                            let gv = guard_done(GuardAgent::Executor, self.config, self.llm, &gctx, &summary, &reason, &git_st).await;
                            if !gv.passed { (gv.feedback, true) } else {
                                transcript.push(ResponseItem::function_call_output(call_id, "ok"))?;
                                close_skipped_calls(&calls[idx..], "task completed via done", &mut transcript)?;
                                return Ok(done_outcome(summary, turn, &transcript));
                            }
                        }
                        Ok(DoneGate::Escalated(e, msg)) => {
                            transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\nPaused for user Judge verdict.")))?;
                            close_skipped_calls(&calls[idx..], "escalated to user for Judge verdict", &mut transcript)?;
                            return Ok(escalated_outcome(e, turn));
                        }
                        Ok(DoneGate::Rejected(msg)) => (msg, true),
                        Err(e) => { state.lock().await.last_probes_passed = false; (format!("DONE REJECTED — probe error: {e}"), true) }
                    },
                    _ => unreachable!(),
                };
                if done_rejected {
                    consecutive_rejected_done += 1;
                    let final_fb = if consecutive_rejected_done >= 2 {
                        format!("REPEATED REJECTION #{consecutive_rejected_done}: You called `done` {consecutive_rejected_done} times in a row without running `bash` or `submit_appeal`.\n{feedback}")
                    } else { feedback.clone() };
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{final_fb}\n{}", meter.format())))?;
                    if consecutive_rejected_done >= 6 {
                        close_skipped_calls(&calls[idx..], "aborted after repeated rejected done calls", &mut transcript)?;
                        return Err(anyhow!("Executor repeated rejected `done` {consecutive_rejected_done} consecutive times without taking corrective action (last rejection: {feedback})"));
                    }
                    if consecutive_rejected_done >= 2 {
                        let stop_msg = format!(
                            "STOP calling `done`. Your last {consecutive_rejected_done} `done` calls were rejected with zero `bash` actions in between. Read the rejection above and run `bash` NOW to fix the exact missing Adapter or failing check before calling `done` again."
                        );
                        transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, &stop_msg, Some(meter.format()))?;
                    }
                } else {
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{feedback}\n{}", meter.format())))?;
                }
            }
            flush_breaker_redirect(pending_redirect, &mut transcript, &mut meter)?;
            if only_async && async_dispatched && (self.web.as_ref().is_some_and(|w| w.active_count() > 0) || sched.active_count() > 0)
                && let Some(ev) = sleep_until_async_event(self.web.as_mut(), &mut sched).await
            {
                push_async_wake_event(ev, &mut sched, &mut transcript, Some(&self.config.tool_outputs_dir()))?;
            }
        }
        Ok(ExecutorOutcome::MaxTurnsReached { turns: self.config.max_executor_turns })
    }

    fn missing_adapters(&self, probes: &[ProbeSpec]) -> Vec<(String, PathBuf, Vec<String>)> {
        let ad = self.config.adapters_dir();
        probes.iter()
            .filter(|p| !p.requests.is_empty() && discover_adapter_in(Some(&ad), &self.config.workspace_dir, &p.name).is_err())
            .map(|p| (p.name.clone(), ad.join(&p.name), p.requests.iter().map(|r| r.id.clone()).collect()))
            .collect()
    }

    async fn try_finalize_done(
        &self,
        runner: &ProbeRunner,
        state: &Arc<AsyncMutex<ExecutorProbeState>>,
        probe_names: &[String],
        drv: &mut FreehandDriver<'_>,
        on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
    ) -> Result<DoneGate> {
        let need = {
            let mut st = state.lock().await;
            let mut n = st.probes.iter().any(|p| !p.requests.is_empty()) && !st.last_probes_passed;
            if let Some(hub) = &self.probe_hub {
                let ups = hub.poll_updates(probe_names, &mut st.seen_vers);
                if !ups.is_empty() {
                    drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                    ProbeHub::apply_updates(&mut st.probes, &ups);
                    n = true;
                }
            }
            n
        };
        if need {
            let probes_snap = state.lock().await.probes.clone();
            let missing = self.missing_adapters(&probes_snap);
            if !missing.is_empty() {
                let details: Vec<String> = missing.iter().map(|(name, path, reqs)| {
                    format!("- Probe `{name}`: create executable Adapter at `{}` handling request(s) [{}] (compile via `mochi rust build <src.rs> -o {}` or write an executable `#!` script).", path.display(), reqs.join(", "), path.display())
                }).collect();
                return Ok(DoneGate::Rejected(format!("DONE REJECTED — missing executable Adapter(s):\n{}\nUse `bash` to create the Adapter(s) and verify via `mochi probe run` before calling `done`.", details.join("\n"))));
            }
            let (p_sum, ok, esc) = run_probes_into_state(state, runner, self.evaluator.clone(), self.probe_hub.as_ref(), probe_names, &self.config.ledger_path(), &self.config.probes_dir(), None, false).await?;
            drain_state_events(state, on_event).await;
            if let Some(e) = esc { return Ok(DoneGate::Escalated(e, p_sum)); }
            if !ok {
                return Ok(DoneGate::Rejected(format!("DONE REJECTED — probes not passing yet:\n{p_sum}\nRun a counterfactual check on why your process missed these checks (limitation blindness, skipped reuse/tooling, unverified assumption, or deferred inspection) and fix the root cause before calling `done`.")));
            }
        }
        while let Some(hub) = self.probe_hub.clone() {
            if hub.all_finalized(probe_names) { break; }
            let mut seen_copy = state.lock().await.seen_vers.clone();
            let ups = hub.wait_for_update_or_finalized(probe_names, &mut seen_copy).await;
            if ups.is_empty() { break; }
            let note = {
                let mut st = state.lock().await;
                st.seen_vers = seen_copy;
                drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                ProbeHub::apply_updates(&mut st.probes, &ups)
            };
            let (p_sum, ok, esc) = run_probes_into_state(state, runner, self.evaluator.clone(), None, probe_names, &self.config.ledger_path(), &self.config.probes_dir(), None, false).await?;
            drain_state_events(state, on_event).await;
            if let Some(e) = esc { return Ok(DoneGate::Escalated(e, p_sum)); }
            if !ok {
                return Ok(DoneGate::Rejected(format!("DONE REJECTED — Probe hardened while you worked:\n{note}\n{p_sum}\nRun a counterfactual check on why your process missed these hardened invariants (limitation blindness, skipped reuse/tooling, unverified assumption, or deferred inspection) and fix the root cause before calling `done`.")));
            }
        }
        Ok(DoneGate::Approved)
    }
}

async fn build_exec_guard_ctx(
    state: &Arc<AsyncMutex<ExecutorProbeState>>,
    contracts: &str,
    full_tx: &str,
    receipt: &AgentReceipt,
    plan_needs_revision: bool,
) -> GuardContext {
    let (probe_names, constraints, live_contracts) = {
        let st = state.lock().await;
        (
            st.probes.iter().map(|p| p.name.clone()).collect::<Vec<_>>(),
            st.probes.iter().flat_map(|p| p.constraints.iter().cloned()).collect::<Vec<_>>(),
            serde_json::to_string(&st.probes).unwrap_or_else(|_| contracts.to_string()),
        )
    };
    let mut tbl = toml::Table::new();
    tbl.insert("active_probes".into(), toml::Value::Array(probe_names.iter().cloned().map(toml::Value::String).collect()));
    tbl.insert("prohibitions".into(), toml::Value::Array(constraints.into_iter().map(toml::Value::String).collect()));
    tbl.insert("probe_contracts_excerpt".into(), toml::Value::String(live_contracts.chars().take(2_500).collect()));
    GuardContext {
        agent: GuardAgent::Executor.as_str().into(),
        contract_toml: toml::to_string(&tbl).unwrap_or_default(),
        active_probes: probe_names,
        full_transcript_path: full_tx.to_string(),
        receipt: Some(receipt.clone()),
        plan_needs_revision,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn make_probe_run_handler(
    state: Arc<AsyncMutex<ExecutorProbeState>>,
    cache: SpecCache,
    workspace_dir: PathBuf,
    adapters_dir: PathBuf,
    tool_outputs_dir: PathBuf,
    sandbox_enabled: bool,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    probe_hub: Option<Arc<ProbeHub>>,
    probe_names: Vec<String>,
    ledger_path: PathBuf,
    probes_dir: PathBuf,
) -> ProbeRunHandler {
    Arc::new(move |probe_filter: Option<String>, json: bool| {
        let (state, cache, ws, ad, tod, eval, hub, pnames, lpath, pdir) = (
            Arc::clone(&state), cache.clone(), workspace_dir.clone(), adapters_dir.clone(), tool_outputs_dir.clone(),
            evaluator.clone(), probe_hub.clone(), probe_names.clone(), ledger_path.clone(), probes_dir.clone(),
        );
        Box::pin(async move {
            let runner = ProbeRunner::new(cache, &ws)
                .with_adapters_dir(&ad)
                .with_tool_outputs_dir(&tod)
                .with_sandbox_enabled(sandbox_enabled)
                .with_reveal_probe_paths(false);
            let (summary, all_ok, esc) = run_probes_into_state(&state, &runner, eval, hub.as_ref(), &pnames, &lpath, &pdir, probe_filter.as_deref(), json).await?;
            if let Some(e) = esc {
                state.lock().await.pending_escalation = Some(e);
                return Ok(format!("{summary}\nPaused for user Judge verdict."));
            }
            if all_ok && probe_filter.is_none() && !json { Ok(format!("{summary}\nAll probes passed — call `done` now.")) } else { Ok(summary) }
        })
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_probes_into_state(
    state: &Arc<AsyncMutex<ExecutorProbeState>>,
    runner: &ProbeRunner,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    probe_hub: Option<&Arc<ProbeHub>>,
    probe_names: &[String],
    ledger_path: &Path,
    probes_dir: &Path,
    probe_filter: Option<&str>,
    json: bool,
) -> Result<(String, bool, Option<JudgeEscalation>)> {
    let (pre_note, selected) = {
        let mut st = state.lock().await;
        let pre = probe_hub.map(|h| h.poll_updates(probe_names, &mut st.seen_vers)).filter(|u| !u.is_empty()).map(|u| {
            st.baseline_dirty = true;
            format!("{}\n", ProbeHub::apply_updates(&mut st.probes, &u))
        }).unwrap_or_default();
        let sel: Vec<ProbeSpec> = st.probes.iter().filter(|p| probe_filter.is_none_or(|f| p.name == f)).cloned().collect();
        (pre, sel)
    };
    if selected.is_empty() {
        return Err(anyhow!("no matching probes found{}", probe_filter.map(|f| format!(" for `{f}`")).unwrap_or_default()));
    }
    let reports: Vec<ProbeReport> = runner.run_many(&selected, evaluator, MAX_BATCH_CONCURRENCY).await?;
    let _ = crate::ledger::LivingLedger::record_reports_to_file(ledger_path, probes_dir, &reports);
    let mut st = state.lock().await;
    let (mut all_text, mut tripped, mut judge_esc, mut all_ok) = (pre_note, Vec::new(), None, !reports.is_empty());
    for report in &reports {
        let passed = report.all_passed();
        all_ok &= passed;
        st.pending_events.push(ExecutorEvent::ProbeFinished { probe_name: report.probe_name.clone(), passed, cache_hits: report.cache_hits });
        if !json { all_text.push_str(&report.format_summary()); }
        for o in &report.outcomes {
            if o.escalated {
                if judge_esc.is_none() {
                    let detail = st.probes.iter().find(|p| p.name == report.probe_name)
                        .and_then(|p| p.requests.iter().find(|r| r.id == o.request_id))
                        .map(|r| match &r.check {
                            CheckKind::Subjective { rubric, context } => if context.is_empty() { rubric.clone() } else { format!("{rubric} ({context})") },
                            _ => r.spec_code.clone(),
                        }).unwrap_or_default();
                    judge_esc = Some(JudgeEscalation { probe_name: report.probe_name.clone(), request_id: o.request_id.clone(), question: o.summary.clone(), detail, cache_key: o.cache_key.clone(), media_paths: o.media_paths.clone() });
                }
                continue;
            }
            if let CircuitState::Tripped { streak, history } = st.cb.record_outcome(&report.probe_name, &o.request_id, o.passed && report.cleanup_ok, &o.summary) {
                st.pending_events.push(ExecutorEvent::CircuitTripped { probe_name: report.probe_name.clone(), request_id: o.request_id.clone(), streak });
                tripped.push(format!(
                    "CIRCUIT_BREAKER_TRIPPED on '{}/{}' after {streak} consecutive failures ({}). Stop repeating this approach: diagnose whether you hit an unaided limitation (requiring external tools or research), a flawed process assumption, or a genuine Probe defect (call `submit_appeal` with exact stderr and Adapter output).",
                    report.probe_name, o.request_id, history.join("; ")
                ));
            }
        }
    }
    if json { all_text = serde_json::to_string_pretty(&reports)?; }
    else { for msg in tripped { all_text.push_str(&msg); all_text.push('\n'); } }
    let clean_pass = all_ok && judge_esc.is_none();
    if !json && !clean_pass {
        all_text.push_str("[Reflect: run a counterfactual check on your process—limitation blindness, skipped leverage/tooling, unverified assumption, or deferred inspection—before retrying.]\n");
    }
    if probe_filter.is_none() { st.last_probes_passed = clean_pass; }
    Ok((all_text, clean_pass, judge_esc))
}

async fn drain_state_events(state: &Arc<AsyncMutex<ExecutorProbeState>>, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) {
    for ev in std::mem::take(&mut state.lock().await.pending_events) { on_event(ev); }
}

fn done_outcome(summary: String, turns: usize, tr: &Transcript) -> ExecutorOutcome {
    ExecutorOutcome::Done { summary, turns, compactions: tr.compactions, self_prunes: tr.self_prune_count, tokens_self_pruned: tr.tokens_self_pruned }
}

fn escalated_outcome(e: JudgeEscalation, turns: usize) -> ExecutorOutcome {
    ExecutorOutcome::EscalatedToUser { kind: "judge".into(), probe_name: e.probe_name, request_id: e.request_id, question: e.question, contradiction: e.detail, cache_key: e.cache_key, media_paths: e.media_paths, turns }
}

fn decode_executor_call(name: &str, args: &str) -> Result<ExecutorAction> {
    let mut val = extract_json_value(args)?;
    if name == "submit_appeal" && val.get("appeal").is_none() {
        return Ok(ExecutorAction::SubmitAppeal { appeal: serde_json::from_value(val).context("decode submit_appeal args")? });
    }
    if let Some(obj) = val.as_object_mut() { obj.entry("action").or_insert_with(|| serde_json::Value::String(name.to_string())); }
    serde_json::from_value(val).context("decode ExecutorAction tool args")
}

fn format_appeal_feedback(probes: &mut [ProbeSpec], appeal: &Appeal, res: &AppealResolution, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> String {
    match res {
        AppealResolution::RejectedExecutorFault { reason } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Rejected (executor fault): {reason}") });
            format!("Appeal REJECTED (executor fault): {reason}")
        }
        AppealResolution::ProbeFixed { explanation, updated_probe } => {
            if let Some(ns) = updated_probe { for s in probes.iter_mut().filter(|p| p.name == appeal.probe_name) { *s = ns.clone(); } }
            on_event(ExecutorEvent::AppealResolved { summary: format!("ProbeFixed: {explanation}") });
            format!("Appeal ACCEPTED (ProbeFixed): {explanation}. Re-run `mochi probe run` in `bash`.")
        }
        AppealResolution::RejectAppeal { guidance } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Appeal Rejected: {guidance}") });
            format!("Appeal REJECTED — Probe is valid. Fix your implementation or Adapter:\n{guidance}")
        }
        AppealResolution::EscalateToUser { .. } => unreachable!(),
    }
}
