use crate::{
    agent_bridge::{AgentBridge, ProbeRunHandler},
    cache::SpecCache,
    circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, SpecifierAdjudicator},
    config::{MochiConfig, UserSettings, load_persona},
    ext_router::AgentRole,
    ext_runtime::AgentExtensions,
    freehand::{FreehandDriver, apply_guarded_mark_prunable, normalize_tool_calls},
    llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice},
    probe::{CheckKind, ProbeReport, ProbeSpec, SubjectiveEvaluator},
    probe_hub::ProbeHub,
    probe_runner::ProbeRunner,
    prompts::{executor_system_prompt, extract_json_value},
    protocol::EscalationPacket,
    rust_probe::discover_adapter_in,
    sandbox::{PermissionApprover, SandboxPolicy},
    scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool},
    session::SessionStore,
    shell::{MAX_BATCH_CONCURRENCY, default_cmd_timeout, snapshot_probe_hashes},
    system_log::{self, SystemEventKind},
    tool_guard::{
        AgentReceipt, GuardAgent, GuardContext, guard_done, guard_schedule, guard_submit_appeal,
    },
    tools::executor_tools,
    transcript::Transcript,
    web_research::{
        WebResearchManager, WebToolkit, handle_web_research_call_guarded, is_web_research_tool,
        sleep_until_next_result,
    },
};
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::{collections::HashMap, path::PathBuf, sync::Arc};
use tokio::sync::Mutex as AsyncMutex;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash {
        command: String,
        #[serde(default = "default_cmd_timeout")]
        timeout_sec: u64,
        #[serde(default)]
        reason: String,
    },
    MarkPrunable {
        call_ids: Vec<String>,
        #[serde(default)]
        note: Option<String>,
        #[serde(default)]
        reason: String,
    },
    SubmitAppeal {
        appeal: Appeal,
    },
    Done {
        summary: String,
        #[serde(default)]
        reason: String,
    },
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

struct JudgeEscalation {
    probe_name: String,
    request_id: String,
    question: String,
    detail: String,
    cache_key: Option<String>,
    media_paths: Vec<String>,
}

enum DoneGate {
    Approved,
    Rejected(String),
    Escalated(JudgeEscalation, String),
}

struct ExecutorProbeState {
    probes: Vec<ProbeSpec>,
    cb: CircuitBreaker,
    seen_vers: HashMap<String, u64>,
    last_probes_passed: bool,
    baseline_dirty: bool,
    pending_events: Vec<ExecutorEvent>,
    pending_escalation: Option<JudgeEscalation>,
}

pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig,
    llm: &'a dyn LlmClient,
    probes: Vec<ProbeSpec>,
    readonly_probe_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: &'a dyn SpecifierAdjudicator,
    approver: Option<Arc<dyn PermissionApprover>>,
    web: Option<WebResearchManager>,
    probe_hub: Option<Arc<ProbeHub>>,
    context_limit: usize,
    compaction_ratio: f32,
    custom_compaction: bool,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(
        config: &'a MochiConfig,
        llm: &'a dyn LlmClient,
        probes: Vec<ProbeSpec>,
        evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
        specifier: &'a dyn SpecifierAdjudicator,
    ) -> Self {
        Self {
            config,
            llm,
            probes,
            readonly_probe_paths: Vec::new(),
            evaluator,
            specifier,
            approver: None,
            web: None,
            probe_hub: None,
            context_limit: config.effective_context_budget(None),
            compaction_ratio: 0.75,
            custom_compaction: false,
        }
    }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_probe_hub(mut self, hub: Arc<ProbeHub>) -> Self { self.probe_hub = Some(hub); self }
    pub fn with_web_research(mut self, llm: Arc<dyn LlmClient>) -> Self {
        let (tk, stem) = (
            WebToolkit::new(UserSettings::data_dir(), self.config.web_search_port, self.config.web_search_url.clone()),
            self.config.transcript_path().file_stem().and_then(|s| s.to_str()).unwrap_or("default").to_string(),
        );
        self.web = Some(
            WebResearchManager::new(llm, self.config.research_model.clone(), tk, Some(self.config.research_dir()))
                .with_config(self.config.clone())
                .with_session_prefix(self.config.session_id("web_research", &format!("exec-{stem}")))
                .with_max_steps(self.config.max_specifier_turns),
        );
        self
    }
    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_probe_paths = paths; self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self
    }

    pub async fn run(&mut self, initial_prompt: &str, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let (persona, contracts, exec_tpath) = (
            load_persona(&self.config.persona_path),
            serde_json::to_string(&self.probes)?,
            self.config.transcript_path(),
        );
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
        let full_log_path = Transcript::full_log_path_for(&exec_tpath);
        let full_log_str = full_log_path.to_string_lossy().into_owned();
        let sys = executor_system_prompt(
            &persona,
            &contracts,
            &self.config.project_scratchpad_dir().display().to_string(),
            &self.config.conv_scratchpad_dir().display().to_string(),
            &self.config.conv_assets_dir().display().to_string(),
            &adapters_dir.display().to_string(),
            &self.config.extensions_dir().display().to_string(),
            &self.config.ephemeral_extensions_dir().display().to_string(),
            self.config.web_research_enabled,
            self.config.circuit_breaker_threshold,
            Some(&full_log_str),
        );
        let mut transcript = Transcript::load_or_new(sys, Some(exec_tpath.clone()))?;
        let spec_cache = SpecCache::open(&self.config.cache_dir)?;
        let runner = ProbeRunner::new(spec_cache.clone(), &self.config.workspace_dir).with_adapters_dir(&adapters_dir);
        let probe_names: Vec<String> = self.probes.iter().map(|p| p.name.clone()).collect();
        let seen_vers: HashMap<String, u64> = probe_names.iter().map(|n| (n.clone(), 1)).collect();
        let state = Arc::new(AsyncMutex::new(ExecutorProbeState {
            probes: self.probes.clone(),
            cb: CircuitBreaker::new(self.config.circuit_breaker_threshold),
            seen_vers,
            last_probes_passed: false,
            baseline_dirty: false,
            pending_events: Vec::new(),
            pending_escalation: None,
        }));

        let mut parse_errs = 0usize;
        let mut precheck_note = String::new();
        if !transcript.input_items().is_empty()
            && !self.probes.is_empty()
            && self.missing_adapters(&self.probes).is_empty()
            && let Ok((summary, all_ok, esc)) = run_probes_into_state(
                &state,
                &runner,
                self.evaluator.clone(),
                self.probe_hub.as_ref(),
                &probe_names,
                &self.config.ledger_path(),
                &self.config.probes_dir(),
                None,
                false,
            )
            .await
        {
            drain_state_events(&state, on_event).await;
            if let Some(e) = esc {
                return Ok(escalated_outcome(e, 0));
            }
            if all_ok && self.probe_hub.as_ref().is_none_or(|h| h.all_finalized(&probe_names)) {
                return Ok(done_outcome(format!("Verified via SpecCache/Probes (0 extra LLM turns).\n{summary}"), 0, &transcript));
            }
            precheck_note = format!("\nPre-check probe results (fix failing items only):\n{summary}");
        }

        let ext = AgentExtensions::load_for_config_with_approver(self.config, AgentRole::Executor, self.approver.clone());
        let bridge_handler = make_probe_run_handler(
            Arc::clone(&state),
            spec_cache,
            self.config.workspace_dir.clone(),
            adapters_dir.clone(),
            self.evaluator.clone(),
            self.probe_hub.clone(),
            probe_names.clone(),
            self.config.ledger_path(),
            self.config.probes_dir(),
        );
        let _bridge = AgentBridge::start(self.config, Some(ext.clone()), Some(bridge_handler)).await.ok();
        let mut ro_paths = self.readonly_probe_paths.clone();
        if let Some(ro) = transcript.full_log_path() {
            ro_paths.push(ro.to_path_buf());
        }
        let mut policy = SandboxPolicy::from_config(self.config)
            .with_extensions_from_config(self.config, true)
            .with_extra_readonly_paths(ro_paths);
        if let Some(b) = &_bridge {
            policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string());
        }
        let (mut meter, baseline) = (
            ResourceMeter::new(self.config.max_executor_turns, self.context_limit)
                .with_compaction_ratio(self.compaction_ratio),
            Some(snapshot_probe_hashes(&self.readonly_probe_paths)?),
        );
        let mut drv = FreehandDriver::new(&self.config.workspace_dir, self.config.max_timeout_sec, self.context_limit, self.compaction_ratio, policy, self.approver.clone(), baseline)
            .with_probe_write_guard(self.probe_hub.as_ref().map(|h| h.write_guard()));
        drv.resolve_dynamic_context(self.config, self.llm, &self.config.executor_model, self.custom_compaction, &mut meter).await;
        self.context_limit = drv.context_limit;

        let sid = self.config.session_id("executor", exec_tpath.file_stem().and_then(|s| s.to_str()).unwrap_or("default"));
        let mut tools = executor_tools();
        if !self.config.web_research_enabled {
            tools.retain(|t| !is_web_research_tool(&t.name));
        }
        let instructions = ext.augment_for_bash(transcript.instructions().to_string()).await;
        transcript.sync_meter(&mut meter);
        let pre_exec_cue = "Before building, inspect the workspace and extensions, calibrate unaided limits, and stand on specialist tools. Own the underlying problem—aim far above a passable first draft.";
        let mut kickoff = if initial_prompt.trim().is_empty() {
            format!("Workspace: {}\nImplement deliverable + stdio Adapter(s) to pass all read-only Probes.\n{pre_exec_cue}{precheck_note}\n{}", self.config.workspace_dir.display(), meter.format())
        } else {
            format!("{initial_prompt}\nWorkspace: {}\n{pre_exec_cue}{precheck_note}\n{}", self.config.workspace_dir.display(), meter.format())
        };
        let ext_hints = ext.task_hints(&format!("{initial_prompt} {contracts}"));
        if !ext_hints.is_empty() {
            kickoff.push_str(&ext_hints);
        }
        transcript.push_user_stamped(&kickoff, "specifier", crate::llm::now_unix_ms())?;

        let mut sched = ScheduleManager::new(
            self.config.resolved_data_dir(),
            "executor",
            self.config.conversation_id.clone(),
            Some(self.config.workspace_dir.display().to_string()),
            false,
        );
        let max_turns = if self.config.max_executor_turns == 0 { usize::MAX } else { self.config.max_executor_turns };
        let mut receipt = AgentReceipt::default();
        let mut consecutive_rejected_done = 0usize;
        let exec_full_tx = transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();
        for turn in 1..=max_turns {
            if let Some(w) = &mut self.web {
                for n in w.drain_completed() {
                    let _ = sched.notify_event("web_research");
                    let wr_body = format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report);
                    transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
                }
            }
            for s in sched.drain_fired() {
                transcript.push_user_stamped(&s.format_message(), "schedule", crate::llm::now_unix_ms())?;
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
                    transcript.push_user_stamped(&note, "probe_hub", crate::llm::now_unix_ms())?;
                }
            }
            meter.turn = turn;
            let (pruned, compacted) = drv.maybe_gc_or_compact(&mut transcript, &meter, self.llm)?;
            if let Some(st) = pruned {
                on_event(ExecutorEvent::SelfPruned { turn, before_tokens: st.before_tokens, after_tokens: st.after_tokens, edit_number: st.edit_number });
            }
            if let Some(count) = compacted {
                on_event(ExecutorEvent::Compacted { count });
            }
            transcript.sync_meter(&mut meter);
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: GuardAgent::Executor.as_str().into(),
                session_id: sid.clone(),
                turn,
                context_tokens: meter.context_tokens,
                context_limit: meter.context_limit,
            });
            on_event(ExecutorEvent::TurnStarted { turn, meter: meter.format() });
            let has_pending_async = self.web.as_ref().is_some_and(|w| w.active_count() > 0) || sched.active_count() > 0;
            let reply = self
                .llm
                .respond(
                    ResponseRequest::new(&self.config.executor_model, transcript.input_items())
                        .with_instructions(&instructions)
                        .with_tools(&tools, ToolChoice::Auto)
                        .with_session_id(&sid),
                )
                .await?;
            meter.add_cost(reply.cost_usd);
            meter.add_cached_tokens(reply.cached_tokens);
            let eff_model = reply.effective_model(&self.config.executor_model);
            let (out_items, mut calls) = normalize_tool_calls(&reply, "exec", turn);
            if calls.is_empty() {
                if has_pending_async
                    && let Some(ev) = sleep_until_async_event(self.web.as_mut(), &mut sched).await
                {
                    if reply.incomplete_reason.as_deref() != Some("max_output_tokens") {
                        transcript.extend_assistant_output(out_items, "executor", &eff_model)?;
                    }
                    match ev {
                        AsyncWakeEvent::Web(n) => {
                            let _ = sched.notify_event("web_research");
                            let wr_body = format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report);
                            transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
                        }
                        AsyncWakeEvent::Sched(s) => {
                            transcript.push_user_stamped(&s.format_message(), "schedule", crate::llm::now_unix_ms())?;
                        }
                    }
                    continue;
                }
                parse_errs += 1;
                on_event(ExecutorEvent::ParseError { turn, error: reply.incomplete_reason.clone().unwrap_or_else(|| "no tool call returned".into()) });
                if parse_errs > 5 {
                    return Err(anyhow!("Executor exceeded parse retry limit: no tool call"));
                }
                if reply.incomplete_reason.as_deref() != Some("max_output_tokens") {
                    transcript.extend_assistant_output(out_items, "executor", &eff_model)?;
                }
                transcript.sync_meter(&mut meter);
                let passed_now = state.lock().await.last_probes_passed;
                let hint = if reply.incomplete_reason.as_deref() == Some("max_output_tokens") {
                    "Previous response hit max_output_tokens mid-reasoning; keep reasoning concise and emit a tool call now."
                } else if passed_now {
                    "All Probes already passed — call `done(summary)` now."
                } else {
                    "Respond with a tool call (`bash`, `mark_prunable`, `submit_appeal`, or `done`) — do not emit plain text without a tool call."
                };
                transcript.push(ResponseItem::user(format!("{hint}\n{}", meter.format())))?;
                continue;
            }
            transcript.extend_assistant_output(out_items, "executor", &eff_model)?;
            parse_errs = 0;

            // Always run same-turn `bash` edits BEFORE `submit_appeal` / `done`.
            calls.sort_by_key(|(_, name, _)| match name.as_str() {
                "submit_appeal" => 1u8,
                "done" => 2u8,
                _ => 0u8,
            });

            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name) || is_schedule_tool(name));
            let mut async_dispatched = false;
            let mut idx = 0usize;
            while idx < calls.len() {
                let active_constraints: Vec<String> = {
                    let st = state.lock().await;
                    st.probes.iter().flat_map(|p| p.constraints.iter().cloned()).collect()
                };
                let probe_names_snap: Vec<String> = {
                    let st = state.lock().await;
                    st.probes.iter().map(|p| p.name.clone()).collect()
                };
                let mut contract_tbl = toml::Table::new();
                contract_tbl.insert(
                    "active_probes".into(),
                    toml::Value::Array(probe_names_snap.iter().cloned().map(toml::Value::String).collect()),
                );
                contract_tbl.insert(
                    "prohibitions".into(),
                    toml::Value::Array(active_constraints.into_iter().map(toml::Value::String).collect()),
                );
                contract_tbl.insert(
                    "probe_contracts_excerpt".into(),
                    toml::Value::String(contracts.chars().take(2_500).collect()),
                );
                let gctx = GuardContext {
                    agent: GuardAgent::Executor.as_str().into(),
                    contract_toml: toml::to_string(&contract_tbl).unwrap_or_default(),
                    active_probes: probe_names_snap,
                    full_transcript_path: exec_full_tx.clone(),
                    receipt: Some(receipt.clone()),
                    ..Default::default()
                };
                let mut bash_batch = Vec::new();
                while idx < calls.len() && calls[idx].1 == "bash" {
                    match decode_executor_call(&calls[idx].1, &calls[idx].2) {
                        Ok(ExecutorAction::Bash { command, timeout_sec, reason }) => {
                            bash_batch.push((calls[idx].0.clone(), command, timeout_sec, reason));
                        }
                        Ok(_) => {
                            transcript.sync_meter(&mut meter);
                            transcript.push(ResponseItem::function_call_output(&calls[idx].0, format!("Unexpected action payload for `bash`.\n{}", meter.format())))?;
                        }
                        Err(err) => {
                            on_event(ExecutorEvent::ParseError { turn, error: err.to_string() });
                            transcript.sync_meter(&mut meter);
                            transcript.push(ResponseItem::function_call_output(&calls[idx].0, format!("Invalid tool args ({err}).\n{}", meter.format())))?;
                        }
                    }
                    idx += 1;
                }
                if !bash_batch.is_empty() {
                    let single_cmd = bash_batch.len() == 1;
                    state.lock().await.last_probes_passed = false;
                    let results = drv
                        .exec_guarded_bash_batch(GuardAgent::Executor, self.config, self.llm, &gctx, &mut receipt, &bash_batch)
                        .await?;
                    for ((cid, ..), (res_opt, out)) in bash_batch.into_iter().zip(results) {
                        if let Some(res) = res_opt {
                            consecutive_rejected_done = 0;
                            on_event(ExecutorEvent::BashExecuted { command: res.command, exit_code: res.exit_code, timed_out: res.timed_out });
                        }
                        transcript.sync_meter(&mut meter);
                        transcript.push_tagged_tool_output(&cid, &out, Some(&meter))?;
                    }
                    drain_state_events(&state, on_event).await;
                    let esc = {
                        let mut st = state.lock().await;
                        if !single_cmd {
                            st.last_probes_passed = false;
                        }
                        if st.baseline_dirty {
                            st.baseline_dirty = false;
                            if let Ok(snap) = snapshot_probe_hashes(&self.readonly_probe_paths) {
                                drv.baseline_hashes = Some(snap);
                            }
                        }
                        st.pending_escalation.take()
                    };
                    if let Some(e) = esc {
                        on_event(ExecutorEvent::AppealResolved { summary: format!("Judge escalated '{}/{}' to user", e.probe_name, e.request_id) });
                        return Ok(escalated_outcome(e, turn));
                    }
                    continue;
                }
                if idx >= calls.len() {
                    break;
                }
                let (call_id, name, args) = &calls[idx];
                idx += 1;
                if is_schedule_tool(name) {
                    let v = extract_json_value(args).unwrap_or_else(|_| serde_json::json!({}));
                    let gv = guard_schedule(GuardAgent::Executor, self.config, self.llm, &gctx, &v).await;
                    let out = if gv.passed {
                        let o = sched.handle_tool_call(args);
                        async_dispatched |= o.starts_with("ok");
                        o
                    } else {
                        gv.feedback
                    };
                    transcript.sync_meter(&mut meter);
                    transcript.push_tagged_tool_output(call_id, &out, Some(&meter))?;
                    continue;
                }
                if is_web_research_tool(name) {
                    let (dispatched, out) = if let Some(w) = self.web.as_mut() {
                        handle_web_research_call_guarded(GuardAgent::Executor, self.config, self.llm, &gctx, w, name, args)
                            .await
                            .unwrap_or_else(|| (false, format!("Web research tool `{name}` failed.")))
                    } else {
                        (false, "Web research is disabled.".into())
                    };
                    if dispatched { receipt.web_spawns += 1; }
                    async_dispatched |= dispatched;
                    transcript.sync_meter(&mut meter);
                    transcript.push_tagged_tool_output(call_id, &out, Some(&meter))?;
                    continue;
                }
                if name == "mark_prunable" {
                    let fb = apply_guarded_mark_prunable(GuardAgent::Executor, self.config, self.llm, &gctx, &mut transcript, call_id, args).await;
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{fb}\n{}", meter.format())))?;
                    continue;
                }
                if name == "submit_appeal" {
                    let v = extract_json_value(args).unwrap_or_else(|_| serde_json::json!({}));
                    let gv = guard_submit_appeal(self.config, self.llm, &gctx, &v).await;
                    if !gv.passed {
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
                    receipt.appeal_count += 1;
                    let res = {
                        let mut st = state.lock().await;
                        st.cb.adjudicate_appeal(&appeal, self.specifier).await?
                    };
                    if let AppealResolution::EscalateToUser { question, contradiction } = &res {
                        on_event(ExecutorEvent::AppealResolved { summary: format!("Escalated to user: {question}") });
                        transcript.push(ResponseItem::function_call_output(call_id, format!("Escalated to user: {question}")))?;
                        return Ok(ExecutorOutcome::EscalatedToUser {
                            kind: "contradiction".into(),
                            probe_name: appeal.probe_name,
                            request_id: appeal.request_id,
                            question: question.clone(),
                            contradiction: contradiction.clone(),
                            cache_key: None,
                            media_paths: vec![],
                            turns: turn,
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
                    ExecutorAction::Bash { .. } | ExecutorAction::MarkPrunable { .. } | ExecutorAction::SubmitAppeal { .. } => unreachable!(),
                    ExecutorAction::Done { summary, reason } => {
                        match self
                            .try_finalize_done(&runner, &state, &probe_names, &mut drv, on_event)
                            .await
                        {
                            Ok(DoneGate::Approved) => {
                                let git_st = std::process::Command::new("git")
                                    .arg("-C")
                                    .arg(&self.config.workspace_dir)
                                    .args(["status", "--short"])
                                    .output()
                                    .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                                    .unwrap_or_default();
                                let gv = guard_done(GuardAgent::Executor, self.config, self.llm, &gctx, &summary, &reason, &git_st).await;
                                if !gv.passed {
                                    (gv.feedback, true)
                                } else {
                                    transcript.push(ResponseItem::function_call_output(call_id, "ok"))?;
                                    return Ok(done_outcome(summary, turn, &transcript));
                                }
                            }
                            Ok(DoneGate::Escalated(e, msg)) => {
                                transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\nPaused for user Judge verdict.")))?;
                                return Ok(escalated_outcome(e, turn));
                            }
                            Ok(DoneGate::Rejected(msg)) => (msg, true),
                            Err(e) => {
                                state.lock().await.last_probes_passed = false;
                                (format!("DONE REJECTED — probe error: {e}"), true)
                            }
                        }
                    }
                };
                if done_rejected {
                    consecutive_rejected_done += 1;
                    let final_fb = if consecutive_rejected_done >= 2 {
                        format!(
                            "REPEATED REJECTION #{consecutive_rejected_done}: You called `done` {consecutive_rejected_done} times in a row without running `bash` or `submit_appeal`.\n{feedback}"
                        )
                    } else {
                        feedback.clone()
                    };
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{final_fb}\n{}", meter.format())))?;
                    if consecutive_rejected_done >= 6 {
                        return Err(anyhow!(
                            "Executor repeated rejected `done` {consecutive_rejected_done} consecutive times without taking corrective action (last rejection: {feedback})"
                        ));
                    }
                    if consecutive_rejected_done >= 2 {
                        transcript.push(ResponseItem::user(format!(
                            "STOP calling `done`. Your last {consecutive_rejected_done} `done` calls were rejected with zero `bash` actions in between. Read the rejection above and run `bash` NOW to fix the exact missing Adapter or failing check before calling `done` again.\n{}",
                            meter.format()
                        )))?;
                    }
                } else {
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(call_id, format!("{feedback}\n{}", meter.format())))?;
                }
            }
            if only_async_calls
                && async_dispatched
                && (self.web.as_ref().is_some_and(|w| w.active_count() > 0) || sched.active_count() > 0)
                && let Some(ev) = sleep_until_async_event(self.web.as_mut(), &mut sched).await
            {
                match ev {
                    AsyncWakeEvent::Web(n) => {
                        let _ = sched.notify_event("web_research");
                        let wr_body = format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report);
                        transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
                    }
                    AsyncWakeEvent::Sched(s) => {
                        transcript.push_user_stamped(&s.format_message(), "schedule", crate::llm::now_unix_ms())?;
                    }
                }
            }
        }
        Ok(ExecutorOutcome::MaxTurnsReached { turns: self.config.max_executor_turns })
    }

    fn missing_adapters(&self, probes: &[ProbeSpec]) -> Vec<(String, PathBuf, Vec<String>)> {
        let ad = self.config.adapters_dir();
        probes
            .iter()
            .filter(|p| {
                !p.requests.is_empty()
                    && p.adapter_cmd.is_empty()
                    && discover_adapter_in(Some(&ad), &self.config.workspace_dir, &p.name).is_err()
            })
            .map(|p| {
                let req_ids = p.requests.iter().map(|r| r.id.clone()).collect();
                (p.name.clone(), ad.join(&p.name), req_ids)
            })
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
        let mut need = {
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
                let details: Vec<String> = missing
                    .iter()
                    .map(|(name, path, reqs)| {
                        format!(
                            "- Probe `{name}`: create executable Adapter at `{}` handling request(s) [{}] (compile via `mochi rust build <src.rs> -o {}` or write an executable `#!` script).",
                            path.display(),
                            reqs.join(", "),
                            path.display(),
                        )
                    })
                    .collect();
                return Ok(DoneGate::Rejected(format!(
                    "DONE REJECTED — missing executable Adapter(s):\n{}\nUse `bash` to create the Adapter(s) and verify via `mochi probe run` before calling `done`.",
                    details.join("\n")
                )));
            }
            let (p_sum, ok, esc) = run_probes_into_state(
                state,
                runner,
                self.evaluator.clone(),
                self.probe_hub.as_ref(),
                probe_names,
                &self.config.ledger_path(),
                &self.config.probes_dir(),
                None,
                false,
            )
            .await?;
            drain_state_events(state, on_event).await;
            if let Some(e) = esc {
                return Ok(DoneGate::Escalated(e, p_sum));
            }
            if !ok {
                return Ok(DoneGate::Rejected(format!("DONE REJECTED — probes not passing yet:\n{p_sum}\nRun a counterfactual check on why your process missed these checks (limitation blindness, skipped reuse/tooling, unverified assumption, or deferred inspection) and fix the root cause before calling `done`.")));
            }
        }
        while let Some(hub) = self.probe_hub.clone() {
            if hub.all_finalized(probe_names) {
                break;
            }
            let mut seen_copy = state.lock().await.seen_vers.clone();
            let ups = hub.wait_for_update_or_finalized(probe_names, &mut seen_copy).await;
            if ups.is_empty() {
                break;
            }
            let note = {
                let mut st = state.lock().await;
                st.seen_vers = seen_copy;
                drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                ProbeHub::apply_updates(&mut st.probes, &ups)
            };
            let (p_sum, ok, esc) = run_probes_into_state(
                state,
                runner,
                self.evaluator.clone(),
                None,
                probe_names,
                &self.config.ledger_path(),
                &self.config.probes_dir(),
                None,
                false,
            )
            .await?;
            drain_state_events(state, on_event).await;
            if let Some(e) = esc {
                return Ok(DoneGate::Escalated(e, p_sum));
            }
            if !ok {
                return Ok(DoneGate::Rejected(format!("DONE REJECTED — Probe hardened while you worked:\n{note}\n{p_sum}\nRun a counterfactual check on why your process missed these hardened invariants (limitation blindness, skipped reuse/tooling, unverified assumption, or deferred inspection) and fix the root cause before calling `done`.")));
            }
        }
        let _ = &mut need;
        Ok(DoneGate::Approved)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_probe_run_handler(
    state: Arc<AsyncMutex<ExecutorProbeState>>,
    cache: SpecCache,
    workspace_dir: PathBuf,
    adapters_dir: PathBuf,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    probe_hub: Option<Arc<ProbeHub>>,
    probe_names: Vec<String>,
    ledger_path: PathBuf,
    probes_dir: PathBuf,
) -> ProbeRunHandler {
    Arc::new(move |probe_filter: Option<String>, json: bool| {
        let state = Arc::clone(&state);
        let cache = cache.clone();
        let workspace_dir = workspace_dir.clone();
        let adapters_dir = adapters_dir.clone();
        let evaluator = evaluator.clone();
        let probe_hub = probe_hub.clone();
        let probe_names = probe_names.clone();
        let ledger_path = ledger_path.clone();
        let probes_dir = probes_dir.clone();
        Box::pin(async move {
            let runner = ProbeRunner::new(cache, &workspace_dir).with_adapters_dir(&adapters_dir);
            let (summary, all_ok, esc) = run_probes_into_state(
                &state,
                &runner,
                evaluator,
                probe_hub.as_ref(),
                &probe_names,
                &ledger_path,
                &probes_dir,
                probe_filter.as_deref(),
                json,
            )
            .await?;
            if let Some(e) = esc {
                state.lock().await.pending_escalation = Some(e);
                return Ok(format!("{summary}\nPaused for user Judge verdict."));
            }
            if all_ok && probe_filter.is_none() && !json {
                Ok(format!("{summary}\nAll probes passed — call `done` now."))
            } else {
                Ok(summary)
            }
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
    ledger_path: &std::path::Path,
    probes_dir: &std::path::Path,
    probe_filter: Option<&str>,
    json: bool,
) -> Result<(String, bool, Option<JudgeEscalation>)> {
    let (pre_note, selected) = {
        let mut st = state.lock().await;
        let pre = probe_hub
            .map(|h| h.poll_updates(probe_names, &mut st.seen_vers))
            .filter(|u| !u.is_empty())
            .map(|u| {
                st.baseline_dirty = true;
                format!("{}\n", ProbeHub::apply_updates(&mut st.probes, &u))
            })
            .unwrap_or_default();
        let sel: Vec<ProbeSpec> = st
            .probes
            .iter()
            .filter(|p| probe_filter.is_none_or(|f| p.name == f))
            .cloned()
            .collect();
        (pre, sel)
    };
    if selected.is_empty() {
        return Err(anyhow!(
            "no matching probes found{}",
            probe_filter.map(|f| format!(" for `{f}`")).unwrap_or_default()
        ));
    }
    let reports: Vec<ProbeReport> = runner.run_many(&selected, evaluator, MAX_BATCH_CONCURRENCY).await?;
    let _ = crate::ledger::LivingLedger::record_reports_to_file(ledger_path, probes_dir, &reports);

    let mut st = state.lock().await;
    let (mut all_text, mut tripped, mut judge_esc, mut all_ok) = (pre_note, Vec::new(), None, !reports.is_empty());
    for report in &reports {
        let passed = report.all_passed();
        all_ok &= passed;
        st.pending_events.push(ExecutorEvent::ProbeFinished {
            probe_name: report.probe_name.clone(),
            passed,
            cache_hits: report.cache_hits,
        });
        if !json {
            all_text.push_str(&report.format_summary());
        }
        for o in &report.outcomes {
            if o.escalated {
                if judge_esc.is_none() {
                    let detail = st
                        .probes
                        .iter()
                        .find(|p| p.name == report.probe_name)
                        .and_then(|p| p.requests.iter().find(|r| r.id == o.request_id))
                        .map(|r| match &r.check {
                            CheckKind::Subjective { rubric, context } => {
                                if context.is_empty() {
                                    rubric.clone()
                                } else {
                                    format!("{rubric} ({context})")
                                }
                            }
                            _ => r.spec_code.clone(),
                        })
                        .unwrap_or_default();
                    judge_esc = Some(JudgeEscalation {
                        probe_name: report.probe_name.clone(),
                        request_id: o.request_id.clone(),
                        question: o.summary.clone(),
                        detail,
                        cache_key: o.cache_key.clone(),
                        media_paths: o.media_paths.clone(),
                    });
                }
                continue;
            }
            if let CircuitState::Tripped { streak, history } =
                st.cb.record_outcome(&report.probe_name, &o.request_id, o.passed && report.cleanup_ok, &o.summary)
            {
                st.pending_events.push(ExecutorEvent::CircuitTripped {
                    probe_name: report.probe_name.clone(),
                    request_id: o.request_id.clone(),
                    streak,
                });
                tripped.push(format!(
                    "CIRCUIT_BREAKER_TRIPPED on '{}/{}' after {streak} consecutive failures ({}). Stop repeating this approach: diagnose whether you hit an unaided limitation (requiring external tools or research), a flawed process assumption, or a genuine Probe defect (call `submit_appeal` with exact stderr and Adapter output).",
                    report.probe_name,
                    o.request_id,
                    history.join("; ")
                ));
            }
        }
    }
    if json {
        all_text = serde_json::to_string_pretty(&reports)?;
    } else {
        for msg in tripped {
            all_text.push_str(&msg);
            all_text.push('\n');
        }
    }
    let clean_pass = all_ok && judge_esc.is_none();
    if !json && !clean_pass {
        all_text.push_str("[Reflect: run a counterfactual check on your process—limitation blindness, skipped leverage/tooling, unverified assumption, or deferred inspection—before retrying.]\n");
    }
    if probe_filter.is_none() {
        st.last_probes_passed = clean_pass;
    }
    Ok((all_text, clean_pass, judge_esc))
}

async fn drain_state_events(state: &Arc<AsyncMutex<ExecutorProbeState>>, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) {
    let events = std::mem::take(&mut state.lock().await.pending_events);
    for ev in events {
        on_event(ev);
    }
}

enum AsyncWakeEvent {
    Web(crate::web_research::ResearchNotification),
    Sched(ScheduleNotification),
}

async fn sleep_until_async_event(
    web: Option<&mut WebResearchManager>,
    sched: &mut ScheduleManager,
) -> Option<AsyncWakeEvent> {
    let web_active = web.as_ref().is_some_and(|w| w.active_count() > 0);
    let sched_active = sched.active_count() > 0;
    match (web, web_active, sched_active) {
        (Some(w), true, true) => {
            tokio::select! {
                w_ev = sleep_until_next_result(w) => w_ev.map(AsyncWakeEvent::Web),
                s_ev = sched.wait_for_next() => s_ev.map(AsyncWakeEvent::Sched),
            }
        }
        (Some(w), true, false) => sleep_until_next_result(w).await.map(AsyncWakeEvent::Web),
        (_, false, true) => sched.wait_for_next().await.map(AsyncWakeEvent::Sched),
        _ => None,
    }
}

fn done_outcome(summary: String, turns: usize, tr: &Transcript) -> ExecutorOutcome {
    ExecutorOutcome::Done {
        summary,
        turns,
        compactions: tr.compactions,
        self_prunes: tr.self_prune_count,
        tokens_self_pruned: tr.tokens_self_pruned,
    }
}

fn escalated_outcome(e: JudgeEscalation, turns: usize) -> ExecutorOutcome {
    ExecutorOutcome::EscalatedToUser {
        kind: "judge".into(),
        probe_name: e.probe_name,
        request_id: e.request_id,
        question: e.question,
        contradiction: e.detail,
        cache_key: e.cache_key,
        media_paths: e.media_paths,
        turns,
    }
}

fn decode_executor_call(name: &str, args: &str) -> Result<ExecutorAction> {
    let mut val = extract_json_value(args)?;
    if name == "submit_appeal" && val.get("appeal").is_none() {
        return Ok(ExecutorAction::SubmitAppeal {
            appeal: serde_json::from_value(val).context("decode submit_appeal args")?,
        });
    }
    if let Some(obj) = val.as_object_mut() {
        obj.entry("action").or_insert_with(|| serde_json::Value::String(name.to_string()));
    }
    serde_json::from_value(val).context("decode ExecutorAction tool args")
}

fn format_appeal_feedback(probes: &mut [ProbeSpec], appeal: &Appeal, res: &AppealResolution, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> String {
    match res {
        AppealResolution::RejectedExecutorFault { reason } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Rejected (executor fault): {reason}") });
            format!("Appeal REJECTED (executor fault): {reason}")
        }
        AppealResolution::ProbeFixed { explanation, updated_probe } => {
            if let Some(ns) = updated_probe {
                for s in probes.iter_mut().filter(|p| p.name == appeal.probe_name) {
                    *s = ns.clone();
                }
            }
            on_event(ExecutorEvent::AppealResolved { summary: format!("ProbeFixed: {explanation}") });
            format!("Appeal ACCEPTED (ProbeFixed): {explanation}. Re-run `mochi probe run` in `bash`.")
        }
        AppealResolution::DemandElaboration { guidance } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Demand Elaboration: {guidance}") });
            format!("Specifier Demand Elaboration: {guidance}")
        }
        AppealResolution::EscalateToUser { .. } => unreachable!(),
    }
}
