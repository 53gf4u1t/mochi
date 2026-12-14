use crate::{
    cache::SpecCache, circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, SpecifierAdjudicator},
    config::{MochiConfig, UserSettings, load_persona}, ext_router::AgentRole, ext_runtime::AgentExtensions,
    freehand::{FreehandDriver, normalize_tool_calls}, llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice},
    probe::{CheckKind, ProbeReport, ProbeSpec, SubjectiveEvaluator}, probe_hub::ProbeHub, probe_runner::ProbeRunner,
    prompts::{executor_system_prompt, extract_json_value}, rust_probe::discover_adapter_in,
    sandbox::{PermissionApprover, SandboxPolicy}, session::SessionStore,
    shell::{MAX_BATCH_CONCURRENCY, default_cmd_timeout, snapshot_probe_hashes}, tools::executor_tools,
    transcript::Transcript,
    web_research::{
        WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
        sleep_until_next_result,
    },
};
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::{collections::HashMap, path::PathBuf, sync::Arc};

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash { command: String, #[serde(default = "default_cmd_timeout")] timeout_sec: u64 },
    MarkPrunable { call_ids: Vec<String>, #[serde(default)] note: Option<String> },
    RunProbes, SubmitAppeal { appeal: Appeal }, Done { summary: String },
}

#[derive(Debug, Clone)]
pub enum ExecutorEvent {
    TurnStarted { turn: usize, meter: String }, BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    ProbeFinished { probe_name: String, passed: bool, cache_hits: usize }, CircuitTripped { probe_name: String, request_id: String, streak: usize },
    AppealResolved { summary: String }, SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize, edit_number: usize },
    Compacted { count: usize }, ParseError { turn: usize, error: String },
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorOutcome {
    Done { summary: String, turns: usize, compactions: usize, self_prunes: usize, tokens_self_pruned: usize },
    EscalatedToUser { kind: String, probe_name: String, request_id: String, question: String, contradiction: String, cache_key: Option<String>, media_paths: Vec<String>, turns: usize },
    MaxTurnsReached { turns: usize },
}
struct JudgeEscalation { probe_name: String, request_id: String, question: String, detail: String, cache_key: Option<String>, media_paths: Vec<String> }
enum DoneGate { Approved, Rejected(String), Escalated(JudgeEscalation, String) }
pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, readonly_probe_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: &'a dyn SpecifierAdjudicator,
    approver: Option<Arc<dyn PermissionApprover>>, web: Option<WebResearchManager>, probe_hub: Option<Arc<ProbeHub>>,
    context_limit: usize, compaction_ratio: f32, custom_compaction: bool,
}
impl<'a> ExecutorLoop<'a> {
    pub fn new(config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: &'a dyn SpecifierAdjudicator) -> Self {
        Self { config, llm, probes, readonly_probe_paths: Vec::new(), evaluator, specifier, approver: None, web: None, probe_hub: None, context_limit: config.effective_context_budget(None), compaction_ratio: 0.75, custom_compaction: false }
    }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_probe_hub(mut self, hub: Arc<ProbeHub>) -> Self { self.probe_hub = Some(hub); self }
    pub fn with_web_research(mut self, llm: Arc<dyn LlmClient>) -> Self {
        let (tk, stem) = (WebToolkit::new(UserSettings::data_dir(), self.config.web_search_port, self.config.web_search_url.clone()), self.config.transcript_path().file_stem().and_then(|s| s.to_str()).unwrap_or("default").to_string());
        self.web = Some(WebResearchManager::new(llm, self.config.research_model.clone(), tk, Some(self.config.research_dir())).with_session_prefix(self.config.session_id("web_research", &format!("exec-{stem}")))); self
    }
    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_probe_paths = paths; self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self { self.context_limit = context_limit.max(64); self.compaction_ratio = compaction_ratio; self.custom_compaction = true; self }

    pub async fn run(&mut self, initial_prompt: &str, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let (persona, contracts, exec_tpath) = (load_persona(&self.config.persona_path), serde_json::to_string(&self.probes)?, self.config.transcript_path());
        if self.config.conversation_id.is_some() {
            for d in [self.config.project_scratchpad_dir(), self.config.conv_scratchpad_dir(), self.config.conv_assets_dir()] { let _ = std::fs::create_dir_all(d); }
            if self.config.executor_transcript_override.is_none() && let (Some(pid), Some(cid)) = (&self.config.project_id, &self.config.conversation_id)
                && let Some(store) = SessionStore::from_project_data_dir(&self.config.project_data_dir)
            { let _ = store.register_subconversation(pid, cid, "executor:default", "executor", "subconversations/executors/default.jsonl"); }
        }
        let adapters_dir = self.config.adapters_dir();
        let _ = std::fs::create_dir_all(&adapters_dir);
        let sys = executor_system_prompt(&persona, &contracts, &exec_tpath.display().to_string(), &self.config.project_scratchpad_dir().display().to_string(), &self.config.conv_scratchpad_dir().display().to_string(), &self.config.conv_assets_dir().display().to_string(), &adapters_dir.display().to_string(), self.config.circuit_breaker_threshold);
        let mut transcript = Transcript::load_or_new(sys, Some(exec_tpath.clone()))?;
        let runner = ProbeRunner::new(SpecCache::open(&self.config.cache_dir)?, &self.config.workspace_dir).with_adapters_dir(&adapters_dir);
        let (mut cb, mut parse_errs, mut last_probes_passed, mut precheck_note) = (CircuitBreaker::new(self.config.circuit_breaker_threshold), 0usize, false, String::new());
        let probe_names: Vec<String> = self.probes.iter().map(|p| p.name.clone()).collect();
        let mut seen_vers: HashMap<String, u64> = probe_names.iter().map(|n| (n.clone(), 1)).collect();
        if !transcript.input_items().is_empty() && !self.probes.is_empty() && self.all_adapters_ready() && let Ok((summary, all_ok, esc)) = self.execute_probes_turn(&runner, &mut cb, on_event).await {
            if let Some(e) = esc { return Ok(escalated_outcome(e, 0)); }
            if all_ok && self.probe_hub.as_ref().is_none_or(|h| h.all_finalized(&probe_names)) {
                return Ok(done_outcome(format!("Verified via SpecCache/Probes (0 extra LLM turns).\n{summary}"), 0, &transcript));
            }
            precheck_note = format!("\nPre-check probe results (fix failing items only):\n{summary}");
        }
        let policy = SandboxPolicy::from_config(self.config).with_readonly_paths(self.readonly_probe_paths.clone());
        let (mut meter, baseline) = (ResourceMeter::new(self.config.max_executor_turns, self.context_limit), Some(snapshot_probe_hashes(&self.readonly_probe_paths)?));
        let mut drv = FreehandDriver::new(&self.config.workspace_dir, self.config.max_timeout_sec, self.context_limit, self.compaction_ratio, policy, self.approver.clone(), baseline)
            .with_probe_write_guard(self.probe_hub.as_ref().map(|h| h.write_guard()));
        drv.resolve_dynamic_context(self.config, self.llm, &self.config.executor_model, self.custom_compaction, &mut meter).await;
        self.context_limit = drv.context_limit;
        let (ext, sid) = (AgentExtensions::load_for_config(self.config, AgentRole::Executor), self.config.session_id("executor", exec_tpath.file_stem().and_then(|s| s.to_str()).unwrap_or("default")));
        let mut base_tools = executor_tools();
        if !self.config.web_research_enabled {
            base_tools.retain(|t| !is_web_research_tool(&t.name));
        }
        let (instructions, tools) = ext.augment(transcript.instructions().to_string(), base_tools).await;
        meter.context_tokens = transcript.estimated_tokens();
        let kickoff = if initial_prompt.trim().is_empty() { format!("Workspace: {}\nImplement deliverable + stdio Adapter(s) to pass all read-only Probes.{precheck_note}\n{}", self.config.workspace_dir.display(), meter.format()) } else { format!("{initial_prompt}\nWorkspace: {}{precheck_note}\n{}", self.config.workspace_dir.display(), meter.format()) };
        transcript.push(ResponseItem::user(kickoff))?;

        let max_turns = if self.config.max_executor_turns == 0 { usize::MAX } else { self.config.max_executor_turns };
        for turn in 1..=max_turns {
            if let Some(w) = &mut self.web { for n in w.drain_completed() { transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?; } }
            if let Some(hub) = &self.probe_hub {
                let ups = hub.poll_updates(&probe_names, &mut seen_vers);
                if !ups.is_empty() {
                    last_probes_passed = false;
                    drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                    transcript.push(ResponseItem::user(ProbeHub::apply_updates(&mut self.probes, &ups)))?;
                }
            }
            meter.turn = turn;
            let (pruned, compacted) = drv.maybe_gc_or_compact(&mut transcript, &meter)?;
            if let Some(st) = pruned { on_event(ExecutorEvent::SelfPruned { turn, before_tokens: st.before_tokens, after_tokens: st.after_tokens, edit_number: st.edit_number }); }
            if let Some(count) = compacted { on_event(ExecutorEvent::Compacted { count }); }
            meter.context_tokens = transcript.estimated_tokens();
            on_event(ExecutorEvent::TurnStarted { turn, meter: meter.format() });
            let reply = self.llm.respond(ResponseRequest::new(&self.config.executor_model, transcript.input_items()).with_instructions(&instructions).with_tools(&tools, ToolChoice::Required).with_session_id(&sid)).await?;
            meter.add_cost(reply.cost_usd); meter.add_cached_tokens(reply.cached_tokens);
            let (out_items, mut calls) = normalize_tool_calls(&reply, "exec", turn);
            if calls.is_empty() {
                if let Some(w) = &mut self.web
                    && w.active_count() > 0
                    && let Some(n) = sleep_until_next_result(w).await
                {
                    if reply.incomplete_reason.as_deref() != Some("max_output_tokens") { transcript.extend(out_items)?; }
                    transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
                    continue;
                }
                parse_errs += 1; on_event(ExecutorEvent::ParseError { turn, error: reply.incomplete_reason.clone().unwrap_or_else(|| "no tool call returned".into()) });
                if parse_errs > 5 { return Err(anyhow!("Executor exceeded parse retry limit: no tool call")); }
                if reply.incomplete_reason.as_deref() != Some("max_output_tokens") { transcript.extend(out_items)?; }
                meter.context_tokens = transcript.estimated_tokens();
                let hint = if reply.incomplete_reason.as_deref() == Some("max_output_tokens") { "Previous response hit max_output_tokens mid-reasoning; keep reasoning concise and emit a tool call now." }
                    else if last_probes_passed { "All Probes already passed — call `done(summary)` now." }
                    else { "Respond with a tool call (`bash`, `run_probes`, `mark_prunable`, `done`, or `submit_appeal`) — do not emit plain text without a tool call." };
                transcript.push(ResponseItem::user(format!("{hint}\n{}", meter.format())))?; continue;
            }
            transcript.extend(out_items)?;
            parse_errs = 0;

            // Always run same-turn `bash` edits BEFORE `run_probes` / `done` / `submit_appeal`
            // so a single turn emitting `[run_probes, bash]` still writes files first.
            calls.sort_by_key(|(_, name, _)| match name.as_str() {
                "run_probes" | "submit_appeal" => 1u8,
                "done" => 2u8,
                _ => 0u8,
            });

            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
            let mut idx = 0usize;
            while idx < calls.len() {
                let (mut bash_ids, mut bash_cmds) = (Vec::new(), Vec::new());
                while idx < calls.len() && calls[idx].1 == "bash" {
                    match decode_executor_call(&calls[idx].1, &calls[idx].2) {
                        Ok(ExecutorAction::Bash { command, timeout_sec }) => { bash_ids.push(calls[idx].0.clone()); bash_cmds.push((command, timeout_sec)); }
                        Ok(_) => {
                            meter.context_tokens = transcript.estimated_tokens();
                            transcript.push(ResponseItem::function_call_output(&calls[idx].0, format!("Unexpected action payload for `bash`.\n{}", meter.format())))?;
                        }
                        Err(err) => { on_event(ExecutorEvent::ParseError { turn, error: err.to_string() }); meter.context_tokens = transcript.estimated_tokens(); transcript.push(ResponseItem::function_call_output(&calls[idx].0, format!("Invalid tool args ({err}).\n{}", meter.format())))?; }
                    }
                    idx += 1;
                }
                if !bash_cmds.is_empty() {
                    last_probes_passed = false;
                    for (cid, (res, out)) in bash_ids.into_iter().zip(drv.exec_bash_parallel(&bash_cmds).await?) {
                        on_event(ExecutorEvent::BashExecuted { command: res.command, exit_code: res.exit_code, timed_out: res.timed_out });
                        meter.context_tokens = transcript.estimated_tokens();
                        transcript.push(ResponseItem::function_call_output(&cid, format!("[call_id={cid}] {out}\n{}", meter.format())))?;
                    }
                    continue;
                }
                if idx >= calls.len() { break; }
                let (call_id, name, args) = &calls[idx]; idx += 1;
                if let Some(out) = self.web.as_mut().and_then(|w| handle_web_research_call(w, name, args)).or(ext.try_handle_call(name, args).await) {
                    meter.context_tokens = transcript.estimated_tokens(); transcript.push(ResponseItem::function_call_output(call_id, format!("{out}\n{}", meter.format())))?; continue;
                }
                let action = match decode_executor_call(name, args) {
                    Ok(a) => a,
                    Err(err) => { on_event(ExecutorEvent::ParseError { turn, error: err.to_string() }); meter.context_tokens = transcript.estimated_tokens(); transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid tool args ({err}).\n{}", meter.format())))?; continue; }
                };
                let feedback = match action {
                    ExecutorAction::Bash { .. } => unreachable!(),
                    ExecutorAction::MarkPrunable { call_ids, note } => format!("Marked {} output(s) for KV-optimal GC (pending={}).", transcript.mark_prunable(call_id, &call_ids, note), transcript.pending_marked_count()),
                    ExecutorAction::RunProbes => {
                        let pre = self.probe_hub.as_ref().map(|h| h.poll_updates(&probe_names, &mut seen_vers)).filter(|u| !u.is_empty()).map(|u| {
                            if let Ok(snap) = snapshot_probe_hashes(&self.readonly_probe_paths) { drv.baseline_hashes = Some(snap); }
                            format!("{}\n", ProbeHub::apply_updates(&mut self.probes, &u))
                        }).unwrap_or_default();
                        match self.execute_probes_turn(&runner, &mut cb, on_event).await {
                            Ok((summary, all_ok, esc)) => {
                                last_probes_passed = all_ok;
                                if let Some(e) = esc { on_event(ExecutorEvent::AppealResolved { summary: format!("Judge escalated '{}/{}' to user", e.probe_name, e.request_id) }); transcript.push(ResponseItem::function_call_output(call_id, format!("{summary}\nPaused for user Judge verdict.")))?; return Ok(escalated_outcome(e, turn)); }
                                if all_ok { format!("{pre}{summary}\nAll probes passed — call `done` now.") } else { format!("{pre}{summary}") }
                            }
                            Err(e) => { last_probes_passed = false; format!("PROBE ERROR: {e}\nCreate/fix the Adapter and deliverable, then call `run_probes` again.") }
                        }
                    }
                    ExecutorAction::SubmitAppeal { appeal } => {
                        let res = cb.adjudicate_appeal(&appeal, self.specifier).await?;
                        if let AppealResolution::EscalateToUser { question, contradiction } = &res {
                            on_event(ExecutorEvent::AppealResolved { summary: format!("Escalated to user: {question}") });
                            transcript.push(ResponseItem::function_call_output(call_id, format!("Escalated to user: {question}")))?;
                            return Ok(ExecutorOutcome::EscalatedToUser { kind: "contradiction".into(), probe_name: appeal.probe_name, request_id: appeal.request_id, question: question.clone(), contradiction: contradiction.clone(), cache_key: None, media_paths: vec![], turns: turn });
                        }
                        let fb = format_appeal_feedback(&mut self.probes, &appeal, &res, on_event);
                        if matches!(res, AppealResolution::ProbeFixed { .. }) { drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?); last_probes_passed = false; }
                        fb
                    }
                    ExecutorAction::Done { summary } => match self.try_finalize_done(&runner, &mut cb, &probe_names, &mut seen_vers, &mut last_probes_passed, &mut drv, on_event).await {
                        Ok(DoneGate::Approved) => { transcript.push(ResponseItem::function_call_output(call_id, "Verified & Done recorded."))?; return Ok(done_outcome(summary, turn, &transcript)); }
                        Ok(DoneGate::Escalated(e, msg)) => { transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\nPaused for user Judge verdict.")))?; return Ok(escalated_outcome(e, turn)); }
                        Ok(DoneGate::Rejected(msg)) => msg,
                        Err(e) => { last_probes_passed = false; format!("DONE REJECTED — probe error: {e}") }
                    },
                };
                meter.context_tokens = transcript.estimated_tokens();
                transcript.push(ResponseItem::function_call_output(call_id, format!("{feedback}\n{}", meter.format())))?;
            }
            if only_async_calls
                && let Some(w) = &mut self.web
                && w.active_count() > 0
                && let Some(n) = sleep_until_next_result(w).await
            {
                transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
            }
        }
        Ok(ExecutorOutcome::MaxTurnsReached { turns: self.config.max_executor_turns })
    }

    fn all_adapters_ready(&self) -> bool { let ad = self.config.adapters_dir(); self.probes.iter().all(|p| !p.adapter_cmd.is_empty() || !discover_adapter_in(Some(&ad), &self.config.workspace_dir, &p.name).is_empty()) }

    #[allow(clippy::too_many_arguments)]
    async fn try_finalize_done(&mut self, runner: &ProbeRunner, cb: &mut CircuitBreaker, probe_names: &[String], seen_vers: &mut HashMap<String, u64>, last_passed: &mut bool, drv: &mut FreehandDriver<'_>, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<DoneGate> {
        let mut need = self.probes.iter().any(|p| !p.requests.is_empty()) && !*last_passed;
        if let Some(hub) = &self.probe_hub {
            let ups = hub.poll_updates(probe_names, seen_vers);
            if !ups.is_empty() {
                drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
                ProbeHub::apply_updates(&mut self.probes, &ups);
                need = true;
            }
        }
        if need {
            if !self.all_adapters_ready() { return Ok(DoneGate::Rejected("DONE REJECTED — missing Adapter (`adapters/<probe_name>.*`). Build Adapter and run `run_probes`.".into())); }
            let (p_sum, ok, esc) = self.execute_probes_turn(runner, cb, on_event).await?; *last_passed = ok;
            if let Some(e) = esc { return Ok(DoneGate::Escalated(e, p_sum)); }
            if !ok { return Ok(DoneGate::Rejected(format!("DONE REJECTED — probes not passing yet:\n{p_sum}\nFix failing checks before `done`."))); }
        }
        while let Some(hub) = self.probe_hub.clone() {
            if hub.all_finalized(probe_names) { break; }
            let ups = hub.wait_for_update_or_finalized(probe_names, seen_vers).await;
            if ups.is_empty() { break; }
            drv.baseline_hashes = Some(snapshot_probe_hashes(&self.readonly_probe_paths)?);
            let note = ProbeHub::apply_updates(&mut self.probes, &ups);
            let (p_sum, ok, esc) = self.execute_probes_turn(runner, cb, on_event).await?; *last_passed = ok;
            if let Some(e) = esc { return Ok(DoneGate::Escalated(e, p_sum)); }
            if !ok { return Ok(DoneGate::Rejected(format!("DONE REJECTED — Probe hardened while you worked:\n{note}\n{p_sum}\nFix failing checks before `done`."))); }
        }
        Ok(DoneGate::Approved)
    }

    async fn execute_probes_turn(&self, runner: &ProbeRunner, cb: &mut CircuitBreaker, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<(String, bool, Option<JudgeEscalation>)> {
        let reports: Vec<ProbeReport> = runner.run_many(&self.probes, self.evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
        let _ = crate::ledger::LivingLedger::record_reports_to_file(&self.config.ledger_path(), &self.config.probes_dir(), &reports);
        let (mut all_text, mut tripped, mut judge_esc, mut all_ok) = (String::new(), Vec::new(), None, !reports.is_empty());
        for report in reports {
            let passed = report.all_passed(); all_ok &= passed;
            on_event(ExecutorEvent::ProbeFinished { probe_name: report.probe_name.clone(), passed, cache_hits: report.cache_hits }); all_text.push_str(&report.format_summary());
            for o in &report.outcomes {
                if o.escalated {
                    if judge_esc.is_none() {
                        let detail = self.probes.iter().find(|p| p.name == report.probe_name).and_then(|p| p.requests.iter().find(|r| r.id == o.request_id))
                            .map(|r| match &r.check { CheckKind::Subjective { rubric, context } => if context.is_empty() { rubric.clone() } else { format!("{rubric} ({context})") }, _ => r.spec_code.clone() }).unwrap_or_default();
                        judge_esc = Some(JudgeEscalation { probe_name: report.probe_name.clone(), request_id: o.request_id.clone(), question: o.summary.clone(), detail, cache_key: o.cache_key.clone(), media_paths: o.media_paths.clone() });
                    }
                    continue;
                }
                if let CircuitState::Tripped { streak, history } = cb.record_outcome(&report.probe_name, &o.request_id, o.passed && report.cleanup_ok, &o.summary) {
                    on_event(ExecutorEvent::CircuitTripped { probe_name: report.probe_name.clone(), request_id: o.request_id.clone(), streak });
                    tripped.push(format!("CIRCUIT_BREAKER_TRIPPED on '{}/{}' after {streak} consecutive failures ({}). Fix code or call `submit_appeal`.", report.probe_name, o.request_id, history.join("; ")));
                }
            }
        }
        for msg in tripped { all_text.push_str(&msg); all_text.push('\n'); }
        Ok((all_text, all_ok && judge_esc.is_none(), judge_esc))
    }
}

fn done_outcome(summary: String, turns: usize, tr: &Transcript) -> ExecutorOutcome { ExecutorOutcome::Done { summary, turns, compactions: tr.compactions, self_prunes: tr.self_prune_count, tokens_self_pruned: tr.tokens_self_pruned } }
fn escalated_outcome(e: JudgeEscalation, turns: usize) -> ExecutorOutcome { ExecutorOutcome::EscalatedToUser { kind: "judge".into(), probe_name: e.probe_name, request_id: e.request_id, question: e.question, contradiction: e.detail, cache_key: e.cache_key, media_paths: e.media_paths, turns } }
fn decode_executor_call(name: &str, args: &str) -> Result<ExecutorAction> {
    if name == "run_probes" && (args.trim().is_empty() || args.trim() == "{}") { return Ok(ExecutorAction::RunProbes); }
    let mut val = extract_json_value(args)?;
    if name == "submit_appeal" && val.get("appeal").is_none() { return Ok(ExecutorAction::SubmitAppeal { appeal: serde_json::from_value(val).context("decode submit_appeal args")? }); }
    if let Some(obj) = val.as_object_mut() { obj.entry("action").or_insert_with(|| serde_json::Value::String(name.to_string())); }
    serde_json::from_value(val).context("decode ExecutorAction tool args")
}
fn format_appeal_feedback(probes: &mut [ProbeSpec], appeal: &Appeal, res: &AppealResolution, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> String {
    match res {
        AppealResolution::RejectedExecutorFault { reason } => { on_event(ExecutorEvent::AppealResolved { summary: format!("Rejected (executor fault): {reason}") }); format!("Appeal REJECTED (executor fault): {reason}") }
        AppealResolution::ProbeFixed { explanation, updated_probe } => { if let Some(ns) = updated_probe { for s in probes.iter_mut().filter(|p| p.name == appeal.probe_name) { *s = ns.clone(); } } on_event(ExecutorEvent::AppealResolved { summary: format!("ProbeFixed: {explanation}") }); format!("Appeal ACCEPTED (ProbeFixed): {explanation}. Re-run probes.") }
        AppealResolution::DemandElaboration { guidance } => { on_event(ExecutorEvent::AppealResolved { summary: format!("Demand Elaboration: {guidance}") }); format!("Specifier Demand Elaboration: {guidance}") }
        AppealResolution::EscalateToUser { .. } => unreachable!(),
    }
}
