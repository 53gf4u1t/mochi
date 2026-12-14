use crate::{
    circuit::{Appeal, AppealResolution, SpecifierAdjudicator}, config::{MochiConfig, UserSettings, load_persona, validate_model_id},
    ext_router::AgentRole, ext_runtime::AgentExtensions, fast_path::{FastPathOutcome, FastPathSession},
    freehand::{FreehandDriver, normalize_tool_calls}, ledger::{LivingLedger, format_probe_inventory_with_ledger},
    llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice}, openai_types::ToolDefinition,
    probe::{ProbeSpec, SubjectiveEvaluator}, probe_hub::{ProbeHub, ProbePlanItem},
    prompts::{extract_json_value, specifier_adjudicate_prompt, specifier_companion_system_prompt},
    rust_probe::{discover_probes_in_dir, readonly_adapter_paths_in}, sandbox::{PermissionApprover, SandboxPolicy},
    session::SessionStore, shell::default_cmd_timeout,
    tools::{specifier_adjudicate_tools, specifier_companion_tools}, transcript::Transcript,
    web_research::{
        WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
        sleep_until_next_result,
    },
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::Deserialize;
use std::{path::{Path, PathBuf}, sync::Arc};
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub enum SpecifierEvent {
    TurnStarted { turn: usize, meter: String }, BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize }, Compacted { count: usize },
    FastPathStarted { summary: String }, FastPathReviewing { failing_count: usize }, HardeningStarted { probes: Vec<String> },
    ValidationFailed { errors: Vec<String> }, Finished { summary: String, probes_found: usize },
}
#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum SpecifierOrchestratorAction {
    Bash { command: String, #[serde(default = "default_cmd_timeout")] timeout_sec: u64 },
    MarkPrunable { call_ids: Vec<String>, #[serde(default)] note: Option<String> },
    CommitProbePlan { #[serde(alias = "probes")] upsert_probes: Vec<ProbePlanItem>, #[serde(default)] remove_probes: Vec<String>, summary: String },
    DispatchDirectExecutor { instructions: String, summary: String },
    ReviewDirectExecutorFailures { #[serde(default)] accept_update_probes: Vec<ProbePlanItem>, #[serde(default)] reject_feedback: String, #[serde(default)] abort_to_full_spec: bool },
    AdjudicateAppeal { resolution: String, #[serde(default)] explanation: Option<String>, #[serde(default)] question: Option<String>, #[serde(default)] contradiction: Option<String>, #[serde(default)] guidance: Option<String> },
}
/// Phase-1 `SpecifierOrchestrator`: owns 100% requirement completeness and non-overlapping Probe
/// partitioning (or fast-path direct Executor on small changes when Probes already exist).
pub struct SpecifierSession {
    config: MochiConfig, llm: Arc<dyn LlmClient>, transcript: Transcript, meter: ResourceMeter,
    context_limit: usize, compaction_ratio: f32, custom_compaction: bool,
    policy: SandboxPolicy, evaluator: Option<Arc<dyn SubjectiveEvaluator>>, approver: Option<Arc<dyn PermissionApprover>>, web: WebResearchManager,
    ext: AgentExtensions, active_hub: Arc<ProbeHub>, fast_path_done: Option<String>,
}

impl SpecifierSession {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> {
        validate_model_id(&config.specifier_model)?;
        let persona = load_persona(&config.persona_path);
        for d in [config.probes_dir(), config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] { let _ = std::fs::create_dir_all(d); }
        let spec_tpath = config.specifier_transcript_path();
        let sys = specifier_companion_system_prompt(
            &persona, &config.workspace_dir.display().to_string(), &config.probes_dir().display().to_string(), &spec_tpath.display().to_string(),
            &config.project_scratchpad_dir().display().to_string(), &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
        );
        let transcript = Transcript::load_or_new(sys, Some(spec_tpath))?;
        if let Some(pid) = &config.project_id && let Some(cid) = &config.conversation_id && let Some(store) = SessionStore::from_project_data_dir(&config.project_data_dir) {
            let _ = store.register_subconversation(pid, cid, "specifier", "specifier", "subconversations/specifier.jsonl");
        }
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit); meter.context_tokens = transcript.estimated_tokens();
        let policy = SandboxPolicy::from_config(&config).with_workspace_readonly(true).with_scratchpad_only_writes(true);
        let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir())).with_session_prefix(config.session_id("web_research", "specifier_orchestrator"));
        let ext = AgentExtensions::load_for_config(&config, AgentRole::Specifier);
        Ok(Self { config, llm, transcript, meter, context_limit: init_limit, compaction_ratio: 0.75, custom_compaction: false, policy, evaluator: None, approver: None, web, ext, active_hub: ProbeHub::new(), fast_path_done: None })
    }

    pub fn with_evaluator(mut self, evaluator: Arc<dyn SubjectiveEvaluator>) -> Self { self.evaluator = Some(evaluator); self }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self { self.context_limit = context_limit.max(64); self.compaction_ratio = compaction_ratio; self.custom_compaction = true; self.meter.context_limit = self.context_limit; self }
    pub fn self_prune_count(&self) -> usize { self.transcript.self_prune_count }
    pub fn take_probe_hub(&mut self) -> Option<Arc<ProbeHub>> { self.active_hub.has_workers().then(|| Arc::clone(&self.active_hub)) }
    pub fn probe_hub(&self) -> Arc<ProbeHub> { Arc::clone(&self.active_hub) }
    pub fn take_fast_path_summary(&mut self) -> Option<String> { self.fast_path_done.take() }
    fn session_id(&self) -> String { self.config.session_id("specifier_orchestrator", "main") }

    async fn prepare_driver<'a>(&mut self, ws: &'a Path, allow_probe_writes: bool) -> FreehandDriver<'a> {
        self.policy.scratchpad_only_writes = !allow_probe_writes;
        self.policy.readonly_paths = readonly_adapter_paths_in(Some(&self.config.adapters_dir()), ws);
        let mut drv = FreehandDriver::new(ws, self.config.max_timeout_sec, self.context_limit, self.compaction_ratio, self.policy.clone(), self.approver.clone(), None);
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &self.config.specifier_model, self.custom_compaction, &mut self.meter).await;
        self.context_limit = drv.context_limit; self.meter.max_turns = self.config.max_specifier_turns; drv
    }

    async fn step_llm(&mut self, drv: &FreehandDriver<'_>, step: usize, instructions: &str, tools: &[ToolDefinition], sid: &str, on_event: &mut (dyn FnMut(SpecifierEvent) + Send)) -> Result<Vec<(String, String, String)>> {
        for n in self.web.drain_completed() { self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?; }
        self.meter.turn = step;
        let (pruned, compacted) = drv.maybe_gc_or_compact(&mut self.transcript, &self.meter)?;
        if let Some(st) = pruned { on_event(SpecifierEvent::SelfPruned { turn: step, before_tokens: st.before_tokens, after_tokens: st.after_tokens }); }
        if let Some(count) = compacted { on_event(SpecifierEvent::Compacted { count }); }
        self.meter.context_tokens = self.transcript.estimated_tokens();
        on_event(SpecifierEvent::TurnStarted { turn: step, meter: self.meter.format() });
        let reply = self.llm.respond(ResponseRequest::new(&self.config.specifier_model, self.transcript.input_items()).with_instructions(instructions).with_tools(tools, ToolChoice::Required).with_session_id(sid)).await?;
        self.meter.add_cost(reply.cost_usd); self.meter.add_cached_tokens(reply.cached_tokens);
        let (out_items, calls) = normalize_tool_calls(&reply, "spec", step);
        if !calls.is_empty() || reply.incomplete_reason.as_deref() != Some("max_output_tokens") { self.transcript.extend(out_items)?; }
        Ok(calls)
    }

    async fn exec_bash_batch(&mut self, drv: &FreehandDriver<'_>, calls: &[(String, String, String)], idx: &mut usize, on_event: &mut (dyn FnMut(SpecifierEvent) + Send)) -> Result<bool> {
        let (mut ids, mut cmds) = (Vec::new(), Vec::new());
        while *idx < calls.len() && calls[*idx].1 == "bash" {
            match decode_action(&calls[*idx].1, &calls[*idx].2) {
                Ok(SpecifierOrchestratorAction::Bash { command, timeout_sec }) => { ids.push(calls[*idx].0.clone()); cmds.push((command, timeout_sec)); }
                Ok(_) => {
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript.push(ResponseItem::function_call_output(&calls[*idx].0, format!("Unexpected action payload for `bash`.\n{}", self.meter.format())))?;
                }
                Err(e) => { self.meter.context_tokens = self.transcript.estimated_tokens(); self.transcript.push(ResponseItem::function_call_output(&calls[*idx].0, format!("Invalid tool args ({e}).\n{}", self.meter.format())))?; }
            }
            *idx += 1;
        }
        if cmds.is_empty() { return Ok(false); }
        for (cid, (r, out)) in ids.into_iter().zip(drv.exec_bash_parallel(&cmds).await?) {
            on_event(SpecifierEvent::BashExecuted { command: r.command, exit_code: r.exit_code, timed_out: r.timed_out });
            self.meter.context_tokens = self.transcript.estimated_tokens();
            self.transcript.push(ResponseItem::function_call_output(&cid, format!("[call_id={cid}] {out}\n{}", self.meter.format())))?;
        }
        Ok(true)
    }

    pub async fn ingest_companion_turn(&mut self, turn_summary: &str, on_event: &mut (dyn FnMut(SpecifierEvent) + Send)) -> Result<(String, Vec<(PathBuf, ProbeSpec)>)> {
        let ws = self.config.workspace_dir.clone();
        let drv = self.prepare_driver(&ws, false).await;
        let mut base_tools = specifier_companion_tools();
        if !self.config.web_research_enabled {
            base_tools.retain(|t| !is_web_research_tool(&t.name));
        }
        let (instructions, tools) = self.ext.augment(self.transcript.instructions().to_string(), base_tools).await;
        let (sid, inv, max_steps) = (self.session_id(), format_probe_inventory_with_ledger(&self.config.probes_dir(), Some(&self.config.ledger_path())), if self.meter.max_turns == 0 { usize::MAX } else { self.meter.max_turns });
        self.fast_path_done = None; self.meter.context_tokens = self.transcript.estimated_tokens();
        self.transcript.push(ResponseItem::user(format!("[Requirement Turn — plan Probes via `commit_probe_plan`, or use `dispatch_direct_executor` ONLY for small localized changes when Probes already exist; never write `.rs` files or deliverables directly]\n{turn_summary}\n{inv}\n{}", self.meter.format())))?;
        let (mut final_summary, mut cached_probes, mut fast_sess): (String, Option<LoadedProbes>, Option<FastPathSession>) = (String::new(), None, None);
        const MAX_PROBE_AUTHOR_RETRIES: usize = 2;
        let mut author_failures = 0usize;
        'outer: for step in 1..=max_steps {
            let calls = self.step_llm(&drv, step, &instructions, &tools, &sid, on_event).await?;
            if calls.is_empty() {
                if self.web.active_count() > 0
                    && let Some(n) = sleep_until_next_result(&mut self.web).await
                {
                    self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
                } else {
                    self.transcript.push(ResponseItem::user(format!("Call `web_research_spawn`, `mark_prunable`, `commit_probe_plan`, or `dispatch_direct_executor`.\n{}", self.meter.format())))?;
                }
                continue;
            }
            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
            for (call_id, name, args) in &calls {
                if let Some(out) = handle_web_research_call(&mut self.web, name, args).or(self.ext.try_handle_call(name, args).await) { self.transcript.push(ResponseItem::function_call_output(call_id, format!("{out}\n{}", self.meter.format())))?; continue; }
                match decode_action(name, args) {
                    Ok(SpecifierOrchestratorAction::MarkPrunable { call_ids, note }) => { let n = self.transcript.mark_prunable(call_id, &call_ids, note); self.transcript.push(ResponseItem::function_call_output(call_id, format!("Marked {n} output(s) for KV-optimal GC (pending={}).\n{}", self.transcript.pending_marked_count(), self.meter.format())))?; }
                    Ok(SpecifierOrchestratorAction::DispatchDirectExecutor { instructions: instr, summary }) => {
                        on_event(SpecifierEvent::FastPathStarted { summary: summary.clone() });
                        match FastPathSession::start_with_evaluator(self.config.clone(), Arc::clone(&self.llm), self.evaluator.clone(), self.approver.clone(), &instr).await {
                            Ok((_s, FastPathOutcome::CleanPass { summary: es, probes })) => { let msg = format!("FAST PATH COMPLETE (0 regressions): {summary} ({es})"); self.fast_path_done = Some(msg.clone()); self.transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\n{}", self.meter.format())))?; cached_probes = Some(probes); final_summary = msg; break 'outer; }
                            Ok((s, FastPathOutcome::Regressions { blackbox_report, failing_probes, .. })) => { on_event(SpecifierEvent::FastPathReviewing { failing_count: failing_probes.len().max(1) }); fast_sess = Some(s); self.transcript.push(ResponseItem::function_call_output(call_id, format!("{blackbox_report}\n{}", self.meter.format())))?; }
                            Err(e) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("FAST PATH UNAVAILABLE: {e}\nUse `commit_probe_plan` instead.\n{}", self.meter.format())))?; }
                        }
                    }
                    Ok(SpecifierOrchestratorAction::ReviewDirectExecutorFailures { accept_update_probes, reject_feedback, abort_to_full_spec }) => {
                        if abort_to_full_spec { fast_sess = None; self.transcript.push(ResponseItem::function_call_output(call_id, format!("Fast-path branch discarded. Call `commit_probe_plan`.\n{}", self.meter.format())))?; continue; }
                        let Some(fs) = fast_sess.as_mut() else { self.transcript.push(ResponseItem::function_call_output(call_id, format!("No active fast-path session; call `dispatch_direct_executor` or `commit_probe_plan`.\n{}", self.meter.format())))?; continue; };
                        match fs.apply_review(accept_update_probes, Some(reject_feedback.as_str())).await {
                            Ok(FastPathOutcome::CleanPass { summary: es, probes }) => { drop(fast_sess.take()); let msg = format!("FAST PATH COMPLETE after review (0 regressions): {es}"); self.fast_path_done = Some(msg.clone()); self.transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\n{}", self.meter.format())))?; cached_probes = Some(probes); final_summary = msg; break 'outer; }
                            Ok(FastPathOutcome::Regressions { blackbox_report, .. }) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("{blackbox_report}\n{}", self.meter.format())))?; }
                            Err(e) => { fast_sess = None; self.transcript.push(ResponseItem::function_call_output(call_id, format!("FAST PATH REVIEW ERROR (branch discarded): {e}\nFall back to `commit_probe_plan`.\n{}", self.meter.format())))?; }
                        }
                    }
                    Ok(SpecifierOrchestratorAction::CommitProbePlan { upsert_probes, remove_probes, summary }) => {
                        fast_sess = None;
                        if upsert_probes.is_empty() {
                            let _ = self.active_hub.apply_plan(self.config.clone(), Arc::clone(&self.llm), Vec::new(), &remove_probes);
                            let (fb, ok, existing) = validate_probes(&self.config, step == max_steps, on_event).await?;
                            self.transcript.push(ResponseItem::function_call_output(call_id, format!("{fb}\n{}", self.meter.format())))?;
                            if ok { cached_probes = existing; final_summary = summary; break 'outer; } continue;
                        }
                        let planned_names: Vec<String> = upsert_probes.iter().map(|p| p.probe_name.clone()).collect();
                        on_event(SpecifierEvent::HardeningStarted { probes: planned_names });
                        let waiters = self.active_hub.apply_plan(self.config.clone(), Arc::clone(&self.llm), upsert_probes, &remove_probes);
                        match ProbeHub::wait_ready(waiters).await {
                            Ok(authored) => {
                                let pdir = self.config.probes_dir();
                                LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
                                    Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                                })?;
                                let (pdir2, wdir2, cdir2) = (self.config.probes_dir(), self.config.workspace_dir.clone(), self.config.cache_dir.join("probe_bins"));
                                let all = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir2, &wdir2, &cdir2))
                                    .await.ok().and_then(|r| r.ok()).unwrap_or(authored);
                                self.transcript.push(ResponseItem::function_call_output(call_id, format!("OK: {} per-Probe Specifier(s) compiled/updated; Phase-2 Exploiter<->Specifier active.\n{}", all.len(), self.meter.format())))?;
                                cached_probes = Some(all); final_summary = summary; break 'outer;
                            }
                            Err(e) => {
                                author_failures += 1;
                                on_event(SpecifierEvent::ValidationFailed { errors: vec![e.to_string()] });
                                if author_failures >= MAX_PROBE_AUTHOR_RETRIES {
                                    let msg = format!("PROBE AUTHORING FAILED after {author_failures} attempts: {e}");
                                    self.transcript.push(ResponseItem::function_call_output(call_id, format!("{msg}\n{}", self.meter.format())))?;
                                    return Err(anyhow!(msg));
                                }
                                self.transcript.push(ResponseItem::function_call_output(call_id, format!("PROBE AUTHORING FAILED (attempt {author_failures}/{MAX_PROBE_AUTHOR_RETRIES}): {e}\nFix the plan/requirements and call `commit_probe_plan` again.\n{}", self.meter.format())))?;
                            }
                        }
                    }
                    Err(e) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid tool args ({e}).\n{}", self.meter.format())))?; }
                    Ok(_) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("Tool `{name}` is not valid during Probe planning.\n{}", self.meter.format())))?; }
                }
            }
            if only_async_calls
                && self.web.active_count() > 0
                && let Some(n) = sleep_until_next_result(&mut self.web).await
            {
                self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
            }
        }
        let probes = match cached_probes {
            Some(p) => p,
            None => {
                let pdir = self.config.probes_dir();
                LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
                    Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                })?;
                let (pdir2, wdir2, cdir2) = (self.config.probes_dir(), self.config.workspace_dir.clone(), self.config.cache_dir.join("probe_bins"));
                tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir2, &wdir2, &cdir2)).await.context("discover probes panicked")??
            }
        };
        on_event(SpecifierEvent::Finished { summary: final_summary.clone(), probes_found: probes.len() });
        Ok((final_summary, probes))
    }

    pub async fn adjudicate_appeal(&mut self, appeal: &Appeal) -> Result<AppealResolution> {
        let ws = self.config.workspace_dir.clone();
        let drv = self.prepare_driver(&ws, true).await;
        let (instructions, tools) = self.ext.augment(self.transcript.instructions().to_string(), specifier_adjudicate_tools()).await;
        let (sid, max_steps) = (self.session_id(), if self.meter.max_turns == 0 { usize::MAX } else { self.meter.max_turns });
        self.meter.context_tokens = self.transcript.estimated_tokens();
        self.transcript.push(ResponseItem::user(format!("{}\n{}", specifier_adjudicate_prompt(appeal, &self.config.probes_dir().display().to_string()), self.meter.format())))?;
        let mut noop = |_: SpecifierEvent| {};
        for step in 1..=max_steps {
            let calls = self.step_llm(&drv, step, &instructions, &tools, &sid, &mut noop).await?;
            if calls.is_empty() {
                if self.web.active_count() > 0
                    && let Some(n) = sleep_until_next_result(&mut self.web).await
                {
                    self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
                } else {
                    self.transcript.push(ResponseItem::user(format!("Call `bash`, `mark_prunable`, or `adjudicate_appeal`.\n{}", self.meter.format())))?;
                }
                continue;
            }
            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
            let mut idx = 0usize;
            let appeal_probe_path = self.config.probes_dir().join(format!("{}.rs", appeal.probe_name));
            let wg = self.active_hub.write_guard();
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let _write_permit = wg.begin_write();
                    let ran = self.exec_bash_batch(&drv, &calls, &mut idx, &mut noop).await?;
                    wg.record_hash(&appeal_probe_path);
                    if ran || idx >= calls.len() { continue; }
                }
                let (call_id, name, args) = &calls[idx]; idx += 1;
                if let Some(out) = handle_web_research_call(&mut self.web, name, args).or(self.ext.try_handle_call(name, args).await) {
                    self.transcript.push(ResponseItem::function_call_output(call_id, format!("{out}\n{}", self.meter.format())))?; continue;
                }
                match decode_action(name, args) {
                    Ok(SpecifierOrchestratorAction::MarkPrunable { call_ids, note }) => { let n = self.transcript.mark_prunable(call_id, &call_ids, note); self.transcript.push(ResponseItem::function_call_output(call_id, format!("Marked {n} output(s) for KV-optimal GC.\n{}", self.meter.format())))?; }
                    Ok(SpecifierOrchestratorAction::AdjudicateAppeal { resolution, explanation, question, contradiction, guidance }) => match resolution.as_str() {
                        "probe_fixed" => {
                            let (fb, ok, probes) = validate_probes(&self.config, step == max_steps, &mut noop).await?;
                            self.transcript.push(ResponseItem::function_call_output(call_id, format!("{fb}\n{}", self.meter.format())))?;
                            if ok { return Ok(AppealResolution::ProbeFixed { explanation: explanation.unwrap_or_else(|| "Probe fixed on disk.".into()), updated_probe: probes.and_then(|ps| ps.into_iter().map(|(_, s)| s).find(|s| s.name == appeal.probe_name)) }); }
                        }
                        "escalate_to_user" => { self.transcript.push(ResponseItem::function_call_output(call_id, "Escalating contradiction to user."))?; return Ok(AppealResolution::EscalateToUser { question: question.unwrap_or_else(|| format!("Resolve contradiction in '{}/{}'", appeal.probe_name, appeal.request_id)), contradiction: contradiction.unwrap_or_else(|| appeal.logical_proof.clone()) }); }
                        _ => { self.transcript.push(ResponseItem::function_call_output(call_id, "Demand elaboration / guidance sent to Executor."))?; return Ok(AppealResolution::DemandElaboration { guidance: guidance.unwrap_or_else(|| "Probe is valid; elaborate logically or fix implementation.".into()) }); }
                    },
                    Err(e) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid tool args ({e}).\n{}", self.meter.format())))?; }
                    Ok(_) => { self.transcript.push(ResponseItem::function_call_output(call_id, format!("Tool `{name}` is not valid during appeal adjudication.\n{}", self.meter.format())))?; }
                }
            }
            if only_async_calls
                && self.web.active_count() > 0
                && let Some(n) = sleep_until_next_result(&mut self.web).await
            {
                self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
            }
        }
        Err(anyhow!("SpecifierOrchestrator exceeded max steps while adjudicating appeal for '{}/{}'", appeal.probe_name, appeal.request_id))
    }
}

type LoadedProbes = Vec<(PathBuf, ProbeSpec)>;

async fn validate_probes(config: &MochiConfig, force: bool, on_event: &mut (dyn FnMut(SpecifierEvent) + Send)) -> Result<(String, bool, Option<LoadedProbes>)> {
    let (_, mut errs) = LivingLedger::reconcile_from_probes_dir(&config.probes_dir(), &LivingLedger::load(config.ledger_path()).unwrap_or_default())?;
    let (pdir, wdir, cdir) = (config.probes_dir(), config.workspace_dir.clone(), config.cache_dir.join("probe_bins"));
    let discovered = match tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir)).await.context("discover probes panicked")? {
        Ok(p) => { if p.is_empty() { errs.push(format!("no .rs Probes found in {} — plan non-empty Probes via `commit_probe_plan`", config.probes_dir().display())); } Some(p) }
        Err(e) => { errs.push(format!("probe compile/describe error: {e:#}")); None }
    };
    let save_locked = || {
        let pd = config.probes_dir();
        LivingLedger::update_locked(&config.ledger_path(), |prev| Ok(LivingLedger::reconcile_from_probes_dir(&pd, &prev)?.0))
    };
    if errs.is_empty() { save_locked()?; Ok(("OK: Probes compiled and LivingLedger validated.".into(), true, discovered)) }
    else if force { on_event(SpecifierEvent::ValidationFailed { errors: errs }); save_locked()?; Ok(("Max steps reached.".into(), true, discovered)) }
    else { on_event(SpecifierEvent::ValidationFailed { errors: errs.clone() }); Ok((format!("LEDGER VALIDATION FAILED — fix Probe metadata/build errors:\n- {}", errs.join("\n- ")), false, None)) }
}
fn decode_action(name: &str, args: &str) -> Result<SpecifierOrchestratorAction> {
    let mut val = extract_json_value(args).context("decode SpecifierOrchestrator tool args")?;
    if let Some(obj) = val.as_object_mut() { obj.entry("action").or_insert_with(|| serde_json::Value::String(name.to_string())); }
    Ok(serde_json::from_value(val)?)
}
pub struct Specifier { session: Arc<Mutex<SpecifierSession>> }
impl Specifier {
    pub fn from_session(session: Arc<Mutex<SpecifierSession>>) -> Self { Self { session } }
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> { Ok(Self { session: Arc::new(Mutex::new(SpecifierSession::new(config, llm)?)) }) }
}
#[async_trait] impl SpecifierAdjudicator for Specifier { async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> { self.session.lock().await.adjudicate_appeal(appeal).await } }
