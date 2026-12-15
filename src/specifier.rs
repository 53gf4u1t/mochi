use crate::{
    circuit::{Appeal, AppealResolution, SpecifierAdjudicator},
    config::{MochiConfig, UserSettings, load_persona, validate_model_id},
    ext_router::AgentRole,
    ext_runtime::AgentExtensions,
    fast_path::{FastPathOutcome, FastPathSession},
    freehand::{FreehandDriver, normalize_tool_calls},
    ledger::LivingLedger,
    llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition,
    probe::{ProbeSpec, SubjectiveEvaluator},
    probe_hub::{ProbeHub, ProbePlanItem},
    prompts::{extract_json_value, specifier_companion_system_prompt},
    rust_probe::{discover_probes_in_dir, readonly_adapter_paths_in},
    sandbox::{PermissionApprover, SandboxPolicy},
    session::SessionStore,
    tools::specifier_companion_tools,
    transcript::Transcript,
    web_research::{
        WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
        sleep_until_next_result,
    },
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub enum SpecifierEvent {
    TurnStarted { turn: usize, meter: String },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize },
    Compacted { count: usize },
    FastPathStarted { summary: String },
    FastPathReviewing { failing_count: usize },
    HardeningStarted { probes: Vec<String> },
    ValidationFailed { errors: Vec<String> },
    Finished { summary: String, probes_found: usize },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum SpecifierOrchestratorAction {
    MarkPrunable {
        call_ids: Vec<String>,
        #[serde(default)]
        note: Option<String>,
    },
    CommitProbePlan {
        #[serde(alias = "probes")]
        upsert_probes: Vec<ProbePlanItem>,
        #[serde(default)]
        remove_probes: Vec<String>,
        summary: String,
    },
    DispatchDirectExecutor {
        instructions: String,
        summary: String,
    },
    ReviewDirectExecutorFailures {
        #[serde(default)]
        accept_update_probes: Vec<ProbePlanItem>,
        #[serde(default)]
        reject_feedback: String,
        #[serde(default)]
        abort_to_full_spec: bool,
    },
}

/// Phase-1 `SpecifierOrchestrator`: owns 100% requirement completeness and non-overlapping Probe
/// partitioning (or fast-path direct Executor on small changes when Probes already exist).
/// Has NO local `bash` access; all workspace investigation and Executor appeals are handled by
/// Phase-2 Per-Probe Specifiers via `ProbeHub`.
pub struct SpecifierSession {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    transcript: Transcript,
    meter: ResourceMeter,
    context_limit: usize,
    compaction_ratio: f32,
    custom_compaction: bool,
    policy: SandboxPolicy,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    approver: Option<Arc<dyn PermissionApprover>>,
    web: WebResearchManager,
    ext: AgentExtensions,
    active_hub: Arc<ProbeHub>,
    fast_path_done: Option<String>,
    last_probe_snapshot: Option<BTreeMap<String, String>>,
}

impl SpecifierSession {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> {
        validate_model_id(&config.specifier_model)?;
        let persona = load_persona(&config.persona_path);
        for d in [
            config.probes_dir(),
            config.project_scratchpad_dir(),
            config.conv_scratchpad_dir(),
            config.conv_assets_dir(),
        ] {
            let _ = std::fs::create_dir_all(d);
        }
        let spec_tpath = config.specifier_transcript_path();
        let sys = specifier_companion_system_prompt(
            &persona,
            &config.workspace_dir.display().to_string(),
            &config.probes_dir().display().to_string(),
            &config.project_scratchpad_dir().display().to_string(),
            &config.conv_scratchpad_dir().display().to_string(),
            &config.conv_assets_dir().display().to_string(),
        );
        let transcript = Transcript::load_or_new(sys, Some(spec_tpath))?;
        if let Some(pid) = &config.project_id
            && let Some(cid) = &config.conversation_id
            && let Some(store) = SessionStore::from_project_data_dir(&config.project_data_dir)
        {
            let _ = store.register_subconversation(
                pid,
                cid,
                "specifier",
                "specifier",
                "subconversations/specifier.jsonl",
            );
        }
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
        meter.context_tokens = transcript.estimated_tokens();
        let policy = SandboxPolicy::from_config(&config)
            .with_workspace_readonly(true)
            .with_scratchpad_only_writes(true);
        let tk = WebToolkit::new(
            UserSettings::data_dir(),
            config.web_search_port,
            config.web_search_url.clone(),
        );
        let web = WebResearchManager::new(
            Arc::clone(&llm),
            config.research_model.clone(),
            tk,
            Some(config.research_dir()),
        )
        .with_session_prefix(config.session_id("web_research", "specifier_orchestrator"))
        .with_max_steps(config.max_specifier_turns);
        let ext = AgentExtensions::load_for_config(&config, AgentRole::Specifier);
        Ok(Self {
            config,
            llm,
            transcript,
            meter,
            context_limit: init_limit,
            compaction_ratio: 0.75,
            custom_compaction: false,
            policy,
            evaluator: None,
            approver: None,
            web,
            ext,
            active_hub: ProbeHub::new(),
            fast_path_done: None,
            last_probe_snapshot: None,
        })
    }

    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self {
        self.approver = Some(approver);
        self
    }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self.meter.compaction_ratio = compaction_ratio;
        self
    }
    pub fn self_prune_count(&self) -> usize {
        self.transcript.self_prune_count
    }
    pub fn take_probe_hub(&mut self) -> Option<Arc<ProbeHub>> {
        self.active_hub.has_workers().then(|| Arc::clone(&self.active_hub))
    }
    pub fn probe_hub(&self) -> Arc<ProbeHub> {
        Arc::clone(&self.active_hub)
    }
    pub fn take_fast_path_summary(&mut self) -> Option<String> {
        self.fast_path_done.take()
    }
    fn session_id(&self) -> String {
        self.config.session_id("specifier_orchestrator", "main")
    }

    /// Computes a compact delta of existing Probes since the previous turn so Phase-1 stays
    /// accurately synced without re-sending the entire LivingLedger copy on every message.
    fn format_probe_inventory_delta(&mut self) -> String {
        let current = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path());
        match &self.last_probe_snapshot {
            None => {
                self.last_probe_snapshot = Some(current.clone());
                if current.is_empty() {
                    "[Existing Probes: none]".into()
                } else {
                    let lines: Vec<String> = current
                        .iter()
                        .map(|(name, desc)| format!("- {name}.rs: {desc}"))
                        .collect();
                    format!("[Existing Probes ({}):\n{}]", current.len(), lines.join("\n"))
                }
            }
            Some(prev) => {
                let mut changes = Vec::new();
                for (name, desc) in &current {
                    match prev.get(name) {
                        None => changes.push(format!("+ {name}.rs: {desc}")),
                        Some(old) if old != desc => changes.push(format!("~ {name}.rs: {desc}")),
                        _ => {}
                    }
                }
                for name in prev.keys() {
                    if !current.contains_key(name) {
                        changes.push(format!("- {name}.rs (removed)"));
                    }
                }
                self.last_probe_snapshot = Some(current);
                if changes.is_empty() {
                    String::new()
                } else {
                    format!("[Probe changes since last turn:\n{}]", changes.join("\n"))
                }
            }
        }
    }

    async fn prepare_driver<'a>(&mut self, ws: &'a Path) -> FreehandDriver<'a> {
        self.policy.readonly_paths = readonly_adapter_paths_in(Some(&self.config.adapters_dir()), ws);
        let mut drv = FreehandDriver::new(
            ws,
            self.config.max_timeout_sec,
            self.context_limit,
            self.compaction_ratio,
            self.policy.clone(),
            self.approver.clone(),
            None,
        );
        drv.resolve_dynamic_context(
            &self.config,
            self.llm.as_ref(),
            &self.config.specifier_model,
            self.custom_compaction,
            &mut self.meter,
        )
        .await;
        self.context_limit = drv.context_limit;
        self.meter.max_turns = self.config.max_specifier_turns;
        drv
    }

    async fn step_llm(
        &mut self,
        drv: &FreehandDriver<'_>,
        step: usize,
        instructions: &str,
        tools: &[ToolDefinition],
        sid: &str,
        on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
    ) -> Result<Vec<(String, String, String)>> {
        for n in self.web.drain_completed() {
            let wr_body = format!(
                "[WebResearch {} {}]:\n{}",
                n.research_id,
                if n.ok { "done" } else { "error" },
                n.report
            );
            self.transcript
                .push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
        }
        self.meter.turn = step;
        let (pruned, compacted) = drv.maybe_gc_or_compact(&mut self.transcript, &self.meter)?;
        if let Some(st) = pruned {
            on_event(SpecifierEvent::SelfPruned {
                turn: step,
                before_tokens: st.before_tokens,
                after_tokens: st.after_tokens,
            });
        }
        if let Some(count) = compacted {
            on_event(SpecifierEvent::Compacted { count });
        }
        self.meter.context_tokens = self.transcript.estimated_tokens();
        on_event(SpecifierEvent::TurnStarted {
            turn: step,
            meter: self.meter.format(),
        });
        let choice = if self.web.active_count() > 0 {
            ToolChoice::Auto
        } else {
            ToolChoice::Required
        };
        let reply = self
            .llm
            .respond(
                ResponseRequest::new(&self.config.specifier_model, self.transcript.input_items())
                    .with_instructions(instructions)
                    .with_tools(tools, choice)
                    .with_session_id(sid),
            )
            .await?;
        self.meter.add_cost(reply.cost_usd);
        self.meter.add_cached_tokens(reply.cached_tokens);
        let eff_model = reply.effective_model(&self.config.specifier_model);
        let (out_items, calls) = normalize_tool_calls(&reply, "spec", step);
        if !calls.is_empty() || reply.incomplete_reason.as_deref() != Some("max_output_tokens") {
            self.transcript
                .extend_assistant_output(out_items, "specifier_orchestrator", &eff_model)?;
        }
        Ok(calls)
    }

    pub async fn ingest_companion_turn(
        &mut self,
        turn_summary: &str,
        on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
    ) -> Result<(String, Vec<(PathBuf, ProbeSpec)>)> {
        self.ingest_companion_turn_at(turn_summary, "companion", crate::llm::now_unix_ms(), on_event)
            .await
    }

    pub async fn ingest_companion_turn_at(
        &mut self,
        turn_summary: &str,
        from: &str,
        sent_ms: u64,
        on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
    ) -> Result<(String, Vec<(PathBuf, ProbeSpec)>)> {
        let ws = self.config.workspace_dir.clone();
        let drv = self.prepare_driver(&ws).await;
        let mut base_tools = specifier_companion_tools();
        if !self.config.web_research_enabled {
            base_tools.retain(|t| !is_web_research_tool(&t.name));
        }
        let (instructions, tools) = self
            .ext
            .augment(self.transcript.instructions().to_string(), base_tools)
            .await;
        let sid = self.session_id();
        let inv_delta = self.format_probe_inventory_delta();
        let max_steps = if self.meter.max_turns == 0 {
            usize::MAX
        } else {
            self.meter.max_turns
        };
        self.fast_path_done = None;
        self.meter.context_tokens = self.transcript.estimated_tokens();
        let ext_hints = self.ext.task_hints(turn_summary);
        let turn_msg = if inv_delta.is_empty() {
            format!("{turn_summary}{ext_hints}\n{}", self.meter.format())
        } else {
            format!("{turn_summary}\n{inv_delta}{ext_hints}\n{}", self.meter.format())
        };
        self.transcript.push_user_stamped(&turn_msg, from, sent_ms)?;
        let (mut final_summary, mut cached_probes, mut fast_sess): (
            String,
            Option<LoadedProbes>,
            Option<FastPathSession>,
        ) = (String::new(), None, None);
        const MAX_PROBE_AUTHOR_RETRIES: usize = 2;
        let mut author_failures = 0usize;
        'outer: for step in 1..=max_steps {
            let calls = self
                .step_llm(&drv, step, &instructions, &tools, &sid, on_event)
                .await?;
            if calls.is_empty() {
                if self.web.active_count() > 0
                    && let Some(n) = sleep_until_next_result(&mut self.web).await
                {
                    let wr_body = format!(
                        "[WebResearch {} {}]:\n{}",
                        n.research_id,
                        if n.ok { "done" } else { "error" },
                        n.report
                    );
                    self.transcript
                        .push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
                } else {
                    self.transcript.push(ResponseItem::user(format!(
                        "Call `web_research_spawn`, `mark_prunable`, `commit_probe_plan`, or `dispatch_direct_executor`.\n{}",
                        self.meter.format()
                    )))?;
                }
                continue;
            }
            let only_async_calls = calls
                .iter()
                .all(|(_, name, _)| is_web_research_tool(name) || name == "mark_prunable" || name == "search_extensions");
            for (call_id, name, args) in &calls {
                if let Some(out) = handle_web_research_call(&mut self.web, name, args) {
                    self.transcript.push(ResponseItem::function_call_output(
                        call_id,
                        format!("{out}\n{}", self.meter.format()),
                    ))?;
                    continue;
                }
                if let Some(out) = self.ext.try_handle_call(name, args).await {
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript
                        .push_tagged_tool_output(call_id, &out, Some(&self.meter))?;
                    continue;
                }
                match decode_action(name, args) {
                    Ok(SpecifierOrchestratorAction::MarkPrunable { call_ids, note }) => {
                        let n = self.transcript.mark_prunable(call_id, &call_ids, note);
                        self.transcript.push(ResponseItem::function_call_output(
                            call_id,
                            format!(
                                "ok ({n} marked, {} pending)\n{}",
                                self.transcript.pending_marked_count(),
                                self.meter.format()
                            ),
                        ))?;
                    }
                    Ok(SpecifierOrchestratorAction::DispatchDirectExecutor {
                        instructions: instr,
                        summary,
                    }) => {
                        on_event(SpecifierEvent::FastPathStarted {
                            summary: summary.clone(),
                        });
                        match FastPathSession::start_with_evaluator(
                            self.config.clone(),
                            Arc::clone(&self.llm),
                            self.evaluator.clone(),
                            self.approver.clone(),
                            &instr,
                        )
                        .await
                        {
                            Ok((_s, FastPathOutcome::CleanPass { summary: es, probes })) => {
                                let msg = format!(
                                    "FAST PATH COMPLETE (0 regressions): {summary} ({es})"
                                );
                                self.fast_path_done = Some(msg.clone());
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!("{msg}\n{}", self.meter.format()),
                                ))?;
                                cached_probes = Some(probes);
                                final_summary = msg;
                                break 'outer;
                            }
                            Ok((
                                s,
                                FastPathOutcome::Regressions {
                                    blackbox_report,
                                    failing_probes,
                                    ..
                                },
                            )) => {
                                on_event(SpecifierEvent::FastPathReviewing {
                                    failing_count: failing_probes.len().max(1),
                                });
                                fast_sess = Some(s);
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!("{blackbox_report}\n{}", self.meter.format()),
                                ))?;
                            }
                            Err(e) => {
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!(
                                        "FAST PATH UNAVAILABLE: {e}\nUse `commit_probe_plan` instead.\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                            }
                        }
                    }
                    Ok(SpecifierOrchestratorAction::ReviewDirectExecutorFailures {
                        accept_update_probes,
                        reject_feedback,
                        abort_to_full_spec,
                    }) => {
                        if abort_to_full_spec {
                            fast_sess = None;
                            self.transcript.push(ResponseItem::function_call_output(
                                call_id,
                                format!(
                                    "Fast-path branch discarded. Call `commit_probe_plan`.\n{}",
                                    self.meter.format()
                                ),
                            ))?;
                            continue;
                        }
                        let Some(fs) = fast_sess.as_mut() else {
                            self.transcript.push(ResponseItem::function_call_output(
                                call_id,
                                format!(
                                    "No active fast-path session; call `dispatch_direct_executor` or `commit_probe_plan`.\n{}",
                                    self.meter.format()
                                ),
                            ))?;
                            continue;
                        };
                        let mut accept_update_probes = accept_update_probes;
                        for p in &mut accept_update_probes {
                            if p.source_request.is_none() && !turn_summary.trim().is_empty() {
                                p.source_request = Some(turn_summary.to_string());
                            }
                        }
                        match fs
                            .apply_review(accept_update_probes, Some(reject_feedback.as_str()))
                            .await
                        {
                            Ok(FastPathOutcome::CleanPass { summary: es, probes }) => {
                                drop(fast_sess.take());
                                let msg = format!(
                                    "FAST PATH COMPLETE after review (0 regressions): {es}"
                                );
                                self.fast_path_done = Some(msg.clone());
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!("{msg}\n{}", self.meter.format()),
                                ))?;
                                cached_probes = Some(probes);
                                final_summary = msg;
                                break 'outer;
                            }
                            Ok(FastPathOutcome::Regressions { blackbox_report, .. }) => {
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!("{blackbox_report}\n{}", self.meter.format()),
                                ))?;
                            }
                            Err(e) => {
                                fast_sess = None;
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!(
                                        "FAST PATH REVIEW ERROR (branch discarded): {e}\nFall back to `commit_probe_plan`.\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                            }
                        }
                    }
                    Ok(SpecifierOrchestratorAction::CommitProbePlan {
                        mut upsert_probes,
                        remove_probes,
                        summary,
                    }) => {
                        fast_sess = None;
                        for p in &mut upsert_probes {
                            if p.source_request.is_none() && !turn_summary.trim().is_empty() {
                                p.source_request = Some(turn_summary.to_string());
                            }
                        }
                        if upsert_probes.is_empty() {
                            let _ = self.active_hub.apply_plan(
                                self.config.clone(),
                                Arc::clone(&self.llm),
                                Vec::new(),
                                &remove_probes,
                            );
                            let (fb, ok, existing) =
                                validate_probes(&self.config, step == max_steps, on_event).await?;
                            self.transcript.push(ResponseItem::function_call_output(
                                call_id,
                                format!("{fb}\n{}", self.meter.format()),
                            ))?;
                            if ok {
                                cached_probes = existing;
                                final_summary = summary;
                                break 'outer;
                            }
                            continue;
                        }
                        let planned_names: Vec<String> =
                            upsert_probes.iter().map(|p| p.probe_name.clone()).collect();
                        on_event(SpecifierEvent::HardeningStarted {
                            probes: planned_names,
                        });
                        let waiters = self.active_hub.apply_plan(
                            self.config.clone(),
                            Arc::clone(&self.llm),
                            upsert_probes,
                            &remove_probes,
                        );
                        match ProbeHub::wait_ready(waiters).await {
                            Ok(authored) => {
                                let pdir = self.config.probes_dir();
                                LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
                                    Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                                })?;
                                let (pdir2, wdir2, cdir2) = (
                                    self.config.probes_dir(),
                                    self.config.workspace_dir.clone(),
                                    self.config.cache_dir.join("probe_bins"),
                                );
                                let all = tokio::task::spawn_blocking(move || {
                                    discover_probes_in_dir(&pdir2, &wdir2, &cdir2)
                                })
                                .await
                                .ok()
                                .and_then(|r| r.ok())
                                .unwrap_or(authored);
                                self.last_probe_snapshot = Some(snapshot_probes_compact(
                                    &self.config.probes_dir(),
                                    &self.config.ledger_path(),
                                ));
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!(
                                        "OK: {} per-Probe Specifier(s) compiled/updated; Phase-2 Exploiter<->Specifier active.\n{}",
                                        all.len(),
                                        self.meter.format()
                                    ),
                                ))?;
                                cached_probes = Some(all);
                                final_summary = summary;
                                break 'outer;
                            }
                            Err(e) => {
                                author_failures += 1;
                                on_event(SpecifierEvent::ValidationFailed {
                                    errors: vec![e.to_string()],
                                });
                                if author_failures >= MAX_PROBE_AUTHOR_RETRIES {
                                    let msg = format!(
                                        "PROBE AUTHORING FAILED after {author_failures} attempts: {e}"
                                    );
                                    self.transcript.push(ResponseItem::function_call_output(
                                        call_id,
                                        format!("{msg}\n{}", self.meter.format()),
                                    ))?;
                                    return Err(anyhow!(msg));
                                }
                                self.transcript.push(ResponseItem::function_call_output(
                                    call_id,
                                    format!(
                                        "PROBE AUTHORING FAILED (attempt {author_failures}/{MAX_PROBE_AUTHOR_RETRIES}): {e}\nFix the plan/requirements and call `commit_probe_plan` again.\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                            }
                        }
                    }
                    Err(e) => {
                        self.transcript.push(ResponseItem::function_call_output(
                            call_id,
                            format!("Invalid tool args ({e}).\n{}", self.meter.format()),
                        ))?;
                    }
                }
            }
            if only_async_calls
                && self.web.active_count() > 0
                && let Some(n) = sleep_until_next_result(&mut self.web).await
            {
                let wr_body = format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                );
                self.transcript
                    .push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
            }
        }
        let probes = match cached_probes {
            Some(p) => p,
            None => {
                let pdir = self.config.probes_dir();
                LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
                    Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                })?;
                let (pdir2, wdir2, cdir2) = (
                    self.config.probes_dir(),
                    self.config.workspace_dir.clone(),
                    self.config.cache_dir.join("probe_bins"),
                );
                tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir2, &wdir2, &cdir2))
                    .await
                    .context("discover probes panicked")??
            }
        };
        self.last_probe_snapshot = Some(snapshot_probes_compact(
            &self.config.probes_dir(),
            &self.config.ledger_path(),
        ));
        on_event(SpecifierEvent::Finished {
            summary: final_summary.clone(),
            probes_found: probes.len(),
        });
        Ok((final_summary, probes))
    }

    /// Routes an Executor Appeal directly to the target Probe's Phase-2 Specifier-Exploiter loop
    /// (or to that Probe's standalone Phase-2 Specifier if its Exploiter loop already stopped).
    pub async fn adjudicate_appeal(&self, appeal: &Appeal) -> Result<AppealResolution> {
        self.active_hub
            .adjudicate_appeal(&self.config, &self.llm, appeal)
            .await
    }
}

fn snapshot_probes_compact(probes_dir: &Path, ledger_path: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let ledger = LivingLedger::load(ledger_path).unwrap_or_default();
    let Ok(rd) = std::fs::read_dir(probes_dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let meta = ledger
            .requirements
            .iter()
            .find(|r| r.probe_name.as_deref() == Some(stem))
            .map(|r| {
                format!(
                    "@id={} | stake={} | [{}] {}",
                    r.id,
                    r.stake,
                    r.status.badge(),
                    r.summary.chars().take(120).collect::<String>()
                )
            })
            .unwrap_or_else(|| "unreconciled".into());
        out.insert(stem.to_string(), meta);
    }
    out
}

type LoadedProbes = Vec<(PathBuf, ProbeSpec)>;

async fn validate_probes(
    config: &MochiConfig,
    force: bool,
    on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
) -> Result<(String, bool, Option<LoadedProbes>)> {
    let (_, mut errs) = LivingLedger::reconcile_from_probes_dir(
        &config.probes_dir(),
        &LivingLedger::load(config.ledger_path()).unwrap_or_default(),
    )?;
    let (pdir, wdir, cdir) = (
        config.probes_dir(),
        config.workspace_dir.clone(),
        config.cache_dir.join("probe_bins"),
    );
    let discovered =
        match tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir))
            .await
            .context("discover probes panicked")?
        {
            Ok(p) => {
                if p.is_empty() {
                    errs.push(format!(
                        "no .rs Probes found in {} — plan non-empty Probes via `commit_probe_plan`",
                        config.probes_dir().display()
                    ));
                }
                Some(p)
            }
            Err(e) => {
                errs.push(format!("probe compile/describe error: {e:#}"));
                None
            }
        };
    let save_locked = || {
        let pd = config.probes_dir();
        LivingLedger::update_locked(&config.ledger_path(), |prev| {
            Ok(LivingLedger::reconcile_from_probes_dir(&pd, &prev)?.0)
        })
    };
    if errs.is_empty() {
        save_locked()?;
        Ok((
            "OK: Probes compiled and LivingLedger validated.".into(),
            true,
            discovered,
        ))
    } else if force {
        on_event(SpecifierEvent::ValidationFailed { errors: errs });
        save_locked()?;
        Ok(("Max steps reached.".into(), true, discovered))
    } else {
        on_event(SpecifierEvent::ValidationFailed {
            errors: errs.clone(),
        });
        Ok((
            format!(
                "LEDGER VALIDATION FAILED — fix Probe metadata/build errors:\n- {}",
                errs.join("\n- ")
            ),
            false,
            None,
        ))
    }
}

fn decode_action(name: &str, args: &str) -> Result<SpecifierOrchestratorAction> {
    let mut val = extract_json_value(args).context("decode SpecifierOrchestrator tool args")?;
    if let Some(obj) = val.as_object_mut() {
        obj.entry("action")
            .or_insert_with(|| serde_json::Value::String(name.to_string()));
    }
    Ok(serde_json::from_value(val)?)
}

pub struct Specifier {
    session: Arc<Mutex<SpecifierSession>>,
}

impl Specifier {
    pub fn from_session(session: Arc<Mutex<SpecifierSession>>) -> Self {
        Self { session }
    }
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> {
        Ok(Self {
            session: Arc::new(Mutex::new(SpecifierSession::new(config, llm)?)),
        })
    }
}

#[async_trait]
impl SpecifierAdjudicator for Specifier {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        let (cfg, llm, hub) = {
            let s = self.session.lock().await;
            (s.config.clone(), Arc::clone(&s.llm), Arc::clone(&s.active_hub))
        };
        hub.adjudicate_appeal(&cfg, &llm, appeal).await
    }
}
