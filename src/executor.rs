//! Resumable per-Probe `ExecutorLoop` with live steering inbox, `update_steps`, and zero-drop `done`.
use crate::{
    agent_bridge::{AgentBridge, BridgeRole, ProbeRunHandler},
    agent_runtime::{
        CommonToolOutcome, FreehandDriver, PlanGate, RejectedCallBreaker, StepChecklist, StepItem,
        close_skipped_calls, collect_bash_batch, dispatch_common_tool, flush_breaker_redirect,
        push_async_wake_event, push_web_notification, record_bash_batch_results, run_llm_turn, sleep_until_async_event,
    },
    cache::SpecCache, clone::JudgeEscalation, config::{MochiConfig, UserSettings, load_persona},
    envelope::Sender, ext_router::AgentRole, ext_runtime::AgentExtensions,
    llm::{LlmClient, ResourceMeter, ResponseItem, ToolChoice, now_unix_ms},
    probe::{CheckKind, ProbeReport, ProbeSpec, SubjectiveEvaluator}, probe_runner::ProbeRunner,
    prompts::{executor_system_prompt, extract_json_value}, sandbox::{PermissionApprover, SandboxPolicy},
    scheduler::ScheduleManager, session::SessionStore, shell::{MAX_BATCH_CONCURRENCY, snapshot_probe_hashes},
    system_log::{self, SystemEventKind}, tools::executor_tools, transcript::Transcript,
    web_research::{WebResearchManager, WebToolkit},
};
use anyhow::{Result, anyhow};
use parking_lot::Mutex as SyncMutex;
use std::{collections::HashMap, path::{Path, PathBuf}, sync::Arc};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

#[derive(Debug, Clone)]
pub struct SteeringMsg { pub seq: u64, pub body: String, pub updated_probe: Option<ProbeSpec> }

#[derive(Debug, Clone)]
pub enum ExecutorEvent {
    TurnStarted { turn: usize, meter: String }, StepsUpdated { steps: Vec<StepItem> },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    ProbeFinished { probe_name: String, passed: bool, cache_hits: usize }, SteeringDelivered { seq: u64 },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize, edit_number: usize }, Compacted { count: usize },
}

#[derive(Debug, Clone)]
pub enum ExecutorOutcome {
    Passed { summary: String, turns: usize, compactions: usize, self_prunes: usize, tokens_self_pruned: usize },
    Blocked { message: String, turns: usize, compactions: usize, self_prunes: usize, tokens_self_pruned: usize },
    EscalatedToUser { escalation: JudgeEscalation, turns: usize }, MaxTurnsReached { turns: usize },
}

enum DoneCheck { Passed, Failed(String), Escalated(JudgeEscalation) }
struct ExecutorProbeState {
    probes: Vec<ProbeSpec>, last_probes_passed: bool, last_probe_ws_fp: Option<u64>,
    pending_events: Vec<ExecutorEvent>, pending_escalation: Option<JudgeEscalation>,
}
/// RAII cleanup ensuring `steering_tx_slot` is always cleared if `ExecutorLoop::run` exits via error or abort.
struct SteeringSlotGuard(Option<Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>>>);
impl Drop for SteeringSlotGuard { fn drop(&mut self) { if let Some(slot) = &self.0 { *slot.lock() = None; } } }

pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, probe_name: String,
    readonly_probe_paths: Vec<PathBuf>, hidden_repo_root: Option<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, approver: Option<Arc<dyn PermissionApprover>>,
    web: Option<WebResearchManager>, checklist: StepChecklist,
    steering_rx: Option<mpsc::UnboundedReceiver<SteeringMsg>>,
    steering_tx_slot: Option<Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>>>,
    context_limit: usize,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>, evaluator: Option<Arc<dyn SubjectiveEvaluator>>) -> Self {
        let probe_name = probes.first().map_or_else(|| "default".into(), |p| p.name.clone());
        Self {
            config, llm, probes, probe_name, readonly_probe_paths: Vec::new(), hidden_repo_root: None, evaluator,
            approver: None, web: None, checklist: StepChecklist::new(), steering_rx: None, steering_tx_slot: None,
            context_limit: config.effective_context_budget(None),
        }
    }
    pub fn with_probe_name(mut self, name: impl Into<String>) -> Self { self.probe_name = name.into(); self }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_probe_paths = paths; self }
    pub fn with_hidden_repo_root(mut self, root: PathBuf) -> Self { self.hidden_repo_root = Some(root); self }
    pub fn with_checklist(mut self, checklist: StepChecklist) -> Self { self.checklist = checklist; self }
    pub fn with_steering(mut self, rx: mpsc::UnboundedReceiver<SteeringMsg>, tx_slot: Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>>) -> Self {
        self.steering_rx = Some(rx); self.steering_tx_slot = Some(tx_slot); self
    }
    pub fn with_web_research(mut self, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(UserSettings::data_dir(), self.config.web_search_port, self.config.web_search_url.clone());
        let stem = self.config.transcript_path().file_stem().and_then(|s| s.to_str()).unwrap_or("default").to_string();
        self.web = Some(
            WebResearchManager::new(llm, self.config.research_model.clone(), tk, Some(self.config.research_dir()))
                .with_config(self.config.clone()).with_session_prefix(self.config.session_id("web_research", &format!("exec-{stem}")))
                .with_max_steps(self.config.max_specifier_turns),
        );
        self
    }

    pub async fn run(&mut self, initial_prompt: &str, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<ExecutorOutcome> {
        let _slot_guard = SteeringSlotGuard(self.steering_tx_slot.clone());
        self.config.validate()?;
        let (persona, contracts, exec_tpath) = (load_persona(&self.config.persona_path), ProbeSpec::public_contracts_json(&self.probes)?, self.config.transcript_path());
        if self.config.conversation_id.is_some() {
            for d in [self.config.project_scratchpad_dir(), self.config.conv_scratchpad_dir(), self.config.conv_assets_dir()] { let _ = std::fs::create_dir_all(d); }
            if self.config.executor_transcript_override.is_none() && let (Some(pid), Some(cid)) = (&self.config.project_id, &self.config.conversation_id)
                && let Some(store) = SessionStore::from_project_data_dir(&self.config.project_data_dir)
            { let _ = store.register_subconversation(pid, cid, "executor:default", "executor", "subconversations/executors/default.jsonl"); }
        }
        let full_log_str = Transcript::full_log_path_for(&exec_tpath).to_string_lossy().into_owned();
        let sys = executor_system_prompt(
            &persona, &self.probe_name, &contracts, &self.config.conv_scratchpad_dir().display().to_string(),
            &self.config.project_scratchpad_dir().display().to_string(), &self.config.conv_assets_dir().display().to_string(),
            &self.config.extensions_dir().display().to_string(), &self.config.ephemeral_extensions_dir().display().to_string(),
            self.config.web_research_enabled, Some(&full_log_str),
        );
        let (mut transcript, spec_cache) = (Transcript::load_or_new(sys, Some(exec_tpath))?, SpecCache::open(&self.config.cache_dir)?);
        let mut runner = ProbeRunner::new(spec_cache.clone(), &self.config.workspace_dir)
            .with_probes_dir(self.config.probes_dir()).with_tool_outputs_dir(self.config.tool_outputs_dir()).with_sandbox_enabled(self.config.sandbox_enabled);
        if let Some(ref root) = self.hidden_repo_root { runner = runner.with_hidden_repo_root(root); }

        let state = Arc::new(AsyncMutex::new(ExecutorProbeState {
            probes: self.probes.clone(), last_probes_passed: false, last_probe_ws_fp: None, pending_events: Vec::new(), pending_escalation: None,
        }));
        let ext = AgentExtensions::load_for_config_with_approver(self.config, AgentRole::Executor, self.approver.clone());
        let bridge_handler = make_probe_run_handler(
            Arc::clone(&state), spec_cache, self.config.workspace_dir.clone(), self.config.tool_outputs_dir(),
            self.hidden_repo_root.clone(), self.config.sandbox_enabled, self.evaluator.clone(), self.config.ledger_path(), self.config.probes_dir(),
        );
        let _bridge = AgentBridge::start(self.config, BridgeRole::Executor, Some(ext.clone()), Some(bridge_handler)).await.ok();
        let ro_paths: Vec<PathBuf> = transcript.full_log_path().into_iter().map(Path::to_path_buf).collect();
        let mut policy = SandboxPolicy::from_config(self.config).with_extensions_from_config(self.config, true)
            .with_extra_readonly_paths(ro_paths).with_probes_public_only(self.config.probes_dir()).with_protected_probe_dir(self.config.probes_dir());
        if let Some(ref root) = self.hidden_repo_root { policy = policy.with_protected_repo_root(root.clone()); }
        if let Some(b) = &_bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }

        let mut meter = ResourceMeter::new(self.config.max_executor_turns, self.context_limit).with_compaction_ratio(0.75);
        let init_hashes = snapshot_probe_hashes_async(&self.readonly_probe_paths).await?;
        let mut drv = FreehandDriver::new(&self.config.workspace_dir, self.config.max_timeout_sec, self.context_limit, 0.75, policy, self.approver.clone(), Some(init_hashes));
        drv.resolve_dynamic_context(self.config, self.llm, &self.config.executor_model, false, &mut meter).await;
        self.context_limit = drv.context_limit;

        let exec_stem = crate::session::sanitize_slug(&self.probe_name);
        let (sid, tools) = (self.config.session_id("executor", if exec_stem.is_empty() { "default" } else { &exec_stem }), executor_tools(self.config.web_research_enabled));
        let instructions = ext.augment_for_bash(transcript.instructions().to_string()).await;
        transcript.sync_meter(&mut meter);

        let wt_note = self.hidden_repo_root.as_ref().map(|orig| format!("\nIsolated worktree: `{}` (copied from `{}`). Edit only inside `{}` (or relative paths).", self.config.workspace_dir.display(), orig.display(), self.config.workspace_dir.display())).unwrap_or_default();
        let ext_hints = ext.task_hints(&format!("{initial_prompt} {contracts}"));
        let hint_tail = if ext_hints.trim().is_empty() { String::new() } else { format!("\n{ext_hints}") };
        let kickoff = if initial_prompt.trim().is_empty() {
            format!("Workspace: {}{wt_note}\nImplement the deliverable so `mochi probe run` passes.{hint_tail}", self.config.workspace_dir.display())
        } else { format!("{initial_prompt}\nWorkspace: {}{wt_note}{hint_tail}", self.config.workspace_dir.display()) };
        transcript.push_sender_message(Sender::Specifier, None, &kickoff, Some(&meter.format()), now_unix_ms())?;

        let mut sched = ScheduleManager::new(self.config.resolved_data_dir(), "executor", self.config.conversation_id.clone(), Some(self.config.workspace_dir.display().to_string()));
        let max_turns = crate::config::effective_step_limit(self.config.max_executor_turns);
        let mut plan_gate = PlanGate::from_transcript("executor", &self.config.conv_scratchpad_dir(), &exec_stem, &transcript);
        let (mut breaker, mut parse_errs, spill_dir) = (RejectedCallBreaker::default(), 0usize, self.config.tool_outputs_dir());

        for turn in 1..=max_turns {
            if let Some(w) = &mut self.web {
                for n in w.drain_completed() { let _ = sched.notify_event("web_research"); push_web_notification(&mut transcript, &n, Some(&spill_dir))?; }
            }
            for s in sched.drain_fired() { transcript.push_system_notice(&s.format_message(), None)?; }
            if drain_steering(&mut self.steering_rx, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, on_event).await? > 0 { let _ = sched.notify_event("specifier"); }

            let turn_res = run_llm_turn(&drv, &mut transcript, &mut meter, self.llm, &self.config.executor_model, &instructions, &tools, ToolChoice::Auto, &sid, "executor", turn, None).await?;
            if let Some(st) = turn_res.pruned { on_event(ExecutorEvent::SelfPruned { turn, before_tokens: st.before_tokens, after_tokens: st.after_tokens, edit_number: st.edit_number }); }
            if let Some(count) = turn_res.compacted { on_event(ExecutorEvent::Compacted { count }); }
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: "executor".into(), session_id: sid.clone(), turn, context_tokens: meter.context_tokens, context_limit: meter.context_limit,
            });
            on_event(ExecutorEvent::TurnStarted { turn, meter: meter.format() });

            let (reply, mut calls) = (turn_res.resp, turn_res.calls);
            if calls.is_empty() {
                if drain_steering(&mut self.steering_rx, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, on_event).await? > 0 { continue; }
                if self.web.as_ref().is_some_and(|w| w.active_count() > 0) || sched.active_count() > 0 {
                    wait_for_async_or_steering(&mut self.steering_rx, self.web.as_mut(), &mut sched, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, &spill_dir, on_event).await?;
                    continue;
                }
                let txt = reply.output_text().trim().to_string();
                if reply.incomplete_reason.is_some() || txt.is_empty() {
                    parse_errs += 1;
                    if parse_errs > 5 { return Err(anyhow!("Executor exceeded empty/truncated response retry limit")); }
                    transcript.sync_meter(&mut meter);
                    transcript.push_system_notice("Previous response was empty or truncated. Emit tool calls or explain your blocker concisely.", Some(&meter.format()))?;
                    continue;
                }
                let late = try_close_steering_or_drain(&self.steering_tx_slot, &mut self.steering_rx);
                if !late.is_empty() { apply_steering_msgs(late, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, on_event).await?; continue; }
                return Ok(ExecutorOutcome::Blocked { message: txt, turns: turn, compactions: transcript.compactions, self_prunes: transcript.self_prune_count, tokens_self_pruned: transcript.tokens_self_pruned });
            }

            parse_errs = 0;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" | "update_steps" => 1u8, "done" => 3u8, _ => 2u8 });
            let is_schedule_only_turn = !calls.is_empty() && calls.iter().any(|(_, n, _)| n == "schedule") && calls.iter().all(|(_, n, _)| matches!(n.as_str(), "schedule" | "mark_prunable" | "update_steps"));
            let (mut pending_redirect, mut idx) = (None::<String>, 0usize);
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let col = match collect_bash_batch(&calls, &mut idx, Some(&plan_gate), &mut breaker, &mut pending_redirect, &mut transcript, &mut meter) {
                        Ok(c) => c, Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), &mut transcript); return Err(e); }
                    };
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                    if !col.batch.is_empty() {
                        let res = drv.exec_bash_batch("executor", self.config, &col.batch).await;
                        let aborted = record_bash_batch_results(col.batch, col.raw_args, res, &mut breaker, &mut pending_redirect, &mut transcript, &mut meter, |cmd, r, out| {
                            on_event(ExecutorEvent::BashExecuted { command: cmd.to_string(), exit_code: r.exit_code, timed_out: r.timed_out }); out
                        })?;
                        drain_state_events(&state, on_event).await;
                        if let Some(esc) = state.lock().await.pending_escalation.take() {
                            close_skipped_calls(&calls[idx..], "paused for user subjective Judge verdict", &mut transcript)?;
                            return Ok(ExecutorOutcome::EscalatedToUser { escalation: esc, turns: turn });
                        }
                        if let Some(msg) = aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                    }
                    continue;
                }
                let (cid, name, raw_args) = &calls[idx]; idx += 1;
                match dispatch_common_tool(cid, name, raw_args, Some(&mut plan_gate), Some(&self.checklist), &mut breaker, &mut pending_redirect, self.web.as_mut(), Some(&mut sched), &mut transcript, &mut meter)? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                    CommonToolOutcome::Handled { .. } => { if name == "update_steps" { on_event(ExecutorEvent::StepsUpdated { steps: self.checklist.snapshot() }); } continue; }
                    CommonToolOutcome::NotHandled => {}
                }
                if name == "done" {
                    let summary = extract_json_value(raw_args).ok().and_then(|v| v.get("summary").and_then(|s| s.as_str()).map(|s| s.trim().to_string())).unwrap_or_default();
                    drv.verify_probe_integrity().await?;
                    match verify_done_probes(&state, &runner, &self.config.workspace_dir, self.evaluator.clone(), &self.config.ledger_path(), &self.config.probes_dir(), on_event).await? {
                        DoneCheck::Escalated(esc) => {
                            transcript.push_tagged_tool_output(cid, "Paused for user subjective Judge verdict.", Some(&meter))?;
                            close_skipped_calls(&calls[idx..], "paused for user subjective Judge verdict", &mut transcript)?;
                            return Ok(ExecutorOutcome::EscalatedToUser { escalation: esc, turns: turn });
                        }
                        DoneCheck::Failed(diag) => {
                            let aborted = breaker.track_rejection("done", raw_args, &mut pending_redirect);
                            transcript.sync_meter(&mut meter); transcript.push_tagged_tool_output(cid, &format!("DONE REJECTED:\n{diag}"), Some(&meter))?;
                            if let Some(msg) = aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}")); }
                        }
                        DoneCheck::Passed => {
                            let late = try_close_steering_or_drain(&self.steering_tx_slot, &mut self.steering_rx);
                            if !late.is_empty() {
                                transcript.sync_meter(&mut meter);
                                transcript.push_tagged_tool_output(cid, "Probes passed, but a new message from Specifier arrived during `done`. Review it before finishing.", Some(&meter))?;
                                apply_steering_msgs(late, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, on_event).await?;
                                close_skipped_calls(&calls[idx..], "steering message arrived during done", &mut transcript)?; break;
                            }
                            breaker.record_progress(); transcript.push(ResponseItem::function_call_output(cid.clone(), "ok"))?;
                            close_skipped_calls(&calls[idx..], "completed via done", &mut transcript)?;
                            return Ok(ExecutorOutcome::Passed {
                                summary: if summary.is_empty() { "All probes passed.".into() } else { summary },
                                turns: turn, compactions: transcript.compactions, self_prunes: transcript.self_prune_count, tokens_self_pruned: transcript.tokens_self_pruned,
                            });
                        }
                    }
                } else {
                    transcript.sync_meter(&mut meter); transcript.push_tagged_tool_output(cid, &format!("Unknown tool `{name}`."), Some(&meter))?;
                    if let Some(msg) = breaker.track_rejection(name, raw_args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; return Err(anyhow!("Executor {msg}"));
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, &mut transcript, &mut meter)?;
            if is_schedule_only_turn && sched.active_count() > 0 {
                wait_for_async_or_steering(&mut self.steering_rx, self.web.as_mut(), &mut sched, &state, &mut drv, &self.readonly_probe_paths, &mut transcript, &spill_dir, on_event).await?;
            }
        }
        Ok(ExecutorOutcome::MaxTurnsReached { turns: max_turns })
    }
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_async_or_steering(
    steering_rx: &mut Option<mpsc::UnboundedReceiver<SteeringMsg>>, web: Option<&mut WebResearchManager>, sched: &mut ScheduleManager,
    state: &Arc<AsyncMutex<ExecutorProbeState>>, drv: &mut FreehandDriver<'_>, ro_paths: &[PathBuf],
    transcript: &mut Transcript, spill_dir: &Path, on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
) -> Result<()> {
    if let Some(rx) = steering_rx {
        tokio::select! {
            ev = sleep_until_async_event(web, sched) => if let Some(ev) = ev { push_async_wake_event(ev, sched, transcript, Some(spill_dir))?; },
            msg = rx.recv() => if let Some(m) = msg { apply_steering_msgs(vec![m], state, drv, ro_paths, transcript, on_event).await?; },
        }
    } else if let Some(ev) = sleep_until_async_event(web, sched).await { push_async_wake_event(ev, sched, transcript, Some(spill_dir))?; }
    Ok(())
}

fn drain_rx(rx_opt: &mut Option<mpsc::UnboundedReceiver<SteeringMsg>>) -> Vec<SteeringMsg> {
    let mut out = Vec::new();
    if let Some(r) = rx_opt { while let Ok(m) = r.try_recv() { out.push(m); } }
    out
}

/// Atomically drains pending steering messages under `tx_slot` lock; ONLY clears `tx_slot` if empty.
fn try_close_steering_or_drain(tx_slot: &Option<Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>>>, rx_opt: &mut Option<mpsc::UnboundedReceiver<SteeringMsg>>) -> Vec<SteeringMsg> {
    if let Some(slot) = tx_slot {
        let mut guard = slot.lock(); let msgs = drain_rx(rx_opt);
        if msgs.is_empty() { *guard = None; }
        msgs
    } else { drain_rx(rx_opt) }
}

async fn drain_steering(rx_opt: &mut Option<mpsc::UnboundedReceiver<SteeringMsg>>, state: &Arc<AsyncMutex<ExecutorProbeState>>, drv: &mut FreehandDriver<'_>, ro_paths: &[PathBuf], transcript: &mut Transcript, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<usize> {
    let msgs = drain_rx(rx_opt); let count = msgs.len();
    if count > 0 { apply_steering_msgs(msgs, state, drv, ro_paths, transcript, on_event).await?; }
    Ok(count)
}

async fn apply_steering_msgs(msgs: Vec<SteeringMsg>, state: &Arc<AsyncMutex<ExecutorProbeState>>, drv: &mut FreehandDriver<'_>, ro_paths: &[PathBuf], transcript: &mut Transcript, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<()> {
    let mut probe_updated = false;
    for msg in msgs {
        if let Some(new_spec) = msg.updated_probe {
            let mut st = state.lock().await;
            if let Some(slot) = st.probes.iter_mut().find(|p| p.name == new_spec.name) { *slot = new_spec; } else { st.probes.push(new_spec); }
            st.last_probes_passed = false; st.last_probe_ws_fp = None; probe_updated = true;
        }
        transcript.push_sender_message(Sender::Specifier, None, &msg.body, None, now_unix_ms())?;
        on_event(ExecutorEvent::SteeringDelivered { seq: msg.seq });
    }
    if probe_updated { drv.baseline_hashes = Some(snapshot_probe_hashes_async(ro_paths).await?); }
    Ok(())
}

async fn snapshot_probe_hashes_async(paths: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
    let p = paths.to_vec(); tokio::task::spawn_blocking(move || snapshot_probe_hashes(&p)).await?
}

async fn verify_done_probes(state: &Arc<AsyncMutex<ExecutorProbeState>>, runner: &ProbeRunner, workspace_dir: &Path, evaluator: Option<Arc<dyn SubjectiveEvaluator>>, ledger_path: &Path, probes_dir: &Path, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<DoneCheck> {
    let (empty, needs_run) = {
        let st = state.lock().await;
        if st.probes.is_empty() { (true, false) }
        else if !st.last_probes_passed { (false, true) }
        else {
            let ws_c = workspace_dir.to_path_buf();
            let cur_fp = tokio::task::spawn_blocking(move || workspace_fingerprint(&ws_c)).await.ok().flatten();
            (false, cur_fp.is_none() || st.last_probe_ws_fp != cur_fp)
        }
    };
    if empty || !needs_run { return Ok(DoneCheck::Passed); }
    let (summary, ok, esc) = run_probes_into_state(state, runner, evaluator, ledger_path, probes_dir, None, false).await?;
    drain_state_events(state, on_event).await;
    let ws_c = workspace_dir.to_path_buf();
    state.lock().await.last_probe_ws_fp = tokio::task::spawn_blocking(move || workspace_fingerprint(&ws_c)).await.ok().flatten();
    if let Some(e) = esc { Ok(DoneCheck::Escalated(e)) } else if ok { Ok(DoneCheck::Passed) } else { Ok(DoneCheck::Failed(summary)) }
}

fn workspace_fingerprint(root: &Path) -> Option<u64> {
    use std::{collections::hash_map::DefaultHasher, hash::{Hash, Hasher}};
    const MAX_ENTRIES: usize = 8_192;
    let (mut stack, mut entries) = (vec![root.to_path_buf()], Vec::<(PathBuf, u64, u128)>::new());
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            if matches!(ent.file_name().to_string_lossy().as_ref(), ".git" | ".mochi" | "target" | "node_modules" | "__pycache__" | ".venv") { continue; }
            let path = ent.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
            if meta.file_type().is_dir() && !meta.file_type().is_symlink() { stack.push(path); continue; }
            let rel = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            entries.push((rel, meta.len(), mtime));
            if entries.len() > MAX_ENTRIES { return None; }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h = DefaultHasher::new();
    for (p, len, mt) in entries { p.hash(&mut h); len.hash(&mut h); mt.hash(&mut h); }
    Some(h.finish())
}

#[allow(clippy::too_many_arguments)]
fn make_probe_run_handler(
    state: Arc<AsyncMutex<ExecutorProbeState>>, cache: SpecCache, workspace_dir: PathBuf, tool_outputs_dir: PathBuf,
    hidden_repo_root: Option<PathBuf>, sandbox_enabled: bool, evaluator: Option<Arc<dyn SubjectiveEvaluator>>, ledger_path: PathBuf, probes_dir: PathBuf,
) -> ProbeRunHandler {
    Arc::new(move |probe_filter: Option<String>, json: bool| {
        let (state, cache, ws, tod, hrr, eval, lpath, pdir) = (
            Arc::clone(&state), cache.clone(), workspace_dir.clone(), tool_outputs_dir.clone(), hidden_repo_root.clone(), evaluator.clone(), ledger_path.clone(), probes_dir.clone(),
        );
        Box::pin(async move {
            let mut runner = ProbeRunner::new(cache, &ws).with_probes_dir(&pdir).with_tool_outputs_dir(&tod).with_sandbox_enabled(sandbox_enabled);
            if let Some(ref root) = hrr { runner = runner.with_hidden_repo_root(root); }
            let (summary, all_ok, esc) = run_probes_into_state(&state, &runner, eval, &lpath, &pdir, probe_filter.as_deref(), json).await?;
            let ws_after = ws.clone();
            state.lock().await.last_probe_ws_fp = tokio::task::spawn_blocking(move || workspace_fingerprint(&ws_after)).await.ok().flatten();
            if let Some(e) = esc { state.lock().await.pending_escalation = Some(e); return Ok(format!("{summary}\nPaused for user Judge verdict.")); }
            if all_ok && probe_filter.is_none() && !json { Ok(format!("{summary}\nAll probes passed.")) } else { Ok(summary) }
        })
    })
}

async fn run_probes_into_state(
    state: &Arc<AsyncMutex<ExecutorProbeState>>, runner: &ProbeRunner, evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    ledger_path: &Path, probes_dir: &Path, probe_filter: Option<&str>, json: bool,
) -> Result<(String, bool, Option<JudgeEscalation>)> {
    let selected: Vec<ProbeSpec> = state.lock().await.probes.iter().filter(|p| probe_filter.is_none_or(|f| p.name == f)).cloned().collect();
    if selected.is_empty() { return Err(anyhow!("no matching probes found{}", probe_filter.map(|f| format!(" for `{f}`")).unwrap_or_default())); }
    let reports: Vec<ProbeReport> = runner.run_many(&selected, evaluator, MAX_BATCH_CONCURRENCY).await?;
    crate::ledger::LivingLedger::record_reports_to_file(ledger_path, probes_dir, &reports)?;
    let mut st = state.lock().await;
    let (mut all_text, mut judge_esc, mut all_ok) = (String::new(), None, !reports.is_empty());
    for report in &reports {
        let passed = report.all_passed(); all_ok &= passed;
        st.pending_events.push(ExecutorEvent::ProbeFinished { probe_name: report.probe_name.clone(), passed, cache_hits: report.cache_hits });
        if !json { all_text.push_str(&report.format_summary()); }
        for o in &report.outcomes {
            if o.escalated && judge_esc.is_none() {
                let (esc_req_id, esc_question) = (o.escalation_request_id.clone().unwrap_or_else(|| o.request_id.clone()), o.escalation_prompt.clone().unwrap_or_else(|| o.summary.clone()));
                let rubric = st.probes.iter().find(|p| p.name == report.probe_name).and_then(|p| p.requests.iter().find(|r| r.id == esc_req_id))
                    .map(|r| match &r.check {
                        CheckKind::Subjective { rubric, context } => if context.is_empty() { rubric.clone() } else { format!("{rubric} ({context})") },
                        _ => r.spec_code.clone(),
                    }).unwrap_or_default();
                judge_esc = Some(JudgeEscalation { probe_name: report.probe_name.clone(), request_id: esc_req_id, question: esc_question, rubric, cache_key: o.cache_key.clone(), media_paths: o.media_paths.clone() });
            }
        }
    }
    if json { all_text = serde_json::to_string_pretty(&reports)?; }
    let clean_pass = all_ok && judge_esc.is_none();
    if probe_filter.is_none() { st.last_probes_passed = clean_pass; }
    Ok((all_text, clean_pass, judge_esc))
}

async fn drain_state_events(state: &Arc<AsyncMutex<ExecutorProbeState>>, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) {
    for ev in std::mem::take(&mut state.lock().await.pending_events) { on_event(ev); }
}
