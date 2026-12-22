//! Shared lean Freehand agent runtime primitives: `FreehandDriver`, `PlanGate`, `StepChecklist`,
//! `RejectedCallBreaker`, common tool dispatch, async wakeup, and Probe compilation/ledger sync.
use crate::{
    config::MochiConfig, envelope::Sender, fs_util::atomic_write,
    ledger::{LivingLedger, load_probe_meta, parse_probe_metadata_comments},
    llm::{LlmClient, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest, TextDeltaCallback, ToolChoice, now_unix_ms},
    openai_types::ToolDefinition, probe::ProbeSpec, prompts::extract_json_value,
    rust_probe::{load_rust_probe_async_caged, validate_rust_probe_purity_caged},
    sandbox::{PermissionApprover, SandboxPolicy}, scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool},
    session::sanitize_slug, shell::{BashToolResult, default_cmd_timeout, run_bash_parallel_sandboxed, run_bash_sandboxed},
    system_log::{self, SystemEventKind}, transcript::{SelfPruneStats, Transcript},
    web_research::{ResearchNotification, WebResearchCallOutcome, WebResearchManager, handle_web_research_call, is_web_research_tool, sleep_until_next_result},
};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::{HashMap, VecDeque}, fs, path::{Path, PathBuf}, sync::Arc};

#[derive(Debug)]
pub struct ProbeTamperError(pub String);
impl std::fmt::Display for ProbeTamperError { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) } }
impl std::error::Error for ProbeTamperError {}

pub struct FreehandDriver<'a> {
    pub workspace_dir: &'a Path, pub max_timeout_sec: u64, pub context_limit: usize,
    pub compaction_ratio: f32, pub cache_read_ratio: f32, pub policy: SandboxPolicy,
    pub approver: Option<Arc<dyn PermissionApprover>>, pub baseline_hashes: Option<HashMap<PathBuf, String>>,
}

impl<'a> FreehandDriver<'a> {
    pub fn new(workspace_dir: &'a Path, max_timeout_sec: u64, context_limit: usize, compaction_ratio: f32, policy: SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>, baseline_hashes: Option<HashMap<PathBuf, String>>) -> Self {
        Self { workspace_dir, max_timeout_sec, context_limit, compaction_ratio, cache_read_ratio: 0.15, policy, approver, baseline_hashes }
    }
    pub async fn resolve_dynamic_context(&mut self, config: &MochiConfig, llm: &dyn LlmClient, model: &str, custom_compaction: bool, meter: &mut ResourceMeter) {
        meter.compaction_ratio = self.compaction_ratio;
        if let Some(caps) = llm.model_caps(model).await {
            self.cache_read_ratio = caps.cache_read_ratio;
            if !custom_compaction && caps.context_length > 0 { self.context_limit = config.effective_context_budget(Some(caps.context_length)); meter.context_limit = self.context_limit; }
        }
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn maybe_gc_or_compact(&self, transcript: &mut Transcript, meter: &ResourceMeter, llm: &dyn LlmClient) -> Result<(Option<SelfPruneStats>, Option<usize>)> {
        self.maybe_gc_or_compact_for(transcript, meter, llm, "freehand", "")
    }
    pub fn maybe_gc_or_compact_for(&self, transcript: &mut Transcript, meter: &ResourceMeter, llm: &dyn LlmClient, agent: &str, session_id: &str) -> Result<(Option<SelfPruneStats>, Option<usize>)> {
        let cal_tok = if meter.context_tokens > 0 { meter.context_tokens } else { meter.scale_tokens(transcript.estimated_tokens()) };
        let force = transcript.calibrated_should_compact(cal_tok, self.context_limit, self.compaction_ratio);
        let pruned = transcript.collect_marked_if_optimal(self.cache_read_ratio, meter.remaining_turns(), force)?;
        if let Some(st) = &pruned { llm.record_self_prune(agent, session_id, st.dropped_count, st.tokens_saved); }
        let post_cal = if let Some(st) = &pruned { cal_tok.saturating_sub(meter.scale_tokens(st.tokens_saved)) } else { cal_tok };
        let compacted = (transcript.calibrated_should_compact(post_cal, self.context_limit, self.compaction_ratio)
            && transcript.emergency_compact_calibrated(post_cal, self.context_limit, self.compaction_ratio)?).then_some(transcript.compactions);
        Ok((pruned, compacted))
    }
    pub async fn exec_bash_batch(&self, agent: &str, config: &MochiConfig, batch: &[(String, String, u64)]) -> Result<Vec<(BashToolResult, String)>> {
        let cmds: Vec<(String, u64)> = batch.iter().map(|(_, c, t)| (c.clone(), *t)).collect();
        let results = self.exec_bash_parallel(&cmds).await?;
        for ((cid, ..), (res, formatted)) in batch.iter().zip(results.iter()) {
            system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ToolExec {
                agent: agent.into(), tool: "bash".into(), call_id: cid.clone(), ok: res.exit_code == Some(0) && !res.timed_out, duration_ms: res.elapsed_ms as u64, out_chars: formatted.len(),
            });
        }
        Ok(results)
    }
    pub async fn exec_bash_parallel(&self, commands: &[(String, u64)]) -> Result<Vec<(BashToolResult, String)>> {
        let results = if commands.len() == 1 { vec![run_bash_sandboxed(self.workspace_dir, &commands[0].0, commands[0].1, self.max_timeout_sec, &self.policy, self.approver.as_deref()).await?] }
            else { run_bash_parallel_sandboxed(self.workspace_dir, commands, self.max_timeout_sec, &self.policy, self.approver.clone()).await? };
        if let Some(hashes) = &self.baseline_hashes { self.verify_hashes(hashes).await?; }
        Ok(results.into_iter().map(|r| { let s = r.format_compact(); (r, s) }).collect())
    }
    pub async fn verify_probe_integrity(&self) -> Result<()> { if let Some(hashes) = &self.baseline_hashes { self.verify_hashes(hashes).await?; } Ok(()) }
    async fn verify_hashes(&self, expected: &HashMap<PathBuf, String>) -> Result<()> {
        for (path, orig_hash) in expected {
            let p = path.clone();
            let actual = tokio::task::spawn_blocking(move || crate::rust_probe::hash_probe_tree(&p)).await.context("hash probe tree panicked")?
                .map_err(|e| anyhow::Error::new(ProbeTamperError(format!("read-only probe missing: {e}"))))?;
            if actual != *orig_hash { return Err(anyhow::Error::new(ProbeTamperError(format!("Executor tampered with read-only probe {}", path.display())))); }
        }
        Ok(())
    }
}

fn sanitize_tool_args(raw: &str) -> String {
    if serde_json::from_str::<Value>(raw).is_ok_and(|v| v.is_object()) { raw.to_string() } else { r#"{"_truncated_invalid_json":true}"#.into() }
}
pub fn normalize_tool_calls(reply: &ModelResponse) -> (Vec<ResponseItem>, Vec<(String, String, String)>) {
    let (mut calls, mut sanitized) = (Vec::new(), Vec::with_capacity(reply.output.len()));
    for item in &reply.output {
        match item {
            ResponseItem::FunctionCall { call_id, name, arguments } => {
                let clean = sanitize_tool_args(arguments);
                calls.push((call_id.clone(), name.clone(), clean.clone()));
                sanitized.push(ResponseItem::FunctionCall { call_id: call_id.clone(), name: name.clone(), arguments: clean });
            }
            other => sanitized.push(other.clone()),
        }
    }
    (sanitized, calls)
}
/// Closes remaining tool `call_id`s when an earlier tool in a batch terminates or returns early.
pub fn close_skipped_calls(remaining: &[(String, String, String)], reason: &str, transcript: &mut Transcript) -> Result<()> {
    for (cid, name, _) in remaining { transcript.push(ResponseItem::function_call_output(cid, format!("Skipped `{name}`: {reason}")))?; }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct PlanGate { plan_path: PathBuf, submitted: bool }
impl PlanGate {
    pub fn new(role: &str, scratchpad_dir: &Path, slug: &str) -> Self {
        let safe = sanitize_slug(slug);
        let stem = if safe.is_empty() { role.to_string() } else { format!("{role}_{safe}") };
        Self { plan_path: scratchpad_dir.join("plans").join(format!("{stem}.md")), submitted: false }
    }
    pub fn from_transcript(role: &str, scratchpad_dir: &Path, slug: &str, transcript: &Transcript) -> Self {
        let mut gate = Self::new(role, scratchpad_dir, slug);
        gate.submitted = transcript.items.iter().any(|it| matches!(it, ResponseItem::FunctionCall { name, .. } if name == "plan"));
        gate
    }
    pub fn plan_path(&self) -> &Path { &self.plan_path }
    pub fn is_submitted(&self) -> bool { self.submitted }
    pub fn check_tool_allowed(&self, tool_name: &str) -> Option<String> {
        if self.submitted || matches!(tool_name, "plan" | "mark_prunable" | "update_steps" | "ask_question") { return None; }
        Some("Call `plan` first to write your concise execution plan before using other tools.".into())
    }
    pub fn handle_plan_call(&mut self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `plan`.".into()); };
        let text = v.get("plan").and_then(Value::as_str).unwrap_or("").trim();
        if text.is_empty() { return (false, "`plan` must be a non-empty string.".into()); }
        if let Err(e) = atomic_write(&self.plan_path, text) { return (false, format!("Failed to save plan to `{}`: {e}", self.plan_path.display())); }
        self.submitted = true; (true, "ok".into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus { Pending, InProgress, Done, Skipped, Failed }
impl StepStatus {
    pub fn icon(self) -> &'static str { match self { Self::Pending => "○", Self::InProgress => "◐", Self::Done => "●", Self::Skipped => "⊘", Self::Failed => "✕" } }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepItem { pub title: String, pub status: StepStatus }

#[derive(Debug, Default, Clone)]
pub struct StepChecklist(Arc<Mutex<Vec<StepItem>>>);
impl StepChecklist {
    pub fn new() -> Self { Self::default() }
    pub fn snapshot(&self) -> Vec<StepItem> { self.0.lock().clone() }
    pub fn set(&self, items: Vec<StepItem>) { *self.0.lock() = items; }
    pub fn clear(&self) { self.0.lock().clear(); }
    pub fn handle_tool_call(&self, raw_args: &str) -> (bool, String) {
        let Ok(v) = extract_json_value(raw_args) else { return (false, "Invalid JSON for `update_steps`.".into()); };
        let Some(arr) = v.get("steps") else { return (false, "`steps` array is required.".into()); };
        match serde_json::from_value::<Vec<StepItem>>(arr.clone()) { Ok(items) => { self.set(items); (true, "ok".into()) } Err(e) => (false, format!("Invalid `steps`: {e}")) }
    }
    pub fn format_compact(&self) -> String {
        let items = self.snapshot();
        if items.is_empty() { return String::new(); }
        items.iter().map(|s| format!("  {} {}", s.status.icon(), s.title)).collect::<Vec<_>>().join("\n")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BreakerAction { None, InjectRedirect(String), Abort(String) }

#[derive(Debug, Default, Clone)]
pub struct RejectedCallBreaker {
    recent_sigs: VecDeque<(String, String)>, last_sig: Option<(String, String)>,
    consecutive_repeats: usize, consecutive_rejections: usize, last_bash_fail_sig: Option<String>, bash_fail_repeats: usize,
}
impl RejectedCallBreaker {
    pub fn record_progress(&mut self) {
        self.recent_sigs.clear(); self.last_sig = None; self.consecutive_repeats = 0;
        self.consecutive_rejections = 0; self.last_bash_fail_sig = None; self.bash_fail_repeats = 0;
    }
    pub fn track_repeated_bash_failure(&mut self, sig: &str, pending_redirect: &mut Option<String>) -> Option<String> {
        if self.last_bash_fail_sig.as_deref() == Some(sig) { self.bash_fail_repeats += 1; }
        else { self.last_bash_fail_sig = Some(sig.to_string()); self.bash_fail_repeats = 1; }
        if self.bash_fail_repeats >= 6 { Some(format!("aborted after {} identical failing `bash` calls", self.bash_fail_repeats)) }
        else if self.bash_fail_repeats >= 3 { *pending_redirect = Some(format!("Same failing `bash` command repeated {} times. Change your command or approach.", self.bash_fail_repeats)); None }
        else { None }
    }
    pub fn record_rejected(&mut self, tool: &str, raw_args: &str) -> BreakerAction {
        let norm = serde_json::from_str::<Value>(raw_args).ok().and_then(|v| serde_json::to_string(&v).ok()).unwrap_or_else(|| raw_args.trim().to_string());
        let sig = (tool.to_string(), norm);
        self.consecutive_rejections += 1;
        if self.last_sig.as_ref() == Some(&sig) { self.consecutive_repeats += 1; } else {
            let seen = self.recent_sigs.iter().filter(|s| *s == &sig).count();
            self.last_sig = Some(sig.clone()); self.consecutive_repeats = seen + 1;
        }
        if self.recent_sigs.len() >= 8 { self.recent_sigs.pop_front(); }
        self.recent_sigs.push_back(sig);
        if self.consecutive_repeats >= 6 || self.consecutive_rejections >= 12 {
            BreakerAction::Abort(format!("aborted after {} repeated / {} consecutive rejected `{tool}` calls", self.consecutive_repeats, self.consecutive_rejections))
        } else if self.consecutive_repeats >= 2 || self.consecutive_rejections >= 4 {
            BreakerAction::InjectRedirect(format!("Repeated rejected `{tool}` call ({} repeats). Fix the cause or change approach.", self.consecutive_repeats))
        } else { BreakerAction::None }
    }
    pub fn track_rejection(&mut self, tool: &str, raw_args: &str, pending_redirect: &mut Option<String>) -> Option<String> {
        match self.record_rejected(tool, raw_args) {
            BreakerAction::Abort(msg) => Some(msg),
            BreakerAction::InjectRedirect(r) => { *pending_redirect = Some(r); None }
            BreakerAction::None => None,
        }
    }
}

pub struct LlmTurnResult { pub resp: ModelResponse, pub calls: Vec<(String, String, String)>, pub pruned: Option<SelfPruneStats>, pub compacted: Option<usize> }

pub fn commit_llm_turn_output(transcript: &mut Transcript, meter: &mut ResourceMeter, pre_raw_est: usize, resp: &ModelResponse, model: &str, role: &str) -> Result<Vec<(String, String, String)>> {
    meter.record_api_usage(pre_raw_est, resp.input_tokens); meter.add_cost(resp.cost_usd); meter.add_cached_tokens(resp.cached_tokens);
    let (eff_model, (out_items, calls)) = (resp.effective_model(model), normalize_tool_calls(resp));
    let truncated = resp.incomplete_reason.is_some() && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
    let final_calls = if truncated { Vec::new() } else { transcript.extend_assistant_output(out_items, role, &eff_model)?; calls };
    transcript.sync_meter(meter);
    Ok(final_calls)
}

#[allow(clippy::too_many_arguments)]
pub async fn run_llm_turn(
    drv: &FreehandDriver<'_>, transcript: &mut Transcript, meter: &mut ResourceMeter, llm: &dyn LlmClient,
    model: &str, instructions: &str, tools: &[ToolDefinition], tool_choice: ToolChoice,
    session_id: &str, role: &str, step: usize, on_delta: Option<TextDeltaCallback>,
) -> Result<LlmTurnResult> {
    meter.turn = step;
    let (pruned, compacted) = drv.maybe_gc_or_compact_for(transcript, meter, llm, role, session_id)?;
    transcript.sync_meter(meter);
    let pre_raw_est = transcript.estimated_tokens();
    let mut req = ResponseRequest::new(model, transcript.input_items()).with_instructions(instructions).with_tools(tools, tool_choice).with_session_id(session_id);
    if let Some(cb) = on_delta { req = req.with_on_text_delta(cb); }
    let resp = llm.respond(req).await?;
    let calls = commit_llm_turn_output(transcript, meter, pre_raw_est, &resp, model, role)?;
    Ok(LlmTurnResult { resp, calls, pruned, compacted })
}

pub struct CollectedBashBatch { pub batch: Vec<(String, String, u64)>, pub raw_args: Vec<String>, pub aborted: Option<String> }

#[allow(clippy::too_many_arguments)]
pub fn collect_bash_batch(
    calls: &[(String, String, String)], idx: &mut usize, plan_gate: Option<&PlanGate>,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>, transcript: &mut Transcript, meter: &mut ResourceMeter,
) -> Result<CollectedBashBatch> {
    let (mut batch, mut raw_args) = (Vec::<(String, String, u64)>::new(), Vec::<String>::new());
    while *idx < calls.len() && calls[*idx].1 == "bash" {
        let (cid, _, args) = &calls[*idx]; *idx += 1;
        let err_msg = plan_gate.and_then(|pg| pg.check_tool_allowed("bash")).or_else(|| match extract_json_value(args) {
            Ok(v) => {
                batch.push((cid.clone(), v.get("command").and_then(Value::as_str).unwrap_or("").to_string(), v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout)));
                raw_args.push(args.clone()); None
            }
            Err(_) => Some("Invalid JSON arguments for `bash`.".into()),
        });
        if let Some(msg) = err_msg {
            let aborted = breaker.track_rejection("bash", args, pending_redirect);
            transcript.sync_meter(meter); transcript.push_tagged_tool_output(cid, &msg, Some(meter))?;
            if let Some(ref am) = aborted {
                for (prev_cid, ..) in batch.drain(..) { transcript.push(ResponseItem::function_call_output(prev_cid, format!("Skipped `bash`: {am}")))?; }
                raw_args.clear();
                return Ok(CollectedBashBatch { batch, raw_args, aborted });
            }
        }
    }
    Ok(CollectedBashBatch { batch, raw_args, aborted: None })
}

#[allow(clippy::too_many_arguments)]
pub fn record_bash_batch_results<F: FnMut(&str, &BashToolResult, String) -> String>(
    batch: Vec<(String, String, u64)>, raw_args: Vec<String>, bash_res: Result<Vec<(BashToolResult, String)>>,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>, transcript: &mut Transcript, meter: &mut ResourceMeter, mut on_each: F,
) -> Result<Option<String>> {
    match bash_res {
        Ok(results) => {
            let mut first_abort: Option<String> = None;
            for (((cid, cmd, _), raw_arg), (res, out)) in batch.into_iter().zip(raw_args).zip(results) {
                if let Some(ref msg) = first_abort { transcript.push(ResponseItem::function_call_output(cid, format!("Skipped `bash`: {msg}")))?; continue; }
                let aborted = if res.exit_code == Some(0) && !res.timed_out && !res.sandbox_denied { breaker.record_progress(); None }
                    else if res.sandbox_denied { breaker.track_rejection("bash", &raw_arg, pending_redirect) }
                    else { breaker.track_repeated_bash_failure(&format!("{}|ec={:?}|to={}|err={}", cmd.trim(), res.exit_code, res.timed_out, res.stderr.chars().take(120).collect::<String>()), pending_redirect) };
                let final_out = on_each(&cmd, &res, out);
                transcript.sync_meter(meter); transcript.push_tagged_tool_output(&cid, &final_out, Some(meter))?;
                if aborted.is_some() { first_abort = aborted; }
            }
            if first_abort.is_some() { return Ok(first_abort); }
        }
        Err(e) => {
            let is_tamper = e.downcast_ref::<ProbeTamperError>().is_some();
            for (cid, ..) in batch { transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}")))?; }
            if is_tamper { return Err(e); }
        }
    }
    Ok(None)
}

pub enum CommonToolOutcome { NotHandled, Handled { async_dispatched: bool }, Aborted(String) }

fn finish_tagged(cid: &str, out: &str, aborted: Option<String>, async_dispatched: bool, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<CommonToolOutcome> {
    transcript.sync_meter(meter); transcript.push_tagged_tool_output(cid, out, Some(meter))?;
    Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched }, CommonToolOutcome::Aborted))
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_common_tool(
    cid: &str, name: &str, args: &str, plan_gate: Option<&mut PlanGate>, checklist: Option<&StepChecklist>,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>,
    web: Option<&mut WebResearchManager>, sched: Option<&mut ScheduleManager>, transcript: &mut Transcript, meter: &mut ResourceMeter,
) -> Result<CommonToolOutcome> {
    if name == "mark_prunable" {
        let out = transcript.apply_mark_prunable_json(cid, args);
        transcript.sync_meter(meter); transcript.push(ResponseItem::function_call_output(cid, format!("{out}\n{}", meter.format())))?;
        return Ok(CommonToolOutcome::Handled { async_dispatched: false });
    }
    if name == "update_steps" && let Some(cl) = checklist {
        let (ok, out) = cl.handle_tool_call(args);
        let aborted = if ok { None } else { breaker.track_rejection(name, args, pending_redirect) };
        transcript.sync_meter(meter); transcript.push(ResponseItem::function_call_output(cid, out))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if name == "plan" && let Some(pg) = plan_gate {
        let (ok, out) = pg.handle_plan_call(args);
        let aborted = if ok { breaker.record_progress(); None } else { breaker.track_rejection("plan", args, pending_redirect) };
        return finish_tagged(cid, &out, aborted, false, transcript, meter);
    }
    if let Some(pg) = plan_gate.as_deref() && let Some(msg) = pg.check_tool_allowed(name) {
        return finish_tagged(cid, &msg, breaker.track_rejection(name, args, pending_redirect), false, transcript, meter);
    }
    if is_web_research_tool(name) {
        let outcome = match web {
            Some(w) => handle_web_research_call(w, name, args).unwrap_or_else(|| WebResearchCallOutcome { dispatched: false, ok: false, output: format!("Web research tool `{name}` failed.") }),
            None => WebResearchCallOutcome { dispatched: false, ok: false, output: "Web research is disabled.".into() },
        };
        let aborted = if outcome.ok { breaker.record_progress(); None } else { breaker.track_rejection(name, args, pending_redirect) };
        return finish_tagged(cid, &outcome.output, aborted, outcome.dispatched, transcript, meter);
    }
    if is_schedule_tool(name) && let Some(sc) = sched {
        let (dispatched, out) = sc.handle_tool_call_typed(args);
        return finish_tagged(cid, &out, None, dispatched, transcript, meter);
    }
    Ok(CommonToolOutcome::NotHandled)
}

pub fn push_web_notification(transcript: &mut Transcript, n: &ResearchNotification, spill_dir: Option<&Path>) -> Result<()> {
    let report = crate::tool_output::format_bounded_output(&n.report, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, spill_dir, "web_research", 0);
    transcript.push_sender_message(Sender::WebResearch, Some(&format!("id: {} | status: {}", n.research_id, if n.ok { "done" } else { "error" })), &report, None, now_unix_ms())
}
pub fn drain_web_notifications(web: &mut WebResearchManager, transcript: &mut Transcript, spill_dir: Option<&Path>) -> Result<()> {
    for n in web.drain_completed() { push_web_notification(transcript, &n, spill_dir)?; }
    Ok(())
}

pub enum AsyncWakeEvent { Web(ResearchNotification), Sched(ScheduleNotification) }
pub async fn sleep_until_async_event(web: Option<&mut WebResearchManager>, sched: &mut ScheduleManager) -> Option<AsyncWakeEvent> {
    let (web_active, sched_active) = (web.as_ref().is_some_and(|w| w.active_count() > 0), sched.active_count() > 0);
    match (web, web_active, sched_active) {
        (Some(w), true, true) => tokio::select! {
            w_ev = sleep_until_next_result(w) => w_ev.map(AsyncWakeEvent::Web),
            s_ev = sched.wait_for_next() => s_ev.map(AsyncWakeEvent::Sched),
        },
        (Some(w), true, false) => sleep_until_next_result(w).await.map(AsyncWakeEvent::Web),
        (_, false, true) => sched.wait_for_next().await.map(AsyncWakeEvent::Sched),
        _ => None,
    }
}
pub fn push_async_wake_event(ev: AsyncWakeEvent, sched: &mut ScheduleManager, transcript: &mut Transcript, spill_dir: Option<&Path>) -> Result<()> {
    match ev {
        AsyncWakeEvent::Web(n) => { let _ = sched.notify_event("web_research"); push_web_notification(transcript, &n, spill_dir) }
        AsyncWakeEvent::Sched(s) => transcript.push_system_notice(&s.format_message(), None),
    }
}
pub fn flush_breaker_redirect(pending_redirect: Option<String>, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<()> {
    if let Some(redir) = pending_redirect { transcript.sync_meter(meter); transcript.push_system_notice(&redir, Some(&meter.format()))?; }
    Ok(())
}

pub async fn compile_and_validate_probe(config: &MochiConfig, probe_path: &Path, default_stem: &str, purity_remedy: &str) -> std::result::Result<(ProbeSpec, String), (String, String)> {
    let (probe_dir, rs_path) = crate::rust_probe::resolve_probe_dir_and_rs(probe_path).map_err(|e| (e.to_string(), format!("INVALID PROBE LAYOUT: {e}")))?;
    let stem = probe_dir.file_name().and_then(|s| s.to_str()).unwrap_or(default_stem);
    let (src_read, has_meta) = (fs::read_to_string(&rs_path), load_probe_meta(&probe_dir).ok().flatten().is_some());
    let mut errs = match &src_read {
        Ok(_) if has_meta => Vec::new(),
        Ok(src) => parse_probe_metadata_comments(src, stem).1,
        Err(e) => vec![format!("probe source '{}' not readable: {e}", rs_path.display())],
    };
    let check_err = |tag: &str, e: anyhow::Error, extra: &str| { let m = format!("{e:#}"); (m.chars().take(240).collect(), format!("{tag}:\n- {m}{extra}")) };
    match load_rust_probe_async_caged(probe_dir.clone(), config.cache_dir.join("probe_bins"), Some(config.tool_outputs_dir()), config.sandbox_enabled).await {
        Ok(new_spec) if errs.is_empty() => {
            crate::rust_probe::validate_probe_private_coverage(&new_spec, &probe_dir).map_err(|e| check_err("MISSING PRIVATE COVERAGE", e, ""))?;
            if let Some(bin) = new_spec.probe_binary.as_deref() {
                let pe = validate_rust_probe_purity_caged(bin, &new_spec, config.sandbox_enabled).await.unwrap_or_else(|e| vec![format!("purity check error: {e:#}")]);
                if !pe.is_empty() { return Err((pe.join("; "), format!("PROBE PURITY CHECK FAILED:\n- {}\n{purity_remedy}", pe.join("\n- ")))); }
            }
            crate::rust_probe::resolve_probe_adapter_cmd(&new_spec).map_err(|e| check_err("MISSING OR INVALID ADAPTER", e, "\nVerify via `mochi probe run` before publishing."))?;
            crate::rust_probe::validate_adapter_portability(&probe_dir, &config.workspace_dir).map_err(|e| check_err("NON-PORTABLE ADAPTER", e, ""))?;
            Ok((new_spec, src_read.unwrap_or_default()))
        }
        Ok(_) => Err((errs.join("; "), format!("LEDGER VALIDATION FAILED:\n- {}\nProvide `meta.json` or `//! @id:` + `//! @summary:` header.", errs.join("\n- ")))),
        Err(e) => { let err_s = format!("{e:#}"); errs.push(format!("compile/describe error: {err_s}")); Err((err_s.chars().take(400).collect(), format!("BUILD FAILED:\n- {}", errs.join("\n- ")))) }
    }
}

pub fn reconcile_ledger_locked(config: &MochiConfig) {
    let probes_dir = config.probes_dir();
    if let Err(e) = LivingLedger::update_locked(&config.ledger_path(), |prev| Ok(LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?.0)) {
        system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ProbeEvent {
            probe_name: "ledger".into(), phase: "reconcile_error".into(), passed: Some(false), version: None, duration_ms: 0, detail: e.to_string(),
        });
    }
}
