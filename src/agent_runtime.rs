//! Shared agent-loop runtime primitives:
//! - `PlanGate`: Turn-1 mandatory `plan` gate + Turn-2 observed-facts revision gate (persists TOML).
//! - `RejectedCallBreaker`: global verbatim-rejected-call loop detector (`>=2` redirect, `>=6` abort).
//! - Shared turn execution, consecutive `bash` batching, common tool handling, and web-research draining.

use crate::config::MochiConfig;
use crate::freehand::{FreehandDriver, apply_guarded_mark_prunable, normalize_tool_calls};
use crate::fs_util::atomic_write;
use crate::ledger::{LivingLedger, parse_probe_metadata_comments};
use crate::llm::{
    LlmClient, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest, TextDeltaCallback,
    ToolChoice, now_unix_ms,
};
use crate::openai_types::ToolDefinition;
use crate::probe::ProbeSpec;
use crate::prompts::extract_json_value;
use crate::protocol::AgentPlan;
use crate::rust_probe::{load_rust_probe_async_with_spill, validate_rust_probe_purity};
use crate::scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool};
use crate::session::sanitize_slug;
use crate::shell::{BashToolResult, default_cmd_timeout};
use crate::tool_guard::{
    AgentReceipt, GuardAgent, GuardContext, guard_plan, guard_schedule, record_stage1_block,
};
use crate::transcript::{SelfPruneStats, Transcript};
use crate::web_research::{
    ResearchNotification, WebResearchManager, handle_web_research_call_guarded,
    sleep_until_next_result,
};
use anyhow::Result;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

const TURN2_GATED_TOOLS: &[&str] = &[
    "publish_probe",
    "done",
    "report_output_exploit",
    "report_adapter_exploit",
    "finalize_probe",
];

#[derive(Debug, Clone)]
pub struct PlanGate {
    agent: GuardAgent,
    plan_path: PathBuf,
    version: u32,
    recon_calls: usize,
    verified_revision: bool,
    last_plan: Option<AgentPlan>,
}

impl PlanGate {
    pub fn new(agent: GuardAgent, scratchpad_dir: &Path, slug: &str) -> Self {
        let safe = sanitize_slug(slug);
        let stem = if safe.is_empty() { agent.as_str().to_string() } else { format!("{}_{}", agent.as_str(), safe) };
        Self { agent, plan_path: scratchpad_dir.join("plans").join(format!("{stem}.toml")), version: 0, recon_calls: 0, verified_revision: false, last_plan: None }
    }

    pub fn plan_path(&self) -> &Path { &self.plan_path }
    pub fn version(&self) -> u32 { self.version }
    pub fn current_plan(&self) -> Option<&AgentPlan> { self.last_plan.as_ref() }
    pub fn record_recon_exec(&mut self) { self.recon_calls += 1; }
    pub fn needs_turn2_revision(&self) -> bool { self.version >= 1 && !self.verified_revision }

    pub fn check_tool_allowed(&self, llm: &dyn LlmClient, tool_name: &str) -> Option<String> {
        if matches!(tool_name, "plan" | "mark_prunable") { return None; }
        if self.version == 0 {
            let msg = "Blocked [plan_required]: Submit and pass your structured plan via `plan` before using other tools.".into();
            return Some(record_stage1_block(llm, self.agent, tool_name, "plan_required", msg, "pre-plan tool call").feedback);
        }
        if self.needs_turn2_revision() && TURN2_GATED_TOOLS.contains(&tool_name) {
            let msg = format!("Blocked [plan_revision_required]: Run your Batch-1 recon/repro first, then call `plan` again with observed `known_facts` (Turn-2 revision) before calling `{tool_name}`.");
            return Some(record_stage1_block(llm, self.agent, tool_name, "plan_revision_required", msg, "missing turn-2 plan revision").feedback);
        }
        None
    }

    pub async fn handle_plan_call(&mut self, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw_args: &str) -> (bool, String) {
        let parsed: Value = match serde_json::from_str(raw_args) {
            Ok(v) => v,
            Err(e) => return (false, record_stage1_block(llm, self.agent, "plan", "invalid_json", format!("Blocked [invalid_json]: Invalid JSON for `plan`: {e}"), "").feedback),
        };
        let is_revision = self.version >= 1;
        if is_revision && self.recon_calls == 0 {
            let msg = "Blocked [no_recon_before_revision]: Execute your Batch-1 recon/repro via `bash` (or `web_research_spawn`) first so your Turn-2 plan revision is grounded in observed facts.".into();
            return (false, record_stage1_block(llm, self.agent, "plan", "no_recon_before_revision", msg, "").feedback);
        }
        match guard_plan(self.agent, config, llm, ctx, &parsed, is_revision).await {
            Ok((mut plan, _)) => {
                self.version += 1;
                plan.version = self.version;
                if is_revision && !plan.known_facts.is_empty() { self.verified_revision = true; }
                let toml_text = plan.to_toml_string().unwrap_or_default();
                let _ = atomic_write(&self.plan_path, &toml_text);
                let batches = plan.batch_summary();
                let note = if self.needs_turn2_revision() {
                    "Turn-1 plan approved. Execute Batch 1 recon/repro in parallel, then call `plan` again with observed `known_facts` before editing, publishing, or finalizing."
                } else {
                    "Plan revision approved (all tools unlocked). Execute parallel batches and revise `plan` if new evidence disproves a hypothesis."
                };
                self.last_plan = Some(plan);
                (true, format!("PLAN APPROVED (v{}, saved to `{}`)\nBatches: {batches}\n{note}\n\n```toml\n{toml_text}```", self.version, self.plan_path.display()))
            }
            Err(verdict) => (false, verdict.feedback),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BreakerAction { None, InjectRedirect(String), Abort(String) }

#[derive(Debug, Default, Clone)]
pub struct RejectedCallBreaker {
    last_sig: Option<(String, String)>,
    consecutive_repeats: usize,
}

impl RejectedCallBreaker {
    pub fn record_progress(&mut self) { self.last_sig = None; self.consecutive_repeats = 0; }

    pub fn record_rejected(&mut self, tool: &str, raw_args: &str) -> BreakerAction {
        let norm = serde_json::from_str::<Value>(raw_args).ok().and_then(|v| serde_json::to_string(&v).ok()).unwrap_or_else(|| raw_args.trim().to_string());
        let sig = (tool.to_string(), norm);
        if self.last_sig.as_ref() == Some(&sig) { self.consecutive_repeats += 1; } else { self.last_sig = Some(sig); self.consecutive_repeats = 1; }
        if self.consecutive_repeats >= 6 {
            BreakerAction::Abort(format!("aborted after {} consecutive identical rejected `{tool}` calls", self.consecutive_repeats))
        } else if self.consecutive_repeats >= 2 {
            BreakerAction::InjectRedirect(format!(
                "You repeated the exact same rejected `{tool}` call {} times verbatim with identical arguments. Stop replaying the same call—change your arguments, address the block message, or switch to a different approach/tool.",
                self.consecutive_repeats
            ))
        } else {
            BreakerAction::None
        }
    }

    pub fn track_rejection(&mut self, tool: &str, raw_args: &str, pending_redirect: &mut Option<String>) -> Option<String> {
        match self.record_rejected(tool, raw_args) {
            BreakerAction::Abort(msg) => Some(msg),
            BreakerAction::InjectRedirect(r) => { *pending_redirect = Some(r); None }
            BreakerAction::None => None,
        }
    }
}

pub struct LlmTurnResult {
    pub resp: ModelResponse,
    pub calls: Vec<(String, String, String)>,
    pub pruned: Option<SelfPruneStats>,
    pub compacted: Option<usize>,
}

/// Runs one standard agent LLM turn: GC/compaction, meter sync, `llm.respond`, cost/cache tracking,
/// tool-call normalization, and assistant transcript recording.
#[allow(clippy::too_many_arguments)]
pub async fn run_llm_turn(
    drv: &FreehandDriver<'_>,
    transcript: &mut Transcript,
    meter: &mut ResourceMeter,
    llm: &dyn LlmClient,
    model: &str,
    instructions: &str,
    tools: &[ToolDefinition],
    session_id: &str,
    role: &str,
    call_prefix: &str,
    step: usize,
    on_delta: Option<TextDeltaCallback>,
) -> Result<LlmTurnResult> {
    meter.turn = step;
    let (pruned, compacted) = drv.maybe_gc_or_compact(transcript, meter, llm)?;
    transcript.sync_meter(meter);
    let mut req = ResponseRequest::new(model, transcript.input_items())
        .with_instructions(instructions)
        .with_tools(tools, ToolChoice::Auto)
        .with_session_id(session_id);
    if let Some(cb) = on_delta { req = req.with_on_text_delta(cb); }
    let resp = llm.respond(req).await?;
    meter.add_cost(resp.cost_usd);
    meter.add_cached_tokens(resp.cached_tokens);
    let eff_model = resp.effective_model(model);
    let (out_items, calls) = normalize_tool_calls(&resp, call_prefix, step);
    if !calls.is_empty() || resp.incomplete_reason.as_deref() != Some("max_output_tokens") {
        transcript.extend_assistant_output(out_items, role, &eff_model)?;
    }
    Ok(LlmTurnResult { resp, calls, pruned, compacted })
}

pub struct CollectedBashBatch {
    pub batch: Vec<(String, String, u64, String)>,
    pub raw_args: Vec<String>,
    pub aborted: Option<String>,
}

/// Collects consecutive `"bash"` calls starting at `*idx`, enforcing optional `PlanGate`,
/// parsing JSON `(command, timeout_sec, reason)`, and recording invalid-JSON or blocked outputs.
#[allow(clippy::too_many_arguments)]
pub fn collect_bash_batch(
    calls: &[(String, String, String)],
    idx: &mut usize,
    llm: &dyn LlmClient,
    mut plan_gate: Option<&PlanGate>,
    breaker: &mut RejectedCallBreaker,
    pending_redirect: &mut Option<String>,
    transcript: &mut Transcript,
    meter: &mut ResourceMeter,
    budget: &str,
) -> Result<CollectedBashBatch> {
    let (mut batch, mut raw_args) = (Vec::new(), Vec::new());
    while *idx < calls.len() && calls[*idx].1 == "bash" {
        let (cid, _, args) = &calls[*idx];
        *idx += 1;
        if let Some(pg) = plan_gate.as_mut() && let Some(block_msg) = pg.check_tool_allowed(llm, "bash") {
            let aborted = breaker.track_rejection("bash", args, pending_redirect);
            transcript.sync_meter(meter);
            transcript.push_tagged_tool_output(cid, &block_msg, Some(meter))?;
            if aborted.is_some() { return Ok(CollectedBashBatch { batch, raw_args, aborted }); }
            continue;
        }
        match extract_json_value(args) {
            Ok(v) => {
                let cmd = v.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                let reason = v.get("reason").and_then(Value::as_str).unwrap_or("").to_string();
                batch.push((cid.clone(), cmd, tsec, reason));
                raw_args.push(args.clone());
            }
            Err(_) => { transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?; }
        }
    }
    Ok(CollectedBashBatch { batch, raw_args, aborted: None })
}

/// Records guarded `bash` batch results into transcript, updating `PlanGate` & `RejectedCallBreaker`.
/// Optional `on_each(cmd, res_opt, out)` can inspect or decorate the output text.
#[allow(clippy::too_many_arguments)]
pub fn record_bash_batch_results<F>(
    batch: Vec<(String, String, u64, String)>,
    raw_args: Vec<String>,
    bash_res: Result<Vec<(Option<BashToolResult>, String)>>,
    mut plan_gate: Option<&mut PlanGate>,
    breaker: &mut RejectedCallBreaker,
    pending_redirect: &mut Option<String>,
    transcript: &mut Transcript,
    meter: &mut ResourceMeter,
    budget: &str,
    mut on_each: F,
) -> Result<Option<String>>
where
    F: FnMut(&str, Option<&BashToolResult>, String) -> String,
{
    match bash_res {
        Ok(results) => {
            for (((cid, cmd, ..), raw_arg), (res_opt, out)) in batch.into_iter().zip(raw_args).zip(results) {
                let mut aborted = None;
                if res_opt.is_some() {
                    if let Some(pg) = plan_gate.as_mut() { pg.record_recon_exec(); }
                    breaker.record_progress();
                } else {
                    aborted = breaker.track_rejection("bash", &raw_arg, pending_redirect);
                }
                let final_out = on_each(&cmd, res_opt.as_ref(), out);
                transcript.sync_meter(meter);
                transcript.push_tagged_tool_output(&cid, &final_out, Some(meter))?;
                if aborted.is_some() { return Ok(aborted); }
            }
        }
        Err(e) => {
            for (cid, ..) in batch {
                transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}\n{budget}")))?;
            }
        }
    }
    Ok(None)
}

pub enum CommonToolOutcome {
    NotHandled,
    Handled { async_dispatched: bool },
    Aborted(String),
}

/// Dispatches shared tools across agents: `plan`, Turn-1/Turn-2 `PlanGate` check,
/// `mark_prunable`, `web_research_*`, and `schedule`.
#[allow(clippy::too_many_arguments)]
pub async fn dispatch_common_tool(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    gctx: &GuardContext,
    cid: &str,
    name: &str,
    args: &str,
    plan_gate: Option<&mut PlanGate>,
    breaker: &mut RejectedCallBreaker,
    pending_redirect: &mut Option<String>,
    receipt: Option<&mut AgentReceipt>,
    web: Option<&mut WebResearchManager>,
    sched: Option<&mut ScheduleManager>,
    transcript: &mut Transcript,
    meter: &mut ResourceMeter,
) -> Result<CommonToolOutcome> {
    if name == "plan" && let Some(pg) = plan_gate {
        let (ok, out) = pg.handle_plan_call(config, llm, gctx, args).await;
        if ok { breaker.record_progress(); }
        else if let Some(msg) = breaker.track_rejection("plan", args, pending_redirect) {
            transcript.sync_meter(meter);
            transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
            return Ok(CommonToolOutcome::Aborted(msg));
        }
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
        return Ok(CommonToolOutcome::Handled { async_dispatched: false });
    }
    if let Some(pg) = plan_gate.as_deref() && let Some(block_msg) = pg.check_tool_allowed(llm, name) {
        let aborted = breaker.track_rejection(name, args, pending_redirect);
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &block_msg, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if name == "mark_prunable" {
        let ack = apply_guarded_mark_prunable(agent, llm, transcript, cid, args);
        let aborted = if ack.starts_with("Blocked [") {
            breaker.track_rejection(name, args, pending_redirect)
        } else {
            breaker.record_progress();
            None
        };
        transcript.sync_meter(meter);
        transcript.push(ResponseItem::function_call_output(cid, format!("{ack}\n{}", meter.format())))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if crate::web_research::is_web_research_tool(name) {
        let (dispatched, out) = if let Some(w) = web {
            handle_web_research_call_guarded(agent, config, llm, gctx, w, name, args)
                .await
                .unwrap_or_else(|| (false, format!("Web research tool `{name}` failed.")))
        } else {
            (false, "Web research is disabled.".into())
        };
        let mut aborted = None;
        if dispatched {
            if let Some(r) = receipt { r.web_spawns += 1; }
            if let Some(pg) = plan_gate { pg.record_recon_exec(); }
            breaker.record_progress();
        } else if out.starts_with("Blocked [") {
            aborted = breaker.track_rejection(name, args, pending_redirect);
        }
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: dispatched }, CommonToolOutcome::Aborted));
    }
    if is_schedule_tool(name) && let Some(sc) = sched {
        let (out, dispatched, aborted) = match extract_json_value(args) {
            Ok(v) => {
                let gv = guard_schedule(agent, config, llm, gctx, &v).await;
                if gv.passed {
                    breaker.record_progress();
                    let o = sc.handle_tool_call(args);
                    let d = o.starts_with("ok");
                    (o, d, None)
                } else {
                    (gv.feedback, false, breaker.track_rejection(name, args, pending_redirect))
                }
            }
            Err(_) => ("Invalid JSON arguments.".into(), false, None),
        };
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: dispatched }, CommonToolOutcome::Aborted));
    }
    Ok(CommonToolOutcome::NotHandled)
}

pub fn push_web_notification(transcript: &mut Transcript, n: &ResearchNotification, suffix: &str, spill_dir: Option<&Path>) -> Result<()> {
    let status = if n.ok { "done" } else { "error" };
    let report = crate::tool_output::format_bounded_output(
        &n.report, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, spill_dir, "web_research", 0,
    );
    let body = if suffix.is_empty() {
        format!("[WebResearch {} {status}]:\n{report}", n.research_id)
    } else {
        format!("[WebResearch {} {status}]:\n{report}\n{suffix}", n.research_id)
    };
    transcript.push_user_stamped(&body, "web_research", now_unix_ms())
}

pub fn drain_web_notifications(web: &mut WebResearchManager, transcript: &mut Transcript, spill_dir: Option<&Path>) -> Result<()> {
    for n in web.drain_completed() { push_web_notification(transcript, &n, "", spill_dir)?; }
    Ok(())
}

pub enum AsyncWakeEvent {
    Web(ResearchNotification),
    Sched(ScheduleNotification),
}

pub async fn sleep_until_async_event(
    web: Option<&mut WebResearchManager>,
    sched: &mut ScheduleManager,
) -> Option<AsyncWakeEvent> {
    let web_active = web.as_ref().is_some_and(|w| w.active_count() > 0);
    let sched_active = sched.active_count() > 0;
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

pub fn push_async_wake_event(
    ev: AsyncWakeEvent,
    sched: &mut ScheduleManager,
    transcript: &mut Transcript,
    spill_dir: Option<&Path>,
) -> Result<()> {
    match ev {
        AsyncWakeEvent::Web(n) => {
            let _ = sched.notify_event("web_research");
            push_web_notification(transcript, &n, "", spill_dir)
        }
        AsyncWakeEvent::Sched(s) => transcript.push_user_stamped(&s.format_message(), "schedule", now_unix_ms()),
    }
}

pub fn flush_breaker_redirect(pending_redirect: Option<String>, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<()> {
    if let Some(redir) = pending_redirect {
        transcript.sync_meter(meter);
        transcript.push(ResponseItem::user(format!("{redir}\n{}", meter.format())))?;
    }
    Ok(())
}

/// Validates ledger metadata comments, compiles the Rust Probe, runs purity checks, and returns
/// `(ProbeSpec, source_text)` on success or a human-readable failure message for the agent.
pub async fn compile_and_validate_probe(
    config: &MochiConfig,
    probe_path: &Path,
    default_stem: &str,
    purity_remedy: &str,
) -> std::result::Result<(ProbeSpec, String), (String, String)> {
    let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or(default_stem);
    let src_read = fs::read_to_string(probe_path);
    let mut errs = match &src_read {
        Ok(src) => parse_probe_metadata_comments(src, stem).1,
        Err(e) => vec![format!("probe file '{}' not readable: {e}", probe_path.display())],
    };
    match load_rust_probe_async_with_spill(probe_path.to_path_buf(), config.workspace_dir.clone(), config.cache_dir.join("probe_bins"), Some(config.tool_outputs_dir())).await {
        Ok(new_spec) if errs.is_empty() => {
            if let Some(bin) = new_spec.probe_binary.as_deref() {
                let purity_errs = validate_rust_probe_purity(bin, &new_spec)
                    .await
                    .unwrap_or_else(|e| vec![format!("purity check error: {e:#}")]);
                if !purity_errs.is_empty() {
                    let short = purity_errs.join("; ");
                    let msg = format!("PROBE PURITY CHECK FAILED:\n- {}\n{purity_remedy}", purity_errs.join("\n- "));
                    return Err((short, msg));
                }
            }
            Ok((new_spec, src_read.unwrap_or_default()))
        }
        Ok(_) => {
            let short = errs.join("; ");
            let msg = format!(
                "LEDGER VALIDATION FAILED:\n- {}\nRequired header: `@id`, `@summary` (5-1000), `@rationale` (3-1000), `@context` (3-1000), `@stake` (1-10).",
                errs.join("\n- ")
            );
            Err((short, msg))
        }
        Err(e) => {
            let err_s = format!("{e:#}");
            errs.push(format!("compile/describe error: {err_s}"));
            Err((err_s.chars().take(400).collect(), format!("BUILD FAILED:\n- {}", errs.join("\n- "))))
        }
    }
}

pub fn reconcile_ledger_locked(config: &MochiConfig) {
    let probes_dir = config.probes_dir();
    let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| {
        Ok(LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?.0)
    });
}
