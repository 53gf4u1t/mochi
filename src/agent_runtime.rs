//! Shared agent-loop runtime primitives:
//! - `PlanGate`: Turn-1 mandatory `plan` gate + Turn-2 observed-facts revision gate (persists TOML).
//! - `RejectedCallBreaker`: global verbatim-rejected-call loop detector (`>=2` redirect, `>=6` abort).
//! - Shared turn execution, consecutive `bash` batching, common tool handling, and web-research draining.

use crate::{
    config::MochiConfig,
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta},
    freehand::{FreehandDriver, apply_guarded_mark_prunable, normalize_tool_calls},
    fs_util::atomic_write,
    ledger::{LivingLedger, load_probe_meta, parse_probe_metadata_comments},
    llm::{LlmClient, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest, TextDeltaCallback, ToolChoice, now_unix_ms},
    openai_types::ToolDefinition,
    probe::ProbeSpec,
    prompts::extract_json_value,
    rust_probe::{load_rust_probe_async_caged, validate_rust_probe_purity_caged},
    scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool},
    session::sanitize_slug,
    shell::{BashToolResult, default_cmd_timeout},
    tool_guard::{GuardAgent, GuardContext, guard_plan_with_prior, guard_schedule, record_stage1_block},
    transcript::{SelfPruneStats, Transcript},
    web_research::{ResearchNotification, WebResearchManager, handle_web_research_call_guarded, sleep_until_next_result},
};
use anyhow::Result;
use serde_json::Value;
use std::{fs, path::{Path, PathBuf}};

const TURN2_GATED_TOOLS: &[&str] = &["publish_probe", "done", "report_false_output_accepted", "report_broken_impl_accepted", "report_valid_output_rejected", "finalize_probe"];
const CONTEXT_GATE_MIN_LIVE_OUTPUTS: usize = 4;
const CONTEXT_GATE_MIN_RECLAIMABLE_TOKENS: usize = 6_000;
const CONTEXT_GATE_MIN_BUMP_TOKENS: usize = 24_000;
const CONTEXT_GATE_MAX_HEADERS: usize = 24;

/// Deterministic Stage-1 context-hygiene backstop gate (0ms, zero Decision calls).
#[derive(Debug, Clone)]
pub struct ContextGate { agent: GuardAgent, armed: bool, next_trigger_tokens: Option<usize> }

impl ContextGate {
    pub fn new(agent: GuardAgent) -> Self { Self { agent, armed: false, next_trigger_tokens: None } }
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_armed(&self) -> bool { self.armed }

    pub fn reset_after_compaction(&mut self) { self.armed = false; self.next_trigger_tokens = None; }

    pub fn before_llm_turn(&mut self, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<()> {
        if meter.live_outputs == 0 { self.armed = false; self.next_trigger_tokens = None; return Ok(()); }
        let base_gate = meter.context_gate_threshold();
        if meter.context_tokens < (base_gate * 7) / 8 { self.armed = false; self.next_trigger_tokens = None; return Ok(()); }
        let trigger = self.next_trigger_tokens.unwrap_or(base_gate);
        if !self.armed && meter.context_tokens >= trigger && transcript.pending_marked_count() == 0 {
            let (live_outputs, reclaimable_tok) = (meter.live_outputs, meter.live_output_tokens);
            if live_outputs >= CONTEXT_GATE_MIN_LIVE_OUTPUTS && reclaimable_tok >= CONTEXT_GATE_MIN_RECLAIMABLE_TOKENS {
                self.armed = true;
                let headers = transcript.live_call_headers();
                let shown = headers.len().min(CONTEXT_GATE_MAX_HEADERS);
                let mut body = format!(
                    "Context reached prune gate ({}/{} tok; {live_outputs} unmarked [cN], ~{reclaimable_tok} reclaimable tok).\nCall `mark_prunable` to tag finished, failed, or superseded [cN] turns (save durable facts in `note`, or pass `null`) before running more commands:\n",
                    meter.context_tokens, trigger
                );
                for h in headers.iter().take(shown) { body.push_str("- "); body.push_str(h); body.push('\n'); }
                if headers.len() > shown { body.push_str(&format!("- ... and {} more unmarked [cN] handles\n", headers.len() - shown)); }
                transcript.push_runtime_notice(EnvelopeEvent::ContextPressure, body.trim_end(), Some(meter.format()))?;
                transcript.sync_meter(meter);
            }
        }
        Ok(())
    }

    pub fn check_tool_allowed(&self, llm: &dyn LlmClient, tool_name: &str) -> Option<String> {
        if !self.armed || matches!(tool_name, "mark_prunable" | "done" | "publish_probe" | "finalize_probe" | "adjudicate_appeal" | "ask_question" | "report_false_output_accepted" | "report_broken_impl_accepted" | "report_valid_output_rejected" | "submit_appeal" | "commit_probe_plan" | "dispatch_direct_executor" | "review_direct_executor_failures" | "manage_extension") {
            return None;
        }
        let msg = format!("Blocked [context_prune_required]: Context reached the prune gate. Call `mark_prunable` first to tag finished, failed, or superseded [cN] handles (saving key paths/values in `note` or passing `null`) before calling `{tool_name}`.");
        Some(record_stage1_block(llm, self.agent, tool_name, "context_prune_required", msg, "context prune gate").feedback)
    }

    pub fn record_pruned(&mut self, meter: &ResourceMeter) {
        let was_armed = self.armed;
        self.armed = false;
        if !was_armed { return; }
        let (base_gate, cut) = (meter.context_gate_threshold(), meter.compaction_threshold().max(1));
        self.next_trigger_tokens = (meter.context_tokens >= base_gate).then(|| {
            let step = (((cut as f64) * 0.12) as usize).max(CONTEXT_GATE_MIN_BUMP_TOKENS).min(cut);
            meter.context_tokens.saturating_add(step).min(cut.saturating_add(1))
        });
    }
}

/// Closes remaining tool `call_id`s when an earlier tool in a batch terminates or returns early.
pub fn close_skipped_calls(remaining: &[(String, String, String)], reason: &str, transcript: &mut Transcript) -> Result<()> {
    for (cid, name, _) in remaining { transcript.push(ResponseItem::function_call_output(cid, format!("Skipped `{name}`: {reason}")))?; }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct PlanGate { agent: GuardAgent, plan_path: PathBuf, version: u32, recon_calls: usize, verified_revision: bool, prior_step_ids: std::collections::HashSet<String> }

impl PlanGate {
    pub fn new(agent: GuardAgent, scratchpad_dir: &Path, slug: &str) -> Self {
        let safe = sanitize_slug(slug);
        let stem = if safe.is_empty() { agent.as_str().to_string() } else { format!("{}_{}", agent.as_str(), safe) };
        Self { agent, plan_path: scratchpad_dir.join("plans").join(format!("{stem}.toml")), version: 0, recon_calls: 0, verified_revision: false, prior_step_ids: std::collections::HashSet::new() }
    }
    pub fn plan_path(&self) -> &Path { &self.plan_path }
    pub fn version(&self) -> u32 { self.version }
    pub fn record_recon_exec(&mut self) { self.recon_calls += 1; }
    pub fn needs_turn2_revision(&self) -> bool { self.version >= 1 && !self.verified_revision }
    pub fn check_tool_allowed(&self, llm: &dyn LlmClient, tool_name: &str) -> Option<String> {
        if matches!(tool_name, "plan" | "mark_prunable") { return None; }
        if self.version == 0 {
            return Some(record_stage1_block(llm, self.agent, tool_name, "plan_required", "Blocked [plan_required]: Submit and pass your structured plan via `plan` before using other tools.".into(), "pre-plan tool call").feedback);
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
            return (false, record_stage1_block(llm, self.agent, "plan", "no_recon_before_revision", "Blocked [no_recon_before_revision]: Execute your Batch-1 recon/repro via `bash` (or `web_research_spawn`) first so your Turn-2 plan revision is grounded in observed facts.".into(), "").feedback);
        }
        match guard_plan_with_prior(self.agent, config, llm, ctx, &parsed, is_revision, &self.prior_step_ids).await {
            Ok((mut plan, gv)) => {
                self.version += 1; plan.version = self.version;
                plan.prohibitions = ctx.active_prohibitions();
                for st in &plan.steps { self.prior_step_ids.insert(st.id.trim().to_string()); }
                if is_revision && !plan.known_facts.is_empty() { self.verified_revision = true; }
                let toml_text = plan.to_toml_string().unwrap_or_default();
                if let Err(e) = atomic_write(&self.plan_path, &toml_text) {
                    return (false, format!("Blocked [plan_write_error]: failed to save plan to `{}`: {e}", self.plan_path.display()));
                }
                let next_milestone = match self.agent {
                    GuardAgent::Specifier => "before writing your Probe folder or calling `publish_probe`",
                    GuardAgent::Exploiter => "before reporting loopholes or calling `finalize_probe`",
                    GuardAgent::SystemEnhancer => "before editing extensions or calling `done`",
                    _ => "before editing workspace files or calling `done`",
                };
                let note = if self.needs_turn2_revision() {
                    format!("Turn-1 plan approved. Execute Batch 1 recon/repro in parallel, then call `plan` again with observed `known_facts` {next_milestone}.")
                } else {
                    "Plan revision approved (all tools unlocked). Execute parallel batches and revise `plan` if new evidence disproves a hypothesis.".into()
                };
                let adv = gv.advisory_suffix();
                (true, format!("PLAN APPROVED (v{}, saved to `{}`)\nBatches: {}\n{note}{adv}\n\n```toml\n{toml_text}```", self.version, self.plan_path.display(), plan.batch_summary()))
            }
            Err(verdict) => (false, verdict.feedback),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BreakerAction { None, InjectRedirect(String), Abort(String) }

#[derive(Debug, Default, Clone)]
pub struct RejectedCallBreaker {
    recent_sigs: std::collections::VecDeque<(String, String)>,
    last_sig: Option<(String, String)>,
    consecutive_repeats: usize,
    consecutive_rejections: usize,
    last_bash_fail_sig: Option<String>,
    bash_fail_repeats: usize,
}

impl RejectedCallBreaker {
    pub fn record_progress(&mut self) {
        self.recent_sigs.clear();
        self.last_sig = None;
        self.consecutive_repeats = 0;
        self.consecutive_rejections = 0;
        self.last_bash_fail_sig = None;
        self.bash_fail_repeats = 0;
    }
    pub fn track_repeated_bash_failure(&mut self, sig: &str, pending_redirect: &mut Option<String>) -> Option<String> {
        if self.last_bash_fail_sig.as_deref() == Some(sig) {
            self.bash_fail_repeats += 1;
        } else {
            self.last_bash_fail_sig = Some(sig.to_string());
            self.bash_fail_repeats = 1;
        }
        if self.bash_fail_repeats >= 6 {
            Some(format!("aborted after {} identical failing `bash` calls without changing approach", self.bash_fail_repeats))
        } else if self.bash_fail_repeats >= 3 {
            *pending_redirect = Some(format!(
                "You ran the exact same failing `bash` command {} times with identical errors. Stop repeating it—inspect the error, change your command, or adjust your approach.",
                self.bash_fail_repeats
            ));
            None
        } else {
            None
        }
    }
    pub fn record_rejected(&mut self, tool: &str, raw_args: &str) -> BreakerAction {
        let norm = serde_json::from_str::<Value>(raw_args).ok().and_then(|v| serde_json::to_string(&v).ok()).unwrap_or_else(|| raw_args.trim().to_string());
        let sig = (tool.to_string(), norm);
        self.consecutive_rejections += 1;
        if self.last_sig.as_ref() == Some(&sig) {
            self.consecutive_repeats += 1;
        } else {
            let seen_recently = self.recent_sigs.iter().filter(|s| *s == &sig).count();
            self.last_sig = Some(sig.clone());
            self.consecutive_repeats = seen_recently + 1;
        }
        if self.recent_sigs.len() >= 8 { self.recent_sigs.pop_front(); }
        self.recent_sigs.push_back(sig);
        if self.consecutive_repeats >= 6 || self.consecutive_rejections >= 12 {
            BreakerAction::Abort(format!("aborted after {} repeated / {} consecutive rejected `{tool}` calls without corrective action", self.consecutive_repeats, self.consecutive_rejections))
        } else if self.consecutive_repeats >= 2 || self.consecutive_rejections >= 4 {
            let msg = if tool == "done" {
                format!("STOP calling `done`. Your last {} `done` calls were rejected with zero corrective actions in between. Read the rejection above and run `bash` NOW to fix the workspace deliverable or call `submit_appeal` for a genuine Probe defect.", self.consecutive_repeats)
            } else {
                format!(
                    "You repeated rejected `{tool}` calls ({} repeat(s), {} consecutive rejections). Stop replaying failed calls—change your arguments, address the block message, or switch approach/tool.",
                    self.consecutive_repeats, self.consecutive_rejections
                )
            };
            BreakerAction::InjectRedirect(msg)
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

#[allow(clippy::too_many_arguments)]
fn emit_gate_block(
    cid: &str, tool: &str, args: &str, block_msg: &str,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>,
    transcript: &mut Transcript, meter: &mut ResourceMeter,
) -> Result<Option<String>> {
    let aborted = breaker.track_rejection(tool, args, pending_redirect);
    transcript.sync_meter(meter);
    transcript.push_tagged_tool_output(cid, block_msg, Some(meter))?;
    Ok(aborted)
}

pub struct LlmTurnResult { pub resp: ModelResponse, pub calls: Vec<(String, String, String)>, pub pruned: Option<SelfPruneStats>, pub compacted: Option<usize> }

/// Records LLM usage/cost/cache stats, normalizes tool calls, and appends assistant items to `transcript`.
/// Drops dead outputs when truncated or when `require_tool` is true and no tool call was emitted so
/// preamble-only text turns never pollute transcript history and prime subsequent turns.
pub fn commit_llm_turn_output(
    transcript: &mut Transcript, meter: &mut ResourceMeter, pre_raw_est: usize,
    resp: &ModelResponse, model: &str, role: &str, require_tool: bool,
) -> Result<Vec<(String, String, String)>> {
    meter.record_api_usage(pre_raw_est, resp.input_tokens);
    meter.add_cost(resp.cost_usd);
    meter.add_cached_tokens(resp.cached_tokens);
    let eff_model = resp.effective_model(model);
    let (out_items, calls) = normalize_tool_calls(resp);
    let truncated_calls = resp.incomplete_reason.is_some()
        && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
    let final_calls = if truncated_calls || (require_tool && calls.is_empty()) {
        Vec::new()
    } else {
        transcript.extend_assistant_output(out_items, role, &eff_model)?;
        calls
    };
    transcript.sync_meter(meter);
    Ok(final_calls)
}

/// Runs one standard agent LLM turn: GC/compaction, meter sync, `llm.respond`, cost/cache tracking,
/// tool-call normalization, and assistant transcript recording.
#[allow(clippy::too_many_arguments)]
pub async fn run_llm_turn(
    drv: &FreehandDriver<'_>, transcript: &mut Transcript, meter: &mut ResourceMeter,
    context_gate: Option<&mut ContextGate>, llm: &dyn LlmClient, model: &str, instructions: &str,
    tools: &[ToolDefinition], tool_choice: ToolChoice, session_id: &str, role: &str, step: usize,
    on_delta: Option<TextDeltaCallback>,
) -> Result<LlmTurnResult> {
    meter.turn = step;
    let (pruned, compacted) = drv.maybe_gc_or_compact_for(transcript, meter, llm, role, session_id)?;
    transcript.sync_meter(meter);
    if let Some(cg) = context_gate {
        if compacted.is_some() { cg.reset_after_compaction(); }
        cg.before_llm_turn(transcript, meter)?;
    }
    let pre_raw_est = transcript.estimated_tokens();
    let mut req = ResponseRequest::new(model, transcript.input_items()).with_instructions(instructions).with_tools(tools, tool_choice).with_session_id(session_id);
    if let Some(cb) = on_delta { req = req.with_on_text_delta(cb); }
    let resp = llm.respond(req).await?;
    let calls = commit_llm_turn_output(transcript, meter, pre_raw_est, &resp, model, role, tool_choice == ToolChoice::Required)?;
    Ok(LlmTurnResult { resp, calls, pruned, compacted })
}

pub struct CollectedBashBatch { pub batch: Vec<(String, String, u64, String)>, pub raw_args: Vec<String>, pub aborted: Option<String> }

#[allow(clippy::too_many_arguments)]
pub fn collect_bash_batch(
    calls: &[(String, String, String)], idx: &mut usize, llm: &dyn LlmClient,
    mut plan_gate: Option<&PlanGate>, context_gate: Option<&ContextGate>,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>,
    transcript: &mut Transcript, meter: &mut ResourceMeter, budget: &str,
) -> Result<CollectedBashBatch> {
    let mut batch: Vec<(String, String, u64, String)> = Vec::new();
    let mut raw_args: Vec<String> = Vec::new();
    while *idx < calls.len() && calls[*idx].1 == "bash" {
        let (cid, _, args) = &calls[*idx]; *idx += 1;
        let block = context_gate.and_then(|cg| cg.check_tool_allowed(llm, "bash"))
            .or_else(|| plan_gate.as_mut().and_then(|pg| pg.check_tool_allowed(llm, "bash")));
        if let Some(block_msg) = block {
            let aborted = emit_gate_block(cid, "bash", args, &block_msg, breaker, pending_redirect, transcript, meter)?;
            if let Some(ref msg) = aborted {
                for (prev_cid, ..) in batch.drain(..) {
                    transcript.push(ResponseItem::function_call_output(prev_cid, format!("Skipped `bash`: {msg}")))?;
                }
                raw_args.clear();
                return Ok(CollectedBashBatch { batch, raw_args, aborted });
            }
            continue;
        }
        match extract_json_value(args) {
            Ok(v) => {
                batch.push((
                    cid.clone(), v.get("command").and_then(Value::as_str).unwrap_or("").to_string(),
                    v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout),
                    v.get("reason").and_then(Value::as_str).unwrap_or("").to_string(),
                ));
                raw_args.push(args.clone());
            }
            Err(_) => {
                let aborted = breaker.track_rejection("bash", args, pending_redirect);
                transcript.sync_meter(meter);
                transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                if let Some(ref msg) = aborted {
                    for (prev_cid, ..) in batch.drain(..) {
                        transcript.push(ResponseItem::function_call_output(prev_cid, format!("Skipped `bash`: {msg}")))?;
                    }
                    raw_args.clear();
                    return Ok(CollectedBashBatch { batch, raw_args, aborted });
                }
            }
        }
    }
    Ok(CollectedBashBatch { batch, raw_args, aborted: None })
}

#[allow(clippy::too_many_arguments)]
pub fn record_bash_batch_results<F: FnMut(&str, Option<&BashToolResult>, String) -> String>(
    batch: Vec<(String, String, u64, String)>, raw_args: Vec<String>,
    bash_res: Result<Vec<(Option<BashToolResult>, String)>>, mut plan_gate: Option<&mut PlanGate>,
    breaker: &mut RejectedCallBreaker, pending_redirect: &mut Option<String>,
    transcript: &mut Transcript, meter: &mut ResourceMeter, budget: &str, mut on_each: F,
) -> Result<Option<String>> {
    match bash_res {
        Ok(results) => {
            let mut first_abort: Option<String> = None;
            for (((cid, cmd, ..), raw_arg), (res_opt, out)) in batch.into_iter().zip(raw_args).zip(results) {
                if let Some(ref msg) = first_abort {
                    transcript.push(ResponseItem::function_call_output(cid, format!("Skipped `bash`: {msg}")))?;
                    continue;
                }
                let aborted = match res_opt.as_ref() {
                    Some(res) => {
                        if let Some(pg) = plan_gate.as_mut() { pg.record_recon_exec(); }
                        if res.exit_code == Some(0) && !res.timed_out && !res.sandbox_denied {
                            breaker.record_progress();
                            None
                        } else if res.sandbox_denied {
                            breaker.track_rejection("bash", &raw_arg, pending_redirect)
                        } else {
                            let err_sig = format!("{}|ec={:?}|to={}|err={}", cmd.trim(), res.exit_code, res.timed_out, res.stderr.chars().take(120).collect::<String>());
                            breaker.track_repeated_bash_failure(&err_sig, pending_redirect)
                        }
                    }
                    None => breaker.track_rejection("bash", &raw_arg, pending_redirect),
                };
                let final_out = on_each(&cmd, res_opt.as_ref(), out);
                transcript.sync_meter(meter);
                transcript.push_tagged_tool_output(&cid, &final_out, Some(meter))?;
                if aborted.is_some() { first_abort = aborted; }
            }
            if first_abort.is_some() { return Ok(first_abort); }
        }
        Err(e) => {
            let is_tamper = e.downcast_ref::<crate::freehand::ProbeTamperError>().is_some();
            for (cid, ..) in batch {
                transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}\n{budget}")))?;
            }
            if is_tamper { return Err(e); }
        }
    }
    Ok(None)
}

pub enum CommonToolOutcome { NotHandled, Handled { async_dispatched: bool }, Aborted(String) }

#[allow(clippy::too_many_arguments)]
pub async fn dispatch_common_tool(
    agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, gctx: &GuardContext,
    cid: &str, name: &str, args: &str, plan_gate: Option<&mut PlanGate>,
    context_gate: Option<&mut ContextGate>, breaker: &mut RejectedCallBreaker,
    pending_redirect: &mut Option<String>,
    web: Option<&mut WebResearchManager>, sched: Option<&mut ScheduleManager>,
    transcript: &mut Transcript, meter: &mut ResourceMeter,
) -> Result<CommonToolOutcome> {
    if name == "mark_prunable" {
        let outcome = apply_guarded_mark_prunable(agent, llm, transcript, cid, args);
        transcript.sync_meter(meter);
        let aborted = if !outcome.accepted {
            breaker.track_rejection(name, args, pending_redirect)
        } else {
            if let Some(cg) = context_gate { cg.record_pruned(meter); }
            None
        };
        transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{}", outcome.message, meter.format())))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if let Some(cg) = context_gate.as_deref() && let Some(msg) = cg.check_tool_allowed(llm, name) {
        let aborted = emit_gate_block(cid, name, args, &msg, breaker, pending_redirect, transcript, meter)?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if name == "plan" && let Some(pg) = plan_gate {
        let (ok, out) = pg.handle_plan_call(config, llm, gctx, args).await;
        let aborted = if ok { breaker.record_progress(); None } else { breaker.track_rejection("plan", args, pending_redirect) };
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if let Some(pg) = plan_gate.as_deref() && let Some(msg) = pg.check_tool_allowed(llm, name) {
        let aborted = emit_gate_block(cid, name, args, &msg, breaker, pending_redirect, transcript, meter)?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: false }, CommonToolOutcome::Aborted));
    }
    if crate::web_research::is_web_research_tool(name) {
        let outcome = if let Some(w) = web {
            handle_web_research_call_guarded(agent, config, llm, gctx, w, name, args).await.unwrap_or_else(|| crate::web_research::WebResearchCallOutcome {
                dispatched: false, blocked: false, output: format!("Web research tool `{name}` failed."),
            })
        } else {
            crate::web_research::WebResearchCallOutcome { dispatched: false, blocked: false, output: "Web research is disabled.".into() }
        };
        let aborted = if outcome.dispatched {
            if let Some(pg) = plan_gate { pg.record_recon_exec(); }
            breaker.record_progress(); None
        } else if outcome.blocked { breaker.track_rejection(name, args, pending_redirect) } else { None };
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &outcome.output, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: outcome.dispatched }, CommonToolOutcome::Aborted));
    }
    if is_schedule_tool(name) && let Some(sc) = sched {
        let (out, dispatched, aborted) = match extract_json_value(args) {
            Ok(v) => {
                let gv = guard_schedule(agent, llm, &v);
                if gv.passed { let (d, o) = sc.handle_tool_call_typed(args); (o, d, None) }
                else { (gv.feedback, false, breaker.track_rejection(name, args, pending_redirect)) }
            }
            Err(_) => ("Invalid JSON arguments.".into(), false, breaker.track_rejection(name, args, pending_redirect)),
        };
        transcript.sync_meter(meter);
        transcript.push_tagged_tool_output(cid, &out, Some(meter))?;
        return Ok(aborted.map_or(CommonToolOutcome::Handled { async_dispatched: dispatched }, CommonToolOutcome::Aborted));
    }
    Ok(CommonToolOutcome::NotHandled)
}

pub fn push_web_notification(transcript: &mut Transcript, n: &ResearchNotification, suffix: &str, spill_dir: Option<&Path>) -> Result<()> {
    let status = if n.ok { "done" } else { "error" };
    let report = crate::tool_output::format_bounded_output(&n.report, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, spill_dir, "web_research", 0);
    let body = if suffix.is_empty() { format!("[WebResearch {} {status}]:\n{report}", n.research_id) } else { format!("[WebResearch {} {status}]:\n{report}\n{suffix}", n.research_id) };
    transcript.push_envelope(Entity::WebResearchAgent, EnvelopeEvent::WebResearchReport, &body, EnvelopeMeta::default(), now_unix_ms())
}

pub fn drain_web_notifications(web: &mut WebResearchManager, transcript: &mut Transcript, spill_dir: Option<&Path>) -> Result<()> {
    for n in web.drain_completed() { push_web_notification(transcript, &n, "", spill_dir)?; }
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
        AsyncWakeEvent::Web(n) => { let _ = sched.notify_event("web_research"); push_web_notification(transcript, &n, "", spill_dir) }
        AsyncWakeEvent::Sched(s) => transcript.push_runtime_notice(EnvelopeEvent::ScheduleFired, &s.format_message(), None),
    }
}

pub fn flush_breaker_redirect(pending_redirect: Option<String>, transcript: &mut Transcript, meter: &mut ResourceMeter) -> Result<()> {
    if let Some(redir) = pending_redirect {
        transcript.sync_meter(meter);
        transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, &redir, Some(meter.format()))?;
    }
    Ok(())
}

pub async fn compile_and_validate_probe(config: &MochiConfig, probe_path: &Path, default_stem: &str, purity_remedy: &str) -> std::result::Result<(ProbeSpec, String), (String, String)> {
    let (probe_dir, rs_path) = match crate::rust_probe::resolve_probe_dir_and_rs(probe_path) {
        Ok(pair) => pair,
        Err(e) => return Err((e.to_string(), format!("INVALID PROBE LAYOUT: {e}"))),
    };
    let stem = probe_dir.file_name().and_then(|s| s.to_str()).unwrap_or(default_stem);
    let src_read = fs::read_to_string(&rs_path);
    let has_meta = load_probe_meta(&probe_dir).ok().flatten().is_some();
    let mut errs = match &src_read {
        Ok(_) if has_meta => Vec::new(),
        Ok(src) => parse_probe_metadata_comments(src, stem).1,
        Err(e) => vec![format!("probe source '{}' not readable: {e}", rs_path.display())],
    };
    match load_rust_probe_async_caged(probe_dir.clone(), config.cache_dir.join("probe_bins"), Some(config.tool_outputs_dir()), config.sandbox_enabled).await {
        Ok(new_spec) if errs.is_empty() => {
            if let Err(e) = crate::rust_probe::validate_probe_private_coverage(&new_spec, &probe_dir) {
                let msg = format!("{e:#}");
                return Err((msg.chars().take(240).collect(), format!("MISSING PRIVATE COVERAGE:\n- {msg}")));
            }
            if let Some(bin) = new_spec.probe_binary.as_deref() {
                let purity_errs = validate_rust_probe_purity_caged(bin, &new_spec, config.sandbox_enabled).await.unwrap_or_else(|e| vec![format!("purity check error: {e:#}")]);
                if !purity_errs.is_empty() {
                    return Err((purity_errs.join("; "), format!("PROBE PURITY CHECK FAILED:\n- {}\n{purity_remedy}", purity_errs.join("\n- "))));
                }
            }
            if let Err(e) = crate::rust_probe::resolve_probe_adapter_cmd(&new_spec) {
                let msg = format!("{e:#}");
                return Err((msg.chars().take(240).collect(), format!("MISSING OR INVALID ADAPTER:\n- {msg}\nVerify your Adapter + Probe end-to-end via `mochi probe run` before publishing.")));
            }
            if let Err(e) = crate::rust_probe::validate_adapter_portability(&probe_dir, &config.workspace_dir) {
                let msg = format!("{e:#}");
                return Err((msg.chars().take(240).collect(), format!("NON-PORTABLE ADAPTER:\n- {msg}")));
            }
            Ok((new_spec, src_read.unwrap_or_default()))
        }
        Ok(_) => Err((errs.join("; "), format!("LEDGER VALIDATION FAILED:\n- {}\nProvide `meta.json` or `//! @id:` + `//! @summary:` (5-1000 chars) header.", errs.join("\n- ")))),
        Err(e) => {
            let err_s = format!("{e:#}"); errs.push(format!("compile/describe error: {err_s}"));
            Err((err_s.chars().take(400).collect(), format!("BUILD FAILED:\n- {}", errs.join("\n- "))))
        }
    }
}

pub fn reconcile_ledger_locked(config: &MochiConfig) {
    let probes_dir = config.probes_dir();
    if let Err(e) = LivingLedger::update_locked(&config.ledger_path(), |prev| Ok(LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?.0)) {
        crate::system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), crate::system_log::SystemEventKind::ProbeEvent {
            probe_name: "ledger".into(), phase: "reconcile_error".into(), passed: Some(false), version: None, duration_ms: 0, detail: e.to_string(),
        });
    }
}
