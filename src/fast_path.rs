use crate::{
    agent_runtime::{RejectedCallBreaker, reconcile_ledger_locked}, cache::SpecCache, config::MochiConfig,
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel, render_envelope}, freehand::normalize_tool_calls,
    ledger::{LivingLedger, ProbeRunSnapshot}, llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice, now_unix_ms},
    openai_types::ToolDefinition, probe::{ProbeReport, ProbeSpec}, probe_hub::{ProbeHub, ProbePlanItem}, probe_runner::ProbeRunner,
    prompts::{envelope_protocol_rule, extract_json_value, iterative_pacing_rule, peers_legend, reactive_tool_execution_rule, ste100_style_rule},
    protocol::{DELEGATION_REQUIRED_KEYS, DelegationPacket, delegation_schema_properties_for}, rust_probe::discover_probes_in_dir,
    sandbox::{PermissionApprover, SandboxPolicy}, session::sanitize_slug,
    shell::{MAX_BATCH_CONCURRENCY, default_cmd_timeout, run_bash_parallel_sandboxed, run_bash_sandboxed},
    system_log::{self, SystemEventKind}, tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_bash, guard_done},
    tools::{bash_tool, probe_plan_item_schema},
    worktree::{WorktreeGuard, ensure_workspace_git_repo, is_git_workspace, resolve_repo_root, run_git, stage_and_commit_if_dirty},
};
use anyhow::{Context, Result, anyhow};
use futures::future::join_all;
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashMap, HashSet}, fs, path::PathBuf, process::Command, sync::{Arc, atomic::{AtomicU64, Ordering}}};

static FAST_WT_SEQ: AtomicU64 = AtomicU64::new(0);

pub enum FastPathOutcome {
    CleanPass { summary: String, probes: Vec<(PathBuf, ProbeSpec)> },
    Regressions { blackbox_report: String, failing_probes: Vec<String> },
}

/// Isolated git-worktree session for Companion's fast path on small/localized changes.
pub struct FastPathSession {
    base_config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    approver: Option<Arc<dyn PermissionApprover>>,
    guard: WorktreeGuard,
    work_dir: PathBuf,
    before: BTreeMap<String, ProbeRunSnapshot>,
    updated_probes: HashSet<String>,
    exec_hist: Vec<ResponseItem>,
    last_exec_summary: String,
    contract_toml: String,
    prohibitions: Vec<String>,
    receipt: AgentReceipt,
}

impl FastPathSession {
    pub async fn start(
        base_config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        approver: Option<Arc<dyn PermissionApprover>>,
        packet: &DelegationPacket,
    ) -> Result<(Self, FastPathOutcome)> {
        let (pdir, wdir, cdir) = (base_config.probes_dir(), base_config.workspace_dir.clone(), base_config.cache_dir.join("probe_bins"));
        let existing = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir)).await.context("discover probes panicked")??;
        if existing.is_empty() {
            return Err(anyhow!("Fast path is forbidden when no Probes exist yet; use `commit_probe_plan` first."));
        }
        let ws_clone = base_config.workspace_dir.clone();
        let (repo_root, rel_subdir, is_git) = tokio::task::spawn_blocking(move || {
            let _ = ensure_workspace_git_repo(&ws_clone);
            let (r, rel) = resolve_repo_root(&ws_clone);
            let ok = is_git_workspace(&r);
            (r, rel, ok)
        }).await.context("git check panicked")?;
        if !is_git {
            return Err(anyhow!("Fast path requires a git repository with a valid HEAD commit for branch isolation; use `commit_probe_plan` instead."));
        }

        let prev_ledger = LivingLedger::load(base_config.ledger_path()).unwrap_or_default();
        let (mut ledger, _) = LivingLedger::reconcile_from_probes_dir(&base_config.probes_dir(), &prev_ledger).unwrap_or((prev_ledger, Vec::new()));
        let missing: Vec<ProbeSpec> = existing.iter().map(|(_, s)| s.clone()).filter(|s| !ledger.probe_results.contains_key(&s.name)).collect();
        if !missing.is_empty() {
            let runner = ProbeRunner::new(SpecCache::open(&base_config.cache_dir)?, &base_config.workspace_dir)
                .with_adapters_dir(base_config.adapters_dir())
                .with_tool_outputs_dir(base_config.tool_outputs_dir())
                .with_sandbox_enabled(base_config.sandbox_enabled)
                .with_reveal_probe_paths(false);
            let base_reports = runner.run_many(&missing, None, MAX_BATCH_CONCURRENCY).await?;
            for r in &base_reports { ledger.record_probe_report(r); }
            let _ = LivingLedger::record_reports_to_file(&base_config.ledger_path(), &base_config.probes_dir(), &base_reports);
        }
        let before = ledger.probe_results.clone();

        fs::create_dir_all(base_config.worktrees_dir())?;
        let seq = FAST_WT_SEQ.fetch_add(1, Ordering::Relaxed);
        let conv = sanitize_slug(base_config.conversation_id.as_deref().unwrap_or("local"));
        let branch = format!("mochi/fast-{}-{}-{seq}", &conv[..conv.len().min(12)], std::process::id());
        let wt_path = base_config.worktrees_dir().join(format!("fast-{}-{seq}", std::process::id()));
        let (rr, br, wt) = (repo_root.clone(), branch.clone(), wt_path.clone());
        tokio::task::spawn_blocking(move || run_git(&rr, &["worktree", "add", "-b", &br, &wt.to_string_lossy(), "HEAD"])).await.context("git worktree add panicked")??;
        let work_dir = if rel_subdir.as_os_str().is_empty() { wt_path.clone() } else { wt_path.join(&rel_subdir) };
        let contract_toml = packet.to_toml_string().unwrap_or_default();

        let mut sess = Self {
            base_config, llm, approver, guard: WorktreeGuard::new(repo_root, wt_path, Some(branch)),
            work_dir, before, updated_probes: HashSet::new(), exec_hist: Vec::new(),
            last_exec_summary: String::new(), contract_toml: contract_toml.clone(),
            prohibitions: packet.boundaries.prohibitions.clone(), receipt: AgentReceipt::default(),
        };
        sess.run_executor_pass(&format!("Apply this localized change in `{}` and call `done(summary, reason)`:\n```toml\n{contract_toml}```", sess.work_dir.display())).await?;
        let outcome = sess.verify_suite().await?;
        Ok((sess, outcome))
    }

    pub async fn apply_review(&mut self, accept_update_probes: Vec<ProbePlanItem>, reject_feedback: Option<&str>) -> Result<FastPathOutcome> {
        if !accept_update_probes.is_empty() {
            let mut pure_cfg = self.base_config.clone();
            pure_cfg.max_hardening_rounds = 0;
            for item in &accept_update_probes { self.updated_probes.insert(item.probe_name.clone()); }
            let hub = ProbeHub::spawn_from_plan(pure_cfg, Arc::clone(&self.llm), accept_update_probes);
            hub.wait_initial_probes().await?;
            reconcile_ledger_locked(&self.base_config);
        }
        if let Some(fb) = reject_feedback.map(str::trim).filter(|s| !s.is_empty()) {
            self.run_executor_pass(&format!("Your change broke existing Probe requirement(s) that STILL HOLD. Fix your implementation (and Adapter if needed), then call `done(summary, reason)`:\n{fb}")).await?;
        }
        self.verify_suite().await
    }

    fn guard_ctx(&self) -> GuardContext {
        GuardContext {
            contract_toml: self.contract_toml.clone(), prohibitions: self.prohibitions.clone(),
            receipt: Some(self.receipt.clone()), ..Default::default()
        }
    }

    async fn run_executor_pass(&mut self, prompt: &str) -> Result<()> {
        let mut wt_cfg = self.base_config.clone();
        wt_cfg.workspace_dir = self.work_dir.clone();
        let policy = SandboxPolicy::from_config(&wt_cfg).with_extensions_from_config(&wt_cfg, true).with_hidden_paths([self.base_config.probes_dir()]);
        let sys = format!(
            "You are Mochi's FastPathExecutor in an isolated branch (`{}`). Apply the localized TOML DelegationPacket cleanly and call `done`. Probes are hidden/read-only; Mochi reruns the full suite after `done`. Reuse proven helpers and keep commands token-efficient.\n{}\n{}\n{}\n{}\n{}",
            self.work_dir.display(),
            peers_legend(Entity::FastPathExecutor),
            envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::FastPathExecutor }),
            iterative_pacing_rule(), reactive_tool_execution_rule(true, false), ste100_style_rule(80, None),
        );
        let tools = fast_executor_tools();
        let sid = self.base_config.session_id("executor", "fast_path");
        let max_steps = if self.base_config.max_executor_turns == 0 { usize::MAX } else { self.base_config.max_executor_turns };
        let mut meter = ResourceMeter::new(self.base_config.max_executor_turns, self.base_config.effective_context_budget(None));
        let mut consecutive_rejected_done = 0usize;
        let mut breaker = RejectedCallBreaker::default();
        let now = now_unix_ms();
        let ch = ReplyChannel::RuntimeToolsOnly { recipient: Entity::FastPathExecutor };
        self.exec_hist.push(ResponseItem::user(render_envelope(
            Entity::Companion, EnvelopeEvent::Delegation, ch, prompt,
            &EnvelopeMeta { meter: Some(meter.format()), ..Default::default() }, now, now,
        )));

        for step in 1..=max_steps {
            meter.turn = step;
            meter.context_tokens = self.exec_hist.iter().map(ResponseItem::estimated_tokens).sum();
            let reply = self.llm.respond(
                ResponseRequest::new(&self.base_config.executor_model, &self.exec_hist).with_instructions(&sys).with_tools(&tools, ToolChoice::Auto).with_session_id(&sid),
            ).await?;
            meter.add_cost(reply.cost_usd);
            meter.add_cached_tokens(reply.cached_tokens);
            let (out_items, mut calls) = normalize_tool_calls(&reply, "fast_exec", step);
            self.exec_hist.extend(out_items);
            calls.sort_by_key(|(_, n, _)| u8::from(n == "done"));
            if calls.is_empty() {
                let t = now_unix_ms();
                self.exec_hist.push(ResponseItem::user(render_envelope(
                    Entity::MochiRuntime, EnvelopeEvent::RuntimeNotice, ch, "Call `bash` or `done`.",
                    &EnvelopeMeta { meter: Some(meter.format()), ..Default::default() }, t, t,
                )));
                continue;
            }
            let (mut idx, mut pending_redirect) = (0usize, None::<String>);
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let (mut batch, mut raw_args) = (Vec::new(), Vec::new());
                    while idx < calls.len() && calls[idx].1 == "bash" {
                        let v = extract_json_value(&calls[idx].2).unwrap_or_else(|_| json!({}));
                        batch.push((
                            calls[idx].0.clone(),
                            v.get("command").and_then(Value::as_str).unwrap_or("").to_string(),
                            v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout),
                            v.get("reason").and_then(Value::as_str).unwrap_or("").to_string(),
                        ));
                        raw_args.push(calls[idx].2.clone());
                        idx += 1;
                    }
                    let gctx = self.guard_ctx();
                    let verdicts = join_all(batch.iter().map(|(_, cmd, tsec, reason)| {
                        guard_bash(GuardAgent::FastPathExecutor, &self.base_config, self.llm.as_ref(), &gctx, cmd, *tsec, reason)
                    })).await;
                    let (mut allowed_idx, mut allowed_cmds, mut final_outs) = (Vec::new(), Vec::new(), vec![None::<String>; batch.len()]);
                    for (i, v) in verdicts.into_iter().enumerate() {
                        if v.passed {
                            allowed_idx.push(i);
                            allowed_cmds.push((batch[i].1.clone(), batch[i].2));
                            breaker.record_progress();
                        } else {
                            if let Some(msg) = breaker.track_rejection("bash", &raw_args[i], &mut pending_redirect) {
                                return Err(anyhow!("FastPathExecutor {msg}"));
                            }
                            final_outs[i] = Some(v.feedback);
                        }
                    }
                    if !allowed_cmds.is_empty() {
                        let exec_res = if allowed_cmds.len() == 1 {
                            vec![run_bash_sandboxed(&self.work_dir, &allowed_cmds[0].0, allowed_cmds[0].1, self.base_config.max_timeout_sec, &policy, self.approver.as_deref()).await]
                        } else {
                            match run_bash_parallel_sandboxed(&self.work_dir, &allowed_cmds, self.base_config.max_timeout_sec, &policy, self.approver.clone()).await {
                                Ok(rs) => rs.into_iter().map(Ok).collect(),
                                Err(e) => (0..allowed_cmds.len()).map(|_| Err(anyhow!("{e}"))).collect(),
                            }
                        };
                        for (orig_i, res) in allowed_idx.into_iter().zip(exec_res) {
                            final_outs[orig_i] = Some(match res {
                                Ok(r) => {
                                    consecutive_rejected_done = 0;
                                    let txt = r.format_compact();
                                    self.receipt.record_bash(&r.command, r.exit_code);
                                    system_log::emit(self.base_config.project_id.as_deref(), self.base_config.conversation_id.as_deref(), SystemEventKind::ToolExec {
                                        agent: GuardAgent::FastPathExecutor.as_str().into(), tool: "bash".into(), call_id: batch[orig_i].0.clone(),
                                        ok: r.exit_code == Some(0) && !r.timed_out, duration_ms: r.elapsed_ms as u64, out_chars: txt.len(), withheld_budget: r.withheld_budget,
                                    });
                                    txt
                                }
                                Err(e) => format!("bash error: {e}"),
                            });
                        }
                    }
                    for ((cid, ..), out) in batch.into_iter().zip(final_outs) {
                        meter.context_tokens = self.exec_hist.iter().map(ResponseItem::estimated_tokens).sum();
                        self.exec_hist.push(ResponseItem::function_call_output(cid, format!("{}\n{}", out.unwrap_or_default(), meter.format())));
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                let v = extract_json_value(args).unwrap_or_else(|_| json!({}));
                if name == "done" {
                    let (summary, reason) = (v.get("summary").and_then(Value::as_str).unwrap_or(""), v.get("reason").and_then(Value::as_str).unwrap_or(""));
                    let git_st = Command::new("git").arg("-C").arg(&self.work_dir).args(["status", "--short"]).output()
                        .map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
                    let gctx = self.guard_ctx();
                    let gv = guard_done(GuardAgent::FastPathExecutor, &self.base_config, self.llm.as_ref(), &gctx, summary, reason, &git_st).await;
                    if !gv.passed {
                        consecutive_rejected_done += 1;
                        let fb = if consecutive_rejected_done >= 2 {
                            format!("REPEATED REJECTION #{consecutive_rejected_done}: You called `done` {consecutive_rejected_done} times without running `bash`.\n{}", gv.feedback)
                        } else { gv.feedback.clone() };
                        self.exec_hist.push(ResponseItem::function_call_output(cid, format!("{fb}\n{}", meter.format())));
                        if consecutive_rejected_done >= 6 {
                            return Err(anyhow!("Fast-Path Executor repeated rejected `done` {consecutive_rejected_done} consecutive times without taking corrective action (last rejection: {})", gv.feedback));
                        }
                        if consecutive_rejected_done >= 2 {
                            let t = now_unix_ms();
                            self.exec_hist.push(ResponseItem::user(render_envelope(
                                Entity::MochiRuntime, EnvelopeEvent::RuntimeNotice, ch,
                                "STOP calling `done`. Run `bash` NOW to fix the rejection above before calling `done` again.",
                                &EnvelopeMeta { meter: Some(meter.format()), ..Default::default() }, t, t,
                            )));
                        }
                        continue;
                    }
                    self.last_exec_summary = summary.to_string();
                    self.exec_hist.push(ResponseItem::function_call_output(cid, "Recorded; running Probe suite verification."));
                    for (rem_cid, ..) in &calls[idx..] {
                        self.exec_hist.push(ResponseItem::function_call_output(rem_cid, "Skipped — earlier `done` call already completed this pass."));
                    }
                    return Ok(());
                }
                self.exec_hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{name}`.")));
            }
            if let Some(redir) = pending_redirect {
                let t = now_unix_ms();
                self.exec_hist.push(ResponseItem::user(render_envelope(
                    Entity::MochiRuntime, EnvelopeEvent::RuntimeNotice, ch, &redir,
                    &EnvelopeMeta { meter: Some(meter.format()), ..Default::default() }, t, t,
                )));
            }
        }
        Err(anyhow!("Fast-Path Executor reached configured turn limit ({max_steps}) without calling `done`."))
    }

    async fn verify_suite(&mut self) -> Result<FastPathOutcome> {
        let (pdir, wdir, cdir) = (self.base_config.probes_dir(), self.work_dir.clone(), self.base_config.cache_dir.join("probe_bins"));
        let loaded = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir)).await.context("discover probes panicked")??;
        let specs: Vec<ProbeSpec> = loaded.iter().map(|(_, s)| s.clone()).collect();
        let runner = ProbeRunner::new(SpecCache::open(&self.base_config.cache_dir)?, &self.work_dir)
            .with_adapters_dir(self.base_config.adapters_dir())
            .with_tool_outputs_dir(self.base_config.tool_outputs_dir())
            .with_sandbox_enabled(self.base_config.sandbox_enabled)
            .with_reveal_probe_paths(false);
        let after_reports = runner.run_many(&specs, None, MAX_BATCH_CONCURRENCY).await?;
        let ledger = LivingLedger::load(self.base_config.ledger_path()).unwrap_or_default();
        let (failing_probes, blackbox_report) = diff_regressions(&self.before, &self.updated_probes, &after_reports, &ledger);
        if failing_probes.is_empty() {
            self.merge_and_finalize(&after_reports).await?;
            return Ok(FastPathOutcome::CleanPass { summary: self.last_exec_summary.clone(), probes: loaded });
        }
        Ok(FastPathOutcome::Regressions { blackbox_report, failing_probes })
    }

    async fn merge_and_finalize(&mut self, after_reports: &[ProbeReport]) -> Result<()> {
        let (br, wt_path, repo_root) = (self.guard.branch.clone().unwrap_or_default(), self.guard.path.clone(), self.guard.repo_root.clone());
        let msg = format!("mochi: fast-path {}", self.last_exec_summary.chars().take(60).collect::<String>());
        tokio::task::spawn_blocking(move || -> Result<()> {
            stage_and_commit_if_dirty(&wt_path, &msg)?;
            let out = Command::new("git").arg("-C").arg(&repo_root)
                .args(["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "merge", "--no-ff", "--no-edit", &br])
                .output().context("git merge fast-path branch")?;
            if !out.status.success() {
                let _ = run_git(&repo_root, &["merge", "--abort"]);
                return Err(anyhow!("Fast-path branch `{br}` had a git merge conflict: {}", String::from_utf8_lossy(&out.stderr).trim()));
            }
            Ok(())
        }).await.context("fast-path git merge panicked")??;
        let _ = LivingLedger::record_reports_to_file(&self.base_config.ledger_path(), &self.base_config.probes_dir(), after_reports);
        self.guard.remove_now_async().await;
        Ok(())
    }
}

pub fn direct_executor_tools() -> Vec<ToolDefinition> {
    let mut dispatch_props = delegation_schema_properties_for(Entity::FastPathExecutor);
    dispatch_props.insert("summary".into(), json!({ "type": "string", "description": "Concise 1-line summary of the localized edit." }));
    let mut dispatch_req = vec!["summary"];
    dispatch_req.extend_from_slice(DELEGATION_REQUIRED_KEYS);
    vec![
        ToolDefinition::function(
            "dispatch_direct_executor",
            "Send a localized edit brief directly to FastPathExecutor ONLY when existing Probes already cover invariants.",
            json!({ "type": "object", "properties": Value::Object(dispatch_props), "required": dispatch_req, "additionalProperties": false }),
        ),
        ToolDefinition::function(
            "review_direct_executor_failures",
            "Triage newly failing Probes after `dispatch_direct_executor` (update superseded Probes, send regression feedback, or abort).",
            json!({
                "type": "object",
                "properties": {
                    "accept_update_probes": { "type": "array", "description": "Probes genuinely superseded by the new user request (pass [] if none).", "items": probe_plan_item_schema() },
                    "reject_feedback": { "type": ["string", "null"], "description": "Failing behavioral requirements that still hold (pass literal JSON null if none)." },
                    "abort_to_full_spec": { "type": "boolean", "description": "True to discard fast-path branch and use `commit_probe_plan`, false otherwise." },
                    "reason": { "type": "string", "description": "Why each failing Probe is superseded vs a genuine regression." }
                },
                "required": ["accept_update_probes", "reject_feedback", "abort_to_full_spec", "reason"],
                "additionalProperties": false
            }),
        ),
    ]
}

fn fast_executor_tools() -> Vec<ToolDefinition> {
    vec![
        bash_tool(),
        ToolDefinition::function(
            "done",
            "Finish localized edit and trigger full Probe suite verification.",
            json!({
                "type": "object",
                "properties": {
                    "summary": { "type": "string", "description": "Concise summary of the localized change." },
                    "reason": { "type": "string", "description": "Why the change is verified and workspace is clean." }
                },
                "required": ["summary", "reason"],
                "additionalProperties": false
            }),
        ),
    ]
}

fn diff_regressions(before: &BTreeMap<String, ProbeRunSnapshot>, updated: &HashSet<String>, after: &[ProbeReport], ledger: &LivingLedger) -> (Vec<String>, String) {
    let (mut failing, mut lines) = (Vec::new(), Vec::new());
    for r in after {
        let (prev, was_updated) = (before.get(&r.probe_name), updated.contains(&r.probe_name));
        let req_meta: HashMap<&str, &str> = ledger.requirements.iter()
            .filter(|q| q.probe_name.as_deref() == Some(r.probe_name.as_str()))
            .map(|q| (q.id.as_str(), q.summary.as_str())).collect();
        let mut regressed = Vec::new();
        for o in &r.outcomes {
            if o.passed && !o.escalated { continue; }
            if prev.and_then(|s| s.requests.get(&o.request_id)).map(|x| x.passed).unwrap_or(true) || was_updated {
                regressed.push(format!("  - request `{}`: FAIL ({})", o.request_id, o.summary.chars().take(180).collect::<String>()));
            }
        }
        if !r.cleanup_ok { regressed.push(format!("  - cleanup: FAIL ({})", r.cleanup_error.as_deref().unwrap_or("error"))); }
        if !regressed.is_empty() {
            failing.push(r.probe_name.clone());
            lines.push(format!("Probe `{}` ({}):\n{}", r.probe_name, req_meta.values().next().copied().unwrap_or("Probe requirement"), regressed.join("\n")));
        }
    }
    let report = format!("Fast-Path Executor finished, but {} Probe(s) now FAIL compared to BEFORE baseline:\n{}\nCall `review_direct_executor_failures` with concrete `reason`.", failing.len(), lines.join("\n"));
    (failing, report)
}
