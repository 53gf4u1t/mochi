use crate::{
    agent_bridge::{AgentBridge, BridgeRole},
    agent_runtime::{
        CommonToolOutcome, ContextGate, RejectedCallBreaker, close_skipped_calls, collect_bash_batch,
        dispatch_common_tool, flush_breaker_redirect, reconcile_ledger_locked, record_bash_batch_results, run_llm_turn,
    },
    cache::SpecCache, config::MochiConfig,
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel},
    ext_router::AgentRole, ext_runtime::AgentExtensions, freehand::FreehandDriver,
    ledger::{LivingLedger, ProbeRunSnapshot}, llm::{LlmClient, ResourceMeter, ResponseItem, ToolChoice, now_unix_ms},
    openai_types::ToolDefinition, probe::{CheckKind, ProbeReport, ProbeSpec, SubjectiveEvaluator}, probe_hub::{ProbeHub, ProbePlanItem}, probe_runner::ProbeRunner,
    prompts::{envelope_protocol_rule, extract_json_value, freehand_pruning_rule, iterative_pacing_rule, peers_legend, reactive_tool_execution_rule, ste100_style_rule},
    protocol::{DELEGATION_REQUIRED_KEYS, DelegationPacket, delegation_schema_properties_for}, rust_probe::discover_probes_in_dir_caged,
    sandbox::{PermissionApprover, SandboxPolicy}, session::sanitize_slug, shell::MAX_BATCH_CONCURRENCY,
    tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_done},
    tools::{bash_tool, mark_prunable_tool}, transcript::Transcript,
    worktree::{WorktreeGuard, ensure_workspace_git_repo, git, is_git_dir_writable, is_git_workspace, resolve_repo_root, run_git, stage_and_commit_if_dirty, with_repo_worktree_lock},
};
use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashMap, HashSet}, fs, path::PathBuf, sync::{Arc, atomic::{AtomicU64, Ordering}}};

static FAST_WT_SEQ: AtomicU64 = AtomicU64::new(0);

pub enum FastPathOutcome {
    CleanPass { summary: String, probes: Vec<(PathBuf, ProbeSpec)> },
    Regressions { blackbox_report: String, failing_probes: Vec<String> },
}

/// Isolated git-worktree session for Companion's fast path on small/localized changes.
pub struct FastPathSession {
    base_config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    approver: Option<Arc<dyn PermissionApprover>>,
    guard: WorktreeGuard,
    work_dir: PathBuf,
    before: BTreeMap<String, ProbeRunSnapshot>,
    updated_probes: HashSet<String>,
    transcript: Transcript,
    context_gate: ContextGate,
    meter: ResourceMeter,
    last_exec_summary: String,
    contract_toml: String,
    user_request: String,
    prohibitions: Vec<String>,
    receipt: AgentReceipt,
}

impl FastPathSession {
    pub async fn start(
        base_config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        approver: Option<Arc<dyn PermissionApprover>>,
        packet: &DelegationPacket,
        user_request: String,
    ) -> Result<(Self, FastPathOutcome)> {
        let (pdir, cdir, sandbox) = (base_config.probes_dir(), base_config.cache_dir.join("probe_bins"), base_config.sandbox_enabled);
        let existing = tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&pdir, &cdir, sandbox)).await.context("discover probes panicked")??;
        if existing.is_empty() {
            return Err(anyhow!("Fast path is forbidden when no Probes exist yet; use `commit_probe_plan` first."));
        }
        let user_settings = crate::config::UserSettings::load_from(crate::config::UserSettings::config_file_path()).unwrap_or_default();
        let evaluator = crate::bg_worker::build_subjective_judge(&base_config, &user_settings, Arc::clone(&llm));
        let has_subjective = existing.iter().any(|(_, s)| s.requests.iter().any(|r| matches!(r.check, CheckKind::Subjective { .. })));
        if has_subjective && evaluator.is_none() {
            return Err(anyhow!("Fast path requires a configured SubjectiveEvaluator when Subjective Probes exist; use `commit_probe_plan` instead."));
        }
        let ws_clone = base_config.workspace_dir.clone();
        let (repo_root, rel_subdir, is_git) = tokio::task::spawn_blocking(move || {
            let _ = ensure_workspace_git_repo(&ws_clone);
            let (r, rel) = resolve_repo_root(&ws_clone);
            let ok = is_git_workspace(&r) && is_git_dir_writable(&r);
            (r, rel, ok)
        }).await.context("git check panicked")?;
        if !is_git {
            return Err(anyhow!("Fast path requires a writable git repository with a valid HEAD commit for branch isolation; use `commit_probe_plan` instead."));
        }

        let prev_ledger = LivingLedger::load(base_config.ledger_path()).unwrap_or_default();
        let (mut ledger, _) = LivingLedger::reconcile_from_probes_dir(&base_config.probes_dir(), &prev_ledger).unwrap_or((prev_ledger, Vec::new()));
        let missing: Vec<ProbeSpec> = existing.iter().map(|(_, s)| s.clone()).filter(|s| !ledger.probe_results.contains_key(&s.name)).collect();
        if !missing.is_empty() {
            let runner = ProbeRunner::new(SpecCache::open(&base_config.cache_dir)?, &base_config.workspace_dir)
                .with_probes_dir(base_config.probes_dir())
                .with_tool_outputs_dir(base_config.tool_outputs_dir())
                .with_sandbox_enabled(base_config.sandbox_enabled);
            let base_reports = runner.run_many(&missing, evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
            for r in &base_reports { ledger.record_probe_report(r); }
            LivingLedger::record_reports_to_file(&base_config.ledger_path(), &base_config.probes_dir(), &base_reports)?;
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
        let sys = format!(
            "You are Mochi's FastPathExecutor in an isolated branch (`{}`). Apply the localized TOML DelegationPacket cleanly and call `done`. Probes (`probe.rs` + `public/`) are read-only; `private/` cases are hidden and run automatically after `done`. Reuse proven helpers and keep commands token-efficient.\n{}\n{}\n{}\n{}\n{}\n{}",
            work_dir.display(),
            peers_legend(Entity::FastPathExecutor),
            envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::FastPathExecutor }),
            freehand_pruning_rule(None),
            iterative_pacing_rule(), reactive_tool_execution_rule(true, false), ste100_style_rule(80, None),
        );
        let init_limit = base_config.effective_context_budget(None);
        let transcript = Transcript::new(sys, None)?.with_reply_channel(ReplyChannel::RuntimeToolsOnly { recipient: Entity::FastPathExecutor });
        let meter = ResourceMeter::new(base_config.max_executor_turns, init_limit);

        let mut sess = Self {
            base_config, llm, evaluator, approver, guard: WorktreeGuard::new(repo_root, wt_path, Some(branch)),
            work_dir, before, updated_probes: HashSet::new(), transcript,
            context_gate: ContextGate::new(GuardAgent::FastPathExecutor), meter,
            last_exec_summary: String::new(), contract_toml: contract_toml.clone(), user_request,
            prohibitions: packet.boundaries.prohibitions.clone(), receipt: AgentReceipt::default(),
        };
        let orig_ws = sess.base_config.workspace_dir.display().to_string();
        let wt_ws = sess.work_dir.display().to_string();
        sess.run_executor_pass(&format!(
            "Apply this localized change in `{wt_ws}` (isolated git worktree branch of `{orig_ws}` — map any `{orig_ws}/...` path to `{wt_ws}/...` and never edit `{orig_ws}` directly) and call `done(summary)`:\n```toml\n{contract_toml}```"
        )).await?;
        let outcome = sess.verify_suite().await?;
        Ok((sess, outcome))
    }

    pub async fn apply_review(&mut self, mut accept_update_probes: Vec<ProbePlanItem>, reject_feedback: Option<&str>) -> Result<FastPathOutcome> {
        if !accept_update_probes.is_empty() {
            let mut pure_cfg = self.base_config.clone();
            pure_cfg.max_hardening_rounds = 0;
            for item in &mut accept_update_probes {
                for p in &self.prohibitions {
                    if !item.packet.boundaries.prohibitions.iter().any(|x| x.eq_ignore_ascii_case(p)) {
                        item.packet.boundaries.prohibitions.push(p.clone());
                    }
                }
                self.updated_probes.insert(item.probe_name.clone());
            }
            let hub = ProbeHub::spawn_from_plan(pure_cfg, Arc::clone(&self.llm), accept_update_probes, self.user_request.clone());
            hub.wait_initial_probes().await?;
            reconcile_ledger_locked(&self.base_config);
        }
        if let Some(fb) = reject_feedback.map(str::trim).filter(|s| !s.is_empty()) {
            self.run_executor_pass(&format!("Your change broke existing Probe requirement(s) that STILL HOLD. Fix your workspace implementation, then call `done(summary)`:\n{fb}")).await?;
        }
        self.verify_suite().await
    }

    fn guard_ctx(&self) -> GuardContext {
        let user_msg = if self.user_request.chars().count() <= 2_500 {
            self.user_request.clone()
        } else {
            crate::llm::compact_middle_str(&self.user_request, 2_500)
        };
        GuardContext {
            contract_toml: self.contract_toml.clone(), prohibitions: self.prohibitions.clone(),
            latest_user_message: user_msg,
            objective_summary: if self.user_request.trim().is_empty() { String::new() } else { crate::llm::compact_middle_str(self.user_request.trim(), 1_500) },
            receipt: Some(self.receipt.clone()), ..Default::default()
        }
    }

    async fn run_executor_pass(&mut self, prompt: &str) -> Result<()> {
        let mut wt_cfg = self.base_config.clone();
        wt_cfg.workspace_dir = self.work_dir.clone();
        let ext = AgentExtensions::load_for_config(&wt_cfg, AgentRole::Executor);
        let bridge = AgentBridge::start(&wt_cfg, BridgeRole::Helper { workspace_writable: true }, Some(ext.clone()), None).await.ok();
        let mut policy = SandboxPolicy::from_config(&wt_cfg)
            .with_extensions_from_config(&wt_cfg, true)
            .with_probes_public_only(self.base_config.probes_dir())
            .with_protected_probe_dir(self.base_config.probes_dir())
            .with_protected_repo_root(self.base_config.workspace_dir.clone());
        if let Some(b) = &bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }
        let instructions = ext.augment_for_bash(self.transcript.instructions().to_string()).await;
        let tools = fast_executor_tools();
        let sid = self.base_config.session_id("executor", "fast_path");
        let max_steps = crate::config::effective_step_limit(self.base_config.max_executor_turns);
        let mut drv = FreehandDriver::new(&self.work_dir, self.base_config.max_timeout_sec, self.meter.context_limit, 0.75, policy, self.approver.clone(), None);
        drv.resolve_dynamic_context(&self.base_config, self.llm.as_ref(), &self.base_config.executor_model, false, &mut self.meter).await;
        let mut breaker = RejectedCallBreaker::default();
        self.transcript.sync_meter(&mut self.meter);
        self.transcript.push_envelope(
            Entity::Companion, EnvelopeEvent::Delegation, prompt,
            EnvelopeMeta { meter: Some(self.meter.format()), ..Default::default() }, now_unix_ms(),
        )?;

        let mut parse_errs = 0usize;
        for step in 1..=max_steps {
            let turn = run_llm_turn(&drv, &mut self.transcript, &mut self.meter, Some(&mut self.context_gate), self.llm.as_ref(), &self.base_config.executor_model, &instructions, &tools, ToolChoice::Required, &sid, "fast_executor", step, None).await?;
            let (reply, mut calls) = (turn.resp, turn.calls);
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "done" => 2u8, _ => 1u8 });
            if calls.is_empty() {
                parse_errs += 1;
                if parse_errs > 5 {
                    return Err(anyhow!("Fast-Path Executor exceeded empty/no-tool-call retry limit"));
                }
                let hint = if reply.incomplete_reason.is_some() {
                    "Previous response was truncated mid-output; keep reasoning concise and emit `bash`, `mark_prunable`, or `done`."
                } else {
                    "Call `bash`, `mark_prunable`, or `done`."
                };
                self.transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(self.meter.format()))?;
                continue;
            }
            parse_errs = 0;
            let (mut idx, mut pending_redirect) = (0usize, None::<String>);
            let budget = self.meter.format();
            while idx < calls.len() {
                let gctx = self.guard_ctx();
                if calls[idx].1 == "bash" {
                    let col = collect_bash_batch(&calls, &mut idx, self.llm.as_ref(), None, Some(&self.context_gate), &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget)?;
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("FastPathExecutor {msg}")); }
                    if !col.batch.is_empty() {
                        let bash_res = drv.exec_guarded_bash_batch(GuardAgent::FastPathExecutor, &self.base_config, self.llm.as_ref(), &gctx, &mut self.receipt, &col.batch).await;
                        if let Some(msg) = record_bash_batch_results(col.batch, col.raw_args, bash_res, None, &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget, |_, _, o| o)? {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                            return Err(anyhow!("FastPathExecutor {msg}"));
                        }
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                match dispatch_common_tool(
                    GuardAgent::FastPathExecutor, &self.base_config, self.llm.as_ref(), &gctx, cid, name, args,
                    None, Some(&mut self.context_gate), &mut breaker, &mut pending_redirect, None, None, &mut self.transcript, &mut self.meter,
                ).await? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Err(anyhow!("FastPathExecutor {msg}")); }
                    CommonToolOutcome::Handled { .. } => continue,
                    CommonToolOutcome::NotHandled => {}
                }
                if name == "done" {
                    let Ok(v) = extract_json_value(args) else {
                        self.transcript.sync_meter(&mut self.meter);
                        self.transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{}", self.meter.format())))?;
                        if let Some(msg) = breaker.track_rejection("done", args, &mut pending_redirect) {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                            return Err(anyhow!("FastPathExecutor {msg}"));
                        }
                        continue;
                    };
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("");
                    let git_st = tokio::process::Command::new("git").args(["-c", "safe.directory=*"]).arg("-C").arg(&self.work_dir).args(["status", "--short"]).output().await
                        .map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
                    let gv = guard_done(GuardAgent::FastPathExecutor, &self.base_config, self.llm.as_ref(), &gctx, summary, &git_st).await;
                    if !gv.passed {
                        self.transcript.sync_meter(&mut self.meter);
                        self.transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{}", gv.feedback, self.meter.format())))?;
                        if let Some(msg) = breaker.track_rejection("done", "", &mut pending_redirect) {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                            return Err(anyhow!("FastPathExecutor {msg} (last rejection: {})", gv.feedback));
                        }
                        continue;
                    }
                    self.last_exec_summary = summary.to_string();
                    self.transcript.push(ResponseItem::function_call_output(cid, "Recorded; running Probe suite verification."))?;
                    close_skipped_calls(&calls[idx..], "earlier `done` call already completed this pass", &mut self.transcript)?;
                    return Ok(());
                }
                self.transcript.sync_meter(&mut self.meter);
                self.transcript.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{name}`.\n{}", self.meter.format())))?;
                if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                    close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                    return Err(anyhow!("FastPathExecutor {msg}"));
                }
            }
            flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;
        }
        Err(anyhow!("Fast-Path Executor reached configured turn limit ({max_steps}) without calling `done`."))
    }

    async fn verify_suite(&mut self) -> Result<FastPathOutcome> {
        let (pdir, cdir, sandbox) = (self.base_config.probes_dir(), self.base_config.cache_dir.join("probe_bins"), self.base_config.sandbox_enabled);
        let loaded = tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&pdir, &cdir, sandbox)).await.context("discover probes panicked")??;
        let specs: Vec<ProbeSpec> = loaded.iter().map(|(_, s)| s.clone()).collect();
        let runner = ProbeRunner::new(SpecCache::open(&self.base_config.cache_dir)?, &self.work_dir)
            .with_probes_dir(self.base_config.probes_dir())
            .with_tool_outputs_dir(self.base_config.tool_outputs_dir())
            .with_hidden_repo_root(&self.base_config.workspace_dir)
            .with_sandbox_enabled(self.base_config.sandbox_enabled);
        let after_reports = runner.run_many(&specs, self.evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
        let ledger = LivingLedger::load(self.base_config.ledger_path()).unwrap_or_default();
        let (failing_probes, blackbox_report) = diff_regressions(&self.before, &self.updated_probes, &after_reports, &ledger);
        if failing_probes.is_empty() {
            self.merge_and_finalize(&specs, &ledger).await?;
            return Ok(FastPathOutcome::CleanPass { summary: self.last_exec_summary.clone(), probes: loaded });
        }
        Ok(FastPathOutcome::Regressions { blackbox_report, failing_probes })
    }

    async fn merge_and_finalize(&mut self, specs: &[ProbeSpec], ledger: &LivingLedger) -> Result<()> {
        let (br, wt_path, repo_root) = (self.guard.branch.clone().unwrap_or_default(), self.guard.path.clone(), self.guard.repo_root.clone());
        let msg = format!("mochi: fast-path {}", self.last_exec_summary.chars().take(60).collect::<String>());
        tokio::task::spawn_blocking(move || -> Result<()> {
            with_repo_worktree_lock(&repo_root, || {
                let _auth = crate::shell::begin_authorized_write(&repo_root);
                stage_and_commit_if_dirty(&wt_path, &msg)?;
                let out = git(&repo_root)
                    .args(["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "merge", "--no-ff", "--no-edit", "--no-verify", &br])
                    .output().context("git merge fast-path branch")?;
                if !out.status.success() {
                    let _ = run_git(&repo_root, &["merge", "--abort"]);
                    return Err(anyhow!("Fast-path branch `{br}` had a git merge conflict: {}", String::from_utf8_lossy(&out.stderr).trim()));
                }
                Ok(())
            })
        }).await.context("fast-path git merge panicked")??;
        let post_runner = ProbeRunner::new(SpecCache::open(&self.base_config.cache_dir)?, &self.base_config.workspace_dir)
            .with_probes_dir(self.base_config.probes_dir())
            .with_tool_outputs_dir(self.base_config.tool_outputs_dir())
            .with_sandbox_enabled(self.base_config.sandbox_enabled);
        let merged_reports = post_runner.run_many(specs, self.evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
        LivingLedger::record_reports_to_file(&self.base_config.ledger_path(), &self.base_config.probes_dir(), &merged_reports)?;
        let (post_failing, post_report) = diff_regressions(&self.before, &self.updated_probes, &merged_reports, ledger);
        if !post_failing.is_empty() {
            return Err(anyhow!("Post-merge Probe verification failed on main workspace ({}):\n{post_report}", post_failing.join(", ")));
        }
        self.guard.remove_now_async().await;
        Ok(())
    }
}

pub fn direct_executor_tools() -> Vec<ToolDefinition> {
    let dispatch_props = delegation_schema_properties_for(Entity::FastPathExecutor);
    vec![
        ToolDefinition::function(
            "dispatch_direct_executor",
            "Send a localized edit brief directly to FastPathExecutor ONLY when existing Probes already cover invariants.",
            json!({ "type": "object", "properties": Value::Object(dispatch_props), "required": DELEGATION_REQUIRED_KEYS, "additionalProperties": false }),
        ),
        ToolDefinition::function(
            "review_direct_executor_failures",
            "Triage newly failing Probes after `dispatch_direct_executor` (update superseded Probes, send regression feedback, or abort).",
            json!({
                "type": "object",
                "properties": {
                    "accept_update_probes": {
                        "type": "array",
                        "description": "Probes superseded by the new user request ([] if none).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "probe_name": { "type": "string", "description": "Existing Probe slug [a-z0-9_-]." },
                                "stake": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Importance 1-10." },
                                "objective": { "type": "string", "description": "Updated working deliverable end-state." },
                                "requirements": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Updated mandatory invariants." }
                            },
                            "required": ["probe_name", "stake", "objective", "requirements"],
                            "additionalProperties": false
                        }
                    },
                    "reject_feedback": { "type": ["string", "null"], "description": "Failing invariants that still hold, or JSON null." },
                    "abort_to_full_spec": { "type": "boolean", "description": "True to discard branch and use `commit_probe_plan`." },
                    "reason": { "type": "string", "description": "Why each failing Probe is superseded vs a regression." }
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
        mark_prunable_tool(),
        ToolDefinition::function(
            "done",
            "Finish localized edit and trigger full Probe suite verification.",
            json!({
                "type": "object",
                "properties": {
                    "summary": { "type": "string", "description": "Concise summary of the localized change and verification." }
                },
                "required": ["summary"],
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
