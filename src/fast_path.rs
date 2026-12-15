use crate::{
    cache::SpecCache, config::MochiConfig, freehand::normalize_tool_calls,
    ledger::{LivingLedger, ProbeRunSnapshot}, llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition, probe::{ProbeReport, ProbeSpec, SubjectiveEvaluator}, probe_hub::{ProbeHub, ProbePlanItem},
    probe_runner::ProbeRunner, prompts::{extract_json_value, iterative_pacing_rule, reactive_tool_execution_rule, ste100_style_rule}, rust_probe::discover_probes_in_dir,
    sandbox::{PermissionApprover, SandboxPolicy}, session::sanitize_slug,
    shell::{MAX_BATCH_CONCURRENCY, default_cmd_timeout, run_bash_parallel_sandboxed, run_bash_sandboxed}, tools::bash_tool,
    worktree::{WorktreeGuard, is_git_workspace, resolve_repo_root, run_git, stage_and_commit_if_dirty},
};
use anyhow::{Context, Result, anyhow};
use serde_json::json;
use std::{collections::{BTreeMap, HashSet}, fs, path::PathBuf, process::Command, sync::{Arc, atomic::{AtomicU64, Ordering}}};

static FAST_WT_SEQ: AtomicU64 = AtomicU64::new(0);

pub enum FastPathOutcome {
    CleanPass { summary: String, probes: Vec<(PathBuf, ProbeSpec)> },
    Regressions { blackbox_report: String, failing_probes: Vec<String> },
}

/// Isolated git-worktree session for `SpecifierOrchestrator`'s fast path on small/localized changes.
/// Keeps the Fast-Path Executor KV-cache-warm across review rejections and never exposes its code diff
/// to `SpecifierOrchestrator` (only black-box BEFORE-vs-AFTER Probe regressions are returned).
pub struct FastPathSession {
    base_config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    approver: Option<Arc<dyn PermissionApprover>>,
    guard: WorktreeGuard,
    work_dir: PathBuf,
    before: BTreeMap<String, ProbeRunSnapshot>,
    updated_probes: HashSet<String>,
    exec_hist: Vec<ResponseItem>,
    last_exec_summary: String,
}

impl FastPathSession {
    pub async fn start(
        base_config: MochiConfig, llm: Arc<dyn LlmClient>, approver: Option<Arc<dyn PermissionApprover>>, instructions: &str,
    ) -> Result<(Self, FastPathOutcome)> {
        Self::start_with_evaluator(base_config, llm, None, approver, instructions).await
    }

    pub async fn start_with_evaluator(
        base_config: MochiConfig, llm: Arc<dyn LlmClient>, evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
        approver: Option<Arc<dyn PermissionApprover>>, instructions: &str,
    ) -> Result<(Self, FastPathOutcome)> {
        let (pdir, wdir, cdir) = (base_config.probes_dir(), base_config.workspace_dir.clone(), base_config.cache_dir.join("probe_bins"));
        let existing = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir)).await.context("discover probes panicked")??;
        if existing.is_empty() {
            return Err(anyhow!("Fast path is forbidden when no Probes exist yet; use `commit_probe_plan` first."));
        }
        let ws_clone = base_config.workspace_dir.clone();
        let (repo_root, rel_subdir, is_git) = tokio::task::spawn_blocking(move || {
            let _ = crate::worktree::ensure_workspace_git_repo(&ws_clone);
            let (r, rel) = resolve_repo_root(&ws_clone);
            let ok = is_git_workspace(&r);
            (r, rel, ok)
        }).await.context("git check panicked")?;
        if !is_git {
            return Err(anyhow!("Fast path requires a git repository with a valid HEAD commit for branch isolation; use `commit_probe_plan` instead."));
        }

        // Populate BEFORE baseline from LivingLedger; run only Probes with no recorded result yet.
        let prev_ledger = LivingLedger::load(base_config.ledger_path()).unwrap_or_default();
        let (mut ledger, _) = LivingLedger::reconcile_from_probes_dir(&base_config.probes_dir(), &prev_ledger).unwrap_or((prev_ledger, Vec::new()));
        let missing: Vec<ProbeSpec> = existing.iter().map(|(_, s)| s.clone()).filter(|s| !ledger.probe_results.contains_key(&s.name)).collect();
        if !missing.is_empty() {
            let cache = SpecCache::open(&base_config.cache_dir)?;
            let runner = ProbeRunner::new(cache, &base_config.workspace_dir).with_adapters_dir(base_config.adapters_dir());
            let base_reports = runner.run_many(&missing, evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
            for r in &base_reports { ledger.record_probe_report(r); }
            let _ = LivingLedger::record_reports_to_file(&base_config.ledger_path(), &base_config.probes_dir(), &base_reports);
        }
        let before = ledger.probe_results.clone();

        // Create isolated git worktree/branch so ongoing workspace changes are untouched.
        fs::create_dir_all(base_config.worktrees_dir())?;
        let seq = FAST_WT_SEQ.fetch_add(1, Ordering::Relaxed);
        let conv = sanitize_slug(base_config.conversation_id.as_deref().unwrap_or("local"));
        let branch = format!("mochi/fast-{}-{}-{seq}", &conv[..conv.len().min(12)], std::process::id());
        let wt_path = base_config.worktrees_dir().join(format!("fast-{}-{seq}", std::process::id()));
        {
            let (rr, br, wt) = (repo_root.clone(), branch.clone(), wt_path.clone());
            tokio::task::spawn_blocking(move || run_git(&rr, &["worktree", "add", "-b", &br, &wt.to_string_lossy(), "HEAD"]))
                .await.context("git worktree add panicked")??;
        }
        let work_dir = if rel_subdir.as_os_str().is_empty() { wt_path.clone() } else { wt_path.join(&rel_subdir) };
        let guard = WorktreeGuard::new(repo_root, wt_path, Some(branch));

        let mut sess = Self {
            base_config, llm, evaluator, approver, guard, work_dir, before,
            updated_probes: HashSet::new(), exec_hist: Vec::new(), last_exec_summary: String::new(),
        };
        sess.run_executor_pass(&format!("Apply this small, localized change in `{}` and call `done(summary)`:\n{instructions}", sess.work_dir.display())).await?;
        let outcome = sess.verify_suite().await?;
        Ok((sess, outcome))
    }

    /// Applies `SpecifierOrchestrator`'s black-box review decision (`accept_update_probes` launches
    /// pure Phase-2 `Specifier`(s); `reject_feedback` prompts the same warm Fast-Path Executor), then
    /// reruns the Probe suite against the Fast-Path worktree until all newly failing tests pass cleanly.
    pub async fn apply_review(&mut self, accept_update_probes: Vec<ProbePlanItem>, reject_feedback: Option<&str>) -> Result<FastPathOutcome> {
        if !accept_update_probes.is_empty() {
            let mut pure_cfg = self.base_config.clone();
            pure_cfg.max_hardening_rounds = 0; // pure Specifier pass to update outdated Probes cleanly
            for item in &accept_update_probes { self.updated_probes.insert(item.probe_name.clone()); }
            let hub = ProbeHub::spawn_from_plan(pure_cfg, Arc::clone(&self.llm), accept_update_probes);
            hub.wait_initial_probes().await?;
            let probes_dir = self.base_config.probes_dir();
            let _ = LivingLedger::update_locked(&self.base_config.ledger_path(), |prev| {
                let (rec, _) = LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?;
                Ok(rec)
            });
        }
        if let Some(fb) = reject_feedback.map(str::trim).filter(|s| !s.is_empty()) {
            self.run_executor_pass(&format!("Your change broke existing Probe requirement(s) that STILL HOLD. Fix your implementation (and Adapter if needed) without weakening requirements, then call `done(summary)`:\n{fb}")).await?;
        }
        self.verify_suite().await
    }

    async fn run_executor_pass(&mut self, prompt: &str) -> Result<()> {
        let probe_paths: Vec<PathBuf> = discover_probes_in_dir(&self.base_config.probes_dir(), &self.base_config.workspace_dir, &self.base_config.cache_dir.join("probe_bins"))
            .unwrap_or_default().into_iter().map(|(p, _)| p).collect();
        let mut wt_cfg = self.base_config.clone();
        wt_cfg.workspace_dir = self.work_dir.clone();
        let policy = SandboxPolicy::from_config(&wt_cfg)
            .with_extensions_from_config(&wt_cfg, true)
            .with_extra_readonly_paths(probe_paths);
        let exec_rule = reactive_tool_execution_rule(true, false);
        let pacing_rule = iterative_pacing_rule();
        let style = ste100_style_rule(80, None);
        let sys = format!(
            "You are Mochi's Fast-Path Executor in an isolated workspace branch (`{}`). Apply the requested localized change cleanly and call `done(summary)` when finished. Probes in `{}` are read-only; Mochi re-runs the full Probe suite automatically after `done`. Stay lazily smart on small edits: reuse existing helpers and proven tools instead of fragile shortcuts. Fix root causes rather than patching symptoms.\n{pacing_rule}\n{exec_rule}\n{style}",
            self.work_dir.display(), self.base_config.probes_dir().display()
        );
        let tools = fast_executor_tools();
        let sid = self.base_config.session_id("executor", "fast_path");
        let max_steps = if self.base_config.max_executor_turns == 0 {
            usize::MAX
        } else {
            self.base_config.max_executor_turns
        };
        let mut meter = ResourceMeter::new(self.base_config.max_executor_turns, self.base_config.effective_context_budget(None));
        self.exec_hist.push(ResponseItem::user(format!("{prompt}\n{}", meter.format())));

        for step in 1..=max_steps {
            meter.turn = step;
            meter.context_tokens = self.exec_hist.iter().map(ResponseItem::estimated_tokens).sum();
            let reply = self.llm.respond(ResponseRequest::new(&self.base_config.executor_model, &self.exec_hist).with_instructions(&sys).with_tools(&tools, ToolChoice::Required).with_session_id(&sid)).await?;
            meter.add_cost(reply.cost_usd);
            meter.add_cached_tokens(reply.cached_tokens);
            let (out_items, mut calls) = normalize_tool_calls(&reply, "fast_exec", step);
            self.exec_hist.extend(out_items);
            calls.sort_by_key(|(_, name, _)| if name == "done" { 1u8 } else { 0u8 });
            if calls.is_empty() { self.exec_hist.push(ResponseItem::user(format!("Call `bash` or `done`.\n{}", meter.format()))); continue; }
            let mut idx = 0usize;
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let mut ids = Vec::new();
                    let mut cmds = Vec::new();
                    while idx < calls.len() && calls[idx].1 == "bash" {
                        let v = extract_json_value(&calls[idx].2).unwrap_or_else(|_| json!({}));
                        let cmd = v.get("command").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let tsec = v.get("timeout_sec").and_then(|x| x.as_u64()).unwrap_or_else(default_cmd_timeout);
                        ids.push(calls[idx].0.clone());
                        cmds.push((cmd, tsec));
                        idx += 1;
                    }
                    let outs = if cmds.len() == 1 {
                        vec![run_bash_sandboxed(&self.work_dir, &cmds[0].0, cmds[0].1, self.base_config.max_timeout_sec, &policy, self.approver.as_deref()).await.map(|r| r.format_compact()).unwrap_or_else(|e| format!("bash error: {e}"))]
                    } else {
                        match run_bash_parallel_sandboxed(&self.work_dir, &cmds, self.base_config.max_timeout_sec, &policy, self.approver.clone()).await {
                            Ok(rs) => rs.into_iter().map(|r| r.format_compact()).collect(),
                            Err(e) => vec![format!("bash error: {e}"); cmds.len()],
                        }
                    };
                    for (cid, out) in ids.into_iter().zip(outs) {
                        meter.context_tokens = self.exec_hist.iter().map(ResponseItem::estimated_tokens).sum();
                        self.exec_hist.push(ResponseItem::function_call_output(cid, format!("{out}\n{}", meter.format())));
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                let v = extract_json_value(args).unwrap_or_else(|_| json!({}));
                match name.as_str() {
                    "done" => {
                        self.last_exec_summary = v.get("summary").and_then(|x| x.as_str()).unwrap_or("Applied localized change.").to_string();
                        self.exec_hist.push(ResponseItem::function_call_output(cid, "Recorded; running Probe suite verification."));
                        return Ok(());
                    }
                    other => self.exec_hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`."))),
                }
            }
        }
        Err(anyhow!("Fast-Path Executor reached configured turn limit ({max_steps}) without calling `done`."))
    }

    async fn verify_suite(&mut self) -> Result<FastPathOutcome> {
        let (pdir, wdir, cdir) = (self.base_config.probes_dir(), self.work_dir.clone(), self.base_config.cache_dir.join("probe_bins"));
        let loaded = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir, &wdir, &cdir)).await.context("discover probes panicked")??;
        let specs: Vec<ProbeSpec> = loaded.iter().map(|(_, s)| s.clone()).collect();
        let cache = SpecCache::open(&self.base_config.cache_dir)?;
        let runner = ProbeRunner::new(cache, &self.work_dir).with_adapters_dir(self.base_config.adapters_dir());
        let after_reports = runner.run_many(&specs, self.evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
        let ledger = LivingLedger::load(self.base_config.ledger_path()).unwrap_or_default();

        let (failing_probes, blackbox_report) = diff_regressions(&self.before, &self.updated_probes, &after_reports, &ledger);
        if failing_probes.is_empty() {
            self.merge_and_finalize(&after_reports).await?;
            return Ok(FastPathOutcome::CleanPass { summary: self.last_exec_summary.clone(), probes: loaded });
        }
        Ok(FastPathOutcome::Regressions { blackbox_report, failing_probes })
    }

    async fn merge_and_finalize(&mut self, after_reports: &[ProbeReport]) -> Result<()> {
        let br = self.guard.branch.clone().unwrap_or_default();
        let wt_path = self.guard.path.clone();
        let repo_root = self.guard.repo_root.clone();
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
    vec![
        ToolDefinition::function("dispatch_direct_executor", "FAST PATH (ONLY when Probes ALREADY exist and the request is small/localized, e.g. quick bugfix, flag rename, or minor tweak — NEVER a generic bash command and FORBIDDEN when 0 Probes exist): skip upfront Probe authoring, run a direct Executor in an isolated git branch, then rerun the full existing Probe suite and compare AFTER vs BEFORE.", json!({
            "type": "object", "properties": {
                "instructions": { "type": "string", "description": "Clear, self-contained instructions for the Fast-Path Executor describing the localized change to make." },
                "summary": { "type": "string", "description": "Concise 1-line summary of the localized change." }
            }, "required": ["instructions", "summary"], "additionalProperties": false
        })),
        ToolDefinition::function("review_direct_executor_failures", "After `dispatch_direct_executor` reports newly failing Probes (black-box test results only; Executor code is hidden), decide per failing Probe whether it is outdated (accept -> launch pure Specifier to update it) or still holds (reject -> prompt Executor to fix its implementation).", json!({
            "type": "object", "properties": {
                "accept_update_probes": { "type": "array", "description": "Outdated Probes that genuinely must change for the user's new request (launches pure per-Probe Specifier(s) to update them).", "items": { "type": "object", "properties": { "probe_name": { "type": "string" }, "probe_id": { "type": "string" }, "stake": { "type": "integer", "minimum": 1, "maximum": 10 }, "scope_and_requirements": { "type": "string" } }, "required": ["probe_name", "probe_id", "stake", "scope_and_requirements"], "additionalProperties": false } },
                "reject_feedback": { "type": "string", "description": "Guidance for the Fast-Path Executor naming which failing Probes/requirements STILL HOLD and must be satisfied (empty string if all failures were accepted as outdated)." },
                "abort_to_full_spec": { "type": "boolean", "description": "Set true to discard the fast-path branch and fall back to `commit_probe_plan`." }
            }, "required": ["accept_update_probes", "reject_feedback", "abort_to_full_spec"], "additionalProperties": false
        })),
    ]
}

fn fast_executor_tools() -> Vec<ToolDefinition> {
    vec![
        bash_tool(),
        ToolDefinition::function("done", "Signal that the localized change is complete and ready for full Probe suite regression verification.", json!({
            "type": "object", "properties": { "summary": { "type": "string", "description": "Concise summary of the change made." } },
            "required": ["summary"], "additionalProperties": false
        })),
    ]
}

fn diff_regressions(
    before: &BTreeMap<String, ProbeRunSnapshot>, updated: &HashSet<String>, after: &[ProbeReport], ledger: &LivingLedger,
) -> (Vec<String>, String) {
    let (mut failing_probes, mut lines) = (Vec::new(), Vec::new());
    for rep in after {
        let prev = before.get(&rep.probe_name);
        let must_pass = updated.contains(&rep.probe_name);
        let mut req_fails = Vec::new();
        for o in &rep.outcomes {
            let was_pass = prev.and_then(|p| p.requests.get(&o.request_id).map(|r| r.passed)).unwrap_or_else(|| prev.is_some_and(|p| p.passed));
            if !o.passed && (was_pass || must_pass) {
                let tag = if must_pass { "UPDATED_PROBE" } else { "PASS" };
                req_fails.push(format!("  - request `{}` ({tag} -> FAIL): {}", o.request_id, o.summary.chars().take(240).collect::<String>()));
            }
        }
        if !rep.cleanup_ok && (must_pass || prev.is_some_and(|p| p.passed)) {
            req_fails.push(format!("  - cleanup failed: {}", rep.cleanup_error.as_deref().unwrap_or("unknown")));
        }
        if !req_fails.is_empty() {
            failing_probes.push(rep.probe_name.clone());
            let meta = ledger.requirements.iter().find(|r| r.probe_name.as_deref() == Some(rep.probe_name.as_str()))
                .map(|r| format!(" (@id: {}, summary: {})", r.id, r.summary.chars().take(120).collect::<String>())).unwrap_or_default();
            lines.push(format!("Probe `{}`{meta}:", rep.probe_name));
            lines.extend(req_fails);
        }
    }
    let report = if lines.is_empty() { String::new() } else {
        format!("FAST-PATH REGRESSIONS DETECTED (BEFORE vs AFTER; black-box test results only — Executor implementation is hidden):\n{}\nReview each failing Probe against the user's request and call `review_direct_executor_failures`.", lines.join("\n"))
    };
    (failing_probes, report)
}
