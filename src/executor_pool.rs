//! Live parallel per-Probe `ExecutorPool` with immediate git worktree spawn, race-free steering
//! delivery tracking, incremental clean merges, cross-Probe reconciliation, and `$0` Walkthroughs.

use crate::{
    agent_runtime::{StepChecklist, StepItem, reconcile_ledger_locked},
    clone::{JudgeEscalation, build_subjective_judge},
    config::{MochiConfig, UserSettings},
    executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome, SteeringMsg},
    llm::LlmClient, probe::{ProbeSpec, SubjectiveEvaluator},
    report::{RunTelemetrySnapshot, WalkthroughReport, finalize_run_walkthrough},
    sandbox::PermissionApprover, session::{SessionStore, sanitize_slug},
    system_log::TokenUsageTotals,
    worktree::{
        AllocatedWorktree, ReconcileOutcome, allocate_probe_worktree, delete_branch_async,
        ensure_workspace_git_repo, git_blocking, is_git_workspace, reconcile_merged_worktrees,
        resolve_repo_root, should_use_worktrees, stage_and_commit_if_dirty, try_merge_branch_clean,
    },
};
use anyhow::{Result, anyhow};
use parking_lot::Mutex as SyncMutex;
use std::{collections::BTreeMap, fmt::Write as _, fs, path::PathBuf, sync::{Arc, Mutex as StdMutex, atomic::{AtomicUsize, Ordering}}, time::Instant};
use tokio::{sync::{Mutex as AsyncMutex, Semaphore, mpsc}, task::JoinHandle};

#[derive(Debug, Clone)]
pub enum ProbeExecStatus {
    Running,
    Passed { merged: bool, conflict: Option<String>, summary: String },
    Blocked { message: String },
    Escalated { escalation: JudgeEscalation },
    Failed { error: String },
}
impl ProbeExecStatus {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Running => "running", Self::Passed { merged: true, .. } => "passed (merged)",
            Self::Passed { merged: false, .. } => "passed (merge conflict pending)",
            Self::Blocked { .. } => "blocked", Self::Escalated { .. } => "escalated", Self::Failed { .. } => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendOutcome { DeliveredResumed, Queued { seq: u64 } }

#[derive(Debug, Clone)]
pub enum PoolEvent {
    StepsUpdated { probe_name: String, steps: Vec<StepItem> },
    ExecutorEvent { probe_name: String, event: ExecutorEvent },
    SteeringDelivered { probe_name: String, seq: u64 },
    ExecutorFinished {
        probe_name: String, passed: bool, merged: bool, conflict: Option<String>,
        summary: String, turns: usize, self_prunes: usize, preserved_branch: Option<String>,
    },
    ExecutorEscalated { probe_name: String, escalation: JudgeEscalation, turns: usize, preserved_branch: Option<String> },
    ExecutorFailed { probe_name: String, error: String },
}

#[derive(Debug, Clone)]
pub enum FinalizeOutcome { Verified(Box<WalkthroughReport>), Escalated(JudgeEscalation), Unresolved(String) }

#[derive(Default)]
struct SteeringTrack { next_seq: u64, queued_seqs: Vec<u64>, delivered_seq: u64 }

struct ProbeSlot {
    probe_name: String, spec: ProbeSpec, probe_dir: PathBuf, status: ProbeExecStatus, checklist: StepChecklist,
    steering_tx_slot: Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>>,
    steering_track: Arc<SyncMutex<SteeringTrack>>, run_mutex: Arc<AsyncMutex<()>>,
    branch: Option<String>, repo_root: Option<PathBuf>, task: Option<JoinHandle<()>>,
    turns: usize, self_prunes: usize,
}

impl ProbeSlot {
    fn try_queue_steering(&self, body: String, updated_probe: Option<ProbeSpec>) -> Option<u64> {
        let mut tx_guard = self.steering_tx_slot.lock();
        let tx = tx_guard.as_ref()?;
        let seq = {
            let mut tr = self.steering_track.lock();
            tr.next_seq += 1; let s = tr.next_seq; tr.queued_seqs.push(s); s
        };
        if tx.send(SteeringMsg { seq, body, updated_probe }).is_ok() { Some(seq) } else { *tx_guard = None; None }
    }
}

pub struct ExecutorPool {
    config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, approver: Option<Arc<dyn PermissionApprover>>,
    session_usage: Option<Arc<StdMutex<TokenUsageTotals>>>, usage_baseline: TokenUsageTotals, run_started: Instant,
    max_parallel_sem: Arc<Semaphore>, direct_ws_sem: Arc<Semaphore>, spawn_seq: AtomicUsize,
    slots: BTreeMap<String, ProbeSlot>, completion_epoch: u64, finalized_epoch: u64,
    tx: mpsc::UnboundedSender<PoolEvent>, rx: mpsc::UnboundedReceiver<PoolEvent>,
}

async fn preserve_wip_branch(alloc: Option<AllocatedWorktree>, label: &str, commit_msg: String) -> Option<String> {
    let mut a = alloc?;
    let gp = a.guard.path.clone();
    let _ = git_blocking(label, move || stage_and_commit_if_dirty(&gp, &commit_msg)).await;
    a.guard.keep_branch = true;
    a.guard.remove_now_async().await;
    Some(a.branch)
}

impl ExecutorPool {
    pub fn new(config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>, approver: Option<Arc<dyn PermissionApprover>>, max_parallel: usize) -> Self {
        let evaluator = build_subjective_judge(&config, &settings, Arc::clone(&llm));
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            config, settings, llm, evaluator, approver,
            session_usage: None, usage_baseline: TokenUsageTotals::default(), run_started: Instant::now(),
            max_parallel_sem: Arc::new(Semaphore::new(max_parallel.max(1))), direct_ws_sem: Arc::new(Semaphore::new(1)),
            spawn_seq: AtomicUsize::new(1), slots: BTreeMap::new(), completion_epoch: 0, finalized_epoch: 0, tx, rx,
        }
    }
    pub fn with_evaluator(mut self, evaluator: Option<Arc<dyn SubjectiveEvaluator>>) -> Self { self.evaluator = evaluator; self }
    pub fn set_approver(&mut self, approver: Arc<dyn PermissionApprover>) { self.approver = Some(approver); }
    pub fn update_runtime(&mut self, config: MochiConfig, settings: UserSettings, llm: Arc<dyn LlmClient>) {
        self.evaluator = build_subjective_judge(&config, &settings, Arc::clone(&llm));
        self.config = config; self.settings = settings; self.llm = llm;
    }
    pub fn with_shared_usage(mut self, usage: Arc<StdMutex<TokenUsageTotals>>) -> Self {
        self.usage_baseline = usage.lock().unwrap_or_else(|e| e.into_inner()).clone(); self.session_usage = Some(usage); self
    }
    pub fn reset_telemetry_window(&mut self) {
        self.run_started = Instant::now();
        if let Some(u) = &self.session_usage { self.usage_baseline = u.lock().unwrap_or_else(|e| e.into_inner()).clone(); }
    }
    pub fn active_count(&self) -> usize { self.slots.values().filter(|s| matches!(s.status, ProbeExecStatus::Running)).count() }
    pub fn probe_counts(&self) -> (usize, usize) {
        (self.slots.len(), self.slots.values().filter(|s| matches!(s.status, ProbeExecStatus::Passed { .. })).count())
    }
    pub fn all_passed(&self) -> bool { !self.slots.is_empty() && self.slots.values().all(|s| matches!(s.status, ProbeExecStatus::Passed { .. })) }
    pub fn has_unfinalized_pass(&self) -> bool { self.all_passed() && self.completion_epoch > self.finalized_epoch }

    /// Immediately spawns a new Executor for `probe_name`, or steers/resumes an existing Executor
    /// with an updated Probe spec. Returns `Ok(true)` if updating an existing Probe, `Ok(false)` if new.
    pub fn spawn_or_update(&mut self, probe_name: &str, spec: ProbeSpec, probe_dir: PathBuf, kickoff: String) -> Result<bool> {
        if let Some(slot) = self.slots.get_mut(probe_name) {
            slot.spec = spec.clone(); slot.probe_dir = probe_dir;
            let body = format!("Probe '{probe_name}' was updated by Specifier. Re-read the Probe and run `mochi probe run`.");
            if slot.try_queue_steering(body, Some(spec)).is_none() {
                self.launch_slot_task(probe_name, format!("Probe '{probe_name}' was updated by Specifier. Inspect changes and verify via `mochi probe run`."));
            }
            return Ok(true);
        }
        self.slots.insert(probe_name.to_string(), ProbeSlot {
            probe_name: probe_name.to_string(), spec, probe_dir, status: ProbeExecStatus::Running,
            checklist: StepChecklist::new(), steering_tx_slot: Arc::new(SyncMutex::new(None)),
            steering_track: Arc::new(SyncMutex::new(SteeringTrack::default())), run_mutex: Arc::new(AsyncMutex::new(())),
            branch: None, repo_root: None, task: None, turns: 0, self_prunes: 0,
        });
        self.launch_slot_task(probe_name, kickoff);
        Ok(false)
    }

    /// Steers a running Executor (`Queued { seq }`) or immediately resumes an idle/blocked Executor (`DeliveredResumed`).
    pub fn send_message(&mut self, probe_name: &str, message: &str) -> Result<SendOutcome> {
        let message = message.trim();
        if message.is_empty() { return Err(anyhow!("`message` must be non-empty")); }
        let slot = self.slots.get_mut(probe_name).ok_or_else(|| anyhow!("no active executor for probe '{probe_name}'"))?;
        if let Some(seq) = slot.try_queue_steering(message.to_string(), None) { return Ok(SendOutcome::Queued { seq }); }
        self.launch_slot_task(probe_name, message.to_string());
        Ok(SendOutcome::DeliveredResumed)
    }

    /// Cancels a Probe's Executor, cleans up its preserved git branch, removes `probes/<probe_name>/`, and reconciles `LivingLedger`.
    pub async fn remove(&mut self, probe_name: &str) -> Result<()> {
        if let Some(mut slot) = self.slots.remove(probe_name) {
            *slot.steering_tx_slot.lock() = None;
            if let Some(h) = slot.task.take() { h.abort(); }
            if let (Some(rr), Some(br)) = (slot.repo_root.take(), slot.branch.take()) { delete_branch_async(rr, br).await; }
        }
        let probes_dir = self.config.probes_dir();
        let target = probes_dir.join(probe_name);
        if target.exists() {
            let (canon_root, canon_target) = (fs::canonicalize(&probes_dir)?, fs::canonicalize(&target)?);
            if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
                anyhow::bail!("refusing to remove probe outside probes directory: {}", target.display());
            }
            if canon_target.is_dir() { fs::remove_dir_all(&canon_target)?; } else { fs::remove_file(&canon_target)?; }
        }
        reconcile_ledger_locked(&self.config);
        self.completion_epoch += 1;
        Ok(())
    }

    pub fn drain_events(&mut self) -> Vec<PoolEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() { self.apply_event(&ev); out.push(ev); }
        out
    }

    pub async fn recv_event(&mut self) -> Option<PoolEvent> {
        if let Ok(ev) = self.rx.try_recv() { self.apply_event(&ev); return Some(ev); }
        if self.active_count() == 0 { return None; }
        let ev = self.rx.recv().await?;
        self.apply_event(&ev);
        Some(ev)
    }

    fn apply_event(&mut self, ev: &PoolEvent) {
        match ev {
            PoolEvent::ExecutorFinished { probe_name, passed, merged, conflict, summary, turns, self_prunes, preserved_branch } => {
                if let Some(slot) = self.slots.get_mut(probe_name) {
                    slot.turns += *turns; slot.self_prunes += *self_prunes; slot.branch = preserved_branch.clone();
                    slot.status = if *passed { ProbeExecStatus::Passed { merged: *merged, conflict: conflict.clone(), summary: summary.clone() } }
                        else { ProbeExecStatus::Blocked { message: summary.clone() } };
                }
                self.completion_epoch += 1;
            }
            PoolEvent::ExecutorEscalated { probe_name, escalation, turns, preserved_branch } => {
                if let Some(slot) = self.slots.get_mut(probe_name) {
                    slot.turns += *turns; slot.branch = preserved_branch.clone();
                    slot.status = ProbeExecStatus::Escalated { escalation: escalation.clone() };
                }
                self.completion_epoch += 1;
            }
            PoolEvent::ExecutorFailed { probe_name, error } => {
                if let Some(slot) = self.slots.get_mut(probe_name) { slot.status = ProbeExecStatus::Failed { error: error.clone() }; }
                self.completion_epoch += 1;
            }
            PoolEvent::StepsUpdated { .. } | PoolEvent::ExecutorEvent { .. } | PoolEvent::SteeringDelivered { .. } => {}
        }
    }

    pub fn status_snapshot(&self, filter: Option<&str>) -> String {
        let selected: Vec<&ProbeSlot> = self.slots.values().filter(|s| filter.is_none_or(|f| s.probe_name == f)).collect();
        if selected.is_empty() {
            return filter.map_or_else(|| "No active executors.".into(), |f| format!("No executor found for probe '{f}'."));
        }
        let mut out = String::new();
        for slot in selected {
            let tr = slot.steering_track.lock();
            let steer_note = if !tr.queued_seqs.is_empty() { format!(" | steering queued: {:?}, delivered <= #{}", tr.queued_seqs, tr.delivered_seq) }
                else if tr.delivered_seq > 0 { format!(" | steering delivered <= #{}", tr.delivered_seq) } else { String::new() };
            let _ = writeln!(out, "- {} [{}]{steer_note}", slot.probe_name, slot.status.label());
            let steps = slot.checklist.format_compact();
            if !steps.is_empty() { out.push_str(&steps); out.push('\n'); }
            match &slot.status {
                ProbeExecStatus::Blocked { message } => { let _ = writeln!(out, "  blocker: {}", message.chars().take(180).collect::<String>()); }
                ProbeExecStatus::Failed { error } => { let _ = writeln!(out, "  error: {}", error.chars().take(180).collect::<String>()); }
                _ => {}
            }
        }
        out.trim_end().to_string()
    }

    /// Runs cross-Probe verification + Merger (only if conflict or cross-Probe regression) + `$0` Walkthrough Report.
    pub async fn finalize_all(&mut self, goal: &str) -> Result<FinalizeOutcome> {
        let all_specs: Vec<ProbeSpec> = self.slots.values().map(|s| s.spec.clone()).collect();
        let all_ro_paths: Vec<PathBuf> = self.slots.values().map(|s| s.probe_dir.clone()).collect();
        let (mut conflicted, mut repo_root) = (Vec::new(), None);
        for slot in self.slots.values() {
            if let ProbeExecStatus::Passed { merged: false, conflict: Some(detail), .. } = &slot.status && let Some(br) = &slot.branch {
                conflicted.push((br.clone(), detail.clone()));
                if repo_root.is_none() { repo_root = slot.repo_root.clone(); }
            }
        }
        if repo_root.is_none() && is_git_workspace(&self.config.workspace_dir) { repo_root = Some(resolve_repo_root(&self.config.workspace_dir).0); }

        match reconcile_merged_worktrees(&self.config, repo_root.as_deref(), Arc::clone(&self.llm), all_specs.clone(), all_ro_paths, self.evaluator.clone(), self.approver.clone(), goal, conflicted).await? {
            ReconcileOutcome::AllPassed => {
                for slot in self.slots.values_mut() {
                    if let ProbeExecStatus::Passed { merged, conflict, .. } = &mut slot.status { *merged = true; *conflict = None; }
                    slot.branch = None;
                }
                let summary: String = self.slots.values().filter_map(|s| match &s.status {
                    ProbeExecStatus::Passed { summary, .. } => Some(format!("{}: {summary}", s.probe_name)), _ => None,
                }).collect::<Vec<_>>().join("; ");
                let report = finalize_run_walkthrough(&self.config, goal.to_string(), summary, false, false, &all_specs, self.evaluator.clone(), self.build_telemetry_snapshot()).await?;
                self.finalized_epoch = self.completion_epoch;
                Ok(FinalizeOutcome::Verified(Box::new(report)))
            }
            ReconcileOutcome::Escalated(esc) => Ok(FinalizeOutcome::Escalated(esc)),
            ReconcileOutcome::Unresolved(detail) => Ok(FinalizeOutcome::Unresolved(detail)),
        }
    }

    fn build_telemetry_snapshot(&self) -> RunTelemetrySnapshot {
        let turns: usize = self.slots.values().map(|s| s.turns).sum();
        let self_prunes: usize = self.slots.values().map(|s| s.self_prunes).sum();
        let (input_tokens, cached_tokens, output_tokens, reasoning_tokens, cost_usd, extra_prunes) = self.session_usage.as_ref().map_or((0, 0, 0, 0, 0.0, 0), |u| {
            let now = u.lock().unwrap_or_else(|e| e.into_inner()).clone();
            (
                now.input_tokens.saturating_sub(self.usage_baseline.input_tokens), now.cached_tokens.saturating_sub(self.usage_baseline.cached_tokens),
                now.output_tokens.saturating_sub(self.usage_baseline.output_tokens), now.reasoning_tokens.saturating_sub(self.usage_baseline.reasoning_tokens),
                (now.cost_usd - self.usage_baseline.cost_usd).max(0.0), now.self_prunes.saturating_sub(self.usage_baseline.self_prunes),
            )
        });
        let cache_hit_pct = if input_tokens == 0 { 0.0 } else { (cached_tokens as f64 / input_tokens as f64) * 100.0 };
        RunTelemetrySnapshot {
            turns, wall_ms: self.run_started.elapsed().as_millis() as u64, input_tokens, cached_tokens, cache_hit_pct,
            output_tokens, reasoning_tokens, cost_usd, self_prunes: self_prunes.max(extra_prunes), model: self.config.executor_model.clone(),
        }
    }

    pub fn shutdown_all(&mut self) {
        for slot in self.slots.values_mut() { *slot.steering_tx_slot.lock() = None; if let Some(h) = slot.task.take() { h.abort(); } }
    }

    fn launch_slot_task(&mut self, probe_name: &str, kickoff: String) {
        let seq = self.spawn_seq.fetch_add(1, Ordering::Relaxed);
        let Some(slot) = self.slots.get_mut(probe_name) else { return };
        slot.status = ProbeExecStatus::Running;
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        *slot.steering_tx_slot.lock() = Some(steer_tx);

        let (base_cfg, llm, eval, approver) = (self.config.clone(), Arc::clone(&self.llm), self.evaluator.clone(), self.approver.clone());
        let (sem, direct_sem, pool_tx) = (Arc::clone(&self.max_parallel_sem), Arc::clone(&self.direct_ws_sem), self.tx.clone());
        let (pname, spec, probe_dir, checklist) = (slot.probe_name.clone(), slot.spec.clone(), slot.probe_dir.clone(), slot.checklist.clone());
        let (tx_slot, steer_track, run_mutex, has_preserved_branch) = (
            Arc::clone(&slot.steering_tx_slot), Arc::clone(&slot.steering_track), Arc::clone(&slot.run_mutex), slot.branch.is_some(),
        );
        if let (Some(pid), Some(cid)) = (&base_cfg.project_id, &base_cfg.conversation_id)
            && let Some(store) = SessionStore::from_project_data_dir(&base_cfg.project_data_dir)
        {
            let _ = store.register_subconversation(pid, cid, &format!("executor:{pname}"), "executor", &format!("subconversations/executors/{}.jsonl", sanitize_slug(&pname)));
        }

        let handle = tokio::spawn(async move {
            let (_run_lock, _permit) = (run_mutex.lock().await, sem.acquire_owned().await.expect("semaphore open"));
            let ws_check = base_cfg.workspace_dir.clone();
            let use_wt = git_blocking("check worktree mode", move || {
                let _ = ensure_workspace_git_repo(&ws_check);
                Ok(should_use_worktrees(&ws_check, 1, has_preserved_branch))
            }).await.unwrap_or(false);

            let _direct_permit = if !use_wt { Some(direct_sem.acquire_owned().await.expect("semaphore open")) } else { None };
            let mut alloc = if use_wt {
                match allocate_probe_worktree(&base_cfg, &pname, seq).await {
                    Ok(a) => Some(a),
                    Err(e) => { *tx_slot.lock() = None; let _ = pool_tx.send(PoolEvent::ExecutorFailed { probe_name: pname, error: format!("allocate worktree: {e:#}") }); return; }
                }
            } else { None };

            let mut exec_cfg = base_cfg.clone();
            let hidden_orig = alloc.as_ref().map(|a| { exec_cfg.workspace_dir = a.workspace_dir.clone(); base_cfg.workspace_dir.clone() });
            exec_cfg.executor_transcript_override = Some(base_cfg.executor_thread_transcript_path(&pname));

            let mut exec = ExecutorLoop::new(&exec_cfg, llm.as_ref(), vec![spec], eval)
                .with_probe_name(pname.clone()).with_readonly_probe_paths(vec![probe_dir])
                .with_checklist(checklist).with_steering(steer_rx, Arc::clone(&tx_slot)).with_web_research(Arc::clone(&llm));
            if let Some(orig) = hidden_orig { exec = exec.with_hidden_repo_root(orig); }
            if let Some(app) = approver { exec = exec.with_approver(app); }

            let (tx_ev, pn_ev, track_ev) = (pool_tx.clone(), pname.clone(), Arc::clone(&steer_track));
            let outcome = exec.run(&kickoff, &mut |ev| match &ev {
                ExecutorEvent::StepsUpdated { steps } => { let _ = tx_ev.send(PoolEvent::StepsUpdated { probe_name: pn_ev.clone(), steps: steps.clone() }); }
                ExecutorEvent::SteeringDelivered { seq } => {
                    { let mut tr = track_ev.lock(); tr.queued_seqs.retain(|&s| s > *seq); tr.delivered_seq = tr.delivered_seq.max(*seq); }
                    let _ = tx_ev.send(PoolEvent::SteeringDelivered { probe_name: pn_ev.clone(), seq: *seq });
                }
                _ => { let _ = tx_ev.send(PoolEvent::ExecutorEvent { probe_name: pn_ev.clone(), event: ev }); }
            }).await;

            match outcome {
                Ok(ExecutorOutcome::Passed { summary, turns, self_prunes, .. }) => {
                    let (mut merged, mut conflict, mut preserved_branch) = (true, None, None);
                    if let Some(mut a) = alloc.take() {
                        let (gp, cmsg) = (a.guard.path.clone(), format!("mochi: complete probe {pname}"));
                        if let Err(e) = git_blocking("git commit worktree", move || stage_and_commit_if_dirty(&gp, &cmsg)).await {
                            a.guard.remove_now_async().await;
                            let _ = pool_tx.send(PoolEvent::ExecutorFailed { probe_name: pname, error: format!("commit worktree: {e:#}") });
                            return;
                        }
                        a.guard.keep_branch = true; a.guard.remove_now_async().await;
                        match try_merge_branch_clean(a.repo_root.clone(), a.branch.clone()).await {
                            Ok(Ok(())) => { delete_branch_async(a.repo_root, a.branch).await; merged = true; }
                            Ok(Err(detail)) => { merged = false; conflict = Some(detail); preserved_branch = Some(a.branch); }
                            Err(e) => { merged = false; conflict = Some(format!("merge error: {e:#}")); preserved_branch = Some(a.branch); }
                        }
                    }
                    let _ = pool_tx.send(PoolEvent::ExecutorFinished { probe_name: pname, passed: true, merged, conflict, summary, turns, self_prunes, preserved_branch });
                }
                Ok(ExecutorOutcome::Blocked { message, turns, self_prunes, .. }) => {
                    let preserved_branch = preserve_wip_branch(alloc.take(), "git commit blocked wip", format!("mochi: wip blocked on {pname}")).await;
                    let _ = pool_tx.send(PoolEvent::ExecutorFinished { probe_name: pname, passed: false, merged: false, conflict: None, summary: message, turns, self_prunes, preserved_branch });
                }
                Ok(ExecutorOutcome::EscalatedToUser { escalation, turns }) => {
                    let preserved_branch = preserve_wip_branch(alloc.take(), "git commit escalation wip", format!("mochi: wip escalation pause on {pname}")).await;
                    let _ = pool_tx.send(PoolEvent::ExecutorEscalated { probe_name: pname, escalation, turns, preserved_branch });
                }
                Ok(ExecutorOutcome::MaxTurnsReached { turns }) => {
                    let preserved_branch = preserve_wip_branch(alloc.take(), "git commit max_turns wip", format!("mochi: wip max_turns pause on {pname}")).await;
                    let _ = pool_tx.send(PoolEvent::ExecutorFinished {
                        probe_name: pname, passed: false, merged: false, conflict: None,
                        summary: format!("Reached max turns ({turns}) without passing done."), turns, self_prunes: 0, preserved_branch,
                    });
                }
                Err(e) => {
                    if let Some(mut a) = alloc.take() { a.guard.remove_now_async().await; }
                    let _ = pool_tx.send(PoolEvent::ExecutorFailed { probe_name: pname, error: format!("{e:#}") });
                }
            }
        });

        slot.task = Some(handle);
        if is_git_workspace(&self.config.workspace_dir) { slot.repo_root = Some(resolve_repo_root(&self.config.workspace_dir).0); }
    }
}

impl Drop for ExecutorPool { fn drop(&mut self) { self.shutdown_all(); } }
