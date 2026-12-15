use crate::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use crate::clone::parse_clone_verdict;
use crate::config::{DeciderKind, MochiConfig};
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::probe_workers::{
    adjudicate_probe_appeal_standalone, run_planned_probe_lifecycle, run_probe_hardening_loop,
};
use crate::rust_probe::discover_probes_in_dir;
use crate::session::sanitize_slug;
use crate::tools::verdict_decider_tools;
use anyhow::{Context, Result};
use async_trait::async_trait;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};
use tokio::task::JoinHandle;

const MAX_FINALIZE_SUMMARY_CHARS: usize = 2000;
const MAX_CONCURRENT_PROBE_AUTHORS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbePlanItem {
    pub probe_name: String,
    pub probe_id: String,
    pub stake: u8,
    pub scope_and_requirements: String,
    /// Verbatim incoming user/task request attached structurally by Mochi's runtime so
    /// global constraints and prohibitions can never be lost in summarization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_request: Option<String>,
}

#[derive(Debug, Clone)]
pub enum PlanEvent {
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

/// Tracks authorized per-Probe Specifier writes so Executor's tamper-detection (`verify_hashes`)
/// never false-positives on concurrent background hardening patches, while still failing closed on
/// any unauthorized edit or deletion.
#[derive(Default)]
pub struct ProbeWriteGuard {
    active: AtomicUsize,
    permitted_hashes: Mutex<HashMap<PathBuf, HashSet<String>>>,
}

pub struct ProbeWritePermit<'a> {
    guard: &'a ProbeWriteGuard,
}

impl Drop for ProbeWritePermit<'_> {
    fn drop(&mut self) {
        self.guard.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ProbeWriteGuard {
    pub fn begin_write(&self) -> ProbeWritePermit<'_> {
        self.active.fetch_add(1, Ordering::AcqRel);
        ProbeWritePermit { guard: self }
    }

    pub fn active_writes(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    pub fn record_hash(&self, path: &Path) {
        let Ok(bytes) = std::fs::read(path) else { return; };
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let mut map = self.permitted_hashes.lock();
        map.entry(path.to_path_buf()).or_default().insert(hash.clone());
        if let Ok(canon) = std::fs::canonicalize(path) {
            map.entry(canon).or_default().insert(hash);
        }
    }

    pub fn is_permitted(&self, path: &Path, actual_hash: &str) -> bool {
        let map = self.permitted_hashes.lock();
        if map.get(path).is_some_and(|set| set.contains(actual_hash)) {
            return true;
        }
        if let Ok(canon) = std::fs::canonicalize(path)
            && map.get(&canon).is_some_and(|set| set.contains(actual_hash))
        {
            return true;
        }
        false
    }
}

#[derive(Debug, Clone)]
pub struct ProbeVersion {
    pub version: u64,
    pub spec: ProbeSpec,
    pub changelog: String,
    pub finalized: bool,
}

#[derive(Debug, Default, Clone)]
pub struct ExploitAudit {
    pub bash_runs: usize,
    pub blocked_bypasses: usize,
    pub exploits_patched: usize,
}

pub struct ProbeUpdateRequest {
    pub item: ProbePlanItem,
    pub ready_tx: oneshot::Sender<Result<(PathBuf, ProbeSpec)>>,
}

pub struct ProbeAppealRequest {
    pub appeal: Appeal,
    pub reply_tx: oneshot::Sender<Result<AppealResolution>>,
}

pub type ProbeReadyWaiter = oneshot::Receiver<Result<(PathBuf, ProbeSpec)>>;

struct ProbeWorkerEntry {
    rx: watch::Receiver<ProbeVersion>,
    tx: watch::Sender<ProbeVersion>,
    update_tx: mpsc::UnboundedSender<ProbeUpdateRequest>,
    appeal_tx: mpsc::UnboundedSender<ProbeAppealRequest>,
    handle: JoinHandle<()>,
}

/// Persistent, live-routable coordinator for N parallel per-Probe `Specifier -> Exploiter <-> Specifier`
/// workers:
/// - New `probe_name`s spawn clean-start per-Probe Specifiers in parallel, unlock matching Executors
///   immediately on v1, and continue adversarial hardening in the background.
/// - Existing `probe_name`s route requirement edits directly into that Probe's already-warm
///   per-Probe Specifier mailbox (`vN+1` on the same transcript), resetting `finalized = false` and
///   pushing live upgrades to both Exploiter and running Executors.
/// - Retracted `remove_probes` cleanly abort their workers and remove their `.rs` files.
pub struct ProbeHub {
    workers: Mutex<HashMap<String, ProbeWorkerEntry>>,
    notify: Arc<Notify>,
    sem: Arc<Semaphore>,
    v1_waiters: Mutex<Vec<ProbeReadyWaiter>>,
    write_guard: Arc<ProbeWriteGuard>,
}

impl ProbeHub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            workers: Mutex::new(HashMap::new()),
            notify: Arc::new(Notify::new()),
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT_PROBE_AUTHORS)),
            v1_waiters: Mutex::new(Vec::new()),
            write_guard: Arc::new(ProbeWriteGuard::default()),
        })
    }

    pub fn write_guard(&self) -> Arc<ProbeWriteGuard> {
        Arc::clone(&self.write_guard)
    }

    pub fn has_workers(&self) -> bool {
        !self.workers.lock().is_empty()
    }

    /// Spawns N parallel per-Probe Specifier-Exploiter loops from Companion's plan.
    pub fn spawn_from_plan(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        plan: Vec<ProbePlanItem>,
    ) -> Arc<Self> {
        let hub = Self::new();
        let waiters = hub.apply_plan(config, llm, plan, &[]);
        hub.v1_waiters.lock().extend(waiters);
        hub
    }

    /// Creates a `SpecifierAdjudicator` backed by this `ProbeHub` so Executor appeals route
    /// directly to the owning Probe's Specifier-Exploiter loop (or standalone Specifier).
    pub fn adjudicator(
        self: &Arc<Self>,
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
    ) -> HubAdjudicator {
        HubAdjudicator {
            config,
            llm,
            hub: Arc::clone(self),
        }
    }

    /// Applies an incremental or full Probe plan from Companion to this persistent `ProbeHub`:
    /// - `remove_probes`: aborts running workers, removes channels, and deletes `probes/<slug>.rs`.
    /// - `upsert_probes`:
    ///   - if `probe_name` already has a live worker in this hub, routes the edit directly into its
    ///     warm mailbox (`update_tx`) and flips `finalized = false`;
    ///   - otherwise spawns a new clean-start per-Probe Specifier (or resumes an existing
    ///     `specifier_<slug>.jsonl` if a previous worker had exited).
    ///
    /// Returns per-batch waiters resolving when each upserted Probe publishes its new revision.
    pub fn apply_plan(
        &self,
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        upsert_probes: Vec<ProbePlanItem>,
        remove_probes: &[String],
    ) -> Vec<ProbeReadyWaiter> {
        let mut workers = self.workers.lock();
        let mut removed_any = false;
        for rem in remove_probes {
            let slug = sanitize_slug(rem);
            if let Some(entry) = workers.remove(&slug) {
                entry.handle.abort();
                removed_any = true;
            }
            let _ = std::fs::remove_file(config.probes_dir().join(format!("{slug}.rs")));
        }
        if removed_any {
            self.notify.notify_waiters();
        }

        let mut seen_in_batch = HashSet::with_capacity(upsert_probes.len());
        let mut waiters = Vec::with_capacity(upsert_probes.len());
        for mut item in upsert_probes {
            let base = sanitize_slug(&item.probe_name);
            let mut slug = base.clone();
            let mut suffix = 2usize;
            while !seen_in_batch.insert(slug.clone()) {
                slug = format!("{base}_{suffix}");
                suffix += 1;
            }
            item.probe_name = slug.clone();

            // Route edit to existing live warm worker if present.
            if let Some(entry) = workers.get(&slug)
                && !entry.handle.is_finished()
            {
                let (ready_tx, ready_rx) = oneshot::channel();
                let cur = entry.rx.borrow().clone();
                let _ = entry.tx.send(ProbeVersion {
                    version: cur.version,
                    spec: cur.spec,
                    changelog: cur.changelog,
                    finalized: false,
                });
                self.notify.notify_waiters();
                match entry.update_tx.send(ProbeUpdateRequest {
                    item: item.clone(),
                    ready_tx,
                }) {
                    Ok(()) => {
                        waiters.push(ready_rx);
                        continue;
                    }
                    Err(_) => {
                        // Worker just exited; fall through to respawn cleanly while preserving prev_version.
                    }
                }
            }

            let probe_path = config.probes_dir().join(format!("{slug}.rs"));
            let prev_version = workers
                .get(&slug)
                .map(|e| e.rx.borrow().version)
                .unwrap_or(0);
            if let Some(old) = workers.remove(&slug) {
                old.handle.abort();
            }
            let placeholder = ProbeSpec {
                name: slug.clone(),
                adapter_cmd: vec![],
                resource_version: format!("v{prev_version}"),
                probe_binary: None,
                probe_source_hash: None,
                requests: vec![],
            };
            let (tx, rx) = watch::channel(ProbeVersion {
                version: prev_version,
                spec: placeholder,
                changelog: "authoring".into(),
                finalized: false,
            });
            let (v1_tx, v1_rx) = oneshot::channel();
            let (update_tx, update_rx) = mpsc::unbounded_channel();
            let (appeal_tx, appeal_rx) = mpsc::unbounded_channel();
            let (cfg_c, llm_c, sem_c, notify_c, tx_c, wg_c) = (
                config.clone(),
                Arc::clone(&llm),
                Arc::clone(&self.sem),
                Arc::clone(&self.notify),
                tx.clone(),
                Arc::clone(&self.write_guard),
            );
            let handle = tokio::spawn(async move {
                run_planned_probe_lifecycle(
                    cfg_c,
                    llm_c,
                    item,
                    probe_path,
                    prev_version,
                    sem_c,
                    v1_tx,
                    tx_c,
                    update_rx,
                    appeal_rx,
                    notify_c,
                    wg_c,
                )
                .await;
            });
            workers.insert(
                slug,
                ProbeWorkerEntry {
                    rx,
                    tx,
                    update_tx,
                    appeal_tx,
                    handle,
                },
            );
            waiters.push(v1_rx);
        }
        waiters
    }

    /// Spawns per-Probe `Exploiter <-> Specifier` hardening threads for existing compiled v1 Probes.
    pub fn spawn_all(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        probes: &[(PathBuf, ProbeSpec)],
    ) -> Arc<Self> {
        let hub = Self::new();
        let enabled = config.max_hardening_rounds > 0;
        let mut workers = hub.workers.lock();
        for (path, spec) in probes {
            let init = ProbeVersion {
                version: 1,
                spec: spec.clone(),
                changelog: "initial".into(),
                finalized: !enabled,
            };
            let (tx, rx) = watch::channel(init);
            let (update_tx, update_rx) = mpsc::unbounded_channel();
            let (appeal_tx, appeal_rx) = mpsc::unbounded_channel();
            let handle = if enabled {
                let (cfg_c, llm_c, p_c, s_c, notify_c, tx_c, wg_c) = (
                    config.clone(),
                    Arc::clone(&llm),
                    path.clone(),
                    spec.clone(),
                    Arc::clone(&hub.notify),
                    tx.clone(),
                    Arc::clone(&hub.write_guard),
                );
                tokio::spawn(async move {
                    run_probe_hardening_loop(
                        cfg_c, llm_c, p_c, s_c, tx_c, update_rx, appeal_rx, notify_c, wg_c,
                    )
                    .await;
                })
            } else {
                tokio::spawn(async {})
            };
            workers.insert(
                spec.name.clone(),
                ProbeWorkerEntry {
                    rx,
                    tx,
                    update_tx,
                    appeal_tx,
                    handle,
                },
            );
        }
        drop(workers);
        hub
    }

    /// Awaits a batch of upserted Probe waiters to finish compiling their new revision.
    /// Fails loudly if ANY planned probe failed (never silently drops missing probes).
    pub async fn wait_ready(waiters: Vec<ProbeReadyWaiter>) -> Result<Vec<(PathBuf, ProbeSpec)>> {
        let mut out = Vec::with_capacity(waiters.len());
        let mut errs = Vec::new();
        for rx in waiters {
            match rx.await {
                Ok(Ok(pair)) => out.push(pair),
                Ok(Err(e)) => errs.push(format!("{e:#}")),
                Err(_) => errs.push("per-probe Specifier task terminated before publishing".into()),
            }
        }
        if !errs.is_empty() {
            anyhow::bail!(
                "Parallel per-Probe Specifier failure ({} failed, {} succeeded):\n- {}",
                errs.len(),
                out.len(),
                errs.join("\n- ")
            );
        }
        Ok(out)
    }

    /// Awaits all initial probe waiters queued by `spawn_from_plan`.
    pub async fn wait_initial_probes(&self) -> Result<Vec<(PathBuf, ProbeSpec)>> {
        let waiters: Vec<ProbeReadyWaiter> = self.v1_waiters.lock().drain(..).collect();
        Self::wait_ready(waiters).await
    }

    pub fn poll_updates(
        &self,
        probe_names: &[String],
        seen_versions: &mut HashMap<String, u64>,
    ) -> Vec<ProbeVersion> {
        let workers = self.workers.lock();
        let mut out = Vec::new();
        for name in probe_names {
            let Some(entry) = workers.get(name) else {
                continue;
            };
            let cur = entry.rx.borrow().clone();
            let prev = seen_versions.get(name).copied().unwrap_or(1);
            if cur.version > prev {
                seen_versions.insert(name.clone(), cur.version);
                out.push(cur);
            }
        }
        out
    }

    pub fn all_finalized(&self, probe_names: &[String]) -> bool {
        let workers = self.workers.lock();
        probe_names
            .iter()
            .all(|n| workers.get(n).is_none_or(|e| e.rx.borrow().finalized))
    }

    pub fn latest_spec(&self, name: &str) -> Option<ProbeSpec> {
        self.workers.lock().get(name).map(|e| e.rx.borrow().spec.clone())
    }

    pub fn apply_updates(probes: &mut [ProbeSpec], updates: &[ProbeVersion]) -> String {
        let mut lines = Vec::new();
        for u in updates {
            if let Some(slot) = probes.iter_mut().find(|p| p.name == u.spec.name) {
                *slot = u.spec.clone();
            }
            lines.push(format!(
                "- Probe `{}` hardened/updated to v{}: {} ({} checks)",
                u.spec.name,
                u.version,
                u.changelog,
                u.spec.requests.len()
            ));
        }
        format!(
            "[LIVE PROBE UPDATE from Specifier]:\n{}\nRe-run `mochi probe run` in `bash` to verify your deliverable against the updated Probe(s).",
            lines.join("\n")
        )
    }

    /// Blocks until either any watched Probe publishes a newer version OR all watched Probes are finalized.
    pub async fn wait_for_update_or_finalized(
        &self,
        probe_names: &[String],
        seen_versions: &mut HashMap<String, u64>,
    ) -> Vec<ProbeVersion> {
        loop {
            let notified = self.notify.notified();
            let ups = self.poll_updates(probe_names, seen_versions);
            if !ups.is_empty() || self.all_finalized(probe_names) {
                return ups;
            }
            notified.await;
        }
    }

    /// Routes an Executor Appeal directly to the target Probe's Specifier:
    /// - If the Probe's `Specifier <-> Exploiter` worker is still live in this hub, wakes that
    ///   warm Per-Probe Specifier (and if fixed while hardening is ongoing, feeds the new Probe
    ///   revision to the running Exploiter for its remaining turns).
    /// - If the worker has already stopped (or was never spawned here), runs the Per-Probe
    ///   Specifier alone on its persistent `specifier_<probe>.jsonl` transcript without restarting
    ///   Exploiter.
    pub async fn adjudicate_appeal(
        &self,
        config: &MochiConfig,
        llm: &Arc<dyn LlmClient>,
        appeal: &Appeal,
    ) -> Result<AppealResolution> {
        let slug = sanitize_slug(&appeal.probe_name);
        let live_tx = {
            let workers = self.workers.lock();
            workers
                .get(&slug)
                .filter(|e| !e.handle.is_finished())
                .map(|e| e.appeal_tx.clone())
        };
        if let Some(appeal_tx) = live_tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            if appeal_tx
                .send(ProbeAppealRequest {
                    appeal: appeal.clone(),
                    reply_tx,
                })
                .is_ok()
                && let Ok(res) = reply_rx.await
            {
                return res;
            }
        }
        adjudicate_probe_appeal_standalone(config, llm.as_ref(), appeal, &self.write_guard).await
    }

    pub fn abort_all(&self) {
        for (_, entry) in self.workers.lock().drain() {
            entry.handle.abort();
        }
        self.notify.notify_waiters();
    }
}

impl Drop for ProbeHub {
    fn drop(&mut self) {
        self.abort_all();
    }
}

/// Decision-Model gate that audits the Exploiter's objective attempt log + summary before
/// finalizing a Probe and releasing its matching Executor.
pub async fn evaluate_finalize_gate(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    probe_name: &str,
    version: u64,
    req_count: usize,
    audit: &ExploitAudit,
    raw_summary: &str,
) -> Result<(bool, String)> {
    let summary: String = raw_summary.trim().chars().take(MAX_FINALIZE_SUMMARY_CHARS).collect();
    let gate_sid = config.session_id("probe_gate", probe_name);
    let state = format!(
        "Probe `{probe_name}` (v{version}, {req_count} requests).\n\
         Objective Audit Receipt: bash_runs={}, blocked_bypasses={}, verified_exploits_patched={}.\n\
         Exploiter's Finalization Summary:\n{summary}",
        audit.bash_runs, audit.blocked_bypasses, audit.exploits_patched
    );
    let instructions = "Decide if Exploiter ran concrete, tool-backed or boundary-probing attacks (including shortcutting or low-quality bypass attempts) and proved this Probe resists bypasses. Reject zero/minimal checks, manual happy-path tweaks, or shallow summaries.";
    let t_crit = "Approve: Exploiter ran real concrete attacks (Audit Receipt + summary) testing realistic failure modes and shortcuts, proving the Probe holds";
    let f_crit = "Reject: shallow summary, minimal checks, or obvious untested loopholes where a shortcutting Executor could pass";
    if config.decider_kind == DeciderKind::Decision
        && let Ok(Some((approved, prob))) = llm
            .decide_noul(
                &config.decider_model,
                Value::String(state.clone()),
                instructions,
                t_crit,
                f_crit,
                Some(&gate_sid),
            )
            .await
    {
        return Ok((approved, format!("p={prob:.2}")));
    }
    let llm_model = if config.decider_kind == DeciderKind::Llm {
        &config.decider_model
    } else {
        &config.specifier_model
    };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state)]);
    let resp = llm
        .respond(
            ResponseRequest::new(llm_model, &input)
                .with_instructions(&format!("{instructions} Call `decide_verdict`."))
                .with_tools(&tools, ToolChoice::Named("decide_verdict".into()))
                .with_max_output_tokens(256)
                .with_session_id(&gate_sid),
        )
        .await?;
    let txt = resp.output_text();
    Ok(parse_clone_verdict(
        resp.function_calls()
            .first()
            .map(|(_, _, a)| *a)
            .unwrap_or(&txt),
    ))
}

/// Routes Executor Appeals directly to the owning Probe's Specifier-Exploiter loop (or standalone
/// Specifier if its Exploiter already stopped).
pub struct HubAdjudicator {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    hub: Arc<ProbeHub>,
}

#[async_trait]
impl SpecifierAdjudicator for HubAdjudicator {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        self.hub.adjudicate_appeal(&self.config, &self.llm, appeal).await
    }
}

/// Compact per-Probe snapshot keyed by stem for Companion's living-ledger delta sync.
pub fn snapshot_probes_compact(probes_dir: &Path, ledger_path: &Path) -> BTreeMap<String, String> {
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

pub type LoadedProbes = Vec<(PathBuf, ProbeSpec)>;

pub async fn validate_probes_dir(
    config: &MochiConfig,
    force: bool,
    on_event: &mut (dyn FnMut(PlanEvent) + Send),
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
        Ok(("OK: Probes compiled and LivingLedger validated.".into(), true, discovered))
    } else if force {
        on_event(PlanEvent::ValidationFailed { errors: errs });
        save_locked()?;
        Ok(("Max steps reached.".into(), true, discovered))
    } else {
        on_event(PlanEvent::ValidationFailed { errors: errs.clone() });
        Ok((
            format!("LEDGER VALIDATION FAILED — fix Probe metadata/build errors:\n- {}", errs.join("\n- ")),
            false,
            None,
        ))
    }
}
