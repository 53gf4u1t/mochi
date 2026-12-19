use crate::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use crate::config::MochiConfig;
use crate::ledger::LivingLedger;
use crate::llm::LlmClient;
use crate::probe::ProbeSpec;
use crate::probe_workers::{adjudicate_probe_appeal_standalone, run_planned_probe_lifecycle, run_probe_hardening_loop};
use crate::protocol::DelegationPacket;
use crate::rust_probe::discover_probes_in_dir_caged;
use crate::session::sanitize_slug;
use anyhow::{Context, Result};
use async_trait::async_trait;
use futures::stream::{FuturesUnordered, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering}};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};
use tokio::task::{AbortHandle, JoinHandle};

const MAX_CONCURRENT_PROBE_AUTHORS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbePlanItem {
    pub probe_name: String,
    pub stake: u8,
    pub packet: DelegationPacket,
}

impl ProbePlanItem {
    /// Parses a flat wire JSON item (`probe_name`, `stake`, plus 9 flat delegation fields; `prohibitions` stamped from plan top level).
    pub fn from_wire_value(v: &serde_json::Value) -> std::result::Result<Self, Vec<String>> {
        let packet = DelegationPacket::parse_and_validate_stage1_probe_item(v)?;
        let probe_name = v.get("probe_name").and_then(serde_json::Value::as_str).unwrap_or("").trim().to_string();
        let stake = v.get("stake").and_then(serde_json::Value::as_u64).unwrap_or(0) as u8;
        if probe_name.is_empty() || !(1..=10).contains(&stake) {
            return Err(vec!["Invalid `probe_name` or `stake` (1..=10).".into()]);
        }
        Ok(Self { probe_name, stake, packet })
    }
    pub fn with_prohibitions(mut self, prohibitions: &[String]) -> Self {
        for p in prohibitions {
            let t = p.trim();
            if !t.is_empty() && !self.packet.boundaries.prohibitions.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                self.packet.boundaries.prohibitions.push(t.to_string());
            }
        }
        self
    }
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

#[derive(Default)]
pub struct ProbeWriteGuard {
    active: AtomicUsize,
    epoch: AtomicU64,
    notify: Notify,
    permitted_hashes: Mutex<HashMap<PathBuf, HashSet<String>>>,
}

pub struct ProbeWritePermit<'a> { guard: &'a ProbeWriteGuard }
impl Drop for ProbeWritePermit<'_> {
    fn drop(&mut self) {
        self.guard.epoch.fetch_add(1, Ordering::AcqRel);
        if self.guard.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.guard.notify.notify_waiters();
        }
    }
}

impl ProbeWriteGuard {
    pub fn begin_write(&self) -> ProbeWritePermit<'_> {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.active.fetch_add(1, Ordering::AcqRel);
        ProbeWritePermit { guard: self }
    }
    pub fn active_writes(&self) -> usize { self.active.load(Ordering::Acquire) }
    pub fn epoch(&self) -> u64 { self.epoch.load(Ordering::Acquire) }

    pub async fn wait_until_idle(&self) {
        loop {
            let notified = self.notify.notified();
            if self.active.load(Ordering::Acquire) == 0 { return; }
            notified.await;
        }
    }

    pub fn record_hash(&self, path: &Path) {
        let Ok(hash) = crate::rust_probe::hash_probe_tree(path) else { return };
        let mut map = self.permitted_hashes.lock();
        map.entry(path.to_path_buf()).or_default().insert(hash.clone());
        if let Ok(canon) = std::fs::canonicalize(path) { map.entry(canon).or_default().insert(hash); }
    }

    pub fn is_permitted(&self, path: &Path, actual_hash: &str) -> bool {
        let map = self.permitted_hashes.lock();
        map.get(path).is_some_and(|s| s.contains(actual_hash))
            || std::fs::canonicalize(path).ok().is_some_and(|c| map.get(&c).is_some_and(|s| s.contains(actual_hash)))
    }
}

#[derive(Debug, Clone)]
pub struct ProbeVersion { pub version: u64, pub spec: ProbeSpec, pub changelog: String, pub finalized: bool }

pub struct ProbeUpdateRequest { pub item: ProbePlanItem, pub user_request: String, pub ready_tx: oneshot::Sender<Result<(PathBuf, ProbeSpec)>> }
pub struct ProbeAppealRequest { pub appeal: Appeal, pub reply_tx: oneshot::Sender<Result<AppealResolution>> }
pub struct ProbeReadyWaiter {
    rx: oneshot::Receiver<Result<(PathBuf, ProbeSpec)>>,
    abort: Option<AbortHandle>,
}
impl ProbeReadyWaiter {
    fn new(rx: oneshot::Receiver<Result<(PathBuf, ProbeSpec)>>, abort: Option<AbortHandle>) -> Self { Self { rx, abort } }
}
pub type LoadedProbes = Vec<(PathBuf, ProbeSpec)>;

struct ProbeWorkerEntry {
    rx: watch::Receiver<ProbeVersion>,
    tx: watch::Sender<ProbeVersion>,
    update_tx: mpsc::UnboundedSender<ProbeUpdateRequest>,
    appeal_tx: mpsc::UnboundedSender<ProbeAppealRequest>,
    accepting_updates: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

pub struct ProbeHub {
    workers: Mutex<HashMap<String, ProbeWorkerEntry>>,
    notify: Arc<Notify>,
    sem: Arc<Semaphore>,
    initial_waiters: Mutex<Vec<ProbeReadyWaiter>>,
    write_guard: Arc<ProbeWriteGuard>,
}

impl ProbeHub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            workers: Mutex::new(HashMap::new()), notify: Arc::new(Notify::new()),
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT_PROBE_AUTHORS)),
            initial_waiters: Mutex::new(Vec::new()), write_guard: Arc::new(ProbeWriteGuard::default()),
        })
    }

    pub fn write_guard(&self) -> Arc<ProbeWriteGuard> { Arc::clone(&self.write_guard) }
    pub fn has_workers(&self) -> bool { !self.workers.lock().is_empty() }

    pub fn spawn_from_plan(config: MochiConfig, llm: Arc<dyn LlmClient>, plan: Vec<ProbePlanItem>, user_request: String) -> Arc<Self> {
        let hub = Self::new();
        let waiters = hub.apply_plan(config, llm, plan, &[], user_request);
        hub.initial_waiters.lock().extend(waiters);
        hub
    }

    pub fn adjudicator(self: &Arc<Self>, config: MochiConfig, llm: Arc<dyn LlmClient>) -> HubAdjudicator {
        HubAdjudicator { config, llm, hub: Arc::clone(self) }
    }

    pub fn apply_plan(&self, config: MochiConfig, llm: Arc<dyn LlmClient>, upsert_probes: Vec<ProbePlanItem>, remove_probes: &[String], user_request: String) -> Vec<ProbeReadyWaiter> {
        let mut paths_to_delete = Vec::with_capacity(remove_probes.len());
        let waiters = {
            let mut workers = self.workers.lock();
            let mut removed_any = false;
            for rem in remove_probes {
                let slug = sanitize_slug(rem);
                if let Some(entry) = workers.remove(&slug) {
                    if let Some(h) = entry.handle { h.abort(); }
                    removed_any = true;
                }
                paths_to_delete.push(config.probes_dir().join(&slug));
            }
            if removed_any { self.notify.notify_waiters(); }

            let (mut seen, mut waiters) = (HashSet::with_capacity(upsert_probes.len()), Vec::with_capacity(upsert_probes.len()));
            for mut item in upsert_probes {
                let base = sanitize_slug(&item.probe_name);
                let (mut slug, mut suffix) = (base.clone(), 2usize);
                while !seen.insert(slug.clone()) { slug = format!("{base}_{suffix}"); suffix += 1; }
                item.probe_name = slug.clone();

                if let Some(entry) = workers.get(&slug)
                    && entry.accepting_updates.load(Ordering::Acquire)
                    && entry.handle.as_ref().is_some_and(|h| !h.is_finished())
                {
                    let (ready_tx, ready_rx) = oneshot::channel();
                    let mut cur = entry.rx.borrow().clone();
                    cur.finalized = false;
                    let _ = entry.tx.send(cur);
                    self.notify.notify_waiters();
                    if entry.update_tx.send(ProbeUpdateRequest { item: item.clone(), user_request: user_request.clone(), ready_tx }).is_ok() {
                        waiters.push(ProbeReadyWaiter::new(ready_rx, None));
                        continue;
                    }
                }
                let probe_dir = config.probes_dir().join(&slug);
                let probe_rs = probe_dir.join("probe.rs");
                let prev_version = workers.get(&slug).map(|e| e.rx.borrow().version).unwrap_or(0);
                if let Some(old) = workers.remove(&slug) {
                    old.accepting_updates.store(false, Ordering::Release);
                    if let Some(h) = old.handle { h.abort(); }
                }
                let placeholder = ProbeSpec {
                    name: slug.clone(), spec_code: String::new(),
                    summary: None, context: None, constraints: vec![], probe_dir: Some(probe_dir.clone()),
                    probe_source_path: Some(probe_rs), probe_binary: None, probe_source_hash: None, requests: vec![],
                };
                let (tx, rx) = watch::channel(ProbeVersion { version: prev_version, spec: placeholder, changelog: "authoring".into(), finalized: false });
                let (ready_tx, ready_rx) = oneshot::channel();
                let ((update_tx, update_rx), (appeal_tx, appeal_rx)) = (mpsc::unbounded_channel(), mpsc::unbounded_channel());
                let accepting = Arc::new(AtomicBool::new(true));
                let (cfg_c, llm_c, sem_c, notify_c, tx_c, wg_c, ureq_c, acc_c) = (config.clone(), Arc::clone(&llm), Arc::clone(&self.sem), Arc::clone(&self.notify), tx.clone(), Arc::clone(&self.write_guard), user_request.clone(), Arc::clone(&accepting));
                let handle = tokio::spawn(async move {
                    run_planned_probe_lifecycle(cfg_c, llm_c, item, ureq_c, probe_dir, prev_version, sem_c, ready_tx, tx_c, update_rx, appeal_rx, notify_c, wg_c, acc_c).await;
                });
                let abort = handle.abort_handle();
                workers.insert(slug, ProbeWorkerEntry { rx, tx, update_tx, appeal_tx, accepting_updates: accepting, handle: Some(handle) });
                waiters.push(ProbeReadyWaiter::new(ready_rx, Some(abort)));
            }
            waiters
        };
        for p in paths_to_delete {
            let _w = crate::shell::begin_authorized_write(&p);
            let _ = std::fs::remove_dir_all(p);
        }
        waiters
    }

    pub fn spawn_all(config: MochiConfig, llm: Arc<dyn LlmClient>, probes: &[(PathBuf, ProbeSpec)]) -> Arc<Self> {
        let hub = Self::new();
        let enabled = config.max_hardening_rounds > 0;
        let mut workers = hub.workers.lock();
        for (path, spec) in probes {
            let slug = path.file_name().and_then(|s| s.to_str()).map(sanitize_slug).filter(|s| !s.is_empty()).unwrap_or_else(|| sanitize_slug(&spec.name));
            let (tx, rx) = watch::channel(ProbeVersion { version: 1, spec: spec.clone(), changelog: "initial".into(), finalized: !enabled });
            let ((update_tx, update_rx), (appeal_tx, appeal_rx)) = (mpsc::unbounded_channel(), mpsc::unbounded_channel());
            let accepting = Arc::new(AtomicBool::new(enabled));
            let handle = enabled.then(|| {
                let (cfg_c, llm_c, p_c, s_c, sem_c, notify_c, tx_c, wg_c, acc_c) = (
                    config.clone(), Arc::clone(&llm), path.clone(), spec.clone(),
                    Arc::clone(&hub.sem), Arc::clone(&hub.notify), tx.clone(), Arc::clone(&hub.write_guard), Arc::clone(&accepting),
                );
                tokio::spawn(async move { run_probe_hardening_loop(cfg_c, llm_c, p_c, s_c, sem_c, tx_c, update_rx, appeal_rx, notify_c, wg_c, acc_c).await; })
            });
            workers.insert(slug, ProbeWorkerEntry { rx, tx, update_tx, appeal_tx, accepting_updates: accepting, handle });
        }
        drop(workers);
        hub
    }

    pub async fn wait_ready(waiters: Vec<ProbeReadyWaiter>) -> Result<LoadedProbes> {
        let total = waiters.len();
        let mut aborts: Vec<Option<AbortHandle>> = Vec::with_capacity(total);
        let mut futs = FuturesUnordered::new();
        for (idx, w) in waiters.into_iter().enumerate() {
            aborts.push(w.abort);
            futs.push(async move { (idx, w.rx.await) });
        }
        let mut out: Vec<(usize, (PathBuf, ProbeSpec))> = Vec::with_capacity(total);
        while let Some((idx, res)) = futs.next().await {
            match res {
                Ok(Ok(pair)) => out.push((idx, pair)),
                Ok(Err(e)) => {
                    for h in aborts.into_iter().flatten() { h.abort(); }
                    anyhow::bail!("Parallel per-Probe Specifier failure ({} succeeded before fail-fast abort):\n- {e:#}", out.len());
                }
                Err(_) => {
                    for h in aborts.into_iter().flatten() { h.abort(); }
                    anyhow::bail!("Parallel per-Probe Specifier failure ({} succeeded before fail-fast abort):\n- per-probe Specifier task terminated before publishing", out.len());
                }
            }
        }
        out.sort_by_key(|(idx, _)| *idx);
        Ok(out.into_iter().map(|(_, p)| p).collect())
    }

    pub async fn wait_initial_probes(&self) -> Result<LoadedProbes> {
        let waiters: Vec<_> = self.initial_waiters.lock().drain(..).collect();
        Self::wait_ready(waiters).await
    }

    pub fn current_version(&self, name: &str) -> u64 {
        let workers = self.workers.lock();
        workers.get(name).or_else(|| workers.get(&sanitize_slug(name))).map(|e| e.rx.borrow().version).unwrap_or(1)
    }

    pub fn poll_updates(&self, probe_names: &[String], seen_versions: &mut HashMap<String, u64>) -> Vec<ProbeVersion> {
        let workers = self.workers.lock();
        let mut out = Vec::new();
        for name in probe_names {
            let Some(entry) = workers.get(name).or_else(|| workers.get(&sanitize_slug(name))) else { continue };
            let cur = entry.rx.borrow().clone();
            if cur.version > seen_versions.get(name).copied().unwrap_or(1) {
                seen_versions.insert(name.clone(), cur.version);
                out.push(cur);
            }
        }
        out
    }

    pub fn all_finalized(&self, probe_names: &[String]) -> bool {
        let workers = self.workers.lock();
        probe_names.iter().all(|n| {
            workers.get(n).or_else(|| workers.get(&sanitize_slug(n))).is_none_or(|e| {
                e.rx.borrow().finalized || e.handle.as_ref().is_some_and(|h| h.is_finished())
            })
        })
    }

    pub fn latest_spec(&self, name: &str) -> Option<ProbeSpec> {
        let workers = self.workers.lock();
        workers.get(name).or_else(|| workers.get(&sanitize_slug(name))).map(|e| e.rx.borrow().spec.clone())
    }

    pub fn apply_updates(probes: &mut [ProbeSpec], updates: &[ProbeVersion]) -> String {
        let mut sections = Vec::with_capacity(updates.len());
        for u in updates {
            if let Some(slot) = probes.iter_mut().find(|p| p.name == u.spec.name) { *slot = u.spec.clone(); }
            let public_json = serde_json::to_string(&u.spec.public_contract_value()).unwrap_or_default();
            let pub_n = u.spec.requests.iter().filter(|r| !r.is_private()).count();
            let priv_n = u.spec.requests.iter().filter(|r| r.is_private()).count();
            sections.push(format!(
                "- Probe `{}` updated to v{}: {} ({pub_n} public + {priv_n} private cases)\nUpdated public Probe contract JSON (read-only `probe.rs`, `adapter`, & `public/` updated; inspect RO files if needed and update your workspace deliverable):\n```json\n{public_json}\n```",
                u.spec.name, u.version, u.changelog
            ));
        }
        format!("{}\nRe-run `mochi probe run` in `bash` to verify your deliverable against the updated Probe(s).", sections.join("\n\n"))
    }

    pub async fn wait_for_update_or_finalized(&self, probe_names: &[String], seen_versions: &mut HashMap<String, u64>) -> Vec<ProbeVersion> {
        loop {
            let notified = self.notify.notified();
            let ups = self.poll_updates(probe_names, seen_versions);
            if !ups.is_empty() || self.all_finalized(probe_names) { return ups; }
            notified.await;
        }
    }

    pub async fn adjudicate_appeal(&self, config: &MochiConfig, llm: &Arc<dyn LlmClient>, appeal: &Appeal) -> Result<AppealResolution> {
        let slug = sanitize_slug(&appeal.probe_name);
        let live_tx = self.workers.lock().get(&slug).filter(|e| e.handle.as_ref().is_some_and(|h| !h.is_finished())).map(|e| e.appeal_tx.clone());
        if let Some(appeal_tx) = live_tx {
            let (reply_tx, reply_rx) = oneshot::channel();
            if appeal_tx.send(ProbeAppealRequest { appeal: appeal.clone(), reply_tx }).is_ok() && let Ok(res) = reply_rx.await {
                return res;
            }
        }
        let res = adjudicate_probe_appeal_standalone(config, llm.as_ref(), appeal, &self.write_guard).await?;
        if let AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) } = res {
            let workers = self.workers.lock();
            if let Some(entry) = workers.get(&slug).or_else(|| workers.get(&appeal.probe_name)) {
                let mut cur = entry.rx.borrow().clone();
                cur.version = cur.version.saturating_add(1);
                cur.spec = (**new_spec).clone();
                cur.changelog = format!("appeal fixed: {explanation}");
                let _ = entry.tx.send(cur);
                self.notify.notify_waiters();
            }
        }
        Ok(res)
    }

    pub fn abort_all(&self) {
        for (_, entry) in self.workers.lock().drain() { if let Some(h) = entry.handle { h.abort(); } }
        self.notify.notify_waiters();
    }
}

impl Drop for ProbeHub { fn drop(&mut self) { self.abort_all(); } }

pub struct HubAdjudicator { config: MochiConfig, llm: Arc<dyn LlmClient>, hub: Arc<ProbeHub> }

#[async_trait]
impl SpecifierAdjudicator for HubAdjudicator {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> { self.hub.adjudicate_appeal(&self.config, &self.llm, appeal).await }
}

pub fn snapshot_probes_compact(probes_dir: &Path, ledger_path: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let ledger = LivingLedger::load(ledger_path).unwrap_or_default();
    let Ok(rd) = std::fs::read_dir(probes_dir) else { return out };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() || !p.join("probe.rs").is_file() { continue; }
        let Some(stem) = p.file_name().and_then(|s| s.to_str()) else { continue };
        let meta = ledger.requirements.iter().find(|r| r.probe_name.as_deref() == Some(stem))
            .map(|r| format!("@id={} | stake={} | [{}] {}", r.id, r.stake, r.status.badge(), r.summary.chars().take(120).collect::<String>()))
            .unwrap_or_else(|| "unreconciled".into());
        out.insert(stem.to_string(), meta);
    }
    out
}

pub async fn validate_probes_dir(config: &MochiConfig, force: bool, on_event: &mut (dyn FnMut(PlanEvent) + Send)) -> Result<(String, bool, Option<LoadedProbes>)> {
    let (_, mut errs) = LivingLedger::reconcile_from_probes_dir(&config.probes_dir(), &LivingLedger::load(config.ledger_path()).unwrap_or_default())?;
    let (pdir, cdir, sandbox) = (config.probes_dir(), config.cache_dir.join("probe_bins"), config.sandbox_enabled);
    let discovered = match tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&pdir, &cdir, sandbox)).await.context("discover probes panicked")? {
        Ok(p) => {
            if p.is_empty() { errs.push(format!("no Probe folders (`<slug>/probe.rs`) found in {} — plan non-empty Probes via `commit_probe_plan`", config.probes_dir().display())); }
            Some(p)
        }
        Err(e) => { errs.push(format!("probe compile/describe error: {e:#}")); None }
    };
    let save_locked = || {
        let pd = config.probes_dir();
        LivingLedger::update_locked(&config.ledger_path(), |prev| Ok(LivingLedger::reconcile_from_probes_dir(&pd, &prev)?.0))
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
        Ok((format!("LEDGER VALIDATION FAILED — fix Probe metadata/build errors:\n- {}", errs.join("\n- ")), false, None))
    }
}
