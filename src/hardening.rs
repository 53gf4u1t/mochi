use crate::clone::parse_clone_verdict;
use crate::config::{DeciderKind, MochiConfig};
use crate::hardening_agents::{run_planned_probe_lifecycle, run_probe_hardening_loop};
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::session::sanitize_slug;
use crate::tools::verdict_decider_tools;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::{Semaphore, oneshot, watch};
use tokio::task::JoinHandle;

const MAX_FINALIZE_SUMMARY_CHARS: usize = 2000;
const MAX_CONCURRENT_PROBE_AUTHORS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbePlanItem {
    pub probe_name: String,
    pub probe_id: String,
    pub stake: u8,
    pub scope_and_requirements: String,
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

type V1Waiter = oneshot::Receiver<Result<(PathBuf, ProbeSpec)>>;

/// Manages N parallel per-Probe `Specifier -> Exploiter <-> Specifier` sub-threads:
/// Phase 2 starts with each Probe's `Specifier` authoring v1 in parallel, immediately unlocks
/// matching Executors on v1, streams live v2+ upgrades, and gates finalization via the Decision Model.
pub struct HardeningHub {
    channels: HashMap<String, watch::Receiver<ProbeVersion>>,
    v1_waiters: Mutex<Vec<V1Waiter>>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

impl HardeningHub {
    /// Spawns N parallel per-Probe sub-threads from `SpecifierOrchestrator`'s plan:
    /// each thread runs `Specifier` first (authoring v1), signals `wait_all_v1_ready()`,
    /// and immediately continues into `Exploiter <-> Specifier` hardening while Executors run.
    pub fn spawn_from_plan(config: MochiConfig, llm: Arc<dyn LlmClient>, plan: Vec<ProbePlanItem>) -> Arc<Self> {
        let mut channels = HashMap::with_capacity(plan.len());
        let mut waiters = Vec::with_capacity(plan.len());
        let mut tasks = Vec::with_capacity(plan.len());
        let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_PROBE_AUTHORS));
        for mut item in plan {
            item.probe_name = sanitize_slug(&item.probe_name);
            let probe_path = config.probes_dir().join(format!("{}.rs", item.probe_name));
            let placeholder = ProbeSpec {
                name: item.probe_name.clone(), adapter_cmd: vec![], resource_version: "v0".into(),
                probe_binary: None, probe_source_hash: None, requests: vec![],
            };
            let (tx, rx) = watch::channel(ProbeVersion { version: 0, spec: placeholder, changelog: "authoring".into(), finalized: false });
            let (v1_tx, v1_rx) = oneshot::channel();
            channels.insert(item.probe_name.clone(), rx);
            waiters.push(v1_rx);
            let (cfg_c, llm_c, sem_c) = (config.clone(), Arc::clone(&llm), Arc::clone(&sem));
            tasks.push(tokio::spawn(async move {
                run_planned_probe_lifecycle(cfg_c, llm_c, item, probe_path, sem_c, v1_tx, tx).await;
            }));
        }
        Arc::new(Self { channels, v1_waiters: Mutex::new(waiters), tasks: Mutex::new(tasks) })
    }

    /// Spawns per-Probe `Exploiter <-> Specifier` hardening threads for existing compiled v1 Probes.
    pub fn spawn_all(config: MochiConfig, llm: Arc<dyn LlmClient>, probes: &[(PathBuf, ProbeSpec)]) -> Arc<Self> {
        let mut channels = HashMap::with_capacity(probes.len());
        let mut tasks = Vec::new();
        let enabled = config.max_hardening_rounds > 0;
        for (path, spec) in probes {
            let init = ProbeVersion { version: 1, spec: spec.clone(), changelog: "initial".into(), finalized: !enabled };
            let (tx, rx) = watch::channel(init);
            channels.insert(spec.name.clone(), rx);
            if enabled {
                let (cfg_c, llm_c, p_c, s_c) = (config.clone(), Arc::clone(&llm), path.clone(), spec.clone());
                tasks.push(tokio::spawn(async move {
                    run_probe_hardening_loop(cfg_c, llm_c, p_c, s_c, tx).await;
                }));
            }
        }
        Arc::new(Self { channels, v1_waiters: Mutex::new(Vec::new()), tasks: Mutex::new(tasks) })
    }

    /// Awaits all parallel per-Probe `Specifier`s to finish compiling v1 (while their Phase-2
    /// `Exploiter <-> Specifier` loops immediately continue running in the background).
    pub async fn wait_all_v1_ready(&self) -> Result<Vec<(PathBuf, ProbeSpec)>> {
        let waiters: Vec<V1Waiter> = self.v1_waiters.lock().unwrap().drain(..).collect();
        let mut out = Vec::with_capacity(waiters.len());
        let mut errs = Vec::new();
        for rx in waiters {
            match rx.await {
                Ok(Ok(pair)) => out.push(pair),
                Ok(Err(e)) => errs.push(format!("{e:#}")),
                Err(_) => errs.push("per-probe Specifier task terminated before publishing v1".into()),
            }
        }
        if !errs.is_empty() && out.is_empty() {
            anyhow::bail!("All parallel per-Probe Specifiers failed:\n- {}", errs.join("\n- "));
        }
        Ok(out)
    }

    pub fn poll_updates(&self, probe_names: &[String], seen_versions: &mut HashMap<String, u64>) -> Vec<ProbeVersion> {
        let mut out = Vec::new();
        for name in probe_names {
            let Some(rx) = self.channels.get(name) else { continue; };
            let cur = rx.borrow().clone();
            let prev = seen_versions.get(name).copied().unwrap_or(1);
            if cur.version > prev {
                seen_versions.insert(name.clone(), cur.version);
                out.push(cur);
            }
        }
        out
    }

    pub fn all_finalized(&self, probe_names: &[String]) -> bool {
        probe_names.iter().all(|n| self.channels.get(n).is_none_or(|rx| rx.borrow().finalized))
    }

    pub fn latest_spec(&self, name: &str) -> Option<ProbeSpec> {
        self.channels.get(name).map(|rx| rx.borrow().spec.clone())
    }

    pub fn apply_updates(probes: &mut [ProbeSpec], updates: &[ProbeVersion]) -> String {
        let mut notes = Vec::with_capacity(updates.len());
        for u in updates {
            for slot in probes.iter_mut().filter(|p| p.name == u.spec.name) { *slot = u.spec.clone(); }
            let contract = serde_json::to_string(&u.spec).unwrap_or_default();
            notes.push(format!("[Probe Updated '{}' v{}]: {}\nUpdated contract: {contract}\nReview changes and call `run_probes`.", u.spec.name, u.version, u.changelog));
        }
        notes.join("\n")
    }

    pub async fn wait_for_update_or_finalized(&self, probe_names: &[String], seen_versions: &mut HashMap<String, u64>) -> Vec<ProbeVersion> {
        let immediate = self.poll_updates(probe_names, seen_versions);
        if !immediate.is_empty() || self.all_finalized(probe_names) { return immediate; }
        let mut rxs: Vec<(String, watch::Receiver<ProbeVersion>)> = probe_names.iter()
            .filter_map(|n| self.channels.get(n).map(|rx| (n.clone(), rx.clone()))).collect();
        loop {
            let updates = self.poll_updates(probe_names, seen_versions);
            if !updates.is_empty() || self.all_finalized(probe_names) { return updates; }
            let pending: Vec<usize> = rxs.iter().enumerate().filter(|(_, (_, rx))| !rx.borrow().finalized).map(|(i, _)| i).collect();
            if pending.is_empty() { return Vec::new(); }
            let mut futs = tokio::task::JoinSet::new();
            for idx in pending {
                let mut rx = rxs[idx].1.clone();
                futs.spawn(async move { let _ = rx.changed().await; idx });
            }
            if let Some(Ok(changed_idx)) = futs.join_next().await { let _ = rxs[changed_idx].1.borrow_and_update(); }
            futs.abort_all();
        }
    }

    pub fn abort_all(&self) {
        if let Ok(mut guard) = self.tasks.lock() { for h in guard.drain(..) { h.abort(); } }
    }
}

impl Drop for HardeningHub { fn drop(&mut self) { self.abort_all(); } }

/// Concise Decision Model gate verifying the Exploiter genuinely tried & struggled before
/// finalizing a Probe and releasing its matching Executor.
pub async fn evaluate_finalize_gate(
    config: &MochiConfig, llm: &dyn LlmClient, probe_name: &str, version: u64, req_count: usize,
    audit: &ExploitAudit, raw_summary: &str,
) -> Result<(bool, String)> {
    let summary: String = raw_summary.trim().chars().take(MAX_FINALIZE_SUMMARY_CHARS).collect();
    let gate_sid = config.session_id("probe_gate", probe_name);
    let state = format!(
        "Probe `{probe_name}` (v{version}, {req_count} requests).\n\
         Objective Audit Receipt: bash_runs={}, blocked_bypasses={}, verified_exploits_patched={}.\n\
         Exploiter's Finalization Summary:\n{summary}",
        audit.bash_runs, audit.blocked_bypasses, audit.exploits_patched
    );
    let instructions = "Decide whether the Exploiter genuinely made a thorough, evidence-backed effort to break this Probe and proved it can no longer be broken easily. Reject if the Exploiter ran zero/minimal concrete checks or gave a shallow justification.";
    let t_crit = "Approve finalization: Exploiter ran real concrete attacks (shown in Objective Audit Receipt + summary) and demonstrated the Probe resists realistic bypasses";
    let f_crit = "Reject finalization: Exploiter gave a lazy/shallow justification, ran too few concrete checks, or left obvious loopholes untested";
    if config.decider_kind == DeciderKind::Decision
        && let Ok(Some((approved, prob))) = llm.decide_noul(&config.decider_model, Value::String(state.clone()), instructions, t_crit, f_crit, Some(&gate_sid)).await
    { return Ok((approved, format!("p={prob:.2}"))); }
    let llm_model = if config.decider_kind == DeciderKind::Llm { &config.decider_model } else { &config.specifier_model };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state)]);
    let resp = llm.respond(ResponseRequest::new(llm_model, &input).with_instructions(&format!("{instructions} Call `decide_verdict`.")).with_tools(&tools, ToolChoice::Named("decide_verdict".into())).with_max_output_tokens(256).with_session_id(&gate_sid)).await?;
    let txt = resp.output_text();
    Ok(parse_clone_verdict(resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&txt)))
}
