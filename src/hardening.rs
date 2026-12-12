use crate::clone::parse_clone_verdict;
use crate::config::{DeciderKind, MochiConfig};
use crate::hardening_agents::run_probe_hardening_loop;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::tools::verdict_decider_tools;
use anyhow::Result;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::watch;
use tokio::task::JoinHandle;

const MAX_FINALIZE_SUMMARY_CHARS: usize = 2000;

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

/// Manages one detached `Exploiter <-> Hardener` red-team sub-thread per Probe file,
/// streaming live atomic Probe upgrades to matching Executors and gating final release
/// through the Decision Model.
pub struct HardeningHub {
    channels: HashMap<String, watch::Receiver<ProbeVersion>>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

impl HardeningHub {
    /// Spawns one independent `Exploiter <-> Hardener` task per Probe file.
    /// If `config.max_hardening_rounds == 0`, returns an immediately-finalized hub with zero tasks.
    pub fn spawn_all(
        config: MochiConfig, llm: Arc<dyn LlmClient>, probes: &[(PathBuf, ProbeSpec)],
    ) -> Arc<Self> {
        let mut channels = HashMap::with_capacity(probes.len());
        let mut tasks = Vec::new();
        let enabled = config.max_hardening_rounds > 0;
        for (path, spec) in probes {
            let init = ProbeVersion {
                version: 1, spec: spec.clone(), changelog: "initial".into(), finalized: !enabled,
            };
            let (tx, rx) = watch::channel(init);
            channels.insert(spec.name.clone(), rx);
            if enabled {
                let (cfg_c, llm_c, p_c, s_c) = (config.clone(), Arc::clone(&llm), path.clone(), spec.clone());
                tasks.push(tokio::spawn(async move {
                    run_probe_hardening_loop(cfg_c, llm_c, p_c, s_c, tx).await;
                }));
            }
        }
        Arc::new(Self { channels, tasks: Mutex::new(tasks) })
    }

    /// Non-blocking check for any watched Probes upgraded since `seen_versions`.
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

    /// Applies updated hardened Probe versions in-place and returns a concise notification for Executor.
    pub fn apply_updates(probes: &mut [ProbeSpec], updates: &[ProbeVersion]) -> String {
        let mut notes = Vec::with_capacity(updates.len());
        for u in updates {
            for slot in probes.iter_mut().filter(|p| p.name == u.spec.name) { *slot = u.spec.clone(); }
            let contract = serde_json::to_string(&u.spec).unwrap_or_default();
            notes.push(format!("[Probe Updated '{}' v{}]: {}\nUpdated contract: {contract}\nReview changes and call `run_probes`.", u.spec.name, u.version, u.changelog));
        }
        notes.join("\n")
    }

    /// Waits until either a watched Probe upgrades (returning the updated versions so Executor can
    /// hot-reload and re-verify) OR all watched Probes are finalized (returning empty Vec).
    pub async fn wait_for_update_or_finalized(
        &self, probe_names: &[String], seen_versions: &mut HashMap<String, u64>,
    ) -> Vec<ProbeVersion> {
        let immediate = self.poll_updates(probe_names, seen_versions);
        if !immediate.is_empty() || self.all_finalized(probe_names) {
            return immediate;
        }
        let mut rxs: Vec<(String, watch::Receiver<ProbeVersion>)> = probe_names
            .iter()
            .filter_map(|n| self.channels.get(n).map(|rx| (n.clone(), rx.clone())))
            .collect();
        loop {
            let updates = self.poll_updates(probe_names, seen_versions);
            if !updates.is_empty() || self.all_finalized(probe_names) {
                return updates;
            }
            let pending: Vec<usize> = rxs.iter().enumerate()
                .filter(|(_, (_, rx))| !rx.borrow().finalized)
                .map(|(i, _)| i)
                .collect();
            if pending.is_empty() { return Vec::new(); }
            // Wait for any pending Probe watch to advance (version bump or finalized=true).
            let mut futs = tokio::task::JoinSet::new();
            for idx in pending {
                let mut rx = rxs[idx].1.clone();
                futs.spawn(async move { let _ = rx.changed().await; idx });
            }
            if let Some(Ok(changed_idx)) = futs.join_next().await {
                let _ = rxs[changed_idx].1.borrow_and_update();
            }
            futs.abort_all();
        }
    }

    pub fn abort_all(&self) {
        if let Ok(mut guard) = self.tasks.lock() {
            for h in guard.drain(..) { h.abort(); }
        }
    }
}

impl Drop for HardeningHub {
    fn drop(&mut self) { self.abort_all(); }
}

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
    {
        return Ok((approved, format!("p={prob:.2}")));
    }
    let llm_model = if config.decider_kind == DeciderKind::Llm { &config.decider_model } else { &config.specifier_model };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state)]);
    let resp = llm.respond(
        ResponseRequest::new(llm_model, &input)
            .with_instructions(&format!("{instructions} Call `decide_verdict`."))
            .with_tools(&tools, ToolChoice::Named("decide_verdict".into()))
            .with_max_output_tokens(256)
            .with_session_id(&gate_sid),
    ).await?;
    let txt = resp.output_text();
    Ok(parse_clone_verdict(resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&txt)))
}
