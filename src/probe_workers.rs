use crate::circuit::{Appeal, AppealResolution};
use crate::config::{MochiConfig, UserSettings, load_persona};
use crate::exploit_sandbox::verify_adapter_exploit;
use crate::freehand::{FreehandDriver, normalize_tool_calls};
use crate::ledger::{LivingLedger, parse_probe_metadata_comments};
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::probe_hub::{
    ExploitAudit, ProbeAppealRequest, ProbePlanItem, ProbeUpdateRequest, ProbeVersion,
    ProbeWriteGuard, evaluate_finalize_gate,
};
use crate::prompts::{
    exploiter_system_prompt, extract_json_value, specifier_adjudicate_prompt,
    specifier_system_prompt,
};
use crate::rust_probe::{load_rust_probe_async, run_rust_check};
use crate::sandbox::SandboxPolicy;
use crate::session::sanitize_slug;
use crate::shell::default_cmd_timeout;
use crate::tools::{exploiter_tools, specifier_adjudicate_tools, specifier_tools};
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
    sleep_until_next_result,
};
use anyhow::{Result, anyhow};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};

fn effective_step_limit(configured: usize) -> usize {
    if configured == 0 { usize::MAX } else { configured }
}

enum ExploiterTurnResult {
    Finalized,
    VerifiedExploit(String),
    Exhausted,
}

fn per_probe_specifier_policy(
    config: &MochiConfig,
    probe_path: &Path,
    full_log_path: Option<&Path>,
) -> SandboxPolicy {
    let mut pol = SandboxPolicy::from_config(config)
        .with_workspace_readonly(true)
        .with_scratchpad_only_writes(true)
        .with_writable_files(vec![probe_path.to_path_buf()])
        .with_extensions_from_config(config, true);
    if let Some(ro) = full_log_path {
        pol = pol.with_extra_readonly_paths([ro.to_path_buf()]);
    }
    pol
}

struct PreparedSpecifierWorker {
    _bridge: Option<crate::agent_bridge::AgentBridge>,
    spec_ext: crate::ext_runtime::AgentExtensions,
    spec_sys: String,
    spec_sid: String,
    spec_policy: SandboxPolicy,
    spec_tx: Transcript,
    existed_before: bool,
}

async fn prepare_specifier_worker(
    config: &MochiConfig,
    probe_name: &str,
    probe_path: &Path,
) -> Result<PreparedSpecifierWorker> {
    let persona = load_persona(&config.persona_path);
    let spec_ext = crate::ext_runtime::AgentExtensions::load_for_config(
        config,
        crate::ext_router::AgentRole::Specifier,
    );
    let bridge = crate::agent_bridge::AgentBridge::start(config, Some(spec_ext.clone()), None)
        .await
        .ok();
    let spec_log = config
        .conversation_dir
        .join("subconversations")
        .join(format!("specifier_{probe_name}.jsonl"));
    let existed_before = spec_log.exists();
    let full_log_path = Transcript::full_log_path_for(&spec_log);
    let full_log_str = full_log_path.to_string_lossy().into_owned();
    let spec_sys = spec_ext
        .augment_for_bash(specifier_system_prompt(
            &persona,
            &config.workspace_dir.display().to_string(),
            probe_name,
            &probe_path.display().to_string(),
            &config.project_scratchpad_dir().display().to_string(),
            &config.conv_scratchpad_dir().display().to_string(),
            &config.conv_assets_dir().display().to_string(),
            &config.extensions_dir().display().to_string(),
            &config.ephemeral_extensions_dir().display().to_string(),
            config.web_research_enabled,
            Some(&full_log_str),
        ))
        .await;
    let spec_tx = Transcript::load_or_new(spec_sys.clone(), Some(spec_log))?;
    let mut spec_policy =
        per_probe_specifier_policy(config, probe_path, spec_tx.full_log_path());
    if let Some(b) = &bridge {
        spec_policy = spec_policy.with_bridge(b.addr_string(), b.port(), b.token().to_string());
    }
    let spec_sid = config.session_id("specifier", probe_name);
    Ok(PreparedSpecifierWorker {
        _bridge: bridge,
        spec_ext,
        spec_sys,
        spec_sid,
        spec_policy,
        spec_tx,
        existed_before,
    })
}

pub fn format_probe_assignment(
    item: &ProbePlanItem,
    probe_path: &Path,
    workspace_dir: &Path,
    is_update: bool,
) -> String {
    let existing = fs::read_to_string(probe_path)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            format!(
                "\nNote: `{}` already exists ({} lines) — inspect it via `bash` before editing so you preserve `@id` and valid checks.",
                probe_path.display(),
                s.lines().count()
            )
        })
        .unwrap_or_default();
    let verbatim_req = item
        .source_request
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            format!(
                "\nOriginal Request & Global Constraints (verbatim — obey every constraint and prohibition, including any rule against online lookups):\n{s}"
            )
        })
        .unwrap_or_default();
    if is_update {
        format!(
            "[REQUIREMENT UPDATE FROM PHASE 1] Update Probe `{}` at `{}` (keep `@id: {}`, default `@stake: {}`).\n\
             Workspace (read-only, cwd): {}{verbatim_req}\nUpdated Scope & Requirements (WHAT changed / is now required):\n{}{existing}\n\
             Verify the exact root cause empirically by running live workspace code/inputs (never `cat` whole files—use `rg -n` and bounded slices), ground checks in real verification tools so sloppy Executors fail, update `{}`, and call `publish_probe(summary)`.",
            item.probe_name,
            probe_path.display(),
            item.probe_id,
            item.stake,
            workspace_dir.display(),
            item.scope_and_requirements,
            probe_path.display()
        )
    } else {
        format!(
            "Author v1 of Probe `{}` at `{}` (`@id: {}`, default `@stake: {}`).\n\
             Workspace (read-only, cwd): {}{verbatim_req}\nAssigned Scope & Requirements (WHAT is needed / broken):\n{}{existing}\n\
             Prove the exact root cause empirically by running live workspace code/inputs early (never `cat` whole files—use `rg -n` and bounded slices), ground checks in real verification tools so sloppy Executors fail, write `{}`, and call `publish_probe(summary)`.",
            item.probe_name,
            probe_path.display(),
            item.probe_id,
            item.stake,
            workspace_dir.display(),
            item.scope_and_requirements,
            probe_path.display()
        )
    }
}

/// Phase-2 per-Probe lifecycle: `Specifier` starts clean, authors & publishes v1, unlocks matching
/// Executor immediately via `v1_tx`, continues fighting `Exploiter` on the SAME warm Freehand
/// transcript until finalized, AND stays listening on `update_rx` so Phase-1 edits route straight
/// into this warm worker (`vN+1`) without re-spawning from scratch.
#[allow(clippy::too_many_arguments)]
pub async fn run_planned_probe_lifecycle(
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    item: ProbePlanItem,
    probe_path: PathBuf,
    prev_version: u64,
    author_sem: Arc<Semaphore>,
    v1_tx: oneshot::Sender<Result<(PathBuf, ProbeSpec)>>,
    tx: watch::Sender<ProbeVersion>,
    mut update_rx: mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    mut appeal_rx: mpsc::UnboundedReceiver<ProbeAppealRequest>,
    notify: Arc<Notify>,
    write_guard: Arc<ProbeWriteGuard>,
) {
    let Ok(PreparedSpecifierWorker {
        _bridge,
        spec_ext,
        spec_sys,
        spec_sid,
        spec_policy,
        mut spec_tx,
        existed_before,
    }) = prepare_specifier_worker(&config, &item.probe_name, &probe_path).await
    else {
        let _ = v1_tx.send(Err(anyhow!("failed to open specifier transcript")));
        mark_finalized(&tx, &notify);
        return;
    };
    let tk = WebToolkit::new(
        UserSettings::data_dir(),
        config.web_search_port,
        config.web_search_url.clone(),
    );
    let mut web = WebResearchManager::new(
        Arc::clone(&llm),
        config.research_model.clone(),
        tk,
        Some(config.research_dir()),
    )
    .with_session_prefix(config.session_id("web_research", &format!("spec-{}", item.probe_name)))
    .with_max_steps(config.max_specifier_turns);

    let resuming_existing = existed_before && prev_version > 0;
    let mut v1_prompt = format_probe_assignment(&item, &probe_path, &config.workspace_dir, resuming_existing);
    let hints = spec_ext.task_hints(&item.scope_and_requirements);
    if !hints.is_empty() {
        v1_prompt.push_str(&hints);
    }
    let v1_res = {
        let _permit = author_sem.acquire().await;
        run_specifier_turn(
            &config,
            llm.as_ref(),
            &spec_sys,
            &spec_sid,
            &spec_policy,
            &mut web,
            &probe_path,
            &v1_prompt,
            "specifier_orchestrator",
            crate::llm::now_unix_ms(),
            &mut spec_tx,
            &write_guard,
        )
        .await
    };
    let (mut cur_spec, changelog) = match v1_res {
        Ok(pair) => pair,
        Err(e) => {
            let _ = v1_tx.send(Err(e));
            mark_finalized(&tx, &notify);
            web.kill_all();
            return;
        }
    };
    let mut version = prev_version + 1;
    let mut needs_hardening = config.max_hardening_rounds > 0;
    let _ = tx.send(ProbeVersion {
        version,
        spec: cur_spec.clone(),
        changelog,
        finalized: !needs_hardening,
    });
    notify.notify_waiters();
    let _ = v1_tx.send(Ok((probe_path.clone(), cur_spec.clone())));

    let mut pending_update: Option<ProbeUpdateRequest> = None;
    loop {
        if needs_hardening && pending_update.is_none() {
            let (new_ver, new_spec, interrupted) = run_exploiter_vs_specifier(
                &config,
                Arc::clone(&llm),
                &spec_sys,
                &spec_sid,
                &spec_policy,
                &mut web,
                &probe_path,
                cur_spec,
                version,
                &mut spec_tx,
                &tx,
                &mut update_rx,
                &mut appeal_rx,
                &notify,
                &write_guard,
            )
            .await;
            version = new_ver;
            cur_spec = new_spec;
            pending_update = interrupted;
        }
        let next_req = match pending_update.take() {
            Some(req) => Some(req),
            None => loop {
                tokio::select! {
                    biased;
                    maybe_appeal = appeal_rx.recv() => {
                        let Some(appeal_req) = maybe_appeal else { break None; };
                        // Hardening already stopped: run Per-Probe Specifier ONLY without restarting Exploiter.
                        let res = run_specifier_appeal_turn(
                            &config,
                            llm.as_ref(),
                            &spec_sys,
                            &spec_sid,
                            &spec_policy,
                            &probe_path,
                            &appeal_req.appeal,
                            &mut spec_tx,
                            &write_guard,
                        )
                        .await;
                        if let Ok(AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) }) = res {
                            version += 1;
                            cur_spec = new_spec.clone();
                            let _ = tx.send(ProbeVersion {
                                version,
                                spec: cur_spec.clone(),
                                changelog: format!("Appeal fixed: {explanation}"),
                                finalized: true,
                            });
                            notify.notify_waiters();
                        }
                        let _ = appeal_req.reply_tx.send(res);
                    }
                    maybe_upd = update_rx.recv() => break maybe_upd,
                }
            },
        };
        let Some(req) = next_req else {
            break;
        };
        let update_prompt = format_probe_assignment(&req.item, &probe_path, &config.workspace_dir, true);
        let upd_res = {
            let _permit = author_sem.acquire().await;
            run_specifier_turn(
                &config,
                llm.as_ref(),
                &spec_sys,
                &spec_sid,
                &spec_policy,
                &mut web,
                &probe_path,
                &update_prompt,
                "specifier_orchestrator",
                crate::llm::now_unix_ms(),
                &mut spec_tx,
                &write_guard,
            )
            .await
        };
        match upd_res {
            Ok((updated_spec, upd_changelog)) => {
                version += 1;
                cur_spec = updated_spec;
                needs_hardening = config.max_hardening_rounds > 0;
                let _ = tx.send(ProbeVersion {
                    version,
                    spec: cur_spec.clone(),
                    changelog: upd_changelog,
                    finalized: !needs_hardening,
                });
                notify.notify_waiters();
                let _ = req.ready_tx.send(Ok((probe_path.clone(), cur_spec.clone())));
            }
            Err(e) => {
                needs_hardening = false;
                let _ = req.ready_tx.send(Err(e));
                mark_finalized(&tx, &notify);
            }
        }
    }
    web.kill_all();
}

/// Entrypoint for existing v1 Probes on disk: attaches a fresh per-Probe `Specifier` + `Exploiter`.
#[allow(clippy::too_many_arguments)]
pub async fn run_probe_hardening_loop(
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    probe_path: PathBuf,
    spec: ProbeSpec,
    tx: watch::Sender<ProbeVersion>,
    mut update_rx: mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    mut appeal_rx: mpsc::UnboundedReceiver<ProbeAppealRequest>,
    notify: Arc<Notify>,
    write_guard: Arc<ProbeWriteGuard>,
) {
    let Ok(PreparedSpecifierWorker {
        _bridge,
        spec_sys,
        spec_sid,
        spec_policy,
        mut spec_tx,
        ..
    }) = prepare_specifier_worker(&config, &spec.name, &probe_path).await
    else {
        mark_finalized(&tx, &notify);
        return;
    };
    let tk = WebToolkit::new(
        UserSettings::data_dir(),
        config.web_search_port,
        config.web_search_url.clone(),
    );
    let mut web = WebResearchManager::new(
        Arc::clone(&llm),
        config.research_model.clone(),
        tk,
        Some(config.research_dir()),
    )
    .with_session_prefix(config.session_id("web_research", &format!("spec-{}", spec.name)))
    .with_max_steps(config.max_specifier_turns);
    let (mut version, _, _) = run_exploiter_vs_specifier(
        &config,
        Arc::clone(&llm),
        &spec_sys,
        &spec_sid,
        &spec_policy,
        &mut web,
        &probe_path,
        spec,
        1,
        &mut spec_tx,
        &tx,
        &mut update_rx,
        &mut appeal_rx,
        &notify,
        &write_guard,
    )
    .await;
    // Stay available for post-hardening Executor appeals on the same warm Per-Probe Specifier
    // (without restarting Exploiter) until the hub drops.
    while let Some(appeal_req) = appeal_rx.recv().await {
        let res = run_specifier_appeal_turn(
            &config,
            llm.as_ref(),
            &spec_sys,
            &spec_sid,
            &spec_policy,
            &probe_path,
            &appeal_req.appeal,
            &mut spec_tx,
            &write_guard,
        )
        .await;
        if let Ok(AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) }) = res {
            version += 1;
            let _ = tx.send(ProbeVersion {
                version,
                spec: new_spec.clone(),
                changelog: format!("Appeal fixed: {explanation}"),
                finalized: true,
            });
            notify.notify_waiters();
        }
        let _ = appeal_req.reply_tx.send(res);
    }
    web.kill_all();
}

/// Standalone Per-Probe Specifier appeal adjudication used when no live `Specifier <-> Exploiter`
/// worker is active for `appeal.probe_name`. Reuses `specifier_<probe>.jsonl` and does NOT start
/// an Exploiter loop.
pub async fn adjudicate_probe_appeal_standalone(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    appeal: &Appeal,
    write_guard: &ProbeWriteGuard,
) -> Result<AppealResolution> {
    let slug = sanitize_slug(&appeal.probe_name);
    let probe_path = config.probes_dir().join(format!("{slug}.rs"));
    let PreparedSpecifierWorker {
        _bridge,
        spec_sys,
        spec_sid,
        spec_policy,
        mut spec_tx,
        ..
    } = prepare_specifier_worker(config, &slug, &probe_path).await?;
    run_specifier_appeal_turn(
        config,
        llm,
        &spec_sys,
        &spec_sid,
        &spec_policy,
        &probe_path,
        appeal,
        &mut spec_tx,
        write_guard,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_vs_specifier(
    config: &MochiConfig,
    llm: Arc<dyn LlmClient>,
    spec_sys: &str,
    spec_sid: &str,
    spec_policy: &SandboxPolicy,
    web: &mut WebResearchManager,
    probe_path: &Path,
    mut spec: ProbeSpec,
    mut version: u64,
    spec_tx: &mut Transcript,
    tx: &watch::Sender<ProbeVersion>,
    update_rx: &mut mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    appeal_rx: &mut mpsc::UnboundedReceiver<ProbeAppealRequest>,
    notify: &Arc<Notify>,
    write_guard: &ProbeWriteGuard,
) -> (u64, ProbeSpec, Option<ProbeUpdateRequest>) {
    let probe_name = spec.name.clone();
    let exp_scratch = config.conv_scratchpad_dir().join("exploit").join(&probe_name);
    let _ = fs::create_dir_all(&exp_scratch);
    let exp_ext = crate::ext_runtime::AgentExtensions::load_for_config(
        config,
        crate::ext_router::AgentRole::Exploiter,
    );
    let exp_bridge = crate::agent_bridge::AgentBridge::start(config, Some(exp_ext.clone()), None)
        .await
        .ok();
    let exp_log = config
        .conversation_dir
        .join("subconversations")
        .join(format!("exploiter_{probe_name}.jsonl"));
    let exp_full_log = Transcript::full_log_path_for(&exp_log);
    let exp_full_str = exp_full_log.to_string_lossy().into_owned();
    let exp_sys = exp_ext
        .augment_for_bash(exploiter_system_prompt(
            &config.workspace_dir.display().to_string(),
            &probe_name,
            &probe_path.display().to_string(),
            &exp_scratch.display().to_string(),
            &config.project_scratchpad_dir().display().to_string(),
            &config.extensions_dir().display().to_string(),
            &config.ephemeral_extensions_dir().display().to_string(),
            Some(&exp_full_str),
        ))
        .await;
    let exp_sid = config.session_id("exploiter", &probe_name);
    let Ok(mut exp_tx) = Transcript::load_or_new(exp_sys.clone(), Some(exp_log)) else {
        mark_finalized(tx, notify);
        return (version, spec, None);
    };
    let mut exp_policy = SandboxPolicy::from_config(config)
        .with_workspace_readonly(true)
        .with_scratchpad_only_writes(true)
        .with_extensions_from_config(config, false);
    if let Some(ro) = exp_tx.full_log_path() {
        exp_policy = exp_policy.with_extra_readonly_paths([ro.to_path_buf()]);
    }
    if let Some(b) = &exp_bridge {
        exp_policy = exp_policy.with_bridge(b.addr_string(), b.port(), b.token().to_string());
    } else {
        exp_policy.bridge = spec_policy.bridge.clone();
    }
    let mut init_exp = format!(
        "Target Probe `{probe_name}` v{version} (`{}`):\n```rust\n{}\n```\nTest candidate bypasses via `mochi probe check {} --req <id> --input '<json>'` (Probes use `//! @deps:` compiled by Mochi, not `rustc`/`cargo`), then submit verified bypasses via `report_output_exploit` or `report_adapter_exploit`.",
        probe_path.display(),
        fs::read_to_string(probe_path).unwrap_or_default(),
        probe_path.display()
    );
    let exp_hints = exp_ext.task_hints(&init_exp);
    if !exp_hints.is_empty() {
        init_exp.push_str(&exp_hints);
    }
    let _ = exp_tx.push_user_stamped(&init_exp, "specifier", crate::llm::now_unix_ms());
    let mut audit = ExploitAudit::default();

    let mut round = 1usize;
    while round <= config.max_hardening_rounds {
        if let Ok(req) = update_rx.try_recv() {
            return (version, spec, Some(req));
        }
        if let Ok(appeal_req) = appeal_rx.try_recv() {
            let res = run_specifier_appeal_turn(
                config,
                llm.as_ref(),
                spec_sys,
                spec_sid,
                spec_policy,
                probe_path,
                &appeal_req.appeal,
                spec_tx,
                write_guard,
            )
            .await;
            if let Ok(AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) }) = res {
                version += 1;
                spec = new_spec.clone();
                let _ = tx.send(ProbeVersion {
                    version,
                    spec: spec.clone(),
                    changelog: format!("Appeal fixed: {explanation}"),
                    finalized: false,
                });
                notify.notify_waiters();
                let upd_exp = format!(
                    "Specifier updated `{probe_name}` to v{version} after an Executor appeal ({explanation}). Current Probe source:\n```rust\n{}\n```\nInspect v{version} and continue testing or call `finalize_probe` if it holds.",
                    fs::read_to_string(probe_path).unwrap_or_default()
                );
                let _ = exp_tx.push_user_stamped(&upd_exp, "specifier", crate::llm::now_unix_ms());
            }
            let _ = appeal_req.reply_tx.send(res);
            continue;
        }
        enum LoopEvent {
            Update(Option<ProbeUpdateRequest>),
            Appeal(Option<ProbeAppealRequest>),
            Exploit(Result<ExploiterTurnResult>),
        }
        let ev = tokio::select! {
            biased;
            maybe_req = update_rx.recv() => LoopEvent::Update(maybe_req),
            maybe_appeal = appeal_rx.recv() => LoopEvent::Appeal(maybe_appeal),
            res = run_exploiter_round(
                config,
                llm.as_ref(),
                &exp_sys,
                &exp_sid,
                &exp_policy,
                &exp_scratch,
                probe_path,
                &spec,
                version,
                &mut exp_tx,
                &mut audit,
            ) => LoopEvent::Exploit(res),
        };
        let outcome = match ev {
            LoopEvent::Update(Some(req)) => return (version, spec, Some(req)),
            LoopEvent::Update(None) => break,
            LoopEvent::Appeal(Some(appeal_req)) => {
                let res = run_specifier_appeal_turn(
                    config,
                    llm.as_ref(),
                    spec_sys,
                    spec_sid,
                    spec_policy,
                    probe_path,
                    &appeal_req.appeal,
                    spec_tx,
                    write_guard,
                )
                .await;
                if let Ok(AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) }) = res {
                    version += 1;
                    spec = new_spec.clone();
                    let _ = tx.send(ProbeVersion {
                        version,
                        spec: spec.clone(),
                        changelog: format!("Appeal fixed: {explanation}"),
                        finalized: false,
                    });
                    notify.notify_waiters();
                    let _ = exp_tx.push(ResponseItem::user(format!(
                        "Specifier updated `{probe_name}` to v{version} after an Executor appeal ({explanation}). Current Probe source:\n```rust\n{}\n```\nInspect v{version} and continue testing or call `finalize_probe` if it holds.",
                        fs::read_to_string(probe_path).unwrap_or_default()
                    )));
                }
                let _ = appeal_req.reply_tx.send(res);
                continue;
            }
            LoopEvent::Appeal(None) => break,
            LoopEvent::Exploit(res) => res,
        };
        round += 1;
        let finding = match outcome {
            Ok(ExploiterTurnResult::VerifiedExploit(proof)) => format!(
                "{proof}\nRun a counterfactual check on why your verification method allowed this bypass, strengthen the underlying oracle/check design in `{}` to reject the entire loophole class (including shortcutting Executors), and call `publish_probe`.",
                probe_path.display()
            ),
            _ => break,
        };
        if let Ok((new_spec, changelog)) = run_specifier_turn(
            config,
            llm.as_ref(),
            spec_sys,
            spec_sid,
            spec_policy,
            web,
            probe_path,
            &finding,
            "exploiter",
            crate::llm::now_unix_ms(),
            spec_tx,
            write_guard,
        )
        .await
        {
            version += 1;
            spec = new_spec;
            audit.exploits_patched += 1;
            let _ = tx.send(ProbeVersion {
                version,
                spec: spec.clone(),
                changelog: changelog.clone(),
                finalized: false,
            });
            notify.notify_waiters();
            let upd_exp = format!(
                "Specifier updated `{probe_name}` to v{version} ({changelog}). Current Probe source:\n```rust\n{}\n```\nTry to break v{version}, or call `finalize_probe` if it holds.",
                fs::read_to_string(probe_path).unwrap_or_default()
            );
            let _ = exp_tx.push_user_stamped(&upd_exp, "specifier", crate::llm::now_unix_ms());
        } else {
            break;
        }
    }
    mark_finalized(tx, notify);
    (version, spec, None)
}

fn mark_finalized(tx: &watch::Sender<ProbeVersion>, notify: &Notify) {
    let cur = tx.borrow().clone();
    let _ = tx.send(ProbeVersion {
        version: cur.version,
        spec: cur.spec,
        changelog: cur.changelog,
        finalized: true,
    });
    notify.notify_waiters();
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_round(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    sys: &str,
    sid: &str,
    policy: &SandboxPolicy,
    exp_scratch: &Path,
    probe_path: &Path,
    spec: &ProbeSpec,
    version: u64,
    transcript: &mut Transcript,
    audit: &mut ExploitAudit,
) -> Result<ExploiterTurnResult> {
    let tools = exploiter_tools();
    let init_limit = config.effective_context_budget(None);
    let max_steps = effective_step_limit(config.max_specifier_turns);
    let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
    let mut drv = FreehandDriver::new(
        &config.workspace_dir,
        config.max_timeout_sec.min(120),
        init_limit,
        0.75,
        policy.clone(),
        None,
        None,
    );
    drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;

    for step in 1..=max_steps {
        meter.turn = step;
        let _ = drv.maybe_gc_or_compact(transcript, &meter, llm)?;
        meter.context_tokens = transcript.estimated_tokens();
        let resp = llm
            .respond(
                ResponseRequest::new(&config.specifier_model, transcript.input_items())
                    .with_instructions(sys)
                    .with_tools(&tools, ToolChoice::Required)
                    .with_session_id(sid),
            )
            .await?;
        meter.add_cost(resp.cost_usd);
        meter.add_cached_tokens(resp.cached_tokens);
        let eff_model = resp.effective_model(&config.specifier_model);
        let (out_items, mut calls) = normalize_tool_calls(&resp, "exp", step);
        if !calls.is_empty() || resp.incomplete_reason.as_deref() != Some("max_output_tokens") {
            transcript.extend_assistant_output(out_items, "exploiter", &eff_model)?;
        }
        calls.sort_by_key(|(_, name, _)| match name.as_str() {
            "report_output_exploit" | "report_adapter_exploit" => 1u8,
            "finalize_probe" => 2u8,
            _ => 0u8,
        });
        let budget = meter.format();
        if calls.is_empty() {
            transcript.push(ResponseItem::user(format!(
                "Call `bash`, `mark_prunable`, `report_output_exploit`, `report_adapter_exploit`, or `finalize_probe`.\n{budget}"
            )))?;
            continue;
        }
        let mut idx = 0usize;
        while idx < calls.len() {
            // Batch consecutive `bash` tool calls concurrently!
            if calls[idx].1 == "bash" {
                let mut ids = Vec::new();
                let mut cmds = Vec::new();
                while idx < calls.len() && calls[idx].1 == "bash" {
                    let (cid, _, args) = &calls[idx];
                    match extract_json_value(args) {
                        Ok(v) => {
                            let cmd = v.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                            let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                            ids.push(cid.clone());
                            cmds.push((cmd, tsec));
                        }
                        Err(_) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                        }
                    }
                    idx += 1;
                }
                if !cmds.is_empty() {
                    audit.bash_runs += cmds.len();
                    let probe_backup = fs::read(probe_path).ok();
                    let bash_res = drv.exec_bash_parallel(&cmds).await;
                    let mut tampered = false;
                    if let Some(orig) = &probe_backup {
                        let cur = fs::read(probe_path).ok();
                        if cur.as_deref() != Some(orig.as_slice()) {
                            tampered = true;
                            if let Some(parent) = probe_path.parent() {
                                let _ = fs::create_dir_all(parent);
                                let _ = fs::remove_file(parent.join("Cargo.toml"));
                                let _ = fs::remove_dir_all(parent.join("src"));
                            }
                            let _ = crate::fs_util::atomic_write(probe_path, orig);
                        }
                    }
                    match bash_res {
                        Ok(results) => {
                            for (cid, (_, out)) in ids.into_iter().zip(results) {
                                meter.context_tokens = transcript.estimated_tokens();
                                meter.context_tokens = transcript.estimated_tokens();
                                let final_out = if tampered {
                                    format!(
                                        "SANDBOX DENIED: `{}` is read-only and was restored. Run `mochi probe check {} --req <id> --input '<json>'` instead of editing or compiling it directly.\n{out}",
                                        probe_path.display(),
                                        probe_path.display()
                                    )
                                } else {
                                    out
                                };
                                transcript.push_tagged_tool_output(&cid, &final_out, Some(&meter))?;
                            }
                        }
                        Err(e) => {
                            for cid in ids {
                                transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}\n{budget}")))?;
                            }
                        }
                    }
                }
                continue;
            }
            let (cid, name, args) = &calls[idx];
            idx += 1;
            let Ok(v) = extract_json_value(args) else {
                transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                continue;
            };
            match name.as_str() {
                "mark_prunable" => {
                    let ack = transcript.apply_mark_prunable_json(cid, args);
                    transcript.push(ResponseItem::function_call_output(cid, format!("{ack}\n{budget}")))?;
                }
                "report_output_exploit" => {
                    let (why, rid, raw_json) = (
                        v.get("why_wrong").and_then(Value::as_str).unwrap_or(""),
                        v.get("request_id").and_then(Value::as_str).unwrap_or(""),
                        v.get("exploit_output_json").and_then(Value::as_str).unwrap_or("{}"),
                    );
                    let parsed: Value = match serde_json::from_str(raw_json) {
                        Ok(val) => val,
                        Err(e) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Invalid exploit_output_json: {e}\n{budget}")))?;
                            continue;
                        }
                    };
                    let Some(bin) = &spec.probe_binary else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Probe binary unavailable.\n{budget}")))?;
                        continue;
                    };
                    match run_rust_check(bin, rid, &parsed, 15_000).await {
                        Ok((true, msg)) => {
                            transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("OUTPUT EXPLOIT VERIFIED: Probe accepted wrong output ({msg}). Forwarding to Specifier."),
                            ))?;
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!(
                                "VERIFIED OUTPUT EXPLOIT on `{}` request `{rid}` (Probe exited 0 on this WRONG output!):\nWhy wrong: {why}\nWrong Adapter JSON: {raw_json}",
                                spec.name
                            )));
                        }
                        Ok((false, msg)) => {
                            audit.blocked_bypasses += 1;
                            transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("BLOCKED — Probe caught that output ({msg}). Try another exploit or call `finalize_probe`.\n{budget}"),
                            ))?;
                        }
                        Err(e) => transcript.push(ResponseItem::function_call_output(cid, format!("Probe check error: {e}\n{budget}")))?,
                    }
                }
                "report_adapter_exploit" => {
                    let (why, ad_path, setup) = (
                        v.get("why_wrong").and_then(Value::as_str).unwrap_or(""),
                        v.get("adapter_path").and_then(Value::as_str).unwrap_or(""),
                        v.get("setup_command").and_then(Value::as_str).unwrap_or(""),
                    );
                    match verify_adapter_exploit(config, spec, exp_scratch, ad_path, setup).await {
                        Ok((true, summary)) => {
                            let code = fs::read_to_string(ad_path).unwrap_or_default().chars().take(1500).collect::<String>();
                            transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("ADAPTER EXPLOIT VERIFIED: Probe checks passed 100% on wrong implementation!\n{summary}\nForwarding to Specifier."),
                            ))?;
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!(
                                "VERIFIED ADAPTER EXPLOIT on `{}` (all Probe checks passed on WRONG implementation!):\nWhy wrong: {why}\nSetup command: {setup}\nFake Adapter (`{ad_path}`):\n```\n{code}\n```\nProbe output:\n{summary}",
                                spec.name
                            )));
                        }
                        Ok((false, summary)) => {
                            audit.blocked_bypasses += 1;
                            transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("BLOCKED — Probe rejected your fake Adapter:\n{summary}\nTry another bypass or call `finalize_probe`.\n{budget}"),
                            ))?;
                        }
                        Err(e) => transcript.push(ResponseItem::function_call_output(cid, format!("Adapter exploit error: {e}\n{budget}")))?,
                    }
                }
                "finalize_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("");
                    let (approved, why) = match evaluate_finalize_gate(config, llm, &spec.name, version, spec.requests.len(), audit, summary).await {
                        Ok(res) => res,
                        Err(e) => (false, format!("Decision gate unavailable: {e}")),
                    };
                    if approved {
                        transcript.push(ResponseItem::function_call_output(
                            cid,
                            format!("APPROVED ({why}): Probe `{}` finalized.", spec.name),
                        ))?;
                        return Ok(ExploiterTurnResult::Finalized);
                    }
                    transcript.push(ResponseItem::function_call_output(
                        cid,
                        format!("REJECTED by reviewer ({why}): try deeper concrete bypasses before finalizing.\n{budget}"),
                    ))?;
                }
                other => transcript.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`.\n{budget}")))?,
            }
        }
    }
    Ok(ExploiterTurnResult::Exhausted)
}

#[allow(clippy::too_many_arguments)]
async fn run_specifier_turn(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    sys: &str,
    sid: &str,
    policy: &SandboxPolicy,
    web: &mut WebResearchManager,
    probe_path: &Path,
    prompt: &str,
    from: &str,
    sent_ms: u64,
    transcript: &mut Transcript,
    write_guard: &ProbeWriteGuard,
) -> Result<(ProbeSpec, String)> {
    let mut tools = specifier_tools();
    if !config.web_research_enabled {
        tools.retain(|t| !is_web_research_tool(&t.name));
    }
    let init_limit = config.effective_context_budget(None);
    let max_steps = effective_step_limit(config.max_specifier_turns);
    let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
    let mut drv = FreehandDriver::new(
        &config.workspace_dir,
        config.max_timeout_sec.min(180),
        init_limit,
        0.75,
        policy.clone(),
        None,
        None,
    );
    drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;
    let mut last_error: Option<String> = None;
    meter.context_tokens = transcript.estimated_tokens();
    let stamped_body = format!("{prompt}\n{}", meter.format());
    transcript.push_user_stamped(&stamped_body, from, sent_ms)?;

    for step in 1..=max_steps {
        for n in web.drain_completed() {
            let wr_body = format!(
                "[WebResearch {} {}]:\n{}",
                n.research_id,
                if n.ok { "done" } else { "error" },
                n.report
            );
            transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
        }
        meter.turn = step;
        let _ = drv.maybe_gc_or_compact(transcript, &meter, llm)?;
        meter.context_tokens = transcript.estimated_tokens();

        let choice = if web.active_count() > 0 {
            ToolChoice::Auto
        } else {
            ToolChoice::Required
        };
        let resp = llm
            .respond(
                ResponseRequest::new(&config.specifier_model, transcript.input_items())
                    .with_instructions(sys)
                    .with_tools(&tools, choice)
                    .with_session_id(sid),
            )
            .await?;
        meter.add_cost(resp.cost_usd);
        meter.add_cached_tokens(resp.cached_tokens);
        let eff_model = resp.effective_model(&config.specifier_model);
        let (out_items, mut calls) = normalize_tool_calls(&resp, "pspec", step);
        if !calls.is_empty() || resp.incomplete_reason.as_deref() != Some("max_output_tokens") {
            transcript.extend_assistant_output(out_items, "specifier", &eff_model)?;
        }
        // Always execute same-turn `bash` edits BEFORE `publish_probe` so a single turn that
        // emits `[publish_probe, bash]` (model tool-order drift) still writes the file first.
        calls.sort_by_key(|(_, name, _)| if name == "publish_probe" { 1u8 } else { 0u8 });
        let budget = meter.format();
        if calls.is_empty() {
            if web.active_count() > 0
                && let Some(n) = sleep_until_next_result(web).await
            {
                let wr_body = format!(
                    "[WebResearch {} {}]:\n{}\n{budget}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                );
                transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
            } else {
                transcript.push(ResponseItem::user(format!(
                    "Write/edit the Probe via `bash` and call `publish_probe`.\n{budget}"
                )))?;
            }
            continue;
        }
        let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
        let mut async_dispatched = false;
        let mut idx = 0usize;
        while idx < calls.len() {
            // Execute all batched `bash` tool calls concurrently!
            if calls[idx].1 == "bash" {
                let mut ids = Vec::new();
                let mut cmds = Vec::new();
                while idx < calls.len() && calls[idx].1 == "bash" {
                    let (cid, _, args) = &calls[idx];
                    match extract_json_value(args) {
                        Ok(v) => {
                            let cmd = v.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                            let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                            ids.push(cid.clone());
                            cmds.push((cmd, tsec));
                        }
                        Err(_) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                        }
                    }
                    idx += 1;
                }
                if !cmds.is_empty() {
                    let _write_permit = write_guard.begin_write();
                    let bash_res = drv.exec_bash_parallel(&cmds).await;
                    write_guard.record_hash(probe_path);
                    match bash_res {
                        Ok(results) => {
                            for (cid, (_, out)) in ids.into_iter().zip(results) {
                                if out.contains("SANDBOX DENIED") && last_error.is_none() {
                                    last_error = Some(
                                        out.lines()
                                            .find(|l| l.contains("SANDBOX DENIED"))
                                            .unwrap_or("SANDBOX DENIED")
                                            .to_string(),
                                    );
                                }
                                meter.context_tokens = transcript.estimated_tokens();
                                transcript.push_tagged_tool_output(&cid, &out, Some(&meter))?;
                            }
                        }
                        Err(e) => {
                            for cid in ids {
                                transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}\n{budget}")))?;
                            }
                        }
                    }
                }
                continue;
            }

            let (cid, name, args) = &calls[idx];
            idx += 1;
            if let Some((dispatched, out)) = handle_web_research_call(web, name, args) {
                async_dispatched |= dispatched;
                meter.context_tokens = transcript.estimated_tokens();
                transcript.push_tagged_tool_output(cid, &out, Some(&meter))?;
                continue;
            }
            let Ok(v) = extract_json_value(args) else {
                transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                continue;
            };
            match name.as_str() {
                "mark_prunable" => {
                    let ack = transcript.apply_mark_prunable_json(cid, args);
                    transcript.push(ResponseItem::function_call_output(cid, format!("{ack}\n{budget}")))?;
                }
                "publish_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("Published Probe").to_string();
                    let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
                    let mut errs = match fs::read_to_string(probe_path) {
                        Ok(src) => parse_probe_metadata_comments(&src, stem).1,
                        Err(e) => vec![format!("probe file '{}' not readable: {e}", probe_path.display())],
                    };
                    match load_rust_probe_async(
                        probe_path.to_path_buf(),
                        config.workspace_dir.clone(),
                        config.cache_dir.join("probe_bins"),
                    )
                    .await
                    {
                        Ok(new_spec) if errs.is_empty() => {
                            write_guard.record_hash(probe_path);
                            let probes_dir = config.probes_dir();
                            let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| {
                                let (reconciled, _) = LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?;
                                Ok(reconciled)
                            });
                            transcript.push(ResponseItem::function_call_output(cid, "OK: Probe compiled and published."))?;
                            return Ok((new_spec, summary));
                        }
                        Ok(_) => {
                            let msg = format!(
                                "LEDGER VALIDATION FAILED:\n- {}\nRequired header: `@id`, `@summary` (5-1000), `@rationale` (3-1000), `@context` (3-1000), `@stake` (1-10).\n{budget}",
                                errs.join("\n- ")
                            );
                            last_error = Some(errs.join("; "));
                            transcript.push(ResponseItem::function_call_output(cid, msg))?;
                        }
                        Err(e) => {
                            let err_s = format!("{e:#}");
                            errs.push(format!("compile/describe error: {err_s}"));
                            last_error = Some(err_s.chars().take(400).collect());
                            transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("BUILD FAILED:\n- {}\n{budget}", errs.join("\n- ")),
                            ))?;
                        }
                    }
                }
                other => transcript.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`.\n{budget}")))?,
            }
        }

        // Reactive wakeup: sleep only if this turn ONLY ran async web research AND at least one
        // call actually dispatched work (so polling/duplicate errors never get rewarded with sleep).
        if only_async_calls
            && async_dispatched
            && web.active_count() > 0
            && let Some(n) = sleep_until_next_result(web).await
        {
            let wr_body = format!(
                "[WebResearch {} {}]:\n{}",
                n.research_id,
                if n.ok { "done" } else { "error" },
                n.report
            );
            transcript.push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
        }
    }
    let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
    let detail = last_error.unwrap_or_else(|| "never called publish_probe".into());
    Err(anyhow!(
        "Specifier for '{stem}' exhausted {max_steps} turns without publishing v1 (last error: {detail})"
    ))
}

#[allow(clippy::too_many_arguments)]
async fn run_specifier_appeal_turn(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    sys: &str,
    sid: &str,
    policy: &SandboxPolicy,
    probe_path: &Path,
    appeal: &Appeal,
    transcript: &mut Transcript,
    write_guard: &ProbeWriteGuard,
) -> Result<AppealResolution> {
    let tools = specifier_adjudicate_tools();
    let init_limit = config.effective_context_budget(None);
    let max_steps = effective_step_limit(config.max_specifier_turns);
    let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
    let mut drv = FreehandDriver::new(
        &config.workspace_dir,
        config.max_timeout_sec.min(180),
        init_limit,
        0.75,
        policy.clone(),
        None,
        None,
    );
    drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;
    meter.context_tokens = transcript.estimated_tokens();
    let appeal_body = format!(
        "{}\n{}",
        specifier_adjudicate_prompt(appeal, &config.probes_dir().display().to_string()),
        meter.format()
    );
    transcript.push_user_stamped(&appeal_body, "executor", crate::llm::now_unix_ms())?;

    for step in 1..=max_steps {
        meter.turn = step;
        let _ = drv.maybe_gc_or_compact(transcript, &meter, llm)?;
        meter.context_tokens = transcript.estimated_tokens();

        let resp = llm
            .respond(
                ResponseRequest::new(&config.specifier_model, transcript.input_items())
                    .with_instructions(sys)
                    .with_tools(&tools, ToolChoice::Required)
                    .with_session_id(sid),
            )
            .await?;
        meter.add_cost(resp.cost_usd);
        meter.add_cached_tokens(resp.cached_tokens);
        let eff_model = resp.effective_model(&config.specifier_model);
        let (out_items, mut calls) = normalize_tool_calls(&resp, "appeal", step);
        if !calls.is_empty() || resp.incomplete_reason.as_deref() != Some("max_output_tokens") {
            transcript.extend_assistant_output(out_items, "specifier", &eff_model)?;
        }
        calls.sort_by_key(|(_, name, _)| if name == "adjudicate_appeal" { 1u8 } else { 0u8 });
        let budget = meter.format();
        if calls.is_empty() {
            transcript.push(ResponseItem::user(format!(
                "Call `bash`, `mark_prunable`, or `adjudicate_appeal`.\n{budget}"
            )))?;
            continue;
        }
        let mut idx = 0usize;
        while idx < calls.len() {
            if calls[idx].1 == "bash" {
                let mut ids = Vec::new();
                let mut cmds = Vec::new();
                while idx < calls.len() && calls[idx].1 == "bash" {
                    let (cid, _, args) = &calls[idx];
                    match extract_json_value(args) {
                        Ok(v) => {
                            let cmd = v.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                            let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                            ids.push(cid.clone());
                            cmds.push((cmd, tsec));
                        }
                        Err(_) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                        }
                    }
                    idx += 1;
                }
                if !cmds.is_empty() {
                    let _write_permit = write_guard.begin_write();
                    let bash_res = drv.exec_bash_parallel(&cmds).await;
                    write_guard.record_hash(probe_path);
                    match bash_res {
                        Ok(results) => {
                            for (cid, (_, out)) in ids.into_iter().zip(results) {
                                meter.context_tokens = transcript.estimated_tokens();
                                transcript.push_tagged_tool_output(&cid, &out, Some(&meter))?;
                            }
                        }
                        Err(e) => {
                            for cid in ids {
                                transcript.push(ResponseItem::function_call_output(cid, format!("bash error: {e}\n{budget}")))?;
                            }
                        }
                    }
                }
                continue;
            }
            let (cid, name, args) = &calls[idx];
            idx += 1;
            let Ok(v) = extract_json_value(args) else {
                transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                continue;
            };
            match name.as_str() {
                "mark_prunable" => {
                    let ack = transcript.apply_mark_prunable_json(cid, args);
                    transcript.push(ResponseItem::function_call_output(cid, format!("{ack}\n{budget}")))?;
                }
                "adjudicate_appeal" => {
                    let resolution = v.get("resolution").and_then(Value::as_str).unwrap_or("");
                    match resolution {
                        "probe_fixed" => {
                            let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or(&appeal.probe_name);
                            let mut errs = match fs::read_to_string(probe_path) {
                                Ok(src) => parse_probe_metadata_comments(&src, stem).1,
                                Err(e) => vec![format!("probe file '{}' not readable: {e}", probe_path.display())],
                            };
                            match load_rust_probe_async(
                                probe_path.to_path_buf(),
                                config.workspace_dir.clone(),
                                config.cache_dir.join("probe_bins"),
                            )
                            .await
                            {
                                Ok(new_spec) if errs.is_empty() => {
                                    write_guard.record_hash(probe_path);
                                    let probes_dir = config.probes_dir();
                                    let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| {
                                        let (reconciled, _) = LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?;
                                        Ok(reconciled)
                                    });
                                    let explanation = v
                                        .get("explanation")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.trim().is_empty())
                                        .unwrap_or("Probe fixed on disk.")
                                        .to_string();
                                    transcript.push(ResponseItem::function_call_output(cid, "OK: Probe compiled and updated."))?;
                                    return Ok(AppealResolution::ProbeFixed {
                                        explanation,
                                        updated_probe: Some(new_spec),
                                    });
                                }
                                Ok(_) => {
                                    transcript.push(ResponseItem::function_call_output(
                                        cid,
                                        format!("LEDGER VALIDATION FAILED:\n- {}\n{budget}", errs.join("\n- ")),
                                    ))?;
                                }
                                Err(e) => {
                                    errs.push(format!("compile/describe error: {e:#}"));
                                    transcript.push(ResponseItem::function_call_output(
                                        cid,
                                        format!("BUILD FAILED:\n- {}\n{budget}", errs.join("\n- ")),
                                    ))?;
                                }
                            }
                        }
                        "escalate_to_user" => {
                            let question = v
                                .get("question")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("Resolve contradiction in '{}/{}'", appeal.probe_name, appeal.request_id));
                            let contradiction = v
                                .get("contradiction")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| appeal.logical_proof.clone());
                            transcript.push(ResponseItem::function_call_output(cid, "Escalating contradiction to user."))?;
                            return Ok(AppealResolution::EscalateToUser { question, contradiction });
                        }
                        _ => {
                            let guidance = v
                                .get("guidance")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or("Probe is valid; fix implementation or provide stronger logical proof.")
                                .to_string();
                            transcript.push(ResponseItem::function_call_output(cid, "Guidance sent to Executor."))?;
                            return Ok(AppealResolution::DemandElaboration { guidance });
                        }
                    }
                }
                other => transcript.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`.\n{budget}")))?,
            }
        }
    }
    Err(anyhow!(
        "Per-Probe Specifier for '{}' exceeded {max_steps} turns while adjudicating appeal '{}'",
        appeal.probe_name,
        appeal.request_id
    ))
}
