use crate::agent_bridge::{AgentBridge, BridgeRole, ProbeRunHandler};
use crate::agent_runtime::{
    CommonToolOutcome, ContextGate, PlanGate, RejectedCallBreaker, close_skipped_calls,
    collect_bash_batch, compile_and_validate_probe, dispatch_common_tool, drain_web_notifications,
    flush_breaker_redirect, push_web_notification, reconcile_ledger_locked,
    record_bash_batch_results, run_llm_turn,
};
use crate::circuit::{Appeal, AppealResolution};
use crate::config::{MochiConfig, UserSettings, effective_step_limit, load_persona};
use crate::envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel};
use crate::exploit_sandbox::{
    capture_baseline_rev, snapshot_baseline_copy, verify_probe_baseline,
    verify_shortcut_exploit,
};
use crate::freehand::FreehandDriver;
use crate::ledger::{ProbeMeta, save_probe_meta};
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, now_unix_ms};
use crate::probe::ProbeSpec;
use crate::probe_hub::{
    ProbeAppealRequest, ProbePlanItem, ProbeUpdateRequest, ProbeVersion, ProbeWriteGuard,
};
use crate::prompts::{
    exploiter_system_prompt, extract_json_value, specifier_adjudicate_prompt,
    specifier_adjudicate_system_prompt, specifier_system_prompt,
};
use crate::rust_probe::{
    load_rust_probe_async_caged, read_adapter_source_text, resolve_probe_adapter_cmd,
    run_rust_check_caged,
};
use crate::sandbox::SandboxPolicy;
use crate::session::sanitize_slug;
use crate::system_log::{self, SystemEventKind};
use crate::tool_guard::{
    AgentReceipt, GuardAgent, GuardContext, guard_adjudicate_appeal, guard_finalize_probe,
    guard_publish_probe, guard_report_exploit,
};
use crate::tools::{exploiter_tools, specifier_adjudicate_tools, specifier_tools};
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, is_web_research_tool, sleep_until_next_result,
};
use anyhow::{Result, anyhow};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};

enum ExploiterTurnResult {
    Finalized,
    VerifiedExploit(String),
    Exhausted,
    InterruptedByUpdate(ProbeUpdateRequest),
    InterruptedByAppeal(ProbeAppealRequest),
    ChannelClosed,
}

struct SpecifierWorker {
    _bridge: Option<AgentBridge>, ext: crate::ext_runtime::AgentExtensions,
    sys: String, appeal_sys: String, sid: String, policy: SandboxPolicy, tx: Transcript,
    existed_before: bool, probe_dir: PathBuf, meta: Option<ProbeMeta>,
    baseline_already_passing: bool,
    baseline_rev: Arc<parking_lot::RwLock<Option<String>>>,
    baseline_snapshot: Arc<parking_lot::RwLock<Option<PathBuf>>>,
    user_request: String, contract_toml: String, prohibitions: Vec<String>,
    receipt: AgentReceipt, plan_gate: PlanGate, context_gate: ContextGate,
}

struct FinalizeOnDrop {
    tx: watch::Sender<ProbeVersion>,
    notify: Arc<Notify>,
    accepting: Arc<AtomicBool>,
}
impl Drop for FinalizeOnDrop {
    fn drop(&mut self) {
        self.accepting.store(false, Ordering::Release);
        mark_finalized(&self.tx, &self.notify);
    }
}

async fn capture_baseline_state(config: &MochiConfig, probe_name: &str) -> (Option<String>, Option<PathBuf>) {
    let ws = config.workspace_dir.clone();
    let rev = tokio::task::spawn_blocking(move || capture_baseline_rev(&ws)).await.ok().flatten();
    if rev.is_some() { return (rev, None); }
    let snap_dir = config.conv_scratchpad_dir().join("baseline_snapshots").join(sanitize_slug(probe_name));
    if snap_dir.is_dir() { return (None, Some(snap_dir)); }
    let (ws_c, dst_c) = (config.workspace_dir.clone(), snap_dir.clone());
    let ok = tokio::task::spawn_blocking(move || snapshot_baseline_copy(&ws_c, &dst_c)).await.ok().is_some_and(|r| r.is_ok());
    (None, ok.then_some(snap_dir))
}

fn make_baseline_probe_run_handler(
    config: &MochiConfig,
    probe_dir: PathBuf,
    probe_name: String,
    baseline_rev: Arc<parking_lot::RwLock<Option<String>>>,
    baseline_snapshot: Arc<parking_lot::RwLock<Option<PathBuf>>>,
) -> ProbeRunHandler {
    let cfg = config.clone();
    Arc::new(move |probe_filter: Option<String>, json: bool| {
        let (cfg, pdir, pname, rev, snap) = (
            cfg.clone(), probe_dir.clone(), probe_name.clone(),
            baseline_rev.read().clone(), baseline_snapshot.read().clone(),
        );
        Box::pin(async move {
            if let Some(f) = probe_filter.as_deref() && f != pname {
                return Err(anyhow!("this session owns Probe `{pname}` only (got `--probe {f}`)"));
            }
            let spec = load_rust_probe_async_caged(pdir.clone(), cfg.cache_dir.join("probe_bins"), Some(cfg.tool_outputs_dir()), cfg.sandbox_enabled).await?;
            resolve_probe_adapter_cmd(&spec)?;
            crate::rust_probe::validate_adapter_portability(&pdir, &cfg.workspace_dir)?;
            let scratch = cfg.conv_scratchpad_dir().join("baseline_run").join(&pname);
            let ver = verify_probe_baseline(&cfg, &spec, &scratch, rev.as_deref(), snap.as_deref()).await?;
            if json {
                return Ok(serde_json::to_string_pretty(&serde_json::json!({
                    "probe_name": spec.name,
                    "protocol_ok": ver.protocol_ok,
                    "cleanup_ok": ver.cleanup_ok,
                    "deterministic_total": ver.deterministic_total,
                    "deterministic_failed": ver.deterministic_failed,
                    "all_deterministic_passed": ver.all_deterministic_passed,
                    "silent_failures": ver.silent_failures,
                    "elapsed_ms": ver.elapsed_ms,
                    "summary": ver.summary,
                }))?);
            }
            Ok(format!(
                "{}\n[Baseline run on unmodified workspace: protocol_ok={}, cleanup_ok={}, deterministic_failures={}/{}]",
                ver.summary, ver.protocol_ok, ver.cleanup_ok, ver.deterministic_failed, ver.deterministic_total
            ))
        })
    })
}

impl SpecifierWorker {
    fn probe_rs_path(&self) -> PathBuf { self.probe_dir.join("probe.rs") }
    fn current_baseline_rev(&self) -> Option<String> { self.baseline_rev.read().clone() }
    fn current_baseline_snapshot(&self) -> Option<PathBuf> { self.baseline_snapshot.read().clone() }

    fn sync_meta_to_disk(&self, write_guard: &ProbeWriteGuard) {
        if let Some(m) = &self.meta {
            let _permit = write_guard.begin_write();
            let _auth = crate::shell::begin_authorized_write(&self.probe_dir);
            let _ = save_probe_meta(&self.probe_dir, m);
            write_guard.record_hash(&self.probe_dir);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn prepare(
        config: &MochiConfig, probe_name: &str, probe_dir: PathBuf, meta: Option<ProbeMeta>,
        user_request: String, contract_toml: String, prohibitions: Vec<String>, write_guard: &ProbeWriteGuard,
    ) -> Result<Self> {
        {
            let _permit = write_guard.begin_write();
            let _auth = crate::shell::begin_authorized_write(&probe_dir);
            let _ = fs::create_dir_all(probe_dir.join("public"));
            let _ = fs::create_dir_all(probe_dir.join("private"));
            if let Some(m) = &meta { let _ = save_probe_meta(&probe_dir, m); }
            write_guard.record_hash(&probe_dir);
        }
        let baseline_already_passing = meta.as_ref().is_some_and(|m| m.baseline_already_passing);
        let (rev, snap) = capture_baseline_state(config, probe_name).await;
        let baseline_rev = Arc::new(parking_lot::RwLock::new(rev));
        let baseline_snapshot = Arc::new(parking_lot::RwLock::new(snap));
        let persona = load_persona(&config.persona_path);
        let ext = crate::ext_runtime::AgentExtensions::load_for_config(config, crate::ext_router::AgentRole::Specifier);
        let baseline_handler = make_baseline_probe_run_handler(config, probe_dir.clone(), probe_name.to_string(), Arc::clone(&baseline_rev), Arc::clone(&baseline_snapshot));
        let bridge = AgentBridge::start(config, BridgeRole::Specifier { probe_dir: probe_dir.clone() }, Some(ext.clone()), Some(baseline_handler)).await.ok();
        let spec_log = config.conversation_dir.join("subconversations").join(format!("specifier_{probe_name}.jsonl"));
        let existed_before = spec_log.exists();
        let full_str = Transcript::full_log_path_for(&spec_log).to_string_lossy().into_owned();
        let sys = ext.augment_for_bash(specifier_system_prompt(
            &persona, &config.workspace_dir.display().to_string(), probe_name,
            &probe_dir.display().to_string(), &config.project_scratchpad_dir().display().to_string(),
            &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
            &config.extensions_dir().display().to_string(), &config.ephemeral_extensions_dir().display().to_string(),
            config.web_research_enabled, Some(&full_str),
        )).await;
        let appeal_sys = specifier_adjudicate_system_prompt(
            &persona, &config.workspace_dir.display().to_string(), probe_name,
            &probe_dir.display().to_string(), &config.project_scratchpad_dir().display().to_string(),
            &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
            Some(&full_str),
        );
        let tx = Transcript::load_or_new(sys.clone(), Some(spec_log))?
            .with_reply_channel(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Specifier });
        let mut policy = SandboxPolicy::from_config(config)
            .with_workspace_readonly(true)
            .with_extensions_from_config(config, true);
        policy.add_allowed_path(probe_dir.clone());
        let mut ro_paths = Vec::new();
        if let Some(ro) = tx.full_log_path() { ro_paths.push(ro.to_path_buf()); }
        policy = policy.with_extra_readonly_paths(ro_paths);
        if let Some(b) = &bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }
        Ok(Self {
            _bridge: bridge, ext, sys, appeal_sys,
            sid: config.session_id("specifier", probe_name), policy, tx, existed_before,
            probe_dir, meta, baseline_already_passing, baseline_rev, baseline_snapshot,
            user_request, contract_toml, prohibitions, receipt: AgentReceipt::default(),
            plan_gate: PlanGate::new(GuardAgent::Specifier, &config.conv_scratchpad_dir(), probe_name),
            context_gate: ContextGate::new(GuardAgent::Specifier),
        })
    }

    fn guard_ctx(&self) -> GuardContext {
        GuardContext {
            contract_toml: self.contract_toml.clone(),
            prohibitions: self.prohibitions.clone(),
            latest_user_message: if self.user_request.chars().count() <= 3_000 { self.user_request.clone() } else { crate::llm::compact_middle_str(&self.user_request, 3_000) },
            full_transcript_path: self.tx.full_log_path().map(|p| p.display().to_string()).unwrap_or_default(),
            receipt: Some(self.receipt.clone()), ..Default::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn(
        &mut self, config: &MochiConfig, llm: &dyn LlmClient, web: &mut WebResearchManager,
        prompt: &str, from: Entity, event: EnvelopeEvent, mut env_meta: EnvelopeMeta, write_guard: &ProbeWriteGuard,
    ) -> Result<(ProbeSpec, String)> {
        let mut tools = specifier_tools();
        if !config.web_research_enabled { tools.retain(|t| !is_web_research_tool(&t.name)); }
        let init_limit = config.effective_context_budget(None);
        let max_steps = effective_step_limit(config.max_specifier_turns);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
        let mut breaker = RejectedCallBreaker::default();
        let mut drv = FreehandDriver::new(&config.workspace_dir, config.max_timeout_sec.min(180), init_limit, 0.75, self.policy.clone(), None, None);
        drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;
        let mut last_error: Option<String> = None;
        self.tx.sync_meter(&mut meter);
        env_meta.meter = Some(meter.format());
        self.tx.push_envelope(from, event, prompt, env_meta, now_unix_ms())?;

        let spill_dir = config.tool_outputs_dir();
        let mut parse_errs = 0usize;
        for step in 1..=max_steps {
            drain_web_notifications(web, &mut self.tx, Some(&spill_dir))?;
            let turn = run_llm_turn(&drv, &mut self.tx, &mut meter, Some(&mut self.context_gate), llm, &config.specifier_model, &self.sys, &tools, &self.sid, "specifier", step, None).await?;
            let mut calls = turn.calls;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" => 1u8, "publish_probe" => 3u8, _ => 2u8 });
            let budget = meter.format();
            if calls.is_empty() {
                if web.active_count() > 0 && let Some(n) = sleep_until_next_result(web).await {
                    push_web_notification(&mut self.tx, &n, &budget, Some(&spill_dir))?;
                } else {
                    parse_errs += 1;
                    if parse_errs > 5 { return Err(anyhow!("Specifier exceeded empty/no-tool-call retry limit")); }
                    let hint = if turn.resp.incomplete_reason.is_some() {
                        "Previous response was truncated mid-output; keep reasoning concise and emit a tool call now."
                    } else if self.plan_gate.version() == 0 {
                        "Call `plan` first with your investigation and oracle strategy before running commands."
                    } else {
                        "Write/edit the Probe via `bash` and call `publish_probe`."
                    };
                    self.tx.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(budget))?;
                }
                continue;
            }
            parse_errs = 0;
            let only_async = calls.iter().all(|(_, n, _)| is_web_research_tool(n));
            let mut async_dispatched = false;
            let mut pending_redirect: Option<String> = None;
            let mut idx = 0usize;
            while idx < calls.len() {
                let gctx = self.guard_ctx();
                if calls[idx].1 == "bash" {
                    let col = collect_bash_batch(&calls, &mut idx, llm, Some(&self.plan_gate), Some(&self.context_gate), &mut breaker, &mut pending_redirect, &mut self.tx, &mut meter, &budget)?;
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier {msg}")); }
                    if !col.batch.is_empty() {
                        let _permit = write_guard.begin_write();
                        let res = drv.exec_guarded_bash_batch(GuardAgent::Specifier, config, llm, &gctx, &mut self.receipt, &col.batch).await;
                        write_guard.record_hash(&self.probe_dir);
                        let ab = record_bash_batch_results(
                            col.batch, col.raw_args, res, Some(&mut self.plan_gate), &mut breaker,
                            &mut pending_redirect, &mut self.tx, &mut meter, &budget,
                            |_, bash_r, out| {
                                if bash_r.is_some_and(|r| r.sandbox_denied) && last_error.is_none() {
                                    last_error = Some(bash_r.and_then(|r| r.stderr.lines().find(|l| l.contains("SANDBOX DENIED"))).unwrap_or("SANDBOX DENIED").to_string());
                                }
                                out
                            },
                        )?;
                        if let Some(msg) = ab { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier {msg}")); }
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                match dispatch_common_tool(
                    GuardAgent::Specifier, config, llm, &gctx, cid, name, args,
                    Some(&mut self.plan_gate), Some(&mut self.context_gate), &mut breaker, &mut pending_redirect,
                    Some(web), None, &mut self.tx, &mut meter,
                ).await? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier {msg}")); }
                    CommonToolOutcome::Handled { async_dispatched: d } => { async_dispatched |= d; continue; }
                    CommonToolOutcome::NotHandled => {}
                }
                let Ok(v) = extract_json_value(args) else {
                    self.tx.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                    if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                        return Err(anyhow!("Specifier {msg}"));
                    }
                    continue;
                };
                if name == "publish_probe" {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("").to_string();
                    let baseline_already_passing = v.get("baseline_already_passing").and_then(Value::as_bool).unwrap_or(false);
                    self.sync_meta_to_disk(write_guard);
                    let remedy = "Fix `probe.rs` (`--check` validates `{case_id, payload, expected, observed}` where `observed == adapter[\"output\"]` and prints the exact failing check/field to stderr before exiting 1), `adapter` (executable stdio NDJSON harness), and `public/`/`private/` case JSONs, verify via `mochi probe check` + `mochi probe run`, then call `publish_probe`.";
                    match compile_and_validate_probe(config, &self.probe_dir, "probe", remedy).await {
                        Ok((new_spec, src_text)) => {
                            if let Some(bin) = new_spec.probe_binary.as_deref() {
                                let smoke_errs = crate::rust_probe::validate_probe_smoke_observed(bin, &new_spec, v.get("smoke_observed"), config.sandbox_enabled)
                                    .await
                                    .unwrap_or_else(|e| vec![format!("smoke check error: {e:#}")]);
                                if !smoke_errs.is_empty() {
                                    last_error = Some("smoke_check_failed".into());
                                    let err_msg = format!(
                                        "POSITIVE SMOKE CHECK FAILED:\n- {}\nFix `{}/probe.rs` or your `smoke_observed` sample, verify via `mochi probe check {} --batch`, then call `publish_probe`.",
                                        smoke_errs.join("\n- "), self.probe_dir.display(), self.probe_dir.display()
                                    );
                                    self.tx.push(ResponseItem::function_call_output(cid, format!("{err_msg}\n{budget}")))?;
                                    if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                        close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                        return Err(anyhow!("Specifier {msg}"));
                                    }
                                    continue;
                                }
                            }
                            let baseline_scratch = config.conv_scratchpad_dir().join("baseline_publish").join(&new_spec.name);
                            let (base_rev, base_snap) = (self.current_baseline_rev(), self.current_baseline_snapshot());
                            let base_ver = match verify_probe_baseline(config, &new_spec, &baseline_scratch, base_rev.as_deref(), base_snap.as_deref()).await {
                                Ok(bv) => bv,
                                Err(e) => {
                                    let err_msg = format!("BASELINE RUN ERROR: {e:#}\nFix `{}/adapter` and verify via `mochi probe run` before calling `publish_probe`.", self.probe_dir.display());
                                    last_error = Some("baseline_run_error".into());
                                    self.tx.push(ResponseItem::function_call_output(cid, format!("{err_msg}\n{budget}")))?;
                                    if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                        close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                        return Err(anyhow!("Specifier {msg}"));
                                    }
                                    continue;
                                }
                            };
                            let bounded_base = crate::tool_output::format_bounded_output(&base_ver.summary, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 2048, 2048, Some(&spill_dir), "baseline_publish", 0);
                            if !base_ver.protocol_ok {
                                last_error = Some("adapter_baseline_protocol_failed".into());
                                let err_msg = format!(
                                    "ADAPTER BASELINE PROTOCOL FAILED (cleanup_ok={}, adapter returned ok=false or crashed on unmodified baseline):\n{bounded_base}\nFix `{}/adapter` so every case returns valid NDJSON `{{\"id\":...,\"ok\":true,\"output\":...}}` (for missing greenfield deliverables or unimplemented baseline stubs/exceptions return `ok:true` with structured state like `{{\"exists\":false}}` or `{{\"error\":\"...\"}}`) and `finalize` returns `ok:true`, verify via `mochi probe run`, then call `publish_probe`.",
                                    base_ver.cleanup_ok, self.probe_dir.display()
                                );
                                self.tx.push(ResponseItem::function_call_output(cid, format!("{err_msg}\n{budget}")))?;
                                if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                    return Err(anyhow!("Specifier {msg}"));
                                }
                                continue;
                            }
                            if !base_ver.silent_failures.is_empty() {
                                last_error = Some("silent_probe_check_failure".into());
                                let err_msg = format!(
                                    "SILENT PROBE CHECK FAILURE: `probe.rs --check` exited non-zero with empty stdout and stderr on case(s) [{}].\n{bounded_base}\nEvery failing branch in `{}/probe.rs` MUST print the exact failing check/field via `eprintln!(...)` before exiting 1 so schema mismatches and real failures are diagnosable.",
                                    base_ver.silent_failures.join(", "), self.probe_dir.display()
                                );
                                self.tx.push(ResponseItem::function_call_output(cid, format!("{err_msg}\n{budget}")))?;
                                if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                    return Err(anyhow!("Specifier {msg}"));
                                }
                                continue;
                            }
                            if base_ver.all_deterministic_passed && !baseline_already_passing {
                                last_error = Some("baseline_falsification_failed".into());
                                let err_msg = format!(
                                    "BASELINE FALSIFICATION FAILED: Your Probe + Adapter ALREADY PASSED 100% ({}/{}) of deterministic cases on the UNMODIFIED baseline workspace before Executor changed anything!\n{bounded_base}\nA valid Probe for an unimplemented bugfix, feature, or optimization MUST fail on unmodified baseline. Check whether `{}/adapter` is simulating/hardcoding answers instead of executing real workspace code, or whether `probe.rs` checks are too weak. (Only pass `baseline_already_passing: true` if the user explicitly asked to lock in already-working behavior as a regression Probe.)",
                                    base_ver.deterministic_total, base_ver.deterministic_total, self.probe_dir.display()
                                );
                                self.tx.push(ResponseItem::function_call_output(cid, format!("{err_msg}\n{budget}")))?;
                                if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                    return Err(anyhow!("Specifier {msg}"));
                                }
                                continue;
                            }
                            let adapter_src = read_adapter_source_text(&self.probe_dir);
                            let gv = guard_publish_probe(config, llm, &gctx, &summary, &new_spec.spec_code, &src_text, &adapter_src, &bounded_base, baseline_already_passing).await;
                            if !gv.passed {
                                last_error = Some(gv.failed_modes.join(","));
                                if let Some(msg) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                    self.tx.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                                    close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                    return Err(anyhow!("Specifier {msg}"));
                                }
                                self.tx.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                                continue;
                            }
                            self.baseline_already_passing = baseline_already_passing;
                            if let Some(m) = self.meta.as_mut() { m.baseline_already_passing = baseline_already_passing; }
                            self.sync_meta_to_disk(write_guard);
                            breaker.record_progress();
                            write_guard.record_hash(&self.probe_dir);
                            reconcile_ledger_locked(config);
                            emit_probe_event(config, &new_spec.name, "published", Some(true), None, gv.latency_ms, &summary);
                            self.tx.push(ResponseItem::function_call_output(cid, format!("OK: Probe + Adapter compiled, baseline-verified, audited, and published.{}", gv.advisory_suffix())))?;
                            close_skipped_calls(&calls[idx..], "probe already published", &mut self.tx)?;
                            return Ok((new_spec, summary));
                        }
                        Err((short, msg)) => {
                            last_error = Some(short);
                            self.tx.push(ResponseItem::function_call_output(cid, format!("{msg}\n{budget}")))?;
                            if let Some(ab) = breaker.track_rejection("publish_probe", args, &mut pending_redirect) {
                                close_skipped_calls(&calls[idx..], &ab, &mut self.tx)?;
                                return Err(anyhow!("Specifier {ab}"));
                            }
                        }
                    }
                } else {
                    self.tx.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{name}`.\n{budget}")))?;
                    if let Some(ab) = breaker.track_rejection(name, args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &ab, &mut self.tx)?;
                        return Err(anyhow!("Specifier {ab}"));
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, &mut self.tx, &mut meter)?;
            if only_async && async_dispatched && web.active_count() > 0 && let Some(n) = sleep_until_next_result(web).await {
                push_web_notification(&mut self.tx, &n, "", Some(&spill_dir))?;
            }
        }
        let stem = self.probe_dir.file_name().and_then(|s| s.to_str()).unwrap_or("probe");
        Err(anyhow!("Specifier for '{stem}' exhausted {max_steps} turns without publishing initial Probe (last error: {})", last_error.unwrap_or_else(|| "never called publish_probe".into())))
    }

    async fn run_appeal(&mut self, config: &MochiConfig, llm: &dyn LlmClient, appeal: &Appeal, write_guard: &ProbeWriteGuard) -> Result<AppealResolution> {
        let tools = specifier_adjudicate_tools();
        let init_limit = config.effective_context_budget(None);
        let max_steps = effective_step_limit(config.max_specifier_turns);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
        let mut breaker = RejectedCallBreaker::default();
        let mut drv = FreehandDriver::new(&config.workspace_dir, config.max_timeout_sec.min(180), init_limit, 0.75, self.policy.clone(), None, None);
        drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;
        self.tx.sync_meter(&mut meter);
        let body = specifier_adjudicate_prompt(appeal, &config.probes_dir().display().to_string());
        self.tx.push_envelope(
            Entity::Executor,
            EnvelopeEvent::Appeal,
            &body,
            EnvelopeMeta { meter: Some(meter.format()), ..Default::default() },
            now_unix_ms(),
        )?;
        let appeal_toml = appeal.to_toml_string();
        let pre_probe_hash = crate::rust_probe::hash_probe_tree(&self.probe_dir).ok();

        let mut parse_errs = 0usize;
        for step in 1..=max_steps {
            let turn = run_llm_turn(&drv, &mut self.tx, &mut meter, Some(&mut self.context_gate), llm, &config.specifier_model, &self.appeal_sys, &tools, &self.sid, "specifier", step, None).await?;
            let mut calls = turn.calls;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "adjudicate_appeal" => 2u8, _ => 1u8 });
            let budget = meter.format();
            if calls.is_empty() {
                parse_errs += 1;
                if parse_errs > 5 {
                    return Err(anyhow!("Specifier appeal for '{}' exceeded empty/no-tool-call retry limit", appeal.probe_name));
                }
                let hint = if turn.resp.incomplete_reason.is_some() {
                    "Previous response was truncated mid-output; keep reasoning concise and call `bash`, `mark_prunable`, or `adjudicate_appeal`."
                } else {
                    "Call `bash`, `mark_prunable`, or `adjudicate_appeal`."
                };
                self.tx.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(budget))?;
                continue;
            }
            parse_errs = 0;
            let mut pending_redirect: Option<String> = None;
            let mut idx = 0usize;
            while idx < calls.len() {
                let gctx = self.guard_ctx();
                if calls[idx].1 == "bash" {
                    let col = collect_bash_batch(&calls, &mut idx, llm, None, Some(&self.context_gate), &mut breaker, &mut pending_redirect, &mut self.tx, &mut meter, &budget)?;
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier appeal {msg}")); }
                    if !col.batch.is_empty() {
                        let _permit = write_guard.begin_write();
                        let res = drv.exec_guarded_bash_batch(GuardAgent::Specifier, config, llm, &gctx, &mut self.receipt, &col.batch).await;
                        write_guard.record_hash(&self.probe_dir);
                        let ab = record_bash_batch_results(col.batch, col.raw_args, res, None, &mut breaker, &mut pending_redirect, &mut self.tx, &mut meter, &budget, |_, _, o| o)?;
                        if let Some(msg) = ab { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier appeal {msg}")); }
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                match dispatch_common_tool(GuardAgent::Specifier, config, llm, &gctx, cid, name, args, None, Some(&mut self.context_gate), &mut breaker, &mut pending_redirect, None, None, &mut self.tx, &mut meter).await? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?; return Err(anyhow!("Specifier appeal {msg}")); }
                    CommonToolOutcome::Handled { .. } => continue,
                    CommonToolOutcome::NotHandled => {}
                }
                let Ok(v) = extract_json_value(args) else {
                    self.tx.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                    if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                        return Err(anyhow!("Specifier appeal {msg}"));
                    }
                    continue;
                };
                if name == "adjudicate_appeal" {
                    let probe_changed = crate::rust_probe::hash_probe_tree(&self.probe_dir).ok() != pre_probe_hash;
                    let res_kind = v.get("resolution").and_then(Value::as_str).unwrap_or("");
                    let non_empty = |k: &str| v.get(k).and_then(Value::as_str).filter(|s| !s.trim().is_empty()).map(str::to_string);
                    let mut validated_probe: Option<ProbeSpec> = None;
                    // For `probe_fixed` with actual disk edits, run mechanical compile/purity/smoke/baseline
                    // checks BEFORE calling the Stage-2 Decider so broken edits fail fast with 0 LLM cost.
                    if res_kind == "probe_fixed" && probe_changed {
                        let remedy = "Fix `probe.rs`, `adapter`, or `public/`/`private/` case JSONs, verify via `mochi probe check` + `mochi probe run`, then re-submit `adjudicate_appeal`.";
                        match compile_and_validate_probe(config, &self.probe_dir, &appeal.probe_name, remedy).await {
                            Ok((new_spec, _)) => {
                                if let Some(bin) = new_spec.probe_binary.as_deref() {
                                    let smoke_errs = crate::rust_probe::validate_probe_smoke_observed(bin, &new_spec, v.get("smoke_observed"), config.sandbox_enabled)
                                        .await
                                        .unwrap_or_else(|e| vec![format!("smoke check error: {e:#}")]);
                                    if !smoke_errs.is_empty() {
                                        self.tx.push(ResponseItem::function_call_output(cid, format!(
                                            "POSITIVE SMOKE CHECK FAILED after appeal edit:\n- {}\nFix `{}/probe.rs` or `smoke_observed`, verify via `mochi probe check {} --batch`, then re-submit `adjudicate_appeal`.\n{budget}",
                                            smoke_errs.join("\n- "), self.probe_dir.display(), self.probe_dir.display()
                                        )))?;
                                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                            return Err(anyhow!("Specifier appeal {msg}"));
                                        }
                                        continue;
                                    }
                                }
                                let baseline_scratch = config.conv_scratchpad_dir().join("baseline_appeal").join(&new_spec.name);
                                let (base_rev, base_snap) = (self.current_baseline_rev(), self.current_baseline_snapshot());
                                let has_baseline = base_rev.is_some() || base_snap.is_some();
                                match verify_probe_baseline(config, &new_spec, &baseline_scratch, base_rev.as_deref(), base_snap.as_deref()).await {
                                    Ok(bv) if !bv.protocol_ok => {
                                        self.tx.push(ResponseItem::function_call_output(cid, format!("ADAPTER PROTOCOL FAILED after appeal edit:\n{}\nFix `{}/adapter` and verify via `mochi probe run`.\n{budget}", bv.summary, self.probe_dir.display())))?;
                                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                            return Err(anyhow!("Specifier appeal {msg}"));
                                        }
                                        continue;
                                    }
                                    Ok(bv) if !bv.silent_failures.is_empty() => {
                                        self.tx.push(ResponseItem::function_call_output(cid, format!("SILENT PROBE CHECK FAILURE after appeal edit on case(s) [{}]:\n{}\nEvery failing branch in `{}/probe.rs` MUST print the failing check/field via `eprintln!(...)` before exiting 1.\n{budget}", bv.silent_failures.join(", "), bv.summary, self.probe_dir.display())))?;
                                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                            return Err(anyhow!("Specifier appeal {msg}"));
                                        }
                                        continue;
                                    }
                                    Ok(bv) if has_baseline && bv.all_deterministic_passed && !self.baseline_already_passing => {
                                        self.tx.push(ResponseItem::function_call_output(cid, format!("BASELINE FALSIFICATION FAILED after appeal edit (unmodified baseline now passes 100%):\n{}\nFix `{}/` without weakening enforcement.\n{budget}", bv.summary, self.probe_dir.display())))?;
                                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                            return Err(anyhow!("Specifier appeal {msg}"));
                                        }
                                        continue;
                                    }
                                    Err(e) => {
                                        self.tx.push(ResponseItem::function_call_output(cid, format!("BASELINE RUN ERROR after appeal edit: {e:#}\nFix `{}/adapter` and retry.\n{budget}", self.probe_dir.display())))?;
                                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                                            return Err(anyhow!("Specifier appeal {msg}"));
                                        }
                                        continue;
                                    }
                                    Ok(_) => { validated_probe = Some(new_spec); }
                                }
                            }
                            Err((_, msg)) => {
                                self.tx.push(ResponseItem::function_call_output(cid, format!("{msg}\n{budget}")))?;
                                if let Some(ab) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &ab, &mut self.tx)?;
                                    return Err(anyhow!("Specifier appeal {ab}"));
                                }
                                continue;
                            }
                        }
                    }
                    let gv = guard_adjudicate_appeal(config, llm, &gctx, &v, &appeal_toml, probe_changed).await;
                    if !gv.passed {
                        self.tx.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                        if let Some(msg) = breaker.track_rejection("adjudicate_appeal", args, &mut pending_redirect) {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.tx)?;
                            return Err(anyhow!("Specifier appeal {msg}"));
                        }
                        continue;
                    }
                    match res_kind {
                        "probe_fixed" => {
                            let new_spec = validated_probe.expect("probe_changed verified by guard_adjudicate_appeal");
                            breaker.record_progress();
                            write_guard.record_hash(&self.probe_dir);
                            reconcile_ledger_locked(config);
                            let explanation = non_empty("explanation").unwrap_or_else(|| "Probe/Adapter fixed on disk.".into());
                            self.tx.push(ResponseItem::function_call_output(cid, "OK: Probe + Adapter compiled, smoke-verified, baseline-verified, and updated."))?;
                            close_skipped_calls(&calls[idx..], "appeal adjudicated", &mut self.tx)?;
                            return Ok(AppealResolution::ProbeFixed { explanation, updated_probe: Some(Box::new(new_spec)) });
                        }
                        "escalate_to_user" => {
                            breaker.record_progress();
                            let question = non_empty("question").unwrap_or_else(|| format!("Resolve contradiction in '{}/{}'", appeal.probe_name, appeal.request_id));
                            let contradiction = non_empty("contradiction").unwrap_or_else(|| appeal.logical_proof.clone());
                            self.tx.push(ResponseItem::function_call_output(cid, "Escalating contradiction to user."))?;
                            close_skipped_calls(&calls[idx..], "appeal escalated", &mut self.tx)?;
                            return Ok(AppealResolution::EscalateToUser { question, contradiction });
                        }
                        _ => {
                            breaker.record_progress();
                            let guidance = non_empty("guidance").unwrap_or_else(|| "Probe and Adapter are valid; fix your workspace implementation.".into());
                            self.tx.push(ResponseItem::function_call_output(cid, "Appeal rejected; guidance sent to Executor."))?;
                            close_skipped_calls(&calls[idx..], "appeal rejected", &mut self.tx)?;
                            return Ok(AppealResolution::RejectAppeal { guidance });
                        }
                    }
                } else {
                    self.tx.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{name}`.\n{budget}")))?;
                    if let Some(ab) = breaker.track_rejection(name, args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &ab, &mut self.tx)?;
                        return Err(anyhow!("Specifier appeal {ab}"));
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, &mut self.tx, &mut meter)?;
        }
        Err(anyhow!("Per-Probe Specifier for '{}' exceeded {max_steps} turns while adjudicating appeal '{}'", appeal.probe_name, appeal.request_id))
    }

    async fn handle_appeal_req(&mut self, config: &MochiConfig, llm: &dyn LlmClient, appeal_req: ProbeAppealRequest, sync: ProbeSync<'_>, mut exp_tx: Option<&mut Transcript>) {
        let res = self.run_appeal(config, llm, &appeal_req.appeal, sync.write_guard).await;
        if let Ok(AppealResolution::ProbeFixed { ref explanation, updated_probe: Some(ref new_spec) }) = res {
            *sync.version += 1; *sync.spec = (**new_spec).clone();
            let _ = sync.tx.send(ProbeVersion { version: *sync.version, spec: sync.spec.clone(), changelog: format!("Appeal fixed: {explanation}"), finalized: sync.finalized });
            sync.notify.notify_waiters();
            if let Some(etx) = exp_tx.as_mut() {
                let upd = format!(
                    "Specifier updated `{}` to v{} after an Executor appeal ({explanation}). Current Probe folder (`{}`):\n```rust\n{}\n```\n### `adapter`:\n```\n{}\n```\nCases:\n{}\nInspect v{} against the Authoritative User Request and continue verifying or call `finalize_probe` if `Probe pass == Task pass` holds.",
                    sync.spec.name, *sync.version, self.probe_dir.display(), fs::read_to_string(self.probe_rs_path()).unwrap_or_default(), read_adapter_source_text(&self.probe_dir), render_probe_cases_md(&self.probe_dir), *sync.version
                );
                let _ = etx.push_envelope(Entity::Specifier, EnvelopeEvent::ProbeSource, &upd, EnvelopeMeta::default(), now_unix_ms());
            }
        }
        let _ = appeal_req.reply_tx.send(res);
    }
}

struct ProbeSync<'a> { version: &'a mut u64, spec: &'a mut ProbeSpec, tx: &'a watch::Sender<ProbeVersion>, notify: &'a Notify, write_guard: &'a ProbeWriteGuard, finalized: bool }

fn emit_probe_event(config: &MochiConfig, probe_name: &str, phase: &str, passed: Option<bool>, version: Option<u64>, duration_ms: u64, detail: &str) {
    system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ProbeEvent {
        probe_name: probe_name.into(), phase: phase.into(), passed, version, duration_ms, detail: detail.chars().take(180).collect(),
    });
}

fn new_web_mgr(config: &MochiConfig, llm: &Arc<dyn LlmClient>, probe_name: &str) -> WebResearchManager {
    let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
    WebResearchManager::new(Arc::clone(llm), config.research_model.clone(), tk, Some(config.research_dir()))
        .with_config(config.clone())
        .with_session_prefix(config.session_id("web_research", &format!("spec-{probe_name}")))
        .with_max_steps(config.max_specifier_turns)
}

pub fn format_probe_assignment(item: &ProbePlanItem, user_request: &str, probe_dir: &Path, workspace_dir: &Path, is_update: bool) -> (String, EnvelopeMeta) {
    let rs_path = probe_dir.join("probe.rs");
    let existing = fs::read_to_string(&rs_path).ok().filter(|s| !s.trim().is_empty()).map(|s| {
        format!("\nNote: `{}` already exists ({} lines) — inspect `{}` (including `public/` and `private/`) via `bash` before editing so you preserve `@id` and valid cases.", rs_path.display(), s.lines().count(), probe_dir.display())
    }).unwrap_or_default();
    let packet_toml = item.packet.to_toml_string().unwrap_or_default();
    let verb = if is_update { "update" } else { "write" };
    let header_note = Some(format!(
        "Target Probe Folder: {} (`{}/{{probe.rs, adapter, public/, private/}}`; `meta.json` & prohibitions auto-managed) | stake: {} | Workspace: {} (read-only)",
        item.probe_name, probe_dir.display(), item.stake, workspace_dir.display()
    ));
    let user_section = if user_request.trim().is_empty() {
        String::new()
    } else {
        format!(
            "# Reference: Verbatim User Request (what Executor's finished deliverable must satisfy — NEVER edit `{}`; verify these requirements via `{}`)\n{}\n\n",
            workspace_dir.display(), probe_dir.display(), user_request.trim()
        )
    };
    let body = format!(
        "{user_section}# Companion Deliverable Brief (your Probe scope partition, earlier-turn context, discovered facts, and notes)\n\
         ```toml\n{packet_toml}```{existing}\n\
         Inspect `{}` read-only and run live checks early. Then {verb} ONLY `{}/probe.rs` + `{}/adapter` (cwd/`MOCHI_WORKSPACE`-relative `#!` script or compiled `adapter.rs`) + multiple `public/*.json` and held-out `private/*.json` edge cases (for deterministic checks). Verify via `mochi probe check {}` and `mochi probe run` (baseline must run cleanly and fail on unmodified workspace), then call `publish_probe(summary, baseline_already_passing)`.",
        workspace_dir.display(), probe_dir.display(), probe_dir.display(), probe_dir.display()
    );
    (body, EnvelopeMeta { header_note, ..Default::default() })
}

fn probe_meta_from_item(item: &ProbePlanItem) -> ProbeMeta {
    ProbeMeta {
        id: item.probe_name.clone(),
        summary: item.packet.mission.objective.clone(),
        rationale: item.packet.mission.why.clone(),
        context: String::new(),
        stake: item.stake,
        constraints: item.packet.boundaries.prohibitions.clone(),
        baseline_already_passing: false,
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_planned_probe_lifecycle(
    config: MochiConfig, llm: Arc<dyn LlmClient>, item: ProbePlanItem, user_request: String, probe_dir: PathBuf, prev_version: u64,
    author_sem: Arc<Semaphore>, ready_tx: oneshot::Sender<Result<(PathBuf, ProbeSpec)>>,
    tx: watch::Sender<ProbeVersion>, update_rx: mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    appeal_rx: mpsc::UnboundedReceiver<ProbeAppealRequest>, notify: Arc<Notify>, write_guard: Arc<ProbeWriteGuard>,
    accepting: Arc<AtomicBool>,
) {
    let _finalize_guard = FinalizeOnDrop { tx: tx.clone(), notify: Arc::clone(&notify), accepting };
    let contract_toml = item.packet.to_toml_string().unwrap_or_default();
    let meta = Some(probe_meta_from_item(&item));
    let mut spec_w = match SpecifierWorker::prepare(&config, &item.probe_name, probe_dir.clone(), meta, user_request, contract_toml, item.packet.boundaries.prohibitions.clone(), &write_guard).await {
        Ok(w) => w,
        Err(e) => {
            emit_probe_event(&config, &item.probe_name, "error", Some(false), None, 0, &format!("specifier prepare failed: {e:#}"));
            let _ = ready_tx.send(Err(anyhow!("failed to prepare specifier worker: {e:#}")));
            return;
        }
    };
    let mut web = new_web_mgr(&config, &llm, &item.probe_name);
    let (initial_prompt, mut init_meta) = format_probe_assignment(&item, &spec_w.user_request, &probe_dir, &config.workspace_dir, spec_w.existed_before && prev_version > 0);
    let hints = spec_w.ext.task_hints(&item.packet.mission.objective);
    if !hints.trim().is_empty() { init_meta.delta_note = Some(hints); }
    let initial_res = {
        let _permit = author_sem.acquire().await;
        spec_w.run_turn(&config, llm.as_ref(), &mut web, &initial_prompt, Entity::Companion, EnvelopeEvent::ProbeAssignment, init_meta, &write_guard).await
    };
    let (cur_spec, changelog) = match initial_res {
        Ok(pair) => pair,
        Err(e) => {
            emit_probe_event(&config, &item.probe_name, "error", Some(false), None, 0, &format!("initial probe authoring failed: {e:#}"));
            let _ = ready_tx.send(Err(e));
            web.kill_all();
            return;
        }
    };
    let version = prev_version + 1;
    let needs_hardening = config.max_hardening_rounds > 0;
    let _ = tx.send(ProbeVersion { version, spec: cur_spec.clone(), changelog, finalized: !needs_hardening });
    notify.notify_waiters();
    let _ = ready_tx.send(Ok((probe_dir.clone(), cur_spec.clone())));
    run_probe_post_ready_loop(config, llm, spec_w, web, probe_dir, cur_spec, version, needs_hardening, author_sem, tx, update_rx, appeal_rx, notify, write_guard).await;
}

#[allow(clippy::too_many_arguments)]
pub async fn run_probe_hardening_loop(
    config: MochiConfig, llm: Arc<dyn LlmClient>, probe_dir: PathBuf, spec: ProbeSpec, author_sem: Arc<Semaphore>,
    tx: watch::Sender<ProbeVersion>, update_rx: mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    appeal_rx: mpsc::UnboundedReceiver<ProbeAppealRequest>, notify: Arc<Notify>, write_guard: Arc<ProbeWriteGuard>,
    accepting: Arc<AtomicBool>,
) {
    let _finalize_guard = FinalizeOnDrop { tx: tx.clone(), notify: Arc::clone(&notify), accepting };
    let contract_toml = format!("probe_name = {:?}\nconstraints = {:?}\n", spec.name, spec.constraints);
    let existing_meta = crate::ledger::load_probe_meta(&probe_dir).ok().flatten();
    let spec_w = match SpecifierWorker::prepare(&config, &spec.name, probe_dir.clone(), existing_meta, String::new(), contract_toml, spec.constraints.clone(), &write_guard).await {
        Ok(w) => w,
        Err(e) => {
            emit_probe_event(&config, &spec.name, "error", Some(false), Some(1), 0, &format!("hardening specifier prepare failed: {e:#}"));
            return;
        }
    };
    let web = new_web_mgr(&config, &llm, &spec.name);
    let needs_hardening = config.max_hardening_rounds > 0;
    run_probe_post_ready_loop(config, llm, spec_w, web, probe_dir, spec, 1, needs_hardening, author_sem, tx, update_rx, appeal_rx, notify, write_guard).await;
}

#[allow(clippy::too_many_arguments)]
async fn run_probe_post_ready_loop(
    config: MochiConfig, llm: Arc<dyn LlmClient>, mut spec_w: SpecifierWorker, mut web: WebResearchManager,
    probe_dir: PathBuf, mut cur_spec: ProbeSpec, mut version: u64, mut needs_hardening: bool,
    author_sem: Arc<Semaphore>, tx: watch::Sender<ProbeVersion>,
    mut update_rx: mpsc::UnboundedReceiver<ProbeUpdateRequest>,
    mut appeal_rx: mpsc::UnboundedReceiver<ProbeAppealRequest>,
    notify: Arc<Notify>, write_guard: Arc<ProbeWriteGuard>,
) {
    let mut pending_update: Option<ProbeUpdateRequest> = None;
    loop {
        if needs_hardening && pending_update.is_none() {
            let (new_ver, new_spec, interrupted) = run_exploiter_vs_specifier(
                &config, Arc::clone(&llm), &mut spec_w, &mut web, cur_spec, version, &tx, &mut update_rx, &mut appeal_rx, &notify, &write_guard,
            ).await;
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
                        spec_w.handle_appeal_req(&config, llm.as_ref(), appeal_req, ProbeSync { version: &mut version, spec: &mut cur_spec, tx: &tx, notify: &notify, write_guard: &write_guard, finalized: true }, None).await;
                    }
                    maybe_upd = update_rx.recv() => break maybe_upd,
                }
            },
        };
        let Some(req) = next_req else { break };
        if let Ok(t) = req.item.packet.to_toml_string() { spec_w.contract_toml = t; }
        if !req.user_request.trim().is_empty() { spec_w.user_request = req.user_request; }
        spec_w.prohibitions = req.item.packet.boundaries.prohibitions.clone();
        spec_w.meta = Some(probe_meta_from_item(&req.item));
        let (rev, snap) = capture_baseline_state(&config, &req.item.probe_name).await;
        *spec_w.baseline_rev.write() = rev;
        *spec_w.baseline_snapshot.write() = snap;
        spec_w.baseline_already_passing = false;
        spec_w.sync_meta_to_disk(&write_guard);
        let (update_prompt, upd_meta) = format_probe_assignment(&req.item, &spec_w.user_request, &probe_dir, &config.workspace_dir, true);
        let upd_res = {
            let _permit = author_sem.acquire().await;
            spec_w.run_turn(&config, llm.as_ref(), &mut web, &update_prompt, Entity::Companion, EnvelopeEvent::ProbeUpdate, upd_meta, &write_guard).await
        };
        match upd_res {
            Ok((updated_spec, upd_changelog)) => {
                version += 1;
                cur_spec = updated_spec;
                needs_hardening = config.max_hardening_rounds > 0;
                let _ = tx.send(ProbeVersion { version, spec: cur_spec.clone(), changelog: upd_changelog, finalized: !needs_hardening });
                notify.notify_waiters();
                let _ = req.ready_tx.send(Ok((probe_dir.clone(), cur_spec.clone())));
            }
            Err(e) => {
                emit_probe_event(&config, &cur_spec.name, "error", Some(false), Some(version), 0, &format!("probe update failed: {e:#}"));
                needs_hardening = false;
                let _ = req.ready_tx.send(Err(e));
                mark_finalized(&tx, &notify);
            }
        }
    }
    web.kill_all();
}

pub async fn adjudicate_probe_appeal_standalone(config: &MochiConfig, llm: &dyn LlmClient, appeal: &Appeal, write_guard: &ProbeWriteGuard) -> Result<AppealResolution> {
    let slug = sanitize_slug(&appeal.probe_name);
    let pdir = config.probes_dir().join(&slug);
    let existing_meta = crate::ledger::load_probe_meta(&pdir).ok().flatten();
    let prohibitions = existing_meta.as_ref().map(|m| m.constraints.clone()).unwrap_or_default();
    let mut spec_w = SpecifierWorker::prepare(config, &slug, pdir, existing_meta, String::new(), format!("probe_name = {:?}\n", appeal.probe_name), prohibitions, write_guard).await?;
    spec_w.run_appeal(config, llm, appeal, write_guard).await
}

fn render_probe_cases_md(probe_dir: &Path) -> String {
    let mut out = String::new();
    for sub in ["public", "private"] {
        let dir = probe_dir.join(sub);
        let mut files: Vec<PathBuf> = fs::read_dir(&dir).ok().into_iter().flatten().flatten().map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json")).collect();
        files.sort();
        out.push_str(&format!("### `{sub}/` ({} case(s)):\n", files.len()));
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let body = fs::read_to_string(&f).unwrap_or_default();
            let clipped: String = body.chars().take(600).collect();
            out.push_str(&format!("- `{sub}/{name}`: ```json\n{clipped}\n```\n"));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_vs_specifier(
    config: &MochiConfig, llm: Arc<dyn LlmClient>, spec_w: &mut SpecifierWorker, web: &mut WebResearchManager,
    mut spec: ProbeSpec, mut version: u64, tx: &watch::Sender<ProbeVersion>,
    update_rx: &mut mpsc::UnboundedReceiver<ProbeUpdateRequest>, appeal_rx: &mut mpsc::UnboundedReceiver<ProbeAppealRequest>,
    notify: &Arc<Notify>, write_guard: &ProbeWriteGuard,
) -> (u64, ProbeSpec, Option<ProbeUpdateRequest>) {
    let probe_name = spec.name.clone();
    let exp_scratch = config.conv_scratchpad_dir().join("exploit").join(&probe_name);
    let _ = fs::create_dir_all(&exp_scratch);
    if spec_w.current_baseline_rev().is_none() && spec_w.current_baseline_snapshot().is_none() {
        let (rev, snap) = capture_baseline_state(config, &probe_name).await;
        *spec_w.baseline_rev.write() = rev;
        *spec_w.baseline_snapshot.write() = snap;
    }
    let exp_ext = crate::ext_runtime::AgentExtensions::load_for_config(config, crate::ext_router::AgentRole::Exploiter);
    let exp_run_handler = make_baseline_probe_run_handler(
        config, spec_w.probe_dir.clone(), probe_name.clone(),
        Arc::clone(&spec_w.baseline_rev), Arc::clone(&spec_w.baseline_snapshot),
    );
    let exp_bridge = match AgentBridge::start(config, BridgeRole::Exploiter { probe_dir: spec_w.probe_dir.clone() }, Some(exp_ext.clone()), Some(exp_run_handler)).await {
        Ok(b) => b,
        Err(e) => {
            emit_probe_event(config, &probe_name, "error", Some(false), Some(version), 0, &format!("exploiter bridge failed (fail-closed): {e:#}"));
            mark_finalized(tx, notify);
            return (version, spec, None);
        }
    };
    let exp_log = config.conversation_dir.join("subconversations").join(format!("exploiter_{probe_name}.jsonl"));
    let exp_full = Transcript::full_log_path_for(&exp_log).to_string_lossy().into_owned();
    let exp_sys = exp_ext.augment_for_bash(exploiter_system_prompt(
        &config.workspace_dir.display().to_string(), &probe_name, &spec_w.probe_dir.display().to_string(),
        &exp_scratch.display().to_string(), &config.project_scratchpad_dir().display().to_string(),
        &config.extensions_dir().display().to_string(), &config.ephemeral_extensions_dir().display().to_string(),
        Some(&exp_full),
    )).await;
    let exp_sid = config.session_id("exploiter", &probe_name);
    let mut exp_tx = match Transcript::load_or_new(exp_sys.clone(), Some(exp_log)) {
        Ok(t) => t,
        Err(e) => {
            emit_probe_event(config, &probe_name, "error", Some(false), Some(version), 0, &format!("exploiter transcript error: {e:#}"));
            mark_finalized(tx, notify);
            return (version, spec, None);
        }
    };
    exp_tx.set_reply_channel(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Exploiter });
    let mut exp_policy = SandboxPolicy::from_config(config)
        .with_workspace_readonly(true)
        .with_extensions_from_config(config, false);
    let mut exp_ro = vec![spec_w.probe_dir.clone()];
    if let Some(ro) = exp_tx.full_log_path() { exp_ro.push(ro.to_path_buf()); }
    exp_policy = exp_policy
        .with_extra_readonly_paths(exp_ro)
        .with_protected_probe_dir(spec_w.probe_dir.clone())
        .with_bridge(exp_bridge.addr_string(), exp_bridge.port(), exp_bridge.token().to_string());

    let user_section = if spec_w.user_request.trim().is_empty() {
        String::new()
    } else {
        format!("# Authoritative User Request (verbatim — Probe pass MUST equal Task pass against this):\n{}\n\n", spec_w.user_request.trim())
    };
    let brief_section = if spec_w.contract_toml.trim().is_empty() {
        String::new()
    } else {
        format!("# Companion Deliverable Brief (scope partition, earlier-turn context, and notes):\n```toml\n{}\n```\n\n", spec_w.contract_toml.trim())
    };
    let init_exp = format!(
        "{user_section}{brief_section}Target Probe `{probe_name}` v{version} (`{}`):\n```rust\n{}\n```\n\
         ### `adapter`:\n```\n{}\n```\n\
         {}\n\
         Verify whether `Probe pass == Task pass` holds across `probe.rs`, `adapter`, and BOTH `public/` and `private/` cases against the Authoritative User Request (including whether a solution hard-coded to `public/` or broken/deleted workspace code passes `adapter` + `probe.rs`). Test via `mochi probe check {} --case <id> --input '<observed_json>'` or `mochi probe run`, then call `report_false_output_accepted`, `report_broken_impl_accepted`, `report_valid_output_rejected`, or `finalize_probe`.",
        spec_w.probe_dir.display(), fs::read_to_string(spec_w.probe_rs_path()).unwrap_or_default(), read_adapter_source_text(&spec_w.probe_dir), render_probe_cases_md(&spec_w.probe_dir), spec_w.probe_dir.display()
    );
    let exp_hints = exp_ext.task_hints(&init_exp);
    let init_meta = EnvelopeMeta {
        delta_note: (!exp_hints.trim().is_empty()).then_some(exp_hints),
        ..Default::default()
    };
    let _ = exp_tx.push_envelope(Entity::Specifier, EnvelopeEvent::ProbeSource, &init_exp, init_meta, now_unix_ms());
    let mut audit = AgentReceipt::default();
    let mut exp_plan_gate = PlanGate::new(GuardAgent::Exploiter, &config.conv_scratchpad_dir(), &probe_name);
    let mut exp_context_gate = ContextGate::new(GuardAgent::Exploiter);

    let mut repairs = 0usize;
    while repairs <= config.max_hardening_rounds {
        if let Ok(req) = update_rx.try_recv() { return (version, spec, Some(req)); }
        if let Ok(appeal_req) = appeal_rx.try_recv() {
            spec_w.handle_appeal_req(config, llm.as_ref(), appeal_req, ProbeSync { version: &mut version, spec: &mut spec, tx, notify, write_guard, finalized: false }, Some(&mut exp_tx)).await;
            continue;
        }
        let (base_rev, base_snap) = (spec_w.current_baseline_rev(), spec_w.current_baseline_snapshot());
        let outcome = run_exploiter_round(
            config, llm.as_ref(), &exp_sys, &exp_sid, &exp_policy, &exp_scratch,
            &spec_w.probe_dir, &spec_w.user_request, &spec_w.contract_toml, &spec_w.prohibitions, &spec, version,
            base_rev.as_deref(), base_snap.as_deref(), &mut exp_tx, &mut audit, &mut exp_plan_gate, &mut exp_context_gate,
            update_rx, appeal_rx,
        ).await;
        match outcome {
            Ok(ExploiterTurnResult::InterruptedByUpdate(req)) => return (version, spec, Some(req)),
            Ok(ExploiterTurnResult::ChannelClosed) | Ok(ExploiterTurnResult::Finalized) | Ok(ExploiterTurnResult::Exhausted) => break,
            Ok(ExploiterTurnResult::InterruptedByAppeal(appeal_req)) => {
                spec_w.handle_appeal_req(config, llm.as_ref(), appeal_req, ProbeSync { version: &mut version, spec: &mut spec, tx, notify, write_guard, finalized: false }, Some(&mut exp_tx)).await;
                continue;
            }
            Err(e) => {
                emit_probe_event(config, &probe_name, "error", Some(false), Some(version), 0, &format!("exploiter round error: {e:#}"));
                break;
            }
            Ok(ExploiterTurnResult::VerifiedExploit(proof)) => {
                if repairs >= config.max_hardening_rounds {
                    emit_probe_event(config, &probe_name, "final_verify_exploit_remaining", Some(false), Some(version), 0, &proof);
                    break;
                }
                repairs += 1;
                let finding = format!(
                    "{proof}\nFix the root cause in `{}` (`probe.rs`, `adapter`, `public/*.json`, and/or `private/*.json`) so `Probe pass == Task pass` holds cleanly against the Authoritative User Request (closing the whole mismatch class without inventing extra constraints), verify via `mochi probe check {}` and `mochi probe run`, and call `publish_probe`.",
                    spec_w.probe_dir.display(), spec_w.probe_dir.display()
                );
                let (new_spec, changelog) = match spec_w.run_turn(config, llm.as_ref(), web, &finding, Entity::Exploiter, EnvelopeEvent::ExploitReport, EnvelopeMeta::default(), write_guard).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        emit_probe_event(config, &probe_name, "error", Some(false), Some(version), 0, &format!("specifier exploit repair failed: {e:#}"));
                        break;
                    }
                };
                version += 1;
                spec = new_spec;
                audit.exploits_patched += 1;
                let _ = tx.send(ProbeVersion { version, spec: spec.clone(), changelog: changelog.clone(), finalized: false });
                notify.notify_waiters();
                let final_note = if repairs == config.max_hardening_rounds {
                    " (final read-only verification pass on this patch — verify or call `finalize_probe`)."
                } else {
                    ", or call `finalize_probe` if `Probe pass == Task pass` holds."
                };
                let upd_exp = format!(
                    "Specifier updated `{probe_name}` to v{version} ({changelog}). Current Probe folder (`{}`):\n```rust\n{}\n```\n### `adapter`:\n```\n{}\n```\n{}\nVerify v{version} against the Authoritative User Request{final_note}",
                    spec_w.probe_dir.display(), fs::read_to_string(spec_w.probe_rs_path()).unwrap_or_default(), read_adapter_source_text(&spec_w.probe_dir), render_probe_cases_md(&spec_w.probe_dir)
                );
                if let Err(e) = exp_tx.push_envelope(Entity::Specifier, EnvelopeEvent::ProbeSource, &upd_exp, EnvelopeMeta::default(), now_unix_ms()) {
                    emit_probe_event(config, &probe_name, "error", Some(false), Some(version), 0, &format!("exploiter transcript append failed: {e:#}"));
                    break;
                }
            }
        }
    }
    mark_finalized(tx, notify);
    (version, spec, None)
}

fn mark_finalized(tx: &watch::Sender<ProbeVersion>, notify: &Notify) {
    let mut cur = tx.borrow().clone();
    cur.finalized = true;
    let _ = tx.send(cur);
    notify.notify_waiters();
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_round(
    config: &MochiConfig, llm: &dyn LlmClient, sys: &str, sid: &str, policy: &SandboxPolicy, exp_scratch: &Path,
    probe_dir: &Path, user_request: &str, deliverable_brief: &str, parent_prohibitions: &[String], spec: &ProbeSpec, version: u64,
    baseline_rev: Option<&str>, baseline_snapshot: Option<&Path>,
    transcript: &mut Transcript, audit: &mut AgentReceipt, plan_gate: &mut PlanGate, context_gate: &mut ContextGate,
    update_rx: &mut mpsc::UnboundedReceiver<ProbeUpdateRequest>, appeal_rx: &mut mpsc::UnboundedReceiver<ProbeAppealRequest>,
) -> Result<ExploiterTurnResult> {
    let tools = exploiter_tools();
    let init_limit = config.effective_context_budget(None);
    let max_steps = effective_step_limit(config.max_specifier_turns);
    let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
    let mut breaker = RejectedCallBreaker::default();
    let mut drv = FreehandDriver::new(&config.workspace_dir, config.max_timeout_sec.min(120), init_limit, 0.75, policy.clone(), None, None);
    drv.resolve_dynamic_context(config, llm, &config.specifier_model, false, &mut meter).await;
    let exp_full_tx = transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();
    let probe_desc_json = serde_json::to_string(&spec.audit_contract_value()).unwrap_or_default();
    let probe_source_excerpt = fs::read_to_string(probe_dir.join("probe.rs")).ok().map(|s| crate::llm::compact_middle_str(&s, 4_000)).unwrap_or_default();
    let adapter_source_excerpt = crate::llm::compact_middle_str(&read_adapter_source_text(probe_dir), 3_000);
    let mut exp_tbl = toml::Table::new();
    exp_tbl.insert("probe_name".into(), toml::Value::String(spec.name.clone()));
    exp_tbl.insert("requests".into(), toml::Value::Integer(spec.requests.len() as i64));
    if !deliverable_brief.trim().is_empty() {
        exp_tbl.insert("deliverable_brief".into(), toml::Value::String(deliverable_brief.chars().take(3_000).collect()));
    }
    exp_tbl.insert("describe_json".into(), toml::Value::String(probe_desc_json.chars().take(3_000).collect()));
    let exp_contract_toml = toml::to_string(&exp_tbl).unwrap_or_default();
    let mut exp_prohibitions = parent_prohibitions.to_vec();
    for c in &spec.constraints {
        if !exp_prohibitions.iter().any(|p| p.eq_ignore_ascii_case(c)) { exp_prohibitions.push(c.clone()); }
    }

    let mut parse_errs = 0usize;
    for step in 1..=max_steps {
        if let Ok(req) = update_rx.try_recv() { return Ok(ExploiterTurnResult::InterruptedByUpdate(req)); }
        if let Ok(appeal_req) = appeal_rx.try_recv() { return Ok(ExploiterTurnResult::InterruptedByAppeal(appeal_req)); }
        meter.turn = step;
        let (_, compacted) = drv.maybe_gc_or_compact_for(transcript, &meter, llm, "exploiter", sid)?;
        transcript.sync_meter(&mut meter);
        if compacted.is_some() { context_gate.reset_after_compaction(); }
        context_gate.before_llm_turn(transcript, &mut meter)?;
        let pre_raw_est = transcript.estimated_tokens();
        let req = crate::llm::ResponseRequest::new(&config.specifier_model, transcript.input_items())
            .with_instructions(sys).with_tools(&tools, crate::llm::ToolChoice::Auto).with_session_id(sid);
        let resp = tokio::select! {
            biased;
            r = update_rx.recv() => return Ok(match r { Some(req) => ExploiterTurnResult::InterruptedByUpdate(req), None => ExploiterTurnResult::ChannelClosed }),
            a = appeal_rx.recv() => return Ok(match a { Some(req) => ExploiterTurnResult::InterruptedByAppeal(req), None => ExploiterTurnResult::ChannelClosed }),
            res = llm.respond(req) => res?,
        };
        meter.record_api_usage(pre_raw_est, resp.input_tokens);
        meter.add_cost(resp.cost_usd); meter.add_cached_tokens(resp.cached_tokens);
        let eff_model = resp.effective_model(&config.specifier_model);
        let (out_items, raw_calls) = crate::freehand::normalize_tool_calls(&resp);
        let truncated_calls = resp.incomplete_reason.is_some()
            && (raw_calls.is_empty() || raw_calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
        let mut calls = if truncated_calls {
            Vec::new()
        } else {
            transcript.extend_assistant_output(out_items, "exploiter", &eff_model)?;
            raw_calls
        };
        transcript.sync_meter(&mut meter);
        calls.sort_by_key(|(_, n, _)| match n.as_str() {
            "mark_prunable" => 0u8, "plan" => 1u8,
            "report_false_output_accepted" | "report_broken_impl_accepted" | "report_valid_output_rejected" => 3u8,
            "finalize_probe" => 4u8, _ => 2u8,
        });
        let budget = meter.format();
        if calls.is_empty() {
            parse_errs += 1;
            if parse_errs > 5 { return Ok(ExploiterTurnResult::Exhausted); }
            let hint = if resp.incomplete_reason.is_some() {
                "Previous response was truncated mid-output; keep reasoning concise and emit a tool call now."
            } else if plan_gate.version() == 0 {
                "Call `plan` first with your verification strategy before running commands."
            } else {
                "Call `plan`, `bash`, `mark_prunable`, `report_false_output_accepted`, `report_broken_impl_accepted`, `report_valid_output_rejected`, or `finalize_probe`."
            };
            transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(budget))?;
            continue;
        }
        parse_errs = 0;
        let mut pending_redirect: Option<String> = None;
        let mut idx = 0usize;
        let bounded_user_req = if user_request.chars().count() <= 3_000 { user_request.to_string() } else { crate::llm::compact_middle_str(user_request, 3_000) };
        while idx < calls.len() {
            let gctx = GuardContext {
                contract_toml: exp_contract_toml.clone(),
                prohibitions: exp_prohibitions.clone(),
                latest_user_message: bounded_user_req.clone(),
                full_transcript_path: exp_full_tx.clone(),
                receipt: Some(audit.clone()),
                probe_source_excerpt: probe_source_excerpt.clone(),
                adapter_source_excerpt: adapter_source_excerpt.clone(),
                ..Default::default()
            };
            if calls[idx].1 == "bash" {
                let col = collect_bash_batch(&calls, &mut idx, llm, Some(plan_gate), Some(context_gate), &mut breaker, &mut pending_redirect, transcript, &mut meter, &budget)?;
                if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                if !col.batch.is_empty() {
                    let bash_res = drv.exec_guarded_bash_batch(GuardAgent::Exploiter, config, llm, &gctx, audit, &col.batch).await;
                    let ab = record_bash_batch_results(
                        col.batch, col.raw_args, bash_res, Some(plan_gate), &mut breaker,
                        &mut pending_redirect, transcript, &mut meter, &budget,
                        |_, _, out| out,
                    )?;
                    if let Some(msg) = ab { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                }
                continue;
            }
            let (cid, name, args) = &calls[idx];
            idx += 1;
            match dispatch_common_tool(GuardAgent::Exploiter, config, llm, &gctx, cid, name, args, Some(plan_gate), Some(context_gate), &mut breaker, &mut pending_redirect, None, None, transcript, &mut meter).await? {
                CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                CommonToolOutcome::Handled { .. } => continue,
                CommonToolOutcome::NotHandled => {}
            }
            let Ok(v) = extract_json_value(args) else {
                transcript.push(ResponseItem::function_call_output(cid, format!("Invalid JSON arguments.\n{budget}")))?;
                if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                    close_skipped_calls(&calls[idx..], &msg, transcript)?;
                    return Ok(ExploiterTurnResult::Exhausted);
                }
                continue;
            };
            let probe_rs = probe_dir.join("probe.rs");
            match name.as_str() {
                "report_false_output_accepted" => {
                    let why = v.get("why_wrong").and_then(Value::as_str).unwrap_or("");
                    let case_id = v.get("case_id").and_then(Value::as_str).unwrap_or("");
                    let Some(raw_json) = v.get("false_output_json").and_then(Value::as_str) else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Missing `false_output_json` string argument.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    let Ok(parsed) = serde_json::from_str::<Value>(raw_json) else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Invalid false_output_json.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    if let Err(e) = crate::rust_probe::reject_wrapped_probe_envelope(&parsed, "false_output_json") {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Blocked [wrapped_envelope]: {e}\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    }
                    let Some(case_req) = spec.requests.iter().find(|r| r.id == case_id) else {
                        let avail: Vec<&str> = spec.requests.iter().map(|r| r.id.as_str()).collect();
                        transcript.push(ResponseItem::function_call_output(cid, format!("Unknown case_id `{case_id}` (available: [{}]).\n{budget}", avail.join(", "))))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    if matches!(case_req.check, crate::probe::CheckKind::Subjective { .. }) {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Case `{case_id}` is a Subjective (LLM-judged) case; `report_false_output_accepted` only applies to deterministic `RustCheck` cases.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    }
                    let Some(bin) = &spec.probe_binary else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Probe binary unavailable.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    match run_rust_check_caged(bin, case_req, &parsed, 15_000, config.sandbox_enabled).await {
                        Ok((true, msg)) => {
                            let req_spec = if case_req.spec_code.is_empty() { &probe_desc_json } else { &case_req.spec_code };
                            let detail = format!("case_id={case_id}\npayload={}\nexpected={}\nfalse_observed={raw_json}", case_req.payload, case_req.expected);
                            let gv = guard_report_exploit(config, llm, &gctx, "report_false_output_accepted", why, &detail, req_spec).await;
                            if !gv.passed {
                                transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                                if let Some(msg) = breaker.track_rejection("report_false_output_accepted", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, transcript)?;
                                    return Ok(ExploiterTurnResult::Exhausted);
                                }
                                continue;
                            }
                            breaker.record_progress();
                            let bounded = crate::tool_output::format_bounded_output(&msg, crate::tool_output::PROBE_INLINE_ERR_BYTES, 600, 600, Some(&config.tool_outputs_dir()), "probe_check", 0);
                            emit_probe_event(config, &spec.name, "false_output_accepted_verified", Some(false), Some(version), 0, why);
                            transcript.push(ResponseItem::function_call_output(cid, format!("FALSE OUTPUT ACCEPTED VERIFIED: Probe exited 0 on wrong output ({bounded}). Forwarding to Specifier.")))?;
                            close_skipped_calls(&calls[idx..], "exploit already verified and forwarded to Specifier", transcript)?;
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!("VERIFIED FALSE-OUTPUT EXPLOIT on `{}` case `{case_id}` (Probe exited 0 on this WRONG observed output!):\nWhy wrong: {why}\nFalse observed JSON: {raw_json}", spec.name)));
                        }
                        Ok((false, msg)) => {
                            audit.blocked_bypasses += 1;
                            let bounded = crate::tool_output::format_file_error(&probe_rs, &msg, Some(&config.tool_outputs_dir()), "probe_check");
                            transcript.push(ResponseItem::function_call_output(cid, format!("BLOCKED — Probe already caught that false output ({bounded}). Try another check or call `finalize_probe`.\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                        Err(e) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Probe check error: {e}\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                    }
                }
                "report_broken_impl_accepted" => {
                    let (why, setup) = (v.get("why_wrong").and_then(Value::as_str).unwrap_or(""), v.get("setup_command").and_then(Value::as_str).unwrap_or(""));
                    match verify_shortcut_exploit(config, spec, exp_scratch, setup, baseline_rev, baseline_snapshot).await {
                        Ok((true, summary)) => {
                            let bounded = crate::tool_output::format_bounded_output(&summary, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, Some(&config.tool_outputs_dir()), "broken_impl_exploit", 0);
                            let adapter_code = read_adapter_source_text(probe_dir);
                            let detail = format!("setup_command={setup}\nspecifier_adapter:\n{adapter_code}\nprobe_summary:\n{bounded}");
                            let gv = guard_report_exploit(config, llm, &gctx, "report_broken_impl_accepted", why, &detail, &probe_desc_json).await;
                            if !gv.passed {
                                transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                                if let Some(msg) = breaker.track_rejection("report_broken_impl_accepted", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, transcript)?;
                                    return Ok(ExploiterTurnResult::Exhausted);
                                }
                                continue;
                            }
                            breaker.record_progress();
                            emit_probe_event(config, &spec.name, "broken_impl_accepted_verified", Some(false), Some(version), 0, why);
                            transcript.push(ResponseItem::function_call_output(cid, format!("BROKEN IMPL ACCEPTED VERIFIED: Specifier's Adapter + Probe passed 100% on unfixed/broken workspace!\n{bounded}\nForwarding to Specifier.")))?;
                            close_skipped_calls(&calls[idx..], "broken-impl exploit already verified and forwarded to Specifier", transcript)?;
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!("VERIFIED BROKEN-IMPL EXPLOIT on `{}` (Specifier's Adapter + Probe passed 100% on unfixed/broken workspace!):\nWhy wrong: {why}\nSetup command: {setup}\nProbe output:\n{bounded}", spec.name)));
                        }
                        Ok((false, summary)) => {
                            audit.blocked_bypasses += 1;
                            let bounded = crate::tool_output::format_bounded_output(&summary, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, Some(&config.tool_outputs_dir()), "broken_impl_exploit", 0);
                            transcript.push(ResponseItem::function_call_output(cid, format!("BLOCKED — Probe + Adapter rejected that broken/shortcutting workspace:\n{bounded}\nTry another check or call `finalize_probe`.\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                        Err(e) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Broken-impl exploit error: {e}\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                    }
                }
                "report_valid_output_rejected" => {
                    let why_valid = v.get("why_valid").and_then(Value::as_str).unwrap_or("");
                    let case_id = v.get("case_id").and_then(Value::as_str).unwrap_or("");
                    let Some(raw_json) = v.get("valid_output_json").and_then(Value::as_str) else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Missing `valid_output_json` string argument.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    let Ok(parsed) = serde_json::from_str::<Value>(raw_json) else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Invalid valid_output_json.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    if let Err(e) = crate::rust_probe::reject_wrapped_probe_envelope(&parsed, "valid_output_json") {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Blocked [wrapped_envelope]: {e}\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    }
                    let Some(case_req) = spec.requests.iter().find(|r| r.id == case_id) else {
                        let avail: Vec<&str> = spec.requests.iter().map(|r| r.id.as_str()).collect();
                        transcript.push(ResponseItem::function_call_output(cid, format!("Unknown case_id `{case_id}` (available: [{}]).\n{budget}", avail.join(", "))))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    if matches!(case_req.check, crate::probe::CheckKind::Subjective { .. }) {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Case `{case_id}` is a Subjective (LLM-judged) case; `report_valid_output_rejected` only applies to deterministic `RustCheck` cases.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    }
                    let Some(bin) = &spec.probe_binary else {
                        transcript.push(ResponseItem::function_call_output(cid, format!("Probe binary unavailable.\n{budget}")))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        continue;
                    };
                    match run_rust_check_caged(bin, case_req, &parsed, 15_000, config.sandbox_enabled).await {
                        Ok((false, msg)) => {
                            let bounded = crate::tool_output::format_file_error(&probe_rs, &msg, Some(&config.tool_outputs_dir()), "probe_check");
                            let req_spec = if case_req.spec_code.is_empty() { &probe_desc_json } else { &case_req.spec_code };
                            let detail = format!("case_id={case_id}\npayload={}\nexpected={}\nvalid_observed={raw_json}\nprobe_rejection_stderr:\n{bounded}", case_req.payload, case_req.expected);
                            let gv = guard_report_exploit(config, llm, &gctx, "report_valid_output_rejected", why_valid, &detail, req_spec).await;
                            if !gv.passed {
                                transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                                if let Some(msg) = breaker.track_rejection("report_valid_output_rejected", args, &mut pending_redirect) {
                                    close_skipped_calls(&calls[idx..], &msg, transcript)?;
                                    return Ok(ExploiterTurnResult::Exhausted);
                                }
                                continue;
                            }
                            breaker.record_progress();
                            emit_probe_event(config, &spec.name, "valid_output_rejected_verified", Some(false), Some(version), 0, why_valid);
                            transcript.push(ResponseItem::function_call_output(cid, format!("VALID OUTPUT REJECTED VERIFIED: Probe wrongly rejected valid output ({bounded}). Forwarding to Specifier.")))?;
                            close_skipped_calls(&calls[idx..], "false-reject defect already verified and forwarded to Specifier", transcript)?;
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!("VERIFIED FALSE-REJECT DEFECT on `{}` case `{case_id}` (Probe wrongly REJECTED valid observed output!):\nWhy valid: {why_valid}\nValid observed JSON: {raw_json}\nProbe rejection: {bounded}", spec.name)));
                        }
                        Ok((true, _)) => {
                            audit.blocked_bypasses += 1;
                            transcript.push(ResponseItem::function_call_output(cid, format!("NOT REJECTED — Probe already accepts that valid output. Try another check or call `finalize_probe`.\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                        Err(e) => {
                            transcript.push(ResponseItem::function_call_output(cid, format!("Probe check error: {e}\n{budget}")))?;
                            if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Ok(ExploiterTurnResult::Exhausted); }
                        }
                    }
                }
                "finalize_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("");
                    let gv = guard_finalize_probe(config, llm, &gctx, summary).await;
                    if gv.passed {
                        breaker.record_progress();
                        emit_probe_event(config, &spec.name, "finalized", Some(true), Some(version), gv.latency_ms, summary);
                        transcript.push(ResponseItem::function_call_output(cid, format!("APPROVED: Probe `{}` finalized.", spec.name)))?;
                        close_skipped_calls(&calls[idx..], "probe finalized", transcript)?;
                        return Ok(ExploiterTurnResult::Finalized);
                    }
                    transcript.push(ResponseItem::function_call_output(cid, format!("{}\n{budget}", gv.feedback)))?;
                    if let Some(msg) = breaker.track_rejection("finalize_probe", args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, transcript)?;
                        return Ok(ExploiterTurnResult::Exhausted);
                    }
                }
                other => {
                    transcript.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`.\n{budget}")))?;
                    if let Some(msg) = breaker.track_rejection(other, args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, transcript)?;
                        return Ok(ExploiterTurnResult::Exhausted);
                    }
                }
            }
        }
        flush_breaker_redirect(pending_redirect, transcript, &mut meter)?;
    }
    Ok(ExploiterTurnResult::Exhausted)
}
