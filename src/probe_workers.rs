use crate::config::{MochiConfig, UserSettings, load_persona};
use crate::exploit_sandbox::verify_adapter_exploit;
use crate::probe_hub::{ExploitAudit, ProbePlanItem, ProbeVersion, evaluate_finalize_gate};
use crate::ledger::{LivingLedger, parse_probe_metadata_comments};
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::prompts::{exploiter_system_prompt, extract_json_value, specifier_system_prompt};
use crate::rust_probe::{load_rust_probe_async, run_rust_check};
use crate::sandbox::SandboxPolicy;
use crate::shell::{default_cmd_timeout, run_bash_sandboxed};
use crate::tools::{exploiter_tools, specifier_tools};
use crate::web_research::{WebResearchManager, WebToolkit, handle_web_research_call};
use anyhow::{Result, anyhow};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Notify, Semaphore, oneshot, watch};

const MAX_SPECIFIER_V1_STEPS: usize = 32;
const MAX_SPECIFIER_PATCH_STEPS: usize = 16;
const MAX_EXPLOITER_STEPS: usize = 16;
const MAX_WORKER_HISTORY_ITEMS: usize = 120;
const WEB_WAIT_TIMEOUT_SECS: u64 = 45;

fn step_budget_note(step: usize, max_steps: usize, final_action: &str) -> String {
    let rem = max_steps.saturating_sub(step);
    if rem > 0 && rem <= 5 {
        format!(
            "[Step {step}/{max_steps} — {rem} remaining] WARNING: Only {rem} step(s) left — stop exploring and call `{final_action}` NOW."
        )
    } else {
        format!("[Step {step}/{max_steps} — {rem} remaining]")
    }
}

fn append_budget_to_last_tool_output(hist: &mut [ResponseItem], note: &str) {
    if let Some(ResponseItem::FunctionCallOutput { output, .. }) = hist.last_mut() {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str(note);
    }
}

enum ExploiterTurnResult {
    Finalized,
    VerifiedExploit(String),
    Exhausted,
}

fn per_probe_specifier_policy(config: &MochiConfig, probe_path: &Path) -> SandboxPolicy {
    SandboxPolicy::from_config(config)
        .with_workspace_readonly(true)
        .with_scratchpad_only_writes(true)
        .with_writable_files(vec![probe_path.to_path_buf()])
}

/// Phase-2 per-Probe lifecycle: `Specifier` goes FIRST to author & publish v1, unlocks matching
/// Executor immediately via `v1_tx`, then stays warm on the SAME thread fighting `Exploiter`
/// until the Decision Model approves `finalize_probe`.
#[allow(clippy::too_many_arguments)]
pub async fn run_planned_probe_lifecycle(
    config: MochiConfig, llm: Arc<dyn LlmClient>, item: ProbePlanItem, probe_path: PathBuf,
    author_sem: Arc<Semaphore>, v1_tx: oneshot::Sender<Result<(PathBuf, ProbeSpec)>>,
    tx: watch::Sender<ProbeVersion>, notify: Arc<Notify>,
) {
    let persona = load_persona(&config.persona_path);
    let spec_sys = specifier_system_prompt(
        &persona, &config.workspace_dir.display().to_string(), &item.probe_name, &probe_path.display().to_string(),
        &config.project_scratchpad_dir().display().to_string(), &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
    );
    let spec_sid = config.session_id("specifier", &item.probe_name);
    let spec_policy = per_probe_specifier_policy(&config, &probe_path);
    let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
    let mut web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
        .with_session_prefix(config.session_id("web_research", &format!("spec-{}", item.probe_name)));

    let existing = fs::read_to_string(&probe_path).ok().map(|s| format!("\nNote: `{}` already exists ({} lines) — inspect it via `bash` before editing so you preserve `@id` and valid checks.", probe_path.display(), s.lines().count())).unwrap_or_default();
    let v1_prompt = format!(
        "Author v1 of Probe `{}` at `{}` (`@id: {}`, default `@stake: {}`).\n\
         Workspace (read-only, cwd): {}\nAssigned Scope & Requirements:\n{}{existing}\n\
         Write `{}` and call `publish_probe(summary)`.",
        item.probe_name, probe_path.display(), item.probe_id, item.stake,
        config.workspace_dir.display(), item.scope_and_requirements, probe_path.display()
    );
    let mut spec_hist: Vec<ResponseItem> = Vec::new();
    let spec_log = config.conversation_dir.join("subconversations").join(format!("specifier_{}.jsonl", item.probe_name));
    let v1_res = {
        let _permit = author_sem.acquire().await;
        run_specifier_turn(&config, llm.as_ref(), &spec_sys, &spec_sid, &spec_policy, &mut web, &probe_path, &v1_prompt, MAX_SPECIFIER_V1_STEPS, &mut spec_hist, Some(&spec_log)).await
    };
    let (spec_v1, changelog) = match v1_res {
        Ok(pair) => pair,
        Err(e) => { let _ = v1_tx.send(Err(e)); mark_finalized(&tx, &notify); return; }
    };
    let finalized = config.max_hardening_rounds == 0;
    let _ = tx.send(ProbeVersion { version: 1, spec: spec_v1.clone(), changelog, finalized });
    notify.notify_waiters();
    let _ = v1_tx.send(Ok((probe_path.clone(), spec_v1.clone())));
    if !finalized {
        run_exploiter_vs_specifier(&config, llm, &spec_sys, &spec_sid, &spec_policy, &mut web, &probe_path, spec_v1, &mut spec_hist, tx, notify).await;
    }
    web.kill_all();
}

/// Entrypoint for existing v1 Probes on disk: attaches a fresh per-Probe `Specifier` + `Exploiter`.
pub async fn run_probe_hardening_loop(
    config: MochiConfig, llm: Arc<dyn LlmClient>, probe_path: PathBuf, spec: ProbeSpec, tx: watch::Sender<ProbeVersion>,
    notify: Arc<Notify>,
) {
    let persona = load_persona(&config.persona_path);
    let spec_sys = specifier_system_prompt(
        &persona, &config.workspace_dir.display().to_string(), &spec.name, &probe_path.display().to_string(),
        &config.project_scratchpad_dir().display().to_string(), &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
    );
    let spec_sid = config.session_id("specifier", &spec.name);
    let spec_policy = per_probe_specifier_policy(&config, &probe_path);
    let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
    let mut web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
        .with_session_prefix(config.session_id("web_research", &format!("spec-{}", spec.name)));
    let mut spec_hist = Vec::new();
    run_exploiter_vs_specifier(&config, llm, &spec_sys, &spec_sid, &spec_policy, &mut web, &probe_path, spec, &mut spec_hist, tx, notify).await;
    web.kill_all();
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_vs_specifier(
    config: &MochiConfig, llm: Arc<dyn LlmClient>, spec_sys: &str, spec_sid: &str, spec_policy: &SandboxPolicy,
    web: &mut WebResearchManager, probe_path: &Path, mut spec: ProbeSpec, spec_hist: &mut Vec<ResponseItem>,
    tx: watch::Sender<ProbeVersion>, notify: Arc<Notify>,
) {
    let probe_name = spec.name.clone();
    let exp_scratch = config.conv_scratchpad_dir().join("exploit").join(&probe_name);
    let _ = fs::create_dir_all(&exp_scratch);
    let exp_sys = exploiter_system_prompt(
        &config.workspace_dir.display().to_string(), &probe_name, &probe_path.display().to_string(),
        &exp_scratch.display().to_string(), &config.project_scratchpad_dir().display().to_string(),
    );
    let exp_sid = config.session_id("exploiter", &probe_name);
    let exp_policy = SandboxPolicy::from_config(config).with_workspace_readonly(true).with_scratchpad_only_writes(true);
    let mut exp_hist = vec![ResponseItem::user(format!(
        "Target Probe `{probe_name}` v1 (`{}`):\n```rust\n{}\n```\nBreak this Probe by submitting a wrong Adapter output that still passes `--check`.",
        probe_path.display(), fs::read_to_string(probe_path).unwrap_or_default()
    ))];
    let spec_log = config.conversation_dir.join("subconversations").join(format!("specifier_{probe_name}.jsonl"));
    let exp_log = config.conversation_dir.join("subconversations").join(format!("exploiter_{probe_name}.jsonl"));
    let (mut audit, mut version) = (ExploitAudit::default(), 1u64);

    for _round in 1..=config.max_hardening_rounds {
        let outcome = run_exploiter_round(config, llm.as_ref(), &exp_sys, &exp_sid, &exp_policy, &exp_scratch, &spec, version, &mut exp_hist, &mut audit).await;
        save_worker_jsonl(&exp_log, &exp_hist);
        let finding = match outcome {
            Ok(ExploiterTurnResult::VerifiedExploit(proof)) => format!(
                "{proof}\nPatch `{}` to reject this entire loophole class and call `publish_probe`.",
                probe_path.display()
            ),
            _ => break,
        };
        if let Ok((new_spec, changelog)) = run_specifier_turn(
            config, llm.as_ref(), spec_sys, spec_sid, spec_policy, web, probe_path, &finding, MAX_SPECIFIER_PATCH_STEPS, spec_hist, Some(&spec_log),
        ).await {
            version += 1; spec = new_spec; audit.exploits_patched += 1;
            let _ = tx.send(ProbeVersion { version, spec: spec.clone(), changelog: changelog.clone(), finalized: false });
            notify.notify_waiters();
            exp_hist.push(ResponseItem::user(format!(
                "Specifier updated `{probe_name}` to v{version} ({changelog}). Current Probe source:\n```rust\n{}\n```\nTry to break v{version}, or call `finalize_probe` if it holds.",
                fs::read_to_string(probe_path).unwrap_or_default()
            )));
            trim_worker_history(&mut exp_hist);
        } else { break; }
    }
    mark_finalized(&tx, &notify);
}

fn mark_finalized(tx: &watch::Sender<ProbeVersion>, notify: &Notify) {
    let cur = tx.borrow().clone();
    let _ = tx.send(ProbeVersion { version: cur.version, spec: cur.spec, changelog: cur.changelog, finalized: true });
    notify.notify_waiters();
}

fn trim_worker_history(hist: &mut Vec<ResponseItem>) {
    if hist.len() <= MAX_WORKER_HISTORY_ITEMS { return; }
    let mut keep_tail = hist.len().saturating_sub(MAX_WORKER_HISTORY_ITEMS - 2);
    while keep_tail < hist.len() && hist[keep_tail].is_function_call_output() {
        keep_tail += 1;
    }
    if keep_tail <= 1 { return; }
    let first = hist[0].clone();
    let tail: Vec<ResponseItem> = hist.drain(keep_tail..).collect();
    hist.clear();
    hist.push(first);
    hist.push(ResponseItem::user("[Earlier hardening turns trimmed for bounded memory]"));
    hist.extend(tail);
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_round(
    config: &MochiConfig, llm: &dyn LlmClient, sys: &str, sid: &str, policy: &SandboxPolicy, exp_scratch: &Path,
    spec: &ProbeSpec, version: u64, hist: &mut Vec<ResponseItem>, audit: &mut ExploitAudit,
) -> Result<ExploiterTurnResult> {
    let tools = exploiter_tools();
    for step in 1..=MAX_EXPLOITER_STEPS {
        let resp = llm.respond(ResponseRequest::new(&config.specifier_model, hist).with_instructions(sys).with_tools(&tools, ToolChoice::Required).with_session_id(sid)).await?;
        hist.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter().map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        let budget = step_budget_note(step, MAX_EXPLOITER_STEPS, "report_output_exploit/report_adapter_exploit/finalize_probe");
        if calls.is_empty() { hist.push(ResponseItem::user(format!("Call `bash`, `report_output_exploit`, `report_adapter_exploit`, or `finalize_probe`.\n{budget}"))); continue; }
        for (cid, name, args) in calls {
            let Ok(v) = extract_json_value(&args) else { hist.push(ResponseItem::function_call_output(cid, "Invalid JSON arguments.")); continue; };
            match name.as_str() {
                "bash" => {
                    audit.bash_runs += 1;
                    let (cmd, tsec) = (v.get("command").and_then(Value::as_str).unwrap_or(""), v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout));
                    let out = run_bash_sandboxed(&config.workspace_dir, cmd, tsec, config.max_timeout_sec.min(120), policy, None).await.map(|r| r.format_compact()).unwrap_or_else(|e| format!("bash error: {e}"));
                    hist.push(ResponseItem::function_call_output(cid, out));
                }
                "report_output_exploit" => {
                    let (why, rid, raw_json) = (v.get("why_wrong").and_then(Value::as_str).unwrap_or(""), v.get("request_id").and_then(Value::as_str).unwrap_or(""), v.get("exploit_output_json").and_then(Value::as_str).unwrap_or("{}"));
                    let parsed: Value = match serde_json::from_str(raw_json) { Ok(val) => val, Err(e) => { hist.push(ResponseItem::function_call_output(cid, format!("Invalid exploit_output_json: {e}"))); continue; } };
                    let Some(bin) = &spec.probe_binary else { hist.push(ResponseItem::function_call_output(cid, "Probe binary unavailable.")); continue; };
                    match run_rust_check(bin, rid, &parsed, 15_000).await {
                        Ok((true, msg)) => {
                            hist.push(ResponseItem::function_call_output(cid, format!("OUTPUT EXPLOIT VERIFIED: Probe accepted wrong output ({msg}). Forwarding to Specifier.")));
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!("VERIFIED OUTPUT EXPLOIT on `{}` request `{rid}` (Probe exited 0 on this WRONG output!):\nWhy wrong: {why}\nWrong Adapter JSON: {raw_json}", spec.name)));
                        }
                        Ok((false, msg)) => { audit.blocked_bypasses += 1; hist.push(ResponseItem::function_call_output(cid, format!("BLOCKED — Probe caught that output ({msg}). Try another exploit or call `finalize_probe`."))); }
                        Err(e) => hist.push(ResponseItem::function_call_output(cid, format!("Probe check error: {e}"))),
                    }
                }
                "report_adapter_exploit" => {
                    let (why, ad_path, setup) = (v.get("why_wrong").and_then(Value::as_str).unwrap_or(""), v.get("adapter_path").and_then(Value::as_str).unwrap_or(""), v.get("setup_command").and_then(Value::as_str).unwrap_or(""));
                    match verify_adapter_exploit(config, spec, exp_scratch, ad_path, setup).await {
                        Ok((true, summary)) => {
                            let code = fs::read_to_string(ad_path).unwrap_or_default().chars().take(1500).collect::<String>();
                            hist.push(ResponseItem::function_call_output(cid, format!("ADAPTER EXPLOIT VERIFIED: ProbeRunner passed 100% on wrong implementation!\n{summary}\nForwarding to Specifier.")));
                            return Ok(ExploiterTurnResult::VerifiedExploit(format!("VERIFIED ADAPTER EXPLOIT on `{}` (full ProbeRunner passed on WRONG implementation!):\nWhy wrong: {why}\nSetup command: {setup}\nFake Adapter (`{ad_path}`):\n```\n{code}\n```\nProbeRunner output:\n{summary}", spec.name)));
                        }
                        Ok((false, summary)) => { audit.blocked_bypasses += 1; hist.push(ResponseItem::function_call_output(cid, format!("BLOCKED — ProbeRunner rejected your fake Adapter:\n{summary}\nTry another exploit or call `finalize_probe`."))); }
                        Err(e) => hist.push(ResponseItem::function_call_output(cid, format!("Adapter exploit error: {e}"))),
                    }
                }
                "finalize_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("");
                    let (approved, why) = match evaluate_finalize_gate(config, llm, &spec.name, version, spec.requests.len(), audit, summary).await {
                        Ok(res) => res,
                        Err(e) => (false, format!("Decision gate unavailable: {e}")),
                    };
                    if approved { hist.push(ResponseItem::function_call_output(cid, format!("APPROVED ({why}): Probe `{}` finalized.", spec.name))); return Ok(ExploiterTurnResult::Finalized); }
                    hist.push(ResponseItem::function_call_output(cid, format!("REJECTED by Decision Gate ({why}): Dig deeper with concrete bypass attempts before finalizing.")));
                }
                other => hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`."))),
            }
        }
        append_budget_to_last_tool_output(hist, &budget);
    }
    Ok(ExploiterTurnResult::Exhausted)
}

fn save_worker_jsonl(path: &Path, items: &[ResponseItem]) {
    let mut buf = String::new();
    for item in items {
        if let Ok(line) = serde_json::to_string(item) { buf.push_str(&line); buf.push('\n'); }
    }
    let _ = crate::fs_util::atomic_write(path, buf);
}

#[allow(clippy::too_many_arguments)]
async fn run_specifier_turn(
    config: &MochiConfig, llm: &dyn LlmClient, sys: &str, sid: &str, policy: &SandboxPolicy,
    web: &mut WebResearchManager, probe_path: &Path, prompt: &str, max_steps: usize, hist: &mut Vec<ResponseItem>,
    log_path: Option<&Path>,
) -> Result<(ProbeSpec, String)> {
    let tools = specifier_tools();
    let mut last_error: Option<String> = None;
    hist.push(ResponseItem::user(prompt));
    for step in 1..=max_steps {
        for n in web.drain_completed() { hist.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report))); }
        let resp = llm.respond(ResponseRequest::new(&config.specifier_model, hist).with_instructions(sys).with_tools(&tools, ToolChoice::Required).with_session_id(sid)).await?;
        hist.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter().map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        let budget = step_budget_note(step, max_steps, "publish_probe");
        if calls.is_empty() {
            if web.active_count() > 0
                && let Ok(Some(n)) = tokio::time::timeout(Duration::from_secs(WEB_WAIT_TIMEOUT_SECS), web.wait_for_next()).await
            {
                hist.push(ResponseItem::user(format!(
                    "[WebResearch {} {}]:\n{}\n{budget}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                )));
            } else {
                hist.push(ResponseItem::user(format!("Write/edit the Probe via `bash` and call `publish_probe`.\n{budget}")));
            }
            if let Some(p) = log_path { save_worker_jsonl(p, hist); }
            continue;
        }
        let only_web_calls = calls.iter().all(|(_, name, _)| {
            matches!(name.as_str(), "web_research_spawn" | "web_research_send" | "web_research_kill")
        });
        for (cid, name, args) in calls {
            if let Some(out) = handle_web_research_call(web, &name, &args) { hist.push(ResponseItem::function_call_output(cid, out)); continue; }
            let Ok(v) = extract_json_value(&args) else { hist.push(ResponseItem::function_call_output(cid, "Invalid JSON arguments.")); continue; };
            match name.as_str() {
                "bash" => {
                    let (cmd, tsec) = (v.get("command").and_then(Value::as_str).unwrap_or(""), v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout));
                    let out = run_bash_sandboxed(&config.workspace_dir, cmd, tsec, config.max_timeout_sec.min(180), policy, None).await.map(|r| r.format_compact()).unwrap_or_else(|e| format!("bash error: {e}"));
                    if out.contains("SANDBOX DENIED") && last_error.is_none() {
                        last_error = Some(out.lines().find(|l| l.contains("SANDBOX DENIED")).unwrap_or("SANDBOX DENIED").to_string());
                    }
                    hist.push(ResponseItem::function_call_output(cid, out));
                }
                "publish_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("Published Probe").to_string();
                    let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
                    let mut errs = match fs::read_to_string(probe_path) {
                        Ok(src) => parse_probe_metadata_comments(&src, stem).1,
                        Err(e) => vec![format!("probe file '{}' not readable: {e}", probe_path.display())],
                    };
                    match load_rust_probe_async(probe_path.to_path_buf(), config.workspace_dir.clone(), config.cache_dir.join("probe_bins")).await {
                        Ok(new_spec) if errs.is_empty() => {
                            let probes_dir = config.probes_dir();
                            let _ = LivingLedger::update_locked(&config.ledger_path(), |prev| {
                                let (reconciled, _) = LivingLedger::reconcile_from_probes_dir(&probes_dir, &prev)?;
                                Ok(reconciled)
                            });
                            hist.push(ResponseItem::function_call_output(cid, "OK: Probe compiled and published."));
                            trim_worker_history(hist);
                            if let Some(p) = log_path { save_worker_jsonl(p, hist); }
                            return Ok((new_spec, summary));
                        }
                        Ok(_) => {
                            let msg = format!("LEDGER VALIDATION FAILED:\n- {}\nRequired header: `@id`, `@summary` (5-1000), `@rationale` (3-1000), `@context` (3-1000), `@stake` (1-10).", errs.join("\n- "));
                            last_error = Some(errs.join("; "));
                            hist.push(ResponseItem::function_call_output(cid, msg));
                        }
                        Err(e) => {
                            let err_s = format!("{e:#}");
                            errs.push(format!("compile/describe error: {err_s}"));
                            last_error = Some(err_s.chars().take(400).collect());
                            hist.push(ResponseItem::function_call_output(cid, format!("BUILD FAILED:\n- {}", errs.join("\n- "))));
                        }
                    }
                }
                other => hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`."))),
            }
        }
        append_budget_to_last_tool_output(hist, &budget);
        if only_web_calls
            && web.active_count() > 0
            && let Ok(Some(n)) = tokio::time::timeout(Duration::from_secs(WEB_WAIT_TIMEOUT_SECS), web.wait_for_next()).await
        {
            hist.push(ResponseItem::user(format!(
                "[WebResearch {} {}]:\n{}",
                n.research_id,
                if n.ok { "done" } else { "error" },
                n.report
            )));
        }
        trim_worker_history(hist);
        if let Some(p) = log_path { save_worker_jsonl(p, hist); }
    }
    let stem = probe_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
    let detail = last_error.unwrap_or_else(|| "never called publish_probe".into());
    Err(anyhow!("Specifier for '{stem}' exhausted {max_steps} steps without publishing v1 (last error: {detail})"))
}
