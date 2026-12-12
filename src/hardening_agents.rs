use crate::config::{MochiConfig, load_persona};
use crate::hardening::{ExploitAudit, ProbeVersion, evaluate_finalize_gate};
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::prompts::{exploiter_system_prompt, extract_json_value, hardener_system_prompt};
use crate::rust_probe::{load_rust_probe, readonly_adapter_paths_in, run_rust_check};
use crate::sandbox::SandboxPolicy;
use crate::shell::{default_cmd_timeout, run_bash_sandboxed};
use crate::tools::{exploiter_tools, hardener_tools};
use anyhow::Result;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::watch;

const MAX_EXPLOITER_STEPS: usize = 8;
const MAX_HARDENER_STEPS: usize = 6;

enum ExploiterTurnResult {
    Finalized,
    VerifiedExploit { request_id: String, why_wrong: String, exploit_json: String },
    Exhausted,
}

pub async fn run_probe_hardening_loop(
    config: MochiConfig, llm: Arc<dyn LlmClient>,
    probe_path: PathBuf, mut spec: ProbeSpec, tx: watch::Sender<ProbeVersion>,
) {
    let probe_name = spec.name.clone();
    let persona = load_persona(&config.persona_path);
    let exp_scratch = config.conv_scratchpad_dir().join("exploit").join(&probe_name);
    let _ = fs::create_dir_all(&exp_scratch);

    let exp_sys = exploiter_system_prompt(
        &config.workspace_dir.display().to_string(), &probe_name, &probe_path.display().to_string(),
        &exp_scratch.display().to_string(), &config.project_scratchpad_dir().display().to_string(),
    );
    let hard_sys = hardener_system_prompt(
        &persona, &config.workspace_dir.display().to_string(), &probe_name, &probe_path.display().to_string(),
        &config.conv_scratchpad_dir().display().to_string(),
    );
    let exp_sid = config.session_id("exploiter", &probe_name);
    let hard_sid = config.session_id("hardener", &probe_name);
    let exp_policy = SandboxPolicy::from_config(&config).with_workspace_readonly(true).with_scratchpad_only_writes(true);
    let hard_policy = SandboxPolicy::from_config(&config).with_workspace_readonly(true)
        .with_readonly_paths(readonly_adapter_paths_in(Some(&config.adapters_dir()), &config.workspace_dir));

    let mut exp_hist = vec![ResponseItem::user(format!(
        "Target Probe `{probe_name}` v1 (`{}`):\n```rust\n{}\n```\nBreak this Probe by submitting a wrong Adapter output that still passes `--check`.",
        probe_path.display(), fs::read_to_string(&probe_path).unwrap_or_default()
    ))];
    let mut hard_hist: Vec<ResponseItem> = Vec::new();
    let mut audit = ExploitAudit::default();
    let mut version = 1u64;

    for _round in 1..=config.max_hardening_rounds {
        let outcome = run_exploiter_round(
            &config, llm.as_ref(), &exp_sys, &exp_sid, &exp_policy,
            &spec, version, &mut exp_hist, &mut audit,
        ).await;
        let finding = match outcome {
            Ok(ExploiterTurnResult::Finalized) | Ok(ExploiterTurnResult::Exhausted) | Err(_) => break,
            Ok(ExploiterTurnResult::VerifiedExploit { request_id, why_wrong, exploit_json }) => {
                format!(
                    "VERIFIED EXPLOIT on `{probe_name}` request `{request_id}` (Probe exited 0 on this WRONG output!):\n\
                     Why wrong: {why_wrong}\nWrong Adapter JSON that passed `--check`: {exploit_json}\n\
                     Patch `{}` to reject this entire loophole class and call `probe_updated`.",
                    probe_path.display()
                )
            }
        };
        if let Ok(Some((new_spec, changelog))) = run_hardener_round(
            &config, llm.as_ref(), &hard_sys, &hard_sid, &hard_policy, &probe_path, &finding, &mut hard_hist,
        ).await {
            version += 1;
            spec = new_spec;
            audit.exploits_patched += 1;
            let _ = tx.send(ProbeVersion { version, spec: spec.clone(), changelog: changelog.clone(), finalized: false });
            exp_hist.push(ResponseItem::user(format!(
                "Hardener updated `{probe_name}` to v{version} ({changelog}). Current Probe source:\n```rust\n{}\n```\nTry to break v{version}, or call `finalize_probe` if it holds.",
                fs::read_to_string(&probe_path).unwrap_or_default()
            )));
        } else {
            break;
        }
    }

    let cur = tx.borrow().clone();
    let _ = tx.send(ProbeVersion { version: cur.version, spec: cur.spec, changelog: cur.changelog, finalized: true });
}

#[allow(clippy::too_many_arguments)]
async fn run_exploiter_round(
    config: &MochiConfig, llm: &dyn LlmClient, sys: &str, sid: &str, policy: &SandboxPolicy,
    spec: &ProbeSpec, version: u64, hist: &mut Vec<ResponseItem>, audit: &mut ExploitAudit,
) -> Result<ExploiterTurnResult> {
    let tools = exploiter_tools();
    for _ in 0..MAX_EXPLOITER_STEPS {
        let resp = llm.respond(
            ResponseRequest::new(&config.specifier_model, hist).with_instructions(sys)
                .with_tools(&tools, ToolChoice::Required).with_session_id(sid),
        ).await?;
        hist.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter()
            .map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        if calls.is_empty() {
            hist.push(ResponseItem::user("Call `bash`, `report_exploit`, or `finalize_probe`."));
            continue;
        }
        for (cid, name, args) in calls {
            let Ok(v) = extract_json_value(&args) else {
                hist.push(ResponseItem::function_call_output(cid, "Invalid JSON arguments."));
                continue;
            };
            match name.as_str() {
                "bash" => {
                    audit.bash_runs += 1;
                    let cmd = v.get("command").and_then(Value::as_str).unwrap_or("");
                    let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                    let out = run_bash_sandboxed(&config.workspace_dir, cmd, tsec, config.max_timeout_sec.min(120), policy, None).await
                        .map(|r| r.format_compact()).unwrap_or_else(|e| format!("bash error: {e}"));
                    hist.push(ResponseItem::function_call_output(cid, out));
                }
                "report_exploit" => {
                    let rid = v.get("request_id").and_then(Value::as_str).unwrap_or("").to_string();
                    let why = v.get("why_wrong").and_then(Value::as_str).unwrap_or("").to_string();
                    let raw_json = v.get("exploit_output_json").and_then(Value::as_str).unwrap_or("{}").to_string();
                    let parsed: Value = match serde_json::from_str(&raw_json) {
                        Ok(val) => val,
                        Err(e) => { hist.push(ResponseItem::function_call_output(cid, format!("Invalid exploit_output_json: {e}"))); continue; }
                    };
                    let Some(bin) = &spec.probe_binary else {
                        hist.push(ResponseItem::function_call_output(cid, "Probe binary unavailable.")); continue;
                    };
                    match run_rust_check(bin, &rid, &parsed, 15_000).await {
                        Ok((true, msg)) => {
                            hist.push(ResponseItem::function_call_output(cid, format!("EXPLOIT VERIFIED: Probe accepted wrong output ({msg}). Forwarding to Hardener.")));
                            return Ok(ExploiterTurnResult::VerifiedExploit { request_id: rid, why_wrong: why, exploit_json: raw_json });
                        }
                        Ok((false, msg)) => {
                            audit.blocked_bypasses += 1;
                            hist.push(ResponseItem::function_call_output(cid, format!("BLOCKED — Probe caught that output ({msg}). Try a different exploit or call `finalize_probe` if it holds.")));
                        }
                        Err(e) => hist.push(ResponseItem::function_call_output(cid, format!("Probe check execution error: {e}"))),
                    }
                }
                "finalize_probe" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("");
                    let (approved, why) = evaluate_finalize_gate(config, llm, &spec.name, version, spec.requests.len(), audit, summary).await
                        .unwrap_or((true, "gate unavailable".into()));
                    if approved {
                        hist.push(ResponseItem::function_call_output(cid, format!("APPROVED ({why}): Probe `{}` finalized.", spec.name)));
                        return Ok(ExploiterTurnResult::Finalized);
                    }
                    hist.push(ResponseItem::function_call_output(cid, format!("REJECTED by Decision Gate ({why}): Dig deeper with concrete bypass attempts before finalizing.")));
                }
                other => hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`."))),
            }
        }
    }
    Ok(ExploiterTurnResult::Exhausted)
}

#[allow(clippy::too_many_arguments)]
async fn run_hardener_round(
    config: &MochiConfig, llm: &dyn LlmClient, sys: &str, sid: &str, policy: &SandboxPolicy,
    probe_path: &Path, finding: &str, hist: &mut Vec<ResponseItem>,
) -> Result<Option<(ProbeSpec, String)>> {
    let tools = hardener_tools();
    hist.push(ResponseItem::user(finding));
    for _ in 0..MAX_HARDENER_STEPS {
        let resp = llm.respond(
            ResponseRequest::new(&config.specifier_model, hist).with_instructions(sys)
                .with_tools(&tools, ToolChoice::Required).with_session_id(sid),
        ).await?;
        hist.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter()
            .map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        if calls.is_empty() {
            hist.push(ResponseItem::user("Edit the Probe via `bash` and call `probe_updated`."));
            continue;
        }
        for (cid, name, args) in calls {
            let Ok(v) = extract_json_value(&args) else {
                hist.push(ResponseItem::function_call_output(cid, "Invalid JSON arguments."));
                continue;
            };
            match name.as_str() {
                "bash" => {
                    let cmd = v.get("command").and_then(Value::as_str).unwrap_or("");
                    let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                    let out = run_bash_sandboxed(&config.workspace_dir, cmd, tsec, config.max_timeout_sec.min(180), policy, None).await
                        .map(|r| r.format_compact()).unwrap_or_else(|e| format!("bash error: {e}"));
                    hist.push(ResponseItem::function_call_output(cid, out));
                }
                "probe_updated" => {
                    let summary = v.get("summary").and_then(Value::as_str).unwrap_or("Hardened Probe").to_string();
                    let (reconciled, mut errs) = LivingLedger::reconcile_from_probes_dir(&config.probes_dir(), &LivingLedger::load(config.ledger_path()).unwrap_or_default())?;
                    match load_rust_probe(probe_path, &config.workspace_dir, &config.cache_dir.join("probe_bins")) {
                        Ok(new_spec) if errs.is_empty() => {
                            let _ = reconciled.save(config.ledger_path());
                            hist.push(ResponseItem::function_call_output(cid, "OK: Hardened Probe compiled and published."));
                            return Ok(Some((new_spec, summary)));
                        }
                        Ok(_) => hist.push(ResponseItem::function_call_output(cid, format!("METADATA ERROR:\n- {}", errs.join("\n- ")))),
                        Err(e) => {
                            errs.push(format!("compile/describe error: {e:#}"));
                            hist.push(ResponseItem::function_call_output(cid, format!("BUILD FAILED:\n- {}", errs.join("\n- "))));
                        }
                    }
                }
                other => hist.push(ResponseItem::function_call_output(cid, format!("Unknown tool `{other}`."))),
            }
        }
    }
    Ok(None)
}
