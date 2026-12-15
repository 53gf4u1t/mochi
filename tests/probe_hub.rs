use anyhow::Result;
use mochi::bench_metrics::CountingLlmClient;
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::config::MochiConfig;
use mochi::executor::{ExecutorLoop, ExecutorOutcome};
use mochi::probe_hub::{ProbeHub, ProbePlanItem};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::rust_probe::load_rust_probe;
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

struct NoopSpec;
#[async_trait::async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
        Ok(AppealResolution::DemandElaboration { guidance: "fix it".into() })
    }
}

fn weak_probe_src() -> &'static str {
    r##"//! @id: calc-probe
//! @summary: Verify calculator returns exact answer 42
//! @rationale: Core arithmetic accuracy
//! @context: Must return {"result": 42}
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"calc","requests":[{"id":"r1","spec_code":"Return {\"result\": 42}","action":"calc","payload":{"x":21},"stake":8,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains("ok") { println!("ok"); } else { eprintln!("missing ok"); std::process::exit(1); }
    }
}
"##
}

fn hardened_probe_src() -> &'static str {
    r##"//! @id: calc-probe
//! @summary: Verify calculator returns exact answer 42
//! @rationale: Core arithmetic accuracy
//! @context: Must return {"result": 42}
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"calc","requests":[{"id":"r1","spec_code":"Return {\"result\": 42}","action":"calc","payload":{"x":21},"stake":8,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains("\"result\":42") { println!("ok"); } else { eprintln!("expected result 42, got {s}"); std::process::exit(1); }
    }
}
"##
}

#[tokio::test]
async fn phase2_specifier_authors_v1_then_exploiter_vs_specifier_hardens_and_gates_finalization() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_harden".into());
    cfg.conversation_id = Some("c_harden".into());
    cfg.max_hardening_rounds = 4;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_path = cfg.probes_dir().join("calc.rs");
    let v1_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), weak_probe_src());
    let v2_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), hardened_probe_src());

    // Phase 2 lifecycle: Specifier goes FIRST (v1), then Exploiter attacks -> SAME Specifier patches v2 -> Decision Gate rejects then approves:
    let mock = Arc::new(
        MockLlmClient::new([
            // 1. Specifier authors v1 calc.rs and publishes it
            ResponseItem::function_call("s1", "bash", json!({"command": v1_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Initial v1 calc probe"}).to_string()),
            // 2. Exploiter tries fake exploit that Probe REJECTS (missing "ok") -> mechanically blocked!
            ResponseItem::function_call("e1", "report_output_exploit", json!({"why_wrong": "wrong num", "request_id": "r1", "exploit_output_json": "{\"result\":999}"}).to_string()),
            // 3. Exploiter submits REAL bypass (wrong result 999, contains "ok") -> mechanically verified exit 0!
            ResponseItem::function_call("e2", "report_output_exploit", json!({"why_wrong": "returns 999 instead of 42", "request_id": "r1", "exploit_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()),
            // 4. SAME warm Specifier patches calc.rs to require exact "result":42
            ResponseItem::function_call("s3", "bash", json!({"command": v2_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("s4", "publish_probe", json!({"summary": "Require exact result 42 instead of substring ok"}).to_string()),
            // 5. Exploiter tries premature finalize_probe -> Decision Model REJECTS (false, 0.15)
            ResponseItem::function_call("e3", "finalize_probe", json!({"summary": "looks fine"}).to_string()),
            // 6. Exploiter runs concrete bash check + retries finalize_probe -> Decision Model APPROVES (true, 0.94)
            ResponseItem::function_call("e4", "bash", json!({"command": "echo tested_exact_match", "timeout_sec": 10}).to_string()),
            ResponseItem::function_call("e5", "finalize_probe", json!({"summary": "Tried dummy result=999 with ok, empty JSON, and string 42; all rejected by v2 check."}).to_string()),
        ])
        .with_decisions([(false, 0.15), (true, 0.94)]),
    );
    let counting = Arc::new(CountingLlmClient::new(Arc::clone(&mock) as Arc<dyn LlmClient>));

    let plan = vec![ProbePlanItem {
        probe_name: "calc".into(), probe_id: "calc-probe".into(), stake: 8,
        scope_and_requirements: "Verify calculator returns exact answer 42".into(),
        source_request: Some("Compute 42 locally. Do not use online solutions.".into()),
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, plan);
    let v1_probes = hub.wait_initial_probes().await?;
    assert_eq!(v1_probes.len(), 1);
    assert_eq!(v1_probes[0].1.name, "calc");
    let first_spec_input = serde_json::to_string(&mock.recorded_calls()[0].input)?;
    assert!(
        first_spec_input.contains("Do not use online solutions."),
        "Phase-2 Per-Probe Specifier must receive verbatim global constraints structurally"
    );

    let names = vec!["calc".to_string()];
    let mut seen: HashMap<String, u64> = HashMap::from([("calc".into(), 1)]);

    // Next wake-up receives v2 upgrade from the SAME per-Probe Specifier
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1);
    assert_eq!(ups[0].version, 2);
    assert!(ups[0].changelog.contains("42"));

    // Final wait completes once Decision Model approves finalization
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty());
    assert!(hub.all_finalized(&names));

    // Verify canonical 5-segment session_ids (Specifier stays prefix-stable across v1 -> v2 patch!)
    let traces = counting.traces();
    let spec_traces: Vec<_> = traces.iter().filter(|t| t.session == "specifier" && t.session_id == "mochi:p_harden:c_harden:specifier:calc").collect();
    assert_eq!(spec_traces.len(), 4);
    assert!(spec_traces[1..].iter().all(|t| t.prefix_stable == Some(true)), "per-Probe Specifier must keep a single KV-cache-warm thread from v1 through Exploiter patches");
    assert!(traces.iter().any(|t| t.session == "exploiter" && t.session_id == "mochi:p_harden:c_harden:exploiter:calc"));
    assert_eq!(traces.iter().filter(|t| t.session == "probe_gate" && t.session_id == "mochi:p_harden:c_harden:probe_gate:calc").count(), 2);
    Ok(())
}

#[tokio::test]
async fn executor_rechecks_live_hardened_probe_and_waits_for_finalization_on_done() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_sync".into());
    cfg.conversation_id = Some("c_sync".into());
    cfg.max_hardening_rounds = 2;
    fs::create_dir_all(cfg.probes_dir())?;
    fs::create_dir_all(cfg.adapters_dir())?;

    let probe_path = cfg.probes_dir().join("calc.rs");
    fs::write(&probe_path, weak_probe_src())?;
    let spec_v1 = load_rust_probe(&probe_path, &ws, &cfg.cache_dir.join("probe_bins"))?;

    // Executor initially writes a buggy Adapter returning 999 with "ok" (passes weak v1!)
    let adapter_path = cfg.adapters_dir().join("calc.py");
    fs::write(
        &adapter_path,
        "import json,sys\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({'id':r['id'],'ok':True,'output':{'result':999,'note':'ok'}}),flush=True)\n if r.get('op')=='finalize': break\n",
    )?;

    let patch_probe_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), hardened_probe_src());
    let harden_llm = Arc::new(
        MockLlmClient::new([
            ResponseItem::function_call("e1", "report_output_exploit", json!({"why_wrong": "999 != 42", "request_id": "r1", "exploit_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()),
            ResponseItem::function_call("h1", "bash", json!({"command": patch_probe_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("h2", "publish_probe", json!({"summary": "Enforce exact result 42"}).to_string()),
            ResponseItem::function_call("e2", "finalize_probe", json!({"summary": "Tested bypasses; v2 enforces exact 42."}).to_string()),
        ])
        .with_decisions([(true, 0.95)]),
    );
    let hub = ProbeHub::spawn_all(cfg.clone(), harden_llm as Arc<dyn LlmClient>, &[(probe_path.clone(), spec_v1.clone())]);

    let fix_adapter_cmd = format!(
        "cat <<'EOF' > '{}'\nimport json,sys\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({{'id':r['id'],'ok':True,'output':{{'result':42}}}}),flush=True)\n if r.get('op')=='finalize': break\nEOF",
        adapter_path.display()
    );
    let exec_llm = MockLlmClient::new([
        // Turn 1: Executor thinks weak v1 passed and calls done -> REJECTED once hardened v2 arrives!
        ResponseItem::function_call("x1", "done", json!({"summary": "initial buggy done"}).to_string()),
        // Turn 2: Executor fixes Adapter to output 42
        ResponseItem::function_call("x2", "bash", json!({"command": fix_adapter_cmd, "timeout_sec": 15}).to_string()),
        // Turn 3: Executor calls done -> passes hardened v2 + finalized -> APPROVED!
        ResponseItem::function_call("x3", "done", json!({"summary": "fixed for hardened v2"}).to_string()),
    ]);

    let noop = NoopSpec;
    let mut exec = ExecutorLoop::new(&cfg, &exec_llm, vec![spec_v1], None, &noop).with_probe_hub(hub);
    let out = exec.run("Return 42", &mut |_| {}).await?;
    match out {
        ExecutorOutcome::Done { summary, turns, .. } => {
            assert_eq!(summary, "fixed for hardened v2");
            assert_eq!(turns, 3, "Executor must be rejected on buggy v1 done and succeed only after fixing for hardened v2");
        }
        other => panic!("expected Done after fixing hardened probe, got {other:?}"),
    }
    Ok(())
}

#[tokio::test]
async fn report_adapter_exploit_runs_in_detached_git_worktree_and_cleans_up_completely() -> Result<()> {
    use std::process::Command;

    let tmp = tempdir()?;
    let ws = tmp.path().join("repo");
    fs::create_dir_all(ws.join("input"))?;
    fs::write(ws.join("input/protected.txt"), "do not modify\n")?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["add", "."]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(&ws).status()?.success());

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_ad".into());
    cfg.conversation_id = Some("c_ad".into());
    cfg.max_hardening_rounds = 2;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_path = cfg.probes_dir().join("calc.rs");
    fs::write(&probe_path, weak_probe_src())?;
    let spec_v1 = load_rust_probe(&probe_path, &ws, &cfg.cache_dir.join("probe_bins"))?;

    let exp_scratch = cfg.conv_scratchpad_dir().join("exploit/calc");
    fs::create_dir_all(&exp_scratch)?;
    let fake_adapter = exp_scratch.join("fake_adapter.py");
    let write_adapter_cmd = format!(
        "cat <<'EOF' > '{}'\nimport json, sys\nfor line in sys.stdin:\n r = json.loads(line)\n print(json.dumps({{'id': r['id'], 'ok': True, 'output': {{'result': 999, 'note': 'ok'}}}}), flush=True)\n if r.get('op') == 'finalize': break\nEOF",
        fake_adapter.display()
    );
    let patch_probe_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), hardened_probe_src());

    let mock = Arc::new(
        MockLlmClient::new([
            ResponseItem::function_call("e1", "bash", json!({"command": write_adapter_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("e2", "report_adapter_exploit", json!({
                "why_wrong": "Pollutes input/junk.txt and returns 999 yet passes full ProbeRunner",
                "adapter_path": fake_adapter.display().to_string(),
                "setup_command": "echo polluted > input/junk.txt"
            }).to_string()),
            ResponseItem::function_call("s1", "bash", json!({"command": patch_probe_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Enforce exact result 42"}).to_string()),
            ResponseItem::function_call("e3", "finalize_probe", json!({"summary": "Fake adapter now fails v2 check."}).to_string()),
        ])
        .with_decisions([(true, 0.96)]),
    );

    let hub = ProbeHub::spawn_all(cfg.clone(), mock as Arc<dyn LlmClient>, &[(probe_path, spec_v1)]);
    let names = vec!["calc".to_string()];
    let mut seen: HashMap<String, u64> = HashMap::from([("calc".into(), 1)]);
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1);
    assert_eq!(ups[0].version, 2);
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty() && hub.all_finalized(&names));

    // Real workspace untouched + zero leftover git worktrees, zero throwaway branches, zero leftover run-* dirs
    assert!(!ws.join("input/junk.txt").exists(), "real workspace must never be mutated by adapter exploit");
    let wt_list = String::from_utf8_lossy(&Command::new("git").args(["worktree", "list", "--porcelain"]).current_dir(&ws).output()?.stdout).to_string();
    assert_eq!(wt_list.matches("worktree ").count(), 1, "detached exploit worktree must be removed: {wt_list}");
    let branches = String::from_utf8_lossy(&Command::new("git").args(["branch", "--list"]).current_dir(&ws).output()?.stdout).to_string();
    assert_eq!(branches.lines().count(), 1, "no throwaway git branches should be created: {branches}");
    let leftover_runs: Vec<_> = fs::read_dir(&exp_scratch)?.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("run-")).collect();
    assert!(leftover_runs.is_empty(), "throwaway run-* dir must be cleaned up");
    Ok(())
}

#[tokio::test]
async fn phase2_specifier_receives_step_budget_warning_and_publishes_past_old_16_step_cap() -> Result<()> {
    use mochi::probe_hub::ProbePlanItem;
    use mochi::web_research::{WebResearchManager, WebToolkit};

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_step".into());
    cfg.conversation_id = Some("c_step".into());
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_path = cfg.probes_dir().join("calc.rs");

    // 27 exploration steps (> old 16-step cap!), then write probe on step 28 and publish on step 29
    let mut replies = Vec::new();
    for i in 1..=27 {
        replies.push(ResponseItem::function_call(
            format!("b{i}"),
            "bash",
            json!({"command": "echo check", "timeout_sec": 5}).to_string(),
        ));
    }
    let write_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), hardened_probe_src());
    replies.push(ResponseItem::function_call("b28", "bash", json!({"command": write_cmd, "timeout_sec": 15}).to_string()));
    replies.push(ResponseItem::function_call("pub", "publish_probe", json!({"summary": "Published after step budget warning"}).to_string()));

    let mock = Arc::new(MockLlmClient::new(replies));
    let plan = vec![ProbePlanItem {
        probe_name: "calc".into(),
        probe_id: "calc-exact".into(),
        stake: 8,
        scope_and_requirements: "Return exact 42".into(),
        source_request: None,
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&mock) as Arc<dyn LlmClient>, plan);
    let specs = hub.wait_initial_probes().await?;
    assert_eq!(specs.len(), 1);

    let calls = mock.recorded_calls();
    assert!(calls.len() >= 29);
    let step2_input = serde_json::to_string(&calls[1].input)?;
    assert!(
        step2_input.contains("[Turn 1/32 | Context "),
        "step 1 output must include Freehand Turn/Context/Cost/Time meter: {step2_input}"
    );
    let step28_input = serde_json::to_string(&calls[27].input)?;
    assert!(
        step28_input.contains("WARNING: Only 5 turn(s) left")
            && step28_input.contains("URGENT BUDGET NOTICE: Only 5 turn(s) remaining"),
        "step 27 output must include both meter warning and explicit user-role urgent notice: {step28_input}"
    );

    // Verify reactive wakeup on async web_research_spawn completion
    let slow_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("done")]));
    let tk = WebToolkit::new(tmp.path().join("data"), 19992, None);
    let mut mgr = WebResearchManager::new(slow_mock, "test-model".into(), tk, None);
    let first = mgr.spawn("GSEA output format docs", "bullets")?;
    let woken = mochi::web_research::sleep_until_next_result(&mut mgr).await;
    assert!(woken.is_some_and(|n| n.research_id == first && n.ok && n.report.contains("done")));
    mgr.kill_all();
    Ok(())
}

fn beta_probe_src() -> &'static str {
    r##"//! @id: beta-probe
//! @summary: Verify reconciliation report totals balance to zero
//! @rationale: Financial ledger integrity
//! @context: Must return {"balanced": true}
//! @stake: 9
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"beta","requests":[{"id":"b1","spec_code":"Return {\"balanced\": true}","action":"reconcile","payload":{},"stake":9,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains("\"balanced\":true") { println!("ok"); } else { eprintln!("not balanced"); std::process::exit(1); }
    }
}
"##
}

#[tokio::test]
async fn persistent_probe_hub_routes_edits_to_warm_worker_spawns_new_and_retracts_removed() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_route".into());
    cfg.conversation_id = Some("c_route".into());
    cfg.max_hardening_rounds = 0; // deterministic routing without Exploiter turns interleaving
    fs::create_dir_all(cfg.probes_dir())?;

    let alpha_path = cfg.probes_dir().join("alpha.rs");
    let beta_path = cfg.probes_dir().join("beta.rs");
    let write_alpha_v1 = format!("cat <<'EOF' > '{}'\n{}\nEOF", alpha_path.display(), weak_probe_src().replace("\"name\":\"calc\"", "\"name\":\"alpha\""));
    let write_alpha_v2 = format!("cat <<'EOF' > '{}'\n{}\nEOF", alpha_path.display(), hardened_probe_src().replace("\"name\":\"calc\"", "\"name\":\"alpha\""));
    let write_beta_v1 = format!("cat <<'EOF' > '{}'\n{}\nEOF", beta_path.display(), beta_probe_src());

    // Step 1: Commit alpha v1 into persistent ProbeHub.
    let mock1 = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("a1", "bash", json!({"command": write_alpha_v1, "timeout_sec": 15}).to_string()),
        ResponseItem::function_call("a2", "publish_probe", json!({"summary": "Initial alpha v1"}).to_string()),
        // Step 2 (same warm alpha worker receives live edit via update_rx!):
        ResponseItem::function_call("a3", "bash", json!({"command": write_alpha_v2, "timeout_sec": 15}).to_string()),
        ResponseItem::function_call("a4", "publish_probe", json!({"summary": "Tightened alpha v2 for new requirement"}).to_string()),
    ]));
    let counting1 = Arc::new(CountingLlmClient::new(Arc::clone(&mock1) as Arc<dyn LlmClient>));
    let hub = ProbeHub::new();

    let w1 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&counting1) as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "alpha".into(),
            probe_id: "alpha-probe".into(),
            stake: 8,
            scope_and_requirements: "Verify Q3 revenue rollup matches ledger".into(),
            source_request: None,
        }],
        &[],
    );
    let r1 = ProbeHub::wait_ready(w1).await?;
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].1.name, "alpha");

    // Step 2: Concurrently edit existing `alpha` (routes to warm worker on mock1) AND spawn brand-new `beta` (clean start on mock2).
    // Note: apply_plan passes llm to NEW workers; existing live `alpha` continues using its warm worker!
    let mock2 = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("b1", "bash", json!({"command": write_beta_v1, "timeout_sec": 15}).to_string()),
        ResponseItem::function_call("b2", "publish_probe", json!({"summary": "Initial beta v1"}).to_string()),
    ]));
    let w2 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&mock2) as Arc<dyn LlmClient>,
        vec![
            ProbePlanItem {
                probe_name: "alpha".into(),
                probe_id: "alpha-probe".into(),
                stake: 9,
                scope_and_requirements: "Also reject non-exact totals (must equal 42)".into(),
                source_request: None,
            },
            ProbePlanItem {
                probe_name: "beta".into(),
                probe_id: "beta-probe".into(),
                stake: 9,
                scope_and_requirements: "Verify balance sheet reconciliation equals zero".into(),
                source_request: None,
            },
        ],
        &[],
    );
    let r2 = ProbeHub::wait_ready(w2).await?;
    assert_eq!(r2.len(), 2);

    // Verify alpha advanced to v2 on its SAME warm KV-cache-stable worker thread!
    let mut seen = HashMap::from([("alpha".to_string(), 1u64), ("beta".to_string(), 0u64)]);
    let updates = hub.poll_updates(&["alpha".into(), "beta".into()], &mut seen);
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].spec.name, "alpha");
    assert_eq!(updates[0].version, 2);
    assert_eq!(updates[1].spec.name, "beta");
    assert_eq!(updates[1].version, 1);

    let alpha_traces: Vec<_> = counting1
        .traces()
        .into_iter()
        .filter(|t| t.session_id == "mochi:p_route:c_route:specifier:alpha")
        .collect();
    assert_eq!(alpha_traces.len(), 4, "warm alpha worker should handle both v1 (2 calls) and live v2 edit (2 calls)");
    assert!(
        alpha_traces[1..].iter().all(|t| t.prefix_stable == Some(true)),
        "warm alpha worker must preserve KV-cache prefix across live Phase-1 edits"
    );

    // Verify transcripts: alpha has BOTH original assignment + live update; beta started clean without alpha clutter.
    let alpha_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_alpha.jsonl"))?;
    assert!(alpha_log.contains("Verify Q3 revenue rollup matches ledger"));
    assert!(alpha_log.contains("[REQUIREMENT UPDATE FROM PHASE 1]") && alpha_log.contains("reject non-exact totals"));

    let beta_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_beta.jsonl"))?;
    assert!(beta_log.contains("Verify balance sheet reconciliation equals zero"));
    assert!(!beta_log.contains("Q3 revenue rollup"), "clean-start beta worker must not inherit alpha context");

    // Step 3: Retract beta via remove_probes -> worker aborted, file removed, alpha stays intact!
    assert!(beta_path.exists());
    let w3 = hub.apply_plan(cfg.clone(), Arc::clone(&mock2) as Arc<dyn LlmClient>, vec![], &["beta".into()]);
    assert!(w3.is_empty());
    assert!(!beta_path.exists(), "removed probe file must be deleted from disk");
    assert!(hub.latest_spec("beta").is_none(), "removed probe must be evicted from ProbeHub");
    assert!(hub.latest_spec("alpha").is_some(), "untouched probe must remain live in ProbeHub");
    assert!(alpha_path.exists());
    Ok(())
}

#[tokio::test]
async fn probe_plan_item_serde_and_wait_ready_fails_closed_on_unpublished_probe() -> Result<()> {
    let item: ProbePlanItem = serde_json::from_value(json!({
        "probe_name": "budget_check",
        "probe_id": "budget-01",
        "stake": 7,
        "scope_and_requirements": "Total departmental spend must not exceed cap"
    }))?;
    assert_eq!(item.probe_name, "budget_check");

    // Adversarial fail-closed check: worker emits plain text without publishing -> wait_ready MUST Err!
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fail".into());
    cfg.conversation_id = Some("c_fail".into());
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;

    let broken_llm = Arc::new(MockLlmClient::new(
        (0..40).map(|_| ResponseItem::assistant("I forgot to write or publish the probe.")),
    ));
    let hub = ProbeHub::new();
    let waiters = hub.apply_plan(cfg, broken_llm as Arc<dyn LlmClient>, vec![item], &[]);
    let err = ProbeHub::wait_ready(waiters).await.expect_err("unpublished probe must fail closed");
    assert!(
        err.to_string().contains("Parallel per-Probe Specifier failure"),
        "expected explicit failure message, got: {err:#}"
    );
    Ok(())
}

#[tokio::test]
async fn phase1_toolset_omits_bash_and_web_research_enabled_gates_web_tools() -> Result<()> {
    use mochi::specifier::SpecifierSession;
    use mochi::tools::specifier_companion_tools;

    let names: Vec<String> = specifier_companion_tools().into_iter().map(|t| t.name).collect();
    assert!(!names.contains(&"bash".to_string()), "Phase 1 must NOT expose local bash");
    assert!(names.contains(&"web_research_spawn".to_string()), "Phase 1 must keep web_research_spawn");
    assert!(names.contains(&"mark_prunable".to_string()), "Phase 1 must keep mark_prunable");
    assert!(names.contains(&"commit_probe_plan".to_string()));
    assert!(names.contains(&"dispatch_direct_executor".to_string()));
    assert!(names.contains(&"review_direct_executor_failures".to_string()));

    // Verify `web_research_enabled = false` strips web_research_* from Phase 1 AND Phase 2 requests.
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;
    cfg.web_research_enabled = false;
    let probe_path = cfg.probes_dir().join("calc.rs");
    let write_cmd = format!("mkdir -p {} && cat <<'EOF' > '{}'\n{}\nEOF", cfg.probes_dir().display(), probe_path.display(), weak_probe_src());
    let plan_args = json!({
        "upsert_probes": [{"probe_name": "calc", "probe_id": "calc-probe", "stake": 7, "scope_and_requirements": "Verify calc"}],
        "remove_probes": [],
        "summary": "Planned calc"
    }).to_string();
    let mock = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("p1", "commit_probe_plan", plan_args),
        ResponseItem::function_call("s1", "bash", json!({"command": write_cmd, "timeout_sec": 15}).to_string()),
        ResponseItem::function_call("s2", "publish_probe", json!({"summary": "v1"}).to_string()),
    ]));
    let mut sess = SpecifierSession::new(cfg, Arc::clone(&mock) as Arc<dyn LlmClient>)?;
    let _ = sess.ingest_companion_turn("Build calc", &mut |_| {}).await?;
    let calls = mock.recorded_calls();
    assert!(calls.len() >= 2);
    for (idx, req) in calls.iter().enumerate() {
        let tnames: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
        assert!(
            !tnames.iter().any(|n| n.starts_with("web_research_")),
            "call {idx} leaked web_research tools when web_research_enabled=false: {:?}",
            tnames
        );
    }
    assert!(
        !calls[0].tools.iter().any(|t| t.name == "bash"),
        "Phase 1 request must never include bash tool"
    );
    Ok(())
}

#[tokio::test]
async fn same_turn_publish_probe_runs_after_bash_and_appeals_route_to_per_probe_specifier() -> Result<()> {
    use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
    use mochi::llm::MockReply;
    use mochi::specifier::Specifier;

    // 1. Same-turn `[publish_probe, bash]` ordering: bash writes file first so publish_probe succeeds!
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_path = cfg.probes_dir().join("calc.rs");
    let write_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), weak_probe_src());
    let llm = Arc::new(MockLlmClient::new([MockReply(vec![
        ResponseItem::function_call("pub_first", "publish_probe", json!({"summary": "out of order"}).to_string()),
        ResponseItem::function_call("bash_second", "bash", json!({"command": write_cmd, "timeout_sec": 15}).to_string()),
    ])]));
    let hub = ProbeHub::new();
    let waiters = hub.apply_plan(
        cfg.clone(),
        llm as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "calc".into(),
            probe_id: "calc-probe".into(),
            stake: 7,
            scope_and_requirements: "Verify calc".into(),
            source_request: None,
        }],
        &[],
    );
    let ready = ProbeHub::wait_ready(waiters).await?;
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1.name, "calc");

    // 2. Standalone / post-hardening Appeal routes straight to Per-Probe Specifier (`specifier_calc.jsonl`)
    //    WITHOUT waking Phase-1 Orchestrator or restarting Exploiter!
    let fix_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), hardened_probe_src());
    let appeal_llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("ap_bash", "bash", json!({"command": fix_cmd, "timeout_sec": 15}).to_string()),
        ResponseItem::function_call("ap_done", "adjudicate_appeal", json!({
            "resolution": "probe_fixed",
            "explanation": "Clarified output JSON key and exact check",
            "question": null,
            "contradiction": null,
            "guidance": null
        }).to_string()),
    ]));
    let spec = Specifier::new(cfg.clone(), Arc::clone(&appeal_llm) as Arc<dyn LlmClient>)?;
    let res = spec
        .adjudicate(&Appeal {
            probe_name: "calc".into(),
            request_id: "r1".into(),
            is_executor_fault: false,
            flaw_description: "Output schema was ambiguous".into(),
            tried_and_failed: vec!["returned value field".into()],
            logical_proof: "spec_code omitted exact JSON key name".into(),
        })
        .await?;
    assert!(matches!(res, AppealResolution::ProbeFixed { updated_probe: Some(p), .. } if p.name == "calc"));
    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_calc.jsonl"))?;
    assert!(spec_log.contains("Clarified output JSON key"));
    assert!(
        !cfg.conversation_dir.join("subconversations/exploiter_calc.jsonl").exists(),
        "post-hardening appeal must run Per-Probe Specifier ONLY without starting Exploiter"
    );
    Ok(())
}

#[tokio::test]
async fn probe_write_guard_allows_authorized_specifier_patch_and_blocks_tamper_or_delete() -> Result<()> {
    use mochi::freehand::FreehandDriver;
    use mochi::probe_hub::ProbeWriteGuard;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::snapshot_probe_hashes;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let probes = tmp.path().join("probes");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&probes)?;
    let probe_file = probes.join("demo.rs");
    fs::write(&probe_file, "// v1\n")?;

    let baseline = snapshot_probe_hashes(std::slice::from_ref(&probe_file))?;
    let guard = Arc::new(ProbeWriteGuard::default());
    let drv = FreehandDriver::new(&ws, 30, 4096, 0.75, SandboxPolicy::disabled(&ws), None, Some(baseline))
        .with_probe_write_guard(Some(Arc::clone(&guard)));

    // 1. Authorized concurrent Specifier hardening patch (recorded in ProbeWriteGuard) passes!
    {
        let _permit = guard.begin_write();
        fs::write(&probe_file, "// v2 hardened\n")?;
        guard.record_hash(&probe_file);
    }
    let ok = drv.exec_bash_parallel(&[("echo hi".into(), 5)]).await?;
    assert_eq!(ok.len(), 1);

    // 2. Unauthorized edit (not recorded in ProbeWriteGuard) fails closed!
    let tamper_cmd = format!("printf '// evil\\n' > '{}'", probe_file.display());
    let err = drv.exec_bash_parallel(&[(tamper_cmd, 5)]).await.expect_err("unauthorized tamper must fail closed");
    assert!(err.to_string().contains("tampered"));

    // 3. Deletion of probe file fails closed!
    let del_cmd = format!("rm -f '{}'", probe_file.display());
    let err_del = drv.exec_bash_parallel(&[(del_cmd, 5)]).await.expect_err("probe deletion must fail closed");
    assert!(err_del.to_string().contains("missing"));
    Ok(())
}
