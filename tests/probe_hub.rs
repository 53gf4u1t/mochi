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
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, plan);
    let v1_probes = hub.wait_all_v1_ready().await?;
    assert_eq!(v1_probes.len(), 1);
    assert_eq!(v1_probes[0].1.name, "calc");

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
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&mock) as Arc<dyn LlmClient>, plan);
    let specs = hub.wait_all_v1_ready().await?;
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

    // Adversarial check: duplicate in-flight web_research_spawn plan is rejected cleanly
    let slow_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("done")]));
    let tk = WebToolkit::new(tmp.path().join("data"), 19992, None);
    let mut mgr = WebResearchManager::new(slow_mock, "test-model".into(), tk, None);
    let first = mgr.spawn("GSEA output format   docs", "bullets")?;
    let dup = mgr.spawn("gsea output format docs", "bullets");
    assert!(
        dup.as_ref().is_err_and(|e| e.to_string().contains(&first) && e.to_string().contains("already running")),
        "duplicate in-flight research plan must be rejected, got {dup:?}"
    );
    let woken = mochi::web_research::sleep_until_next_result(&mut mgr).await;
    assert!(woken.is_some_and(|n| n.research_id == first && n.ok && n.report.contains("done")));
    mgr.kill_all();
    Ok(())
}
