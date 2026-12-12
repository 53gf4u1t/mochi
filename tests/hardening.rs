use anyhow::Result;
use mochi::bench_metrics::CountingLlmClient;
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::config::MochiConfig;
use mochi::executor::{ExecutorLoop, ExecutorOutcome};
use mochi::hardening::HardeningHub;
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
async fn per_probe_exploiter_hardener_verifies_exploits_and_gates_finalization() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_harden".into());
    cfg.conversation_id = Some("c_harden".into());
    cfg.max_hardening_rounds = 4;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_path = cfg.probes_dir().join("calc.rs");
    fs::write(&probe_path, weak_probe_src())?;
    let spec_v1 = load_rust_probe(&probe_path, &ws, &cfg.cache_dir.join("probe_bins"))?;

    let patch_cmd = format!(
        "cat <<'EOF' > '{}'\n{}\nEOF",
        probe_path.display(),
        hardened_probe_src()
    );

    // Sequence of LLM calls across Exploiter -> Hardener -> Exploiter (reject then approve):
    let mock = Arc::new(
        MockLlmClient::new([
            // 1. Exploiter tries fake exploit that Probe REJECTS (missing "ok") -> mechanically blocked!
            ResponseItem::function_call("e1", "report_exploit", json!({"request_id": "r1", "why_wrong": "wrong num", "exploit_output_json": "{\"result\":999}"}).to_string()),
            // 2. Exploiter submits REAL bypass (wrong result 999, contains "ok") -> mechanically verified exit 0!
            ResponseItem::function_call("e2", "report_exploit", json!({"request_id": "r1", "why_wrong": "returns 999 instead of 42", "exploit_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()),
            // 3. Hardener patches calc.rs to require exact "result":42
            ResponseItem::function_call("h1", "bash", json!({"command": patch_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("h2", "probe_updated", json!({"summary": "Require exact result 42 instead of substring ok"}).to_string()),
            // 4. Exploiter tries premature finalize_probe -> Decision Model REJECTS (false, 0.15)
            ResponseItem::function_call("e3", "finalize_probe", json!({"summary": "looks fine"}).to_string()),
            // 5. Exploiter runs concrete bash check + retries finalize_probe -> Decision Model APPROVES (true, 0.94)
            ResponseItem::function_call("e4", "bash", json!({"command": "echo tested_exact_match", "timeout_sec": 10}).to_string()),
            ResponseItem::function_call("e5", "finalize_probe", json!({"summary": "Tried dummy result=999 with ok, empty JSON, and string 42; all rejected by v2 check."}).to_string()),
        ])
        .with_decisions([(false, 0.15), (true, 0.94)]),
    );
    let counting = Arc::new(CountingLlmClient::new(Arc::clone(&mock) as Arc<dyn LlmClient>));

    let hub = HardeningHub::spawn_all(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, &[(probe_path.clone(), spec_v1)]);
    let names = vec!["calc".to_string()];
    let mut seen: HashMap<String, u64> = HashMap::from([("calc".into(), 1)]);

    // First wake-up receives v2 upgrade from Hardener
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1);
    assert_eq!(ups[0].version, 2);
    assert!(ups[0].changelog.contains("42"));

    // Next wait completes once Decision Model approves finalization
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty());
    assert!(hub.all_finalized(&names));

    // Verify canonical 5-segment session_ids across exploiter, hardener, and probe_gate
    let traces = counting.traces();
    assert!(traces.iter().any(|t| t.session == "exploiter" && t.session_id == "mochi:p_harden:c_harden:exploiter:calc"));
    assert!(traces.iter().any(|t| t.session == "hardener" && t.session_id == "mochi:p_harden:c_harden:hardener:calc"));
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
            ResponseItem::function_call("e1", "report_exploit", json!({"request_id": "r1", "why_wrong": "999 != 42", "exploit_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()),
            ResponseItem::function_call("h1", "bash", json!({"command": patch_probe_cmd, "timeout_sec": 15}).to_string()),
            ResponseItem::function_call("h2", "probe_updated", json!({"summary": "Enforce exact result 42"}).to_string()),
            ResponseItem::function_call("e2", "finalize_probe", json!({"summary": "Tested bypasses; v2 enforces exact 42."}).to_string()),
        ])
        .with_decisions([(true, 0.95)]),
    );
    let hub = HardeningHub::spawn_all(cfg.clone(), harden_llm as Arc<dyn LlmClient>, &[(probe_path.clone(), spec_v1.clone())]);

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
    let mut exec = ExecutorLoop::new(&cfg, &exec_llm, vec![spec_v1], None, &noop).with_hardening(hub);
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
