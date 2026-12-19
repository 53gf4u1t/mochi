mod common;

use anyhow::Result;
use async_trait::async_trait;
use common::BasisEmbedder;
use mochi::bg_worker::{BgMsg, SharedRag, resolve_user_escalation};
use mochi::cache::SpecCache;
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision};
use mochi::config::{MochiConfig, UserSettings};
use mochi::embedder::Embedder;
use mochi::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use mochi::llm::{MockLlmClient, ResponseItem};
use mochi::probe::{CheckKind, ProbeRequest, ProbeSpec};
use mochi::probe_runner::ProbeRunner;
use mochi::rag::RagStore;
use mochi::rust_probe::load_rust_probe_caged;
use mochi::tui_state::PendingEscalation;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use tempfile::tempdir;

struct CountingCloneBackend { calls: AtomicUsize }
#[async_trait]
impl CloneBackend for CountingCloneBackend {
    async fn predict(&self, _system: &str, _user: &str) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(r#"{"passed":true,"reasoning":"matches user taste"}"#.into())
    }
}

fn write_habit_adapter(path: &Path) -> Result<()> {
    fs::write(
        path,
        r#"#!/usr/bin/env python3
import json, sys
items = []
for line in sys.stdin:
    req = json.loads(line)
    sys.stderr.write("STDERR_NOISE_" * 10 + "\n")
    sys.stderr.flush()
    op = req.get("op")
    if op == "finalize":
        items.clear()
        print(json.dumps({"id": req["id"], "ok": True, "output": {"reset": True}, "metadata": {}}), flush=True)
        break
    if op == "cleanup":
        items.clear()
        print(json.dumps({"id": req["id"], "ok": True, "output": {"items": []}, "metadata": {}}), flush=True)
        continue
    if req.get("action") == "add":
        items.append(req["payload"]["name"])
    print(json.dumps({"id": req["id"], "ok": True, "output": {"items": list(items), "count": len(items)}, "metadata": {"rv": 1}}), flush=True)
"#,
    )?;
    Ok(())
}

struct BugFixingSpecifier { appeals_seen: AtomicUsize, fixed_probe_dir: PathBuf, bin_dir: PathBuf }
#[async_trait]
impl SpecifierAdjudicator for BugFixingSpecifier {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        self.appeals_seen.fetch_add(1, Ordering::SeqCst);
        assert_eq!(appeal.request_id, "check_after_add");
        write_count_probe_folder(&self.fixed_probe_dir, 1)?;
        let fixed = load_rust_probe_caged(&self.fixed_probe_dir, &self.bin_dir, None, true)?;
        Ok(AppealResolution::ProbeFixed {
            explanation: "Adding 1 habit makes count == 1, not 0".into(),
            updated_probe: Some(Box::new(fixed)),
        })
    }
}

fn write_count_probe_folder(probe_dir: &Path, expected: usize) -> Result<()> {
    fs::create_dir_all(probe_dir.join("public"))?;
    let rs = r####"//! @id: habit-count
//! @summary: Adding one habit sets count to expected
//! @rationale: Verify stateful habit counter
//! @context: Circuit breaker appeal test
//! @stake: 5
use std::io::{self, Read};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"habit_buggy_probe","spec_code":"observed.count == expected.count"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        let exp = s.split("\"expected\":{\"count\":").nth(1).and_then(|t| t.split('}').next()).unwrap_or("");
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if exp.is_empty() || !obs.contains(&format!("\"count\":{exp}")) {
            eprintln!("expected count={exp}, got {s}");
            std::process::exit(1);
        }
    }
}"####;
    fs::write(probe_dir.join("probe.rs"), rs)?;
    fs::write(
        probe_dir.join("public/check_after_add.json"),
        format!(r#"{{"action":"add","payload":{{"name":"hydrate"}},"expected":{{"count":{expected}}},"timeout_sec":5,"stake":5}}"#),
    )?;
    Ok(())
}

struct NoopSpec;
#[async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _: &Appeal) -> Result<AppealResolution> { unreachable!() }
}

#[tokio::test]
async fn workflow_probe_state_cleanup_blake3_cache_and_rag_judge() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let probe_dir = cfg.probes_dir().join("habit_e2e");
    fs::create_dir_all(probe_dir.join("public"))?;
    write_habit_adapter(&probe_dir.join("adapter"))?;
    fs::write(probe_dir.join("probe.rs"), r####"//! @id: habit-e2e
//! @summary: Stateful habit add, intermediate reset, and high-stake subjective layout judge
//! @rationale: Verify full Rust probe + Adapter + blake3 cache + RAG judge pipeline
//! @context: Workflow test
//! @stake: 8
use std::io::{self, Read};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"habit_e2e","spec_code":"observed.items matches expected.items"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        let ok = match a.get(2).map(String::as_str) {
            Some("s1") => s.contains(r#"["hydrate"]"#),
            Some("s2") => s.contains(r#"["hydrate","read"]"#),
            _ => false,
        };
        if !ok { eprintln!("mismatch: {s}"); std::process::exit(1); }
    }
}"####)?;
    fs::write(probe_dir.join("public/s1.json"), r#"{"action":"add","payload":{"name":"hydrate"},"expected":{"items":["hydrate"]},"timeout_sec":5,"stake":4}"#)?;
    fs::write(probe_dir.join("public/s2.json"), r#"{"action":"add","payload":{"name":"read"},"expected":{"items":["hydrate","read"]},"intermediate_cleanup":{"action":"reset","payload":null},"timeout_sec":5,"stake":4}"#)?;
    fs::write(probe_dir.join("public/s3_judge.json"), r#"{"action":"add","payload":{"name":"walk"},"expected":{"items":["walk"]},"timeout_sec":5,"stake":9,"check":{"kind":"subjective","rubric":"Minimal linear habit layout","context":"only walk exists"}}"#)?;

    let emb = BasisEmbedder;
    let mut store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    store.add_message(&emb, "global", "default", "Minimal linear habit layout", "PASS", "Crisp single-column layout", "seed")?;
    let judge = CloneJudge::new(store, emb, CountingCloneBackend { calls: AtomicUsize::new(0) }, "Likes minimalism", 0.75);
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, dir.path());
    let mut spec = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;

    let r1 = runner.run(&spec, Some(&judge)).await?;
    assert!(r1.all_passed() && r1.cache_hits == 0, "{}", r1.format_summary());
    let r2 = runner.run(&spec, Some(&judge)).await?;
    assert!(r2.all_passed() && r2.cache_hits == 3);
    spec.probe_source_hash = Some("v2-source-hash".into());
    let r3 = runner.run(&spec, Some(&judge)).await?;
    assert!(r3.all_passed() && r3.cache_hits == 0);
    Ok(())
}

#[tokio::test]
async fn workflow_rag_escalation_feedback_and_contradiction() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let emb = BasisEmbedder;
    let store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    let judge = CloneJudge::new(store, emb, CountingCloneBackend { calls: AtomicUsize::new(0) }, "Local-first preference", 0.75);

    assert!(matches!(judge.judge("Require user login auth screen", "", &Value::Null, true).await?, ConfidenceDecision::EscalateToUser { .. }));
    let mut store2 = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    mochi::clone_data::record_escalation_verdict(Some((&mut store2, &BasisEmbedder)), &cfg.training_jsonl_path(), "global", "judge", "Require user login auth screen", false, "Zero login wall")?;
    let judge2 = CloneJudge::new(store2, BasisEmbedder, CountingCloneBackend { calls: AtomicUsize::new(0) }, "Local-first preference", 0.75);
    assert!(matches!(judge2.judge("Add login auth modal", "", &Value::Null, true).await?, ConfidenceDecision::TrustedVerdict { .. }));

    let mut store3 = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    mochi::clone_data::record_escalation_verdict(Some((&mut store3, &BasisEmbedder)), &cfg.training_jsonl_path(), "global", "judge", "Add login auth screen for sync", true, "Sync needs auth")?;
    let judge3 = CloneJudge::new(store3, BasisEmbedder, CountingCloneBackend { calls: AtomicUsize::new(0) }, "Local-first preference", 0.75);
    assert!(matches!(judge3.judge("User login auth gate", "", &Value::Null, true).await?, ConfidenceDecision::EscalateToUser { .. }));
    Ok(())
}

#[tokio::test]
async fn workflow_executor_circuit_breaker_appeal_and_self_pruning() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("habit_buggy_probe");
    let bin_dir = cfg.cache_dir.join("probe_bins");
    write_count_probe_folder(&probe_dir, 0)?;
    fs::write(
        probe_dir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\ncount = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get('op') == 'finalize':\n        print(json.dumps({'id': req['id'], 'ok': True, 'output': {'reset': True}, 'metadata': {}}), flush=True)\n        break\n    if req.get('action') == 'add': count += 1\n    print(json.dumps({'id': req['id'], 'ok': True, 'output': {'count': count}, 'metadata': {}}), flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let probe = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    let llm = MockLlmClient::new([
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b0", "bash", r#"{"command":"echo inspect_probe_ok","timeout_sec":10,"reason":"inspect read-only probe and adapter"}"#),
        ]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b1", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe attempt 1"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe attempt 2"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b3", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe attempt 3"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b4", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe attempt 4"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b5", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe attempt 5"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("a1", "submit_appeal", r#"{"probe_name":"habit_buggy_probe","request_id":"check_after_add","is_executor_fault":true,"summary":"my bug in adapter","tried_and_failed":["retry adapter run"],"commands_run":["mochi probe run"],"observed_evidence":"my code failed with wrong count","flaw_analysis":"my code failed to increment properly","requested_resolution":"fix my code directly"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("a2", "submit_appeal", r#"{"probe_name":"habit_buggy_probe","request_id":"check_after_add","is_executor_fault":false,"summary":"Probe expects count==0 after 1 add","tried_and_failed":["Verified add increments count to 1"],"commands_run":["mochi probe run"],"observed_evidence":"expected count=0, got {\"count\":1}","flaw_analysis":"Adding 1 item implies count==1, contradicting probe expectation count==0","requested_resolution":"Update probe check to expect count==1"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b6", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"verify fixed probe passes"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b7", "bash", r#"{"command":"python3 -c \"print('x'*4000)\"","timeout_sec":5,"reason":"generate large output for prune test"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("mp1", "mark_prunable", r#"{"call_ids":["b7"],"note":"discarded verbose output"}"#)]),
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("d1", "done", r#"{"summary":"Passed probes after appeal & automatic KV GC","reason":"all probe checks passed cleanly after probe fix"}"#),
        ]),
    ]);

    let specifier = BugFixingSpecifier { appeals_seen: AtomicUsize::new(0), fixed_probe_dir: probe_dir.clone(), bin_dir };
    let mut events = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe], None, &specifier).with_readonly_probe_paths(vec![probe_dir]);
    let outcome = exec.run("Build habit adapter", &mut |ev| events.push(ev)).await?;

    assert!(matches!(outcome, ExecutorOutcome::Done { turns: 12, self_prunes: 1, .. }));
    assert_eq!(specifier.appeals_seen.load(Ordering::SeqCst), 1);
    assert!(events.iter().any(|e| matches!(e, ExecutorEvent::CircuitTripped { streak: 5, .. })));
    assert!(events.iter().any(|e| matches!(e, ExecutorEvent::SelfPruned { .. })));
    for call in llm.recorded_calls().iter().skip(1) {
        let last_item = call.input.last().unwrap();
        let is_tool_meter = last_item.is_function_call_output() && last_item.text().contains("[Turn ") && last_item.text().contains("Cost $0.0000");
        let is_pruned_note = last_item.text().contains("Event: Prune Summary");
        assert!(is_tool_meter || is_pruned_note, "unexpected trailing item: {last_item:?}");
    }
    Ok(())
}

#[tokio::test]
async fn workflow_judge_high_stake_escalation_caches_verdict_and_resumes_worktree_wip() -> Result<()> {
    use mochi::worktree::run_parallel_worktrees;
    use std::process::Command;

    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("README.md"), "init\n")?;
    assert!(Command::new("git").args(["add", "."]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let mut cfg = MochiConfig::for_workspace(ws);
    cfg.conversation_id = Some("conv-wip-1".into());
    let taste_dir = cfg.probes_dir().join("taste_probe");
    fs::create_dir_all(&taste_dir)?;
    write_habit_adapter(&taste_dir.join("adapter"))?;

    let emb = BasisEmbedder;
    let store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    let judge: Arc<dyn mochi::probe::SubjectiveEvaluator> = Arc::new(CloneJudge::new(store, emb, CountingCloneBackend { calls: AtomicUsize::new(0) }, "Minimal", 0.75));
    let probe = ProbeSpec {
        name: "taste_probe".into(),
        summary: None, context: None, spec_code: String::new(), probe_dir: Some(taste_dir), probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![],
        requests: vec![ProbeRequest {
            id: "hero_vibe".into(), spec_code: "judge hero vibe".into(), action: "add".into(),
            payload: serde_json::json!({"name": "hero"}), expected: Value::Null, visibility: mochi::probe::CaseVisibility::Public, intermediate_cleanup: None,
            timeout_sec: 5, timeout_ms: None, stake: 9,
            check: CheckKind::Subjective { rubric: "Unseen futuristic neon theme".into(), context: "hero".into() },
        }],
    };

    // Run 1: Executor writes partial_work.txt inside its worktree, then pauses on Judge EscalatedToUser!
    let llm1 = Arc::new(MockLlmClient::new([
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", r#"{"command":"echo wip_saved > partial_work.txt","timeout_sec":5,"reason":"write partial deliverable to worktree"}"#),
        ]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"mochi probe run","timeout_sec":30,"reason":"run probe to trigger subjective judge check"}"#)]),
    ]));
    let r1 = run_parallel_worktrees(&cfg, llm1, vec![(None, probe.clone())], Some(Arc::clone(&judge)), Arc::new(NoopSpec), "Verify taste", 1, None, None, None).await?;
    let (esc_q, esc_c, esc_key) = match &r1[0].outcome {
        ExecutorOutcome::EscalatedToUser { kind, probe_name, request_id, question, contradiction, cache_key, .. } => {
            assert_eq!(kind, "judge"); assert_eq!(probe_name, "taste_probe"); assert_eq!(request_id, "hero_vibe");
            assert!(cache_key.is_some(), "escalated Judge check must include cache_key");
            (question.clone(), contradiction.clone(), cache_key.clone())
        }
        other => panic!("expected Judge EscalatedToUser, got {other:?}"),
    };
    assert!(!ws.join("partial_work.txt").exists(), "not merged yet while paused");

    // User replies naturally -> decider LLM parses PASS, caches into SpecCache, emits direct ResumeExecutor!
    let decider = MockLlmClient::new([ResponseItem::function_call("dv1", "decide_verdict", r#"{"passed":true,"reasoning":"Looks super crisp"}"#)]);
    let (btx, mut brx) = tokio::sync::mpsc::unbounded_channel();
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let esc = PendingEscalation { kind: "judge".into(), probe_name: "taste_probe".into(), request_id: "hero_vibe".into(), question: esc_q, contradiction: esc_c, cache_key: esc_key, media_paths: vec![] };
    let msg = resolve_user_escalation(&cfg, &UserSettings::default(), &decider, &shared_rag, "conv-wip-1", &esc, "Looks super crisp, ship it!", "Matches my Linear vibe", Some(&btx)).await;
    assert!(msg.contains("PASS"));
    assert!(matches!(brx.try_recv().unwrap(), BgMsg::ResumeExecutor { probe_name, .. } if probe_name == "taste_probe"));

    // Run 2: Resumes the exact preserved WIP branch (partial_work.txt intact!), short-circuits in 0 LLM turns via SpecCache PASS, merges cleanly!
    let llm2 = Arc::new(MockLlmClient::new(Vec::<&str>::new()));
    let r2 = run_parallel_worktrees(&cfg, Arc::clone(&llm2) as Arc<dyn mochi::llm::LlmClient>, vec![(None, probe)], Some(judge), Arc::new(NoopSpec), "Resume", 1, None, None, None).await?;
    assert!(r2[0].merged && r2[0].merge_conflict.is_none());
    assert!(matches!(r2[0].outcome, ExecutorOutcome::Done { turns: 0, .. }), "Judge PASS resume must finish in 0 extra LLM turns");
    assert_eq!(llm2.recorded_calls().len(), 0, "must not wake Executor LLM when SpecCache already makes all probes PASS");
    assert_eq!(fs::read_to_string(ws.join("partial_work.txt"))?.trim(), "wip_saved");
    Ok(())
}

#[tokio::test]
async fn workflow_freehand_specifier_creates_rust_probe_and_self_prunes() -> Result<()> {
    use mochi::companion::Companion;
    use mochi::probe_hub::PlanEvent;
    use std::sync::Arc;

    let dir = tempdir()?;
    let mut cfg = MochiConfig::for_workspace(dir.path());
    cfg.max_hardening_rounds = 0; // focus this test on Companion -> Specifier v1 authoring & self-pruning
    let probe_dir = dir.path().join(".mochi/probes/smoke_rs_probe");
    let probe_src = probe_dir.join("probe.rs");
    let good_rust_src = r####"//! @id: smoke-rust-probe
//! @summary: Zero-dependency compiled Rust probe check
//! @rationale: Fast compile and standalone binary execution
//! @context: Core harness verification
//! @stake: 9
use std::io::Read;
fn main() {
  let args: Vec<String> = std::env::args().collect();
  if args.get(1).map(String::as_str) == Some("--describe") {
    println!("{}", r#"{"name":"smoke_rs_probe","spec_code":"observed contains ok:true"}"#);
  } else if args.get(1).map(String::as_str) == Some("--check") {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let obs = s.split("\"observed\":").nth(1).unwrap_or("");
    if obs.contains("\"ok\":true") { println!("ok"); } else { eprintln!("missing ok:true"); std::process::exit(1); }
  }
}
"####;
    let bad_cmd = format!(
        "mkdir -p {d}/public && cat <<'EOF' > {rs}\n{good_rust_src}EOF\ncat <<'EOF' > {d}/adapter\n#!/usr/bin/env python3\nimport json,sys,pathlib\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({{'id':r['id'],'ok':True,'output':{{}}}}),flush=True); break\n ok=pathlib.Path('ready.txt').is_file()\n print(json.dumps({{'id':r['id'],'ok':True,'output':{{'ok':ok}}}}),flush=True)\nEOF\nchmod +x {d}/adapter\nprintf '%s' '[package]\nname = \"bad\"\n' > {d}/Cargo.toml\nprintf '%s' '{{\"action\":\"run\",\"payload\":{{}},\"expected\":{{\"ok\":true}},\"stake\":9}}' > {d}/public/r1.json",
        d = probe_dir.display(), rs = probe_src.display()
    );
    let fix_cmd = format!("rm -f {}/Cargo.toml", probe_dir.display());
    let plan_args = serde_json::json!({
        "upsert_probes": [{
            "probe_name": "smoke_rs_probe", "stake": 9,
            "objective": "Verify zero-dependency Rust probe check", "why": "Fast compile and deterministic check",
            "known_facts": [], "hypotheses": [], "artifacts": [],
            "requirements": ["Compile zero-dependency Rust probe"], "non_goals": [],
            "expected_output": "Compiled probe binary", "done_when": ["smoke_rs_probe.rs compiles and passes --describe"]
        }],
        "remove_probes": [],
        "prohibitions": [],
        "summary": "Planned smoke_rs_probe covering all requirements"
    }).to_string();
    let mock = Arc::new(MockLlmClient::new([
        // Companion commits probe plan directly
        mochi::llm::MockReply::from(mochi::llm::ResponseItem::function_call("c_plan", "commit_probe_plan", plan_args)),
        // Per-Probe Specifier runs Turn-1 plan + 2 parallel bash calls, marks noisy output prunable, writes bad metadata -> Turn-2 plan + rejected -> fixes -> publishes valid v1:
        mochi::llm::MockReply(vec![
            mochi::llm::ResponseItem::function_call("sp1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            mochi::llm::ResponseItem::function_call("s_ls1", "bash", serde_json::json!({"command": "echo inspect_ok", "timeout_sec": 5, "reason": "check workspace readiness"}).to_string()),
            mochi::llm::ResponseItem::function_call("s_ls2", "bash", serde_json::json!({"command": "python3 -c \"print('parallel_ok ' + 'z'*4000)\"", "timeout_sec": 5, "reason": "inspect parallel output"}).to_string()),
        ]),
        mochi::llm::MockReply::from(mochi::llm::ResponseItem::function_call("s_mark", "mark_prunable", r#"{"call_ids":["s_ls2"],"note":"parallel check done","reason":"noisy output no longer needed"}"#)),
        mochi::llm::MockReply::from(mochi::llm::ResponseItem::function_call("s_bad", "bash", serde_json::json!({"command": bad_cmd, "timeout_sec": 10, "reason": "write initial probe source"}).to_string())),
        mochi::llm::MockReply(vec![
            mochi::llm::ResponseItem::function_call("sp2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            mochi::llm::ResponseItem::function_call("s_pub1", "publish_probe", r#"{"summary":"Premature v1 with bad metadata","baseline_already_passing":false,"smoke_observed":{"r1":{"ok":true}}}"#),
        ]),
        mochi::llm::MockReply::from(mochi::llm::ResponseItem::function_call("s_fix", "bash", serde_json::json!({"command": fix_cmd, "timeout_sec": 10, "reason": "fix probe metadata headers"}).to_string())),
        mochi::llm::MockReply::from(mochi::llm::ResponseItem::function_call("s_pub2", "publish_probe", r#"{"summary":"Fixed metadata and compiled smoke_rs_probe.rs","baseline_already_passing":false,"smoke_observed":{"r1":{"ok":true}}}"#)),
    ]));

    let mut comp = Companion::new(cfg.clone(), Arc::clone(&mock) as Arc<dyn mochi::llm::LlmClient>, None)
        .with_headless(true);
    let mut events = Vec::new();
    let (summary, probes) = comp
        .run_headless_plan(
            "Turn #1: User chose zero-dependency Rust probe checks (Note: fast compile).",
            |e| events.push(e),
        )
        .await?;
    assert!(summary.contains("smoke_rs_probe"));
    assert_eq!(probes.len(), 1);
    assert_eq!(probes[0].1.name, "smoke_rs_probe");
    assert!(probes[0].1.probe_binary.is_some());
    // Verify Companion saw [Existing Probes], Specifier ran BOTH same-turn parallel bash calls, and received LEDGER VALIDATION FAILED!
    assert!(events.iter().any(|e| matches!(e, PlanEvent::Finished { probes_found: 1, .. })));
    let calls: Vec<_> = mock.recorded_calls().into_iter().filter(|c| !c.session_id.as_deref().unwrap_or("").contains("intent_tracker")).collect();
    assert!(calls[0].tools.iter().any(|t| t.name == "bash"), "Unified Companion has offline read-only bash");
    assert!(calls[0].input[0].text().contains("[Message from: User |"));
    assert!(!calls[0].input[0].text().contains("[Existing Probes: none]"));
    let p2_turn2_in = &calls[2].input;
    assert!(p2_turn2_in.iter().any(|it| matches!(it, mochi::llm::ResponseItem::FunctionCallOutput { call_id, .. } if call_id == "s_ls1")));
    assert!(p2_turn2_in.iter().any(|it| matches!(it, mochi::llm::ResponseItem::FunctionCallOutput { call_id, output } if call_id == "s_ls2" && output.contains("parallel_ok"))));
    assert!(calls[5].input.last().unwrap().text().contains("NOT a Cargo crate"));
    // Programmatic LivingLedger reconciliation from runtime-managed meta.json
    let ledger = mochi::ledger::LivingLedger::load(cfg.ledger_path())?;
    assert_eq!(ledger.requirements.len(), 1);
    assert_eq!(ledger.requirements[0].id, "smoke_rs_probe");
    assert_eq!(ledger.requirements[0].probe_name.as_deref(), Some("smoke_rs_probe"));
    assert_eq!(ledger.requirements[0].stake, 9);
    assert!(ledger.requirements[0].is_high_stake());
    Ok(())
}

#[tokio::test]
async fn workflow_parallel_git_worktree_executors_merge_and_cleanup() -> Result<()> {
    use mochi::worktree::run_parallel_worktrees;
    use std::process::Command;
    use std::sync::Arc;

    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("README.txt"), "base repo\n")?;
    assert!(Command::new("git").args(["add", "README.txt"]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let cfg = MochiConfig::for_workspace(ws);
    let probes = vec![
        (None, ProbeSpec { name: "probe_alpha".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
        (None, ProbeSpec { name: "probe_beta".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
    ];

    // Per-session deterministic mock queues so both parallel worktree Executors run concurrently with zero FIFO race!
    struct KeyedParallelMock {
        queues: std::sync::Mutex<std::collections::HashMap<String, std::collections::VecDeque<Vec<ResponseItem>>>>,
    }
    #[async_trait]
    impl mochi::llm::LlmClient for KeyedParallelMock {
        async fn respond(&self, req: mochi::llm::ResponseRequest<'_>) -> Result<mochi::llm::ModelResponse> {
            let sid = req.session_id.unwrap_or("");
            let key = if sid.contains("probe_alpha") { "alpha" } else { "beta" };
            let mut g = self.queues.lock().unwrap();
            let output = g.get_mut(key).and_then(|q| q.pop_front()).unwrap_or_default();
            Ok(mochi::llm::ModelResponse {
                output,
                input_tokens: 100, output_tokens: 20, cached_tokens: 0, reasoning_tokens: 0,
                cost_usd: 0.0, incomplete_reason: None, model: String::new(), routed_model: None,
            })
        }
        async fn decide_batch(
            &self, _model: &str, _state: serde_json::Value, questions: &[mochi::llm::DecisionChoice<'_>], _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), 0.99)).collect())))
        }
    }
    let p1 = ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let mut qs = std::collections::HashMap::new();
    qs.insert("alpha".to_string(), std::collections::VecDeque::from([
        vec![p1.clone(), ResponseItem::function_call("b1", "bash", r#"{"command":"echo alpha > alpha.txt","timeout_sec":5,"reason":"create alpha deliverable"}"#)],
        vec![p2.clone(), ResponseItem::function_call("d1", "done", r#"{"summary":"alpha done cleanly","reason":"alpha.txt created and verified in worktree"}"#)],
    ]));
    qs.insert("beta".to_string(), std::collections::VecDeque::from([
        vec![p1, ResponseItem::function_call("b2", "bash", r#"{"command":"echo beta > beta.txt","timeout_sec":5,"reason":"create beta deliverable"}"#)],
        vec![p2, ResponseItem::function_call("d2", "done", r#"{"summary":"beta done cleanly","reason":"beta.txt created and verified in worktree"}"#)],
    ]));
    let llm: Arc<dyn mochi::llm::LlmClient> = Arc::new(KeyedParallelMock { queues: std::sync::Mutex::new(qs) });

    let results = run_parallel_worktrees(
        &cfg, llm, probes, None, Arc::new(NoopSpec), "Create independent files in parallel worktrees", 2, None, None, None,
    ).await?;
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|r| r.merged && r.merge_conflict.is_none()));
    assert!(ws.join("alpha.txt").exists());
    assert!(ws.join("beta.txt").exists());

    // Zero leftover worktrees after completion!
    let wt_list = Command::new("git").args(["-C", &ws.display().to_string(), "worktree", "list"]).output()?;
    let wt_out = String::from_utf8_lossy(&wt_list.stdout);
    let lines: Vec<_> = wt_out.lines().collect();
    assert_eq!(lines.len(), 1, "expected zero leftover worktrees, got: {lines:?}");
    Ok(())
}

#[tokio::test]
async fn workflow_parallel_worktree_conflict_resolved_by_merger_executor() -> Result<()> {
    use mochi::worktree::run_parallel_worktrees;
    use std::process::Command;
    use std::sync::Arc;

    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("shared.txt"), "base\n")?;
    assert!(Command::new("git").args(["add", "shared.txt"]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let cfg = MochiConfig::for_workspace(ws);
    let probes = vec![
        (None, ProbeSpec { name: "probe_one".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
        (None, ProbeSpec { name: "probe_two".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
    ];

    // 2 sequential worktrees (max_parallel=1 so mock turn order is deterministic) both edit shared.txt -> merge conflict
    // -> Merger Executor runs automatically to reconcile both changes and call done!
    let p1 = ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let llm = Arc::new(MockLlmClient::new([
        vec![p1.clone(), ResponseItem::function_call("b1", "bash", r#"{"command":"echo alpha > shared.txt","timeout_sec":5,"reason":"write alpha to shared.txt"}"#)],
        vec![p2.clone(), ResponseItem::function_call("d1", "done", r#"{"summary":"one done cleanly","reason":"alpha written to shared.txt in worktree"}"#)],
        vec![p1.clone(), ResponseItem::function_call("b2", "bash", r#"{"command":"echo beta > shared.txt","timeout_sec":5,"reason":"write beta to shared.txt"}"#)],
        vec![p2.clone(), ResponseItem::function_call("d2", "done", r#"{"summary":"two done cleanly","reason":"beta written to shared.txt in worktree"}"#)],
        // Merger Executor turns:
        vec![p1, ResponseItem::function_call("b3", "bash", r#"{"command":"printf 'alpha\nbeta\n' > shared.txt","timeout_sec":5,"reason":"merge alpha and beta lines"}"#)],
        vec![p2, ResponseItem::function_call("d3", "done", r#"{"summary":"merged alpha and beta cleanly","reason":"resolved conflict in shared.txt preserving both lines"}"#)],
    ]));

    let results = run_parallel_worktrees(
        &cfg, Arc::clone(&llm) as Arc<dyn mochi::llm::LlmClient>, probes, None, Arc::new(NoopSpec), "Combine alpha and beta into shared.txt", 1, None, None, None,
    ).await?;
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|r| r.merged && r.merge_conflict.is_none()), "Merger Executor must resolve conflict: {results:?}");
    let merged_txt = fs::read_to_string(ws.join("shared.txt"))?;
    assert!(merged_txt.contains("alpha") && merged_txt.contains("beta"), "reconciled file missing content: {merged_txt:?}");
    // Verify Merger Executor ran with the conflicting branch context and deleted wip branches after merge
    let calls = llm.recorded_calls();
    assert_eq!(calls.len(), 6);
    assert!(format!("{:?}", calls[4].input).contains("probe_two"), "Merger Executor must receive conflicting branch name");
    let branches = String::from_utf8_lossy(&Command::new("git").args(["-C", &ws.display().to_string(), "branch"]).output()?.stdout).to_string();
    assert!(!branches.contains("mochi/wip-"), "merged wip branches must be cleaned up, got: {branches}");
    Ok(())
}

#[tokio::test]
async fn workflow_anti_spin_gate_json_notice_and_probe_tamper_fail_closed() -> Result<()> {
    // Part A (B2 Option 1): `--json` emits RuntimeNotice on CircuitBreaker trip, anti-spin gate blocks
    // 5th identical unchanged `mochi probe run --json` at `threshold * 2 = 4`, and a real workspace edit unlocks it!
    let dir = tempdir()?;
    let ws = dir.path();
    fs::write(ws.join("answer.txt"), "0\n")?;
    let mut cfg = MochiConfig::for_workspace(ws);
    cfg.circuit_breaker_threshold = 2;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("ans_probe");
    fs::create_dir_all(probe_dir.join("public"))?;
    let bin_dir = cfg.cache_dir.join("probe_bins");
    fs::write(
        probe_dir.join("probe.rs"),
        r####"//! @id: ans-probe
//! @summary: Verify answer.txt holds 42
//! @rationale: Anti-spin gate integration test
//! @stake: 5
use std::io::{self, Read};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"ans_probe","spec_code":"observed.val == 42"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !obs.contains("\"val\":42") { eprintln!("expected val=42, got {obs}"); std::process::exit(1); }
    }
}"####,
    )?;
    fs::write(probe_dir.join("public/c1.json"), r#"{"action":"read","payload":{},"expected":{"val":42}}"#)?;
    fs::write(
        probe_dir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, os, sys\nws = os.environ.get('MOCHI_WORKSPACE', os.getcwd())\nfor l in sys.stdin:\n r = json.loads(l)\n if r.get('op') == 'finalize': print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True); break\n v = int(open(os.path.join(ws, 'answer.txt')).read().strip())\n print(json.dumps({'id': r['id'], 'ok': True, 'output': {'val': v}}), flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let probe = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    let llm = MockLlmClient::new([
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", r#"{"command":"mochi probe run --json","timeout_sec":30,"reason":"baseline check 1"}"#),
        ]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"mochi probe run --json","timeout_sec":30,"reason":"check 2 trips breaker"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b3", "bash", r#"{"command":"mochi probe run --json","timeout_sec":30,"reason":"check 3"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b4", "bash", r#"{"command":"mochi probe run --json","timeout_sec":30,"reason":"check 4 hits anti-spin threshold"}"#)]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("b5", "bash", r#"{"command":"mochi probe run --json","timeout_sec":30,"reason":"check 5 must hit anti-spin gate"}"#)]),
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("b6", "bash", r#"{"command":"printf '42\n' > answer.txt && mochi probe run","timeout_sec":30,"reason":"fix workspace and verify probe unlocks"}"#),
        ]),
        mochi::llm::MockReply(vec![ResponseItem::function_call("d1", "done", r#"{"summary":"Updated answer.txt to 42 and verified ans_probe passes"}"#)]),
    ]);
    let mut events = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe.clone()], None, &NoopSpec).with_readonly_probe_paths(vec![probe_dir.clone()]);
    let outcome = exec.run("Make answer.txt contain 42", &mut |ev| events.push(ev)).await?;
    assert!(matches!(outcome, ExecutorOutcome::Done { .. }), "expected Done after edit unlocked anti-spin gate, got {outcome:?}");

    let all_inputs: String = llm.recorded_calls().iter().flat_map(|c| c.input.iter()).map(|it| it.text()).collect::<Vec<_>>().join("\n");
    assert!(all_inputs.contains("CIRCUIT_BREAKER_TRIPPED") && all_inputs.contains("Event: Runtime Notice"), "--json trip must inject RuntimeNotice envelope");
    assert!(all_inputs.contains("ANTI-SPIN GATE"), "5th unchanged failing probe run must be structurally blocked by ANTI-SPIN GATE");

    // Part B (A2.1): ProbeTamperError must fail closed inside ExecutorLoop (never swallowed into bash output or soft done rejection)!
    let dir2 = tempdir()?;
    let ws2 = dir2.path();
    fs::write(ws2.join("answer.txt"), "42\n")?;
    let mut cfg2 = MochiConfig::for_workspace(ws2);
    cfg2.sandbox_enabled = false;
    fs::create_dir_all(cfg2.probes_dir())?;
    let pdir2 = cfg2.probes_dir().join("ans_probe");
    fs::create_dir_all(pdir2.join("public"))?;
    fs::copy(probe_dir.join("probe.rs"), pdir2.join("probe.rs"))?;
    fs::copy(probe_dir.join("public/c1.json"), pdir2.join("public/c1.json"))?;
    fs::copy(probe_dir.join("adapter"), pdir2.join("adapter"))?;
    let probe2 = load_rust_probe_caged(&pdir2, &cfg2.cache_dir.join("probe_bins"), None, false)?;

    // Tamper probe.rs right before `done` (simulating out-of-band tamper): `try_finalize_done` MUST propagate `ProbeTamperError` as `Err`!
    let pdir2_hook = pdir2.clone();
    struct TamperingMock {
        calls: std::sync::atomic::AtomicUsize,
        pdir: PathBuf,
    }
    #[async_trait]
    impl mochi::llm::LlmClient for TamperingMock {
        async fn respond(&self, _req: mochi::llm::ResponseRequest<'_>) -> Result<mochi::llm::ModelResponse> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            let output = match n {
                0 => vec![
                    ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
                    ResponseItem::function_call("b1", "bash", r#"{"command":"echo ok","timeout_sec":5,"reason":"recon"}"#),
                ],
                _ => {
                    // Unauthorized modification to probe.rs outside ProbeWriteGuard
                    let _ = fs::write(self.pdir.join("probe.rs"), "// TAMPERED\nfn main() {}\n");
                    vec![
                        ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
                        ResponseItem::function_call("d1", "done", r#"{"summary":"Attempting done after unauthorized probe tamper"}"#),
                    ]
                }
            };
            Ok(mochi::llm::ModelResponse {
                output, input_tokens: 50, output_tokens: 20, cached_tokens: 0, reasoning_tokens: 0,
                cost_usd: 0.0, incomplete_reason: None, model: String::new(), routed_model: None,
            })
        }
        async fn decide_batch(
            &self, _model: &str, _state: serde_json::Value, questions: &[mochi::llm::DecisionChoice<'_>], _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), 0.99)).collect())))
        }
    }
    let t_llm = TamperingMock { calls: AtomicUsize::new(0), pdir: pdir2_hook };
    let mut exec2 = ExecutorLoop::new(&cfg2, &t_llm, vec![probe2], None, &NoopSpec).with_readonly_probe_paths(vec![pdir2]);
    let tamper_err = exec2.run("Verify tamper fail-closed", &mut |_| {}).await.expect_err("unauthorized probe tamper MUST fail closed");
    assert!(
        tamper_err.downcast_ref::<mochi::freehand::ProbeTamperError>().is_some()
            || tamper_err.to_string().contains("PROBE INTEGRITY VIOLATION"),
        "expected ProbeTamperError, got: {tamper_err:#}"
    );
    Ok(())
}
