mod common;

use anyhow::Result;
use async_trait::async_trait;
use common::BasisEmbedder;
use mochi::agent_runtime::{ProbeTamperError, StepStatus};
use mochi::cache::SpecCache;
use mochi::clone::{
    CloneBackend, CloneJudge, ConfidenceDecision, SharedRag, resolve_judge_escalation,
};
use mochi::config::{MochiConfig, UserSettings};
use mochi::embedder::Embedder;
use mochi::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use mochi::executor_pool::{ExecutorPool, FinalizeOutcome, PoolEvent, SendOutcome};
use mochi::llm::{LlmClient, MockLlmClient, MockReply, ResponseItem};
use mochi::probe::{CaseVisibility, CheckKind, ProbeRequest, ProbeSpec, SubjectiveEvaluator};
use mochi::probe_runner::ProbeRunner;
use mochi::rag::RagStore;
use mochi::rust_probe::load_rust_probe_caged;
use mochi::specifier::{Specifier, SpecifierEvent};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use tempfile::tempdir;

struct CountingCloneBackend {
    calls: Arc<AtomicUsize>,
}

impl CountingCloneBackend {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (Self { calls: Arc::clone(&calls) }, calls)
    }
}

#[async_trait]
impl CloneBackend for CountingCloneBackend {
    async fn predict(&self, _system: &str, _user: &str) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(r#"{"passed":true,"reasoning":"matches user taste"}"#.into())
    }
}

fn set_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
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
    set_executable(path)?;
    Ok(())
}

fn write_placeholder_probe_rs(probe_dir: &Path, id: &str) -> Result<()> {
    fs::create_dir_all(probe_dir)?;
    fs::write(
        probe_dir.join("probe.rs"),
        format!("//! @id: {id}\n//! @summary: Verify {id}\nfn main() {{}}\n"),
    )?;
    let adapter = probe_dir.join("adapter");
    fs::write(
        &adapter,
        "#!/bin/sh\nwhile IFS= read -r line; do\n  rid=$(printf '%s' \"$line\" | sed -n 's/.*\"id\":\"\\([^\"]*\\)\".*/\\1/p')\n  printf '{\"id\":\"%s\",\"ok\":true,\"output\":{}}\\n' \"$rid\"\n  case \"$line\" in *'\"action\":\"finalize\"'*) exit 0;; esac\ndone\n",
    )?;
    set_executable(&adapter)?;
    Ok(())
}

fn write_count_probe_folder(probe_dir: &Path, expected: usize) -> Result<()> {
    fs::create_dir_all(probe_dir.join("public"))?;
    let rs = r####"//! @id: habit-count
//! @summary: Adding one habit sets count to expected
//! @rationale: Verify stateful habit counter
//! @context: Executor blocked & probe fix workflow test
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
    let (backend, _) = CountingCloneBackend::new();
    let judge = CloneJudge::new(store, emb, backend, "Likes minimalism", 0.75);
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
    let (b1, _) = CountingCloneBackend::new();
    let judge = CloneJudge::new(store, emb, b1, "Local-first preference", 0.75);

    assert!(matches!(judge.judge("Require user login auth screen", "", &Value::Null, true).await?, ConfidenceDecision::EscalateToUser { .. }));
    let mut store2 = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    mochi::clone_data::record_escalation_verdict(Some((&mut store2, &BasisEmbedder)), &cfg.training_jsonl_path(), "global", "judge", "Require user login auth screen", false, "Zero login wall")?;
    let (b2, _) = CountingCloneBackend::new();
    let judge2 = CloneJudge::new(store2, BasisEmbedder, b2, "Local-first preference", 0.75);
    assert!(matches!(judge2.judge("Add login auth modal", "", &Value::Null, true).await?, ConfidenceDecision::TrustedVerdict { .. }));

    let mut store3 = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    mochi::clone_data::record_escalation_verdict(Some((&mut store3, &BasisEmbedder)), &cfg.training_jsonl_path(), "global", "judge", "Add login auth screen for sync", true, "Sync needs auth")?;
    let (b3, _) = CountingCloneBackend::new();
    let judge3 = CloneJudge::new(store3, BasisEmbedder, b3, "Local-first preference", 0.75);
    assert!(matches!(judge3.judge("User login auth gate", "", &Value::Null, true).await?, ConfidenceDecision::EscalateToUser { .. }));
    Ok(())
}

#[tokio::test]
async fn workflow_executor_blocked_probe_fix_steps_and_self_pruning() -> Result<()> {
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
    set_executable(&probe_dir.join("adapter"))?;
    let buggy_probe = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    // Run 1: Executor submits Turn-1 plan + update_steps, runs buggy probe, and reports a plain-text blocker to Specifier.
    let llm1 = MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("p1", "plan", r#"{"plan":"Inspect adapter and run habit_buggy_probe."}"#),
            ResponseItem::function_call("st1", "update_steps", r#"{"steps":[{"title":"Verify habit count probe","status":"in_progress"}]}"#),
            ResponseItem::function_call("b0", "bash", r#"{"command":"echo inspect_probe_ok","timeout_sec":10}"#),
        ]),
        MockReply(vec![ResponseItem::function_call("b1", "bash", r#"{"command":"mochi probe run","timeout_sec":30}"#)]),
        MockReply::from("Probe defect: adding 1 habit increments count to 1, but check_after_add expects count==0."),
    ]);

    let mut events1 = Vec::new();
    let mut exec1 = ExecutorLoop::new(&cfg, &llm1, vec![buggy_probe], None)
        .with_readonly_probe_paths(vec![probe_dir.clone()]);
    let out1 = exec1.run("Build habit adapter", &mut |ev| events1.push(ev)).await?;
    assert!(
        matches!(out1, ExecutorOutcome::Blocked { ref message, turns: 3, .. } if message.contains("count==0")),
        "expected Blocked escalation on buggy probe, got {out1:?}"
    );
    assert!(events1.iter().any(|e| matches!(
        e,
        ExecutorEvent::StepsUpdated { steps } if steps.len() == 1 && steps[0].status == StepStatus::InProgress
    )));

    // Specifier fixes the defective Probe expectation to count == 1 and resumes Executor on its persisted transcript.
    write_count_probe_folder(&probe_dir, 1)?;
    let fixed_probe = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    let llm2 = MockLlmClient::new([
        MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"mochi probe run","timeout_sec":30}"#)]),
        MockReply(vec![ResponseItem::function_call("b3", "bash", r#"{"command":"python3 -c \"print('x'*8000)\"","timeout_sec":5}"#)]),
        MockReply(vec![ResponseItem::function_call("mp1", "mark_prunable", r#"{"call_ids":["b3"],"note":"discarded verbose output"}"#)]),
        MockReply(vec![
            ResponseItem::function_call("st2", "update_steps", r#"{"steps":[{"title":"Verify habit count probe","status":"done"}]}"#),
            ResponseItem::function_call("d1", "done", r#"{"summary":"Passed fixed habit_buggy_probe after automatic KV GC."}"#),
        ]),
    ]);

    let mut events2 = Vec::new();
    let mut exec2 = ExecutorLoop::new(&cfg, &llm2, vec![fixed_probe], None)
        .with_readonly_probe_paths(vec![probe_dir]);
    let out2 = exec2.run("Updated probe to expect count==1. Re-run and finish.", &mut |ev| events2.push(ev)).await?;

    assert!(
        matches!(out2, ExecutorOutcome::Passed { turns: 4, self_prunes: 1, .. }),
        "expected Passed with 1 self-prune, got {out2:?}"
    );
    assert!(events2.iter().any(|e| matches!(e, ExecutorEvent::ProbeFinished { passed: true, .. })));
    assert!(events2.iter().any(|e| matches!(e, ExecutorEvent::SelfPruned { .. })));
    for call in llm2.recorded_calls().iter().skip(1) {
        let last_item = call.input.last().unwrap();
        let is_tool_meter = last_item.is_function_call_output()
            && last_item.text().contains("[Turn ")
            && last_item.text().contains("Cost $0.0000");
        let is_pruned_note = last_item.text().contains("[From: System | pruned]");
        assert!(is_tool_meter || is_pruned_note, "unexpected trailing item: {last_item:?}");
    }
    Ok(())
}

#[tokio::test]
async fn workflow_judge_high_stake_escalation_caches_verdict_and_resumes_worktree_wip() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("README.md"), "init\n")?;
    assert!(Command::new("git").args(["add", "."]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let mut cfg = MochiConfig::for_workspace(ws);
    cfg.conversation_id = Some("conv-wip-1".into());
    let taste_dir = cfg.probes_dir().join("taste_probe");
    write_placeholder_probe_rs(&taste_dir, "taste-probe")?;
    write_habit_adapter(&taste_dir.join("adapter"))?;

    let emb = BasisEmbedder;
    let store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    let (backend, clone_calls) = CountingCloneBackend::new();
    let judge: Arc<dyn SubjectiveEvaluator> = Arc::new(CloneJudge::new(store, emb, backend, "Minimal", 0.75));
    let probe = ProbeSpec {
        name: "taste_probe".into(),
        summary: None, context: None, spec_code: String::new(), probe_dir: Some(taste_dir.clone()),
        probe_source_path: Some(taste_dir.join("probe.rs")), probe_binary: None, probe_source_hash: None, constraints: vec![],
        requests: vec![ProbeRequest {
            id: "hero_vibe".into(), spec_code: "judge hero vibe".into(), action: "add".into(),
            payload: serde_json::json!({"name": "hero"}), expected: Value::Null, visibility: CaseVisibility::Public,
            intermediate_cleanup: None, timeout_sec: 5, timeout_ms: None, stake: 9,
            check: CheckKind::Subjective { rubric: "Unseen futuristic neon theme".into(), context: "hero".into() },
        }],
    };

    // Run 1 writes partial_work.txt in its worktree and pauses on Judge escalation;
    // Run 2 resumes the preserved WIP branch and finishes via SpecCache hit!
    let llm = Arc::new(MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("p1", "plan", r#"{"plan":"Write partial work and run taste_probe."}"#),
            ResponseItem::function_call("b1", "bash", r#"{"command":"echo wip_saved > partial_work.txt","timeout_sec":5}"#),
        ]),
        MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"mochi probe run","timeout_sec":30}"#)]),
        MockReply(vec![ResponseItem::function_call("d1", "done", r#"{"summary":"Verified taste via cached user verdict."}"#)]),
    ]));

    let mut pool = ExecutorPool::new(
        cfg.clone(),
        UserSettings::default(),
        Arc::clone(&llm) as Arc<dyn LlmClient>,
        None,
        1,
    )
    .with_evaluator(Some(Arc::clone(&judge)));
    pool.spawn_or_update("taste_probe", probe, taste_dir, "Verify taste".into())?;

    let mut escalated = None;
    let mut preserved = None;
    while let Some(ev) = pool.recv_event().await {
        if let PoolEvent::ExecutorEscalated { probe_name, escalation, preserved_branch, .. } = ev {
            assert_eq!(probe_name, "taste_probe");
            assert_eq!(escalation.probe_name, "taste_probe");
            assert_eq!(escalation.request_id, "hero_vibe");
            assert!(escalation.cache_key.is_some(), "escalated Judge check must include cache_key");
            preserved = preserved_branch;
            escalated = Some(escalation);
        }
    }
    let esc = escalated.expect("expected PoolEvent::ExecutorEscalated");
    assert!(preserved.is_some(), "paused worktree WIP branch must be preserved");
    assert!(!ws.join("partial_work.txt").exists(), "not merged yet while paused");
    assert_eq!(clone_calls.load(Ordering::SeqCst), 1, "Clone called once for initial guess before escalation");

    // User replies naturally -> decider classifies PASS, caches into SpecCache, and resumes ExecutorPool WIP branch!
    let decider = MockLlmClient::new([
        ResponseItem::function_call("dv1", "decide_verdict", r#"{"passed":true,"reasoning":"Looks super crisp"}"#),
    ]);
    let shared_rag: SharedRag = Arc::new(Mutex::new(None));
    let (passed, note, summary) = resolve_judge_escalation(
        &cfg, &UserSettings::default(), &decider, &shared_rag, "conv-wip-1",
        &esc, "Looks super crisp, ship it!", "Matches my Linear vibe",
    ).await;
    assert!(passed && summary.contains("PASS") && note.contains("PASS"));

    assert_eq!(pool.send_message("taste_probe", &note)?, SendOutcome::DeliveredResumed);

    let mut saw_cache_hit = false;
    let mut finished_ok = false;
    while let Some(ev) = pool.recv_event().await {
        match ev {
            PoolEvent::ExecutorEvent { event: ExecutorEvent::ProbeFinished { passed: true, cache_hits: 1, .. }, .. } => {
                saw_cache_hit = true;
            }
            PoolEvent::ExecutorFinished { probe_name, passed: true, merged: true, conflict: None, turns, .. } => {
                assert_eq!(probe_name, "taste_probe");
                assert_eq!(turns, 1, "resumed WIP Executor should finish immediately on done via SpecCache");
                finished_ok = true;
            }
            other => {
                if let PoolEvent::ExecutorFailed { error, .. } = other {
                    panic!("resumed Executor failed unexpectedly: {error}");
                }
            }
        }
    }
    assert!(saw_cache_hit, "resumed Judge verification must hit SpecCache");
    assert!(finished_ok, "resumed WIP Executor must pass and merge cleanly");
    assert_eq!(clone_calls.load(Ordering::SeqCst), 1, "SpecCache PASS must avoid re-calling Clone backend");
    assert_eq!(fs::read_to_string(ws.join("partial_work.txt"))?.trim(), "wip_saved");
    Ok(())
}

#[tokio::test]
async fn workflow_freehand_specifier_hardener_executor_and_self_pruning() -> Result<()> {
    let dir = tempdir()?;
    let mut cfg = MochiConfig::for_workspace(dir.path());
    cfg.extensions_settings.auto_evolve = false;
    let probe_dir = cfg.probes_dir().join("smoke_rs_probe");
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

    let mock = Arc::new(
        MockLlmClient::new(Vec::<MockReply>::new())
            .with_responses_for(":specifier:", [
                // Turn 1: plan + 2 parallel bash calls (one noisy for self-prune test)
                MockReply(vec![
                    ResponseItem::function_call("sp1", "plan", r#"{"plan":"Inspect workspace, author smoke_rs_probe, consult Hardener, and publish."}"#),
                    ResponseItem::function_call("s_ls1", "bash", r#"{"command":"echo inspect_ok","timeout_sec":5}"#),
                    ResponseItem::function_call("s_ls2", "bash", r#"{"command":"python3 -c \"print('parallel_ok ' + 'z'*8000)\"","timeout_sec":5}"#),
                ]),
                // Turn 2: mark noisy output prunable + write probe folder with forbidden Cargo.toml
                MockReply(vec![
                    ResponseItem::function_call("s_mark", "mark_prunable", r#"{"call_ids":["s_ls2"],"note":"parallel check done"}"#),
                    ResponseItem::function_call("s_bad", "bash", serde_json::json!({"command": bad_cmd, "timeout_sec": 10}).to_string()),
                ]),
                // Turn 3 (after automatic KV-cache GC): premature publish_probe BEFORE consulting Hardener -> Gate 2 rejects!
                MockReply::from(ResponseItem::function_call(
                    "s_pub0", "publish_probe",
                    r#"{"probe_name":"smoke_rs_probe","stake":9,"smoke_observed":{"r1":{"ok":true}},"baseline_already_passing":false}"#,
                )),
                // Turn 4: consult Hardener via message_hardener
                MockReply::from(ResponseItem::function_call(
                    "s_hard", "message_hardener",
                    r#"{"message":"Review smoke_rs_probe checking ready.txt via adapter."}"#,
                )),
                // Turn 5: publish_probe with Cargo.toml present -> Gate 4 rejects ("NOT a Cargo crate")!
                MockReply::from(ResponseItem::function_call(
                    "s_pub1", "publish_probe",
                    r#"{"probe_name":"smoke_rs_probe","stake":9,"smoke_observed":{"r1":{"ok":true}},"baseline_already_passing":false}"#,
                )),
                // Turn 6: remove Cargo.toml
                MockReply::from(ResponseItem::function_call(
                    "s_fix", "bash", serde_json::json!({"command": fix_cmd, "timeout_sec": 10}).to_string(),
                )),
                // Turn 7: publish_probe succeeds and immediately spawns worktree Executor!
                MockReply::from(ResponseItem::function_call(
                    "s_pub2", "publish_probe",
                    r#"{"probe_name":"smoke_rs_probe","stake":9,"smoke_observed":{"r1":{"ok":true}},"baseline_already_passing":false}"#,
                )),
                // Turn 8: brief user update while Executor runs in background
                MockReply::from("Published smoke_rs_probe; executor is creating ready.txt."),
                // Turn 9: final confirmation once Executor passes and merges
                MockReply::from("smoke_rs_probe verified and merged cleanly."),
            ])
            .with_responses_for(":hardener:", [
                MockReply::from("Reviewed smoke_rs_probe. Ensure Cargo.toml is removed; baseline falsification looks solid."),
            ])
            .with_responses_for(":executor:", [
                MockReply(vec![
                    ResponseItem::function_call("ep1", "plan", r#"{"plan":"Create ready.txt and verify smoke_rs_probe."}"#),
                    ResponseItem::function_call("eb1", "bash", r#"{"command":"touch ready.txt && mochi probe run","timeout_sec":30}"#),
                ]),
                MockReply::from(ResponseItem::function_call("ed1", "done", r#"{"summary":"Created ready.txt and verified smoke_rs_probe passes."}"#)),
            ]),
    );

    let events: Arc<Mutex<Vec<SpecifierEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_sink = Arc::clone(&events);
    let mut spec = Specifier::new(cfg.clone(), UserSettings::default(), Arc::clone(&mock) as Arc<dyn LlmClient>)?
        .with_event_callback(Arc::new(move |ev| ev_sink.lock().unwrap().push(ev)));

    let mut final_out = spec
        .run_user_message("Create ready.txt and verify it with a zero-dependency Rust probe.", &[])
        .await?;
    while let Some(ev) = spec.wait_next_pool_event().await {
        if let Some(out) = spec.handle_background_event(ev, None).await? {
            final_out = out;
        }
    }

    assert!(final_out.assistant_text.contains("smoke_rs_probe"));
    assert_eq!(final_out.probes_total, 1);
    assert_eq!(final_out.probes_passed, 1);
    assert!(final_out.self_prunes >= 1, "expected automatic KV-cache self-prune");
    assert!(final_out.walkthrough.is_some(), "expected WalkthroughReport after all probes passed");
    assert!(dir.path().join("ready.txt").is_file(), "Executor worktree merge must land ready.txt in workspace");

    let recorded_events = events.lock().unwrap().clone();
    assert!(recorded_events.iter().any(|e| matches!(e, SpecifierEvent::HardenerReply { .. })));
    assert!(recorded_events.iter().any(|e| matches!(e, SpecifierEvent::ProbePublished { probe_name, is_update: false } if probe_name == "smoke_rs_probe")));
    assert!(recorded_events.iter().any(|e| matches!(e, SpecifierEvent::ExecutorFinished { probe_name, passed: true, merged: true, .. } if probe_name == "smoke_rs_probe")));
    assert!(recorded_events.iter().any(|e| matches!(e, SpecifierEvent::WalkthroughReady(_))));

    // Verify Specifier wire contracts: RO bash, [From: User |], parallel bash outputs, Hardener gate, and Cargo.toml rejection
    let spec_calls: Vec<_> = mock
        .recorded_calls()
        .into_iter()
        .filter(|c| c.session_id.as_deref().unwrap_or("").contains(":specifier:"))
        .collect();
    assert!(spec_calls[0].tools.iter().any(|t| t.name == "bash"), "Unified Specifier has RO workspace bash");
    assert!(spec_calls[0].input[0].text().contains("[From: User |"));
    let turn2_in = &spec_calls[1].input;
    assert!(turn2_in.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { call_id, .. } if call_id == "s_ls1")));
    assert!(turn2_in.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { call_id, output } if call_id == "s_ls2" && output.contains("parallel_ok"))));
    assert!(spec_calls[3].input.last().unwrap().text().contains("Consult Hardener"));
    assert!(spec_calls[5].input.last().unwrap().text().contains("NOT a Cargo crate"));

    // Programmatic LivingLedger reconciliation from runtime-managed meta.json
    let ledger = mochi::ledger::LivingLedger::load(cfg.ledger_path())?;
    assert_eq!(ledger.requirements.len(), 1);
    assert_eq!(ledger.requirements[0].id, "smoke-rust-probe");
    assert_eq!(ledger.requirements[0].probe_name.as_deref(), Some("smoke_rs_probe"));
    assert_eq!(ledger.requirements[0].stake, 9);
    assert!(ledger.requirements[0].is_high_stake());
    assert_eq!(ledger.requirements[0].status, mochi::ledger::RequirementStatus::Pass);
    Ok(())
}

#[tokio::test]
async fn workflow_parallel_git_worktree_executors_merge_and_cleanup() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("README.txt"), "base repo\n")?;
    assert!(Command::new("git").args(["add", "README.txt"]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let cfg = MochiConfig::for_workspace(ws);
    let alpha_dir = cfg.probes_dir().join("probe_alpha");
    let beta_dir = cfg.probes_dir().join("probe_beta");
    write_placeholder_probe_rs(&alpha_dir, "probe-alpha")?;
    write_placeholder_probe_rs(&beta_dir, "probe-beta")?;

    let alpha_spec = ProbeSpec {
        name: "probe_alpha".into(), summary: None, context: None, spec_code: String::new(),
        probe_dir: Some(alpha_dir.clone()), probe_source_path: Some(alpha_dir.join("probe.rs")),
        probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![],
    };
    let beta_spec = ProbeSpec {
        name: "probe_beta".into(), summary: None, context: None, spec_code: String::new(),
        probe_dir: Some(beta_dir.clone()), probe_source_path: Some(beta_dir.join("probe.rs")),
        probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![],
    };

    // Per-session deterministic mock queues so both parallel worktree Executors run concurrently with zero FIFO race!
    let llm: Arc<dyn LlmClient> = Arc::new(
        MockLlmClient::new(Vec::<Vec<ResponseItem>>::new())
            .with_responses_for("probe_alpha", [
                vec![
                    ResponseItem::function_call("p1", "plan", r#"{"plan":"Create alpha.txt."}"#),
                    ResponseItem::function_call("b1", "bash", r#"{"command":"echo alpha > alpha.txt","timeout_sec":5}"#),
                ],
                vec![ResponseItem::function_call("d1", "done", r#"{"summary":"alpha done cleanly"}"#)],
            ])
            .with_responses_for("probe_beta", [
                vec![
                    ResponseItem::function_call("p2", "plan", r#"{"plan":"Create beta.txt."}"#),
                    ResponseItem::function_call("b2", "bash", r#"{"command":"echo beta > beta.txt","timeout_sec":5}"#),
                ],
                vec![ResponseItem::function_call("d2", "done", r#"{"summary":"beta done cleanly"}"#)],
            ]),
    );

    let mut pool = ExecutorPool::new(cfg.clone(), UserSettings::default(), llm, None, 2).with_evaluator(None);
    pool.spawn_or_update("probe_alpha", alpha_spec, alpha_dir, "Create alpha.txt".into())?;
    pool.spawn_or_update("probe_beta", beta_spec, beta_dir, "Create beta.txt".into())?;

    let mut finished = Vec::new();
    let mut failed = Vec::new();
    while let Some(ev) = pool.recv_event().await {
        match ev {
            PoolEvent::ExecutorFinished { probe_name, passed, merged, conflict, .. } => {
                finished.push((probe_name, passed, merged, conflict));
            }
            PoolEvent::ExecutorFailed { probe_name, error } => failed.push((probe_name, error)),
            _ => {}
        }
    }
    assert!(failed.is_empty(), "executor failures: {failed:#?}");
    assert_eq!(finished.len(), 2);
    assert!(finished.iter().all(|(_, passed, merged, conflict)| *passed && *merged && conflict.is_none()), "{finished:?}");
    assert!(matches!(pool.finalize_all("Create independent files in parallel worktrees").await?, FinalizeOutcome::Verified(_)));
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
    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join("shared.txt"), "base\n")?;
    assert!(Command::new("git").args(["add", "shared.txt"]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let cfg = MochiConfig::for_workspace(ws);
    let one_dir = cfg.probes_dir().join("probe_one");
    let two_dir = cfg.probes_dir().join("probe_two");
    write_placeholder_probe_rs(&one_dir, "probe-one")?;
    write_placeholder_probe_rs(&two_dir, "probe-two")?;

    let one_spec = ProbeSpec {
        name: "probe_one".into(), summary: None, context: None, spec_code: String::new(),
        probe_dir: Some(one_dir.clone()), probe_source_path: Some(one_dir.join("probe.rs")),
        probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![],
    };
    let two_spec = ProbeSpec {
        name: "probe_two".into(), summary: None, context: None, spec_code: String::new(),
        probe_dir: Some(two_dir.clone()), probe_source_path: Some(two_dir.join("probe.rs")),
        probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![],
    };

    // Both worktrees branch off initial HEAD concurrently (brief sleep guarantees both allocate before either merges)
    // and edit shared.txt -> merge conflict -> finalize_all runs Merger Executor to reconcile both changes!
    let llm = Arc::new(
        MockLlmClient::new(Vec::<Vec<ResponseItem>>::new())
            .with_responses_for("probe_one", [
                vec![
                    ResponseItem::function_call("p1", "plan", r#"{"plan":"Write alpha to shared.txt."}"#),
                    ResponseItem::function_call("b1", "bash", r#"{"command":"sleep 0.25 && echo alpha > shared.txt","timeout_sec":5}"#),
                ],
                vec![ResponseItem::function_call("d1", "done", r#"{"summary":"one done cleanly"}"#)],
            ])
            .with_responses_for("probe_two", [
                vec![
                    ResponseItem::function_call("p2", "plan", r#"{"plan":"Write beta to shared.txt."}"#),
                    ResponseItem::function_call("b2", "bash", r#"{"command":"sleep 0.25 && echo beta > shared.txt","timeout_sec":5}"#),
                ],
                vec![ResponseItem::function_call("d2", "done", r#"{"summary":"two done cleanly"}"#)],
            ])
            .with_responses_for("merger", [
                vec![
                    ResponseItem::function_call("pm", "plan", r#"{"plan":"Reconcile alpha and beta in shared.txt."}"#),
                    ResponseItem::function_call("bm", "bash", r#"{"command":"printf 'alpha\nbeta\n' > shared.txt","timeout_sec":5}"#),
                ],
                vec![ResponseItem::function_call("dm", "done", r#"{"summary":"merged alpha and beta cleanly"}"#)],
            ]),
    );

    let mut pool = ExecutorPool::new(cfg.clone(), UserSettings::default(), Arc::clone(&llm) as Arc<dyn LlmClient>, None, 2)
        .with_evaluator(None);
    pool.spawn_or_update("probe_one", one_spec, one_dir, "Write alpha to shared.txt".into())?;
    pool.spawn_or_update("probe_two", two_spec, two_dir, "Write beta to shared.txt".into())?;

    let mut saw_conflict = false;
    while let Some(ev) = pool.recv_event().await {
        if let PoolEvent::ExecutorFinished { passed: true, merged: false, conflict: Some(_), .. } = ev {
            saw_conflict = true;
        }
    }
    assert!(saw_conflict, "concurrent edits to shared.txt must trigger a merge conflict for Merger Executor");

    let fin = pool.finalize_all("Combine alpha and beta into shared.txt").await?;
    assert!(matches!(fin, FinalizeOutcome::Verified(_)), "Merger Executor must resolve conflict cleanly: {fin:?}");
    let merged_txt = fs::read_to_string(ws.join("shared.txt"))?;
    assert!(merged_txt.contains("alpha") && merged_txt.contains("beta"), "reconciled file missing content: {merged_txt:?}");

    let merger_calls: Vec<_> = llm
        .recorded_calls()
        .into_iter()
        .filter(|c| c.session_id.as_deref().unwrap_or("").contains("merger"))
        .collect();
    assert_eq!(merger_calls.len(), 2, "Merger Executor should run 2 turns");
    assert!(format!("{:?}", merger_calls[0].input).contains("mochi/wip-"), "Merger Executor must receive conflicting wip branch");

    let branches = String::from_utf8_lossy(&Command::new("git").args(["-C", &ws.display().to_string(), "branch"]).output()?.stdout).to_string();
    assert!(!branches.contains("mochi/wip-"), "merged wip branches must be cleaned up, got: {branches}");
    Ok(())
}

#[tokio::test]
async fn workflow_executor_loop_breaker_recovery_and_probe_tamper_fail_closed() -> Result<()> {
    // Part A: RejectedCallBreaker redirects after 3 identical failing bash calls, and a real fix recovers cleanly.
    let dir = tempdir()?;
    let ws = dir.path();
    fs::write(ws.join("answer.txt"), "0\n")?;
    let cfg = MochiConfig::for_workspace(ws);
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("ans_probe");
    fs::create_dir_all(probe_dir.join("public"))?;
    let bin_dir = cfg.cache_dir.join("probe_bins");
    fs::write(
        probe_dir.join("probe.rs"),
        r####"//! @id: ans-probe
//! @summary: Verify answer.txt holds 42
//! @rationale: Loop breaker and tamper fail-closed integration test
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
    set_executable(&probe_dir.join("adapter"))?;
    let probe = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    let llm = MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("p1", "plan", r#"{"plan":"Update answer.txt to 42 and verify ans_probe."}"#),
            ResponseItem::function_call("b1", "bash", r#"{"command":"false","timeout_sec":5}"#),
        ]),
        MockReply(vec![ResponseItem::function_call("b2", "bash", r#"{"command":"false","timeout_sec":5}"#)]),
        MockReply(vec![ResponseItem::function_call("b3", "bash", r#"{"command":"false","timeout_sec":5}"#)]),
        MockReply(vec![ResponseItem::function_call("b4", "bash", r#"{"command":"printf '42\n' > answer.txt && mochi probe run","timeout_sec":30}"#)]),
        MockReply(vec![ResponseItem::function_call("d1", "done", r#"{"summary":"Updated answer.txt to 42 and verified ans_probe passes."}"#)]),
    ]);
    let mut events = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe], None)
        .with_readonly_probe_paths(vec![probe_dir.clone()]);
    let outcome = exec.run("Make answer.txt contain 42", &mut |ev| events.push(ev)).await?;
    assert!(matches!(outcome, ExecutorOutcome::Passed { .. }), "expected Passed after recovering from loop redirect, got {outcome:?}");
    let all_inputs: String = llm.recorded_calls().iter().flat_map(|c| c.input.iter()).map(|it| it.text()).collect::<Vec<_>>().join("\n");
    assert!(
        all_inputs.contains("Same failing `bash` command repeated 3 times"),
        "3rd identical failing bash call must inject RejectedCallBreaker redirect"
    );
    assert_eq!(fs::read_to_string(ws.join("answer.txt"))?.trim(), "42");

    // Part B: ProbeTamperError must fail closed inside ExecutorLoop (never swallowed into bash output or soft done rejection)!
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

    // Tamper probe.rs right before `done` (simulating out-of-band tamper): `ExecutorLoop` MUST propagate `ProbeTamperError` as `Err`!
    let pdir2_hook = pdir2.clone();
    struct TamperingMock {
        calls: AtomicUsize,
        pdir: PathBuf,
    }
    #[async_trait]
    impl LlmClient for TamperingMock {
        async fn respond(&self, _req: mochi::llm::ResponseRequest<'_>) -> Result<mochi::llm::ModelResponse> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            let output = match n {
                0 => vec![
                    ResponseItem::function_call("p1", "plan", r#"{"plan":"Verify probe integrity."}"#),
                    ResponseItem::function_call("b1", "bash", r#"{"command":"echo ok","timeout_sec":5}"#),
                ],
                _ => {
                    let _ = fs::write(self.pdir.join("probe.rs"), "// TAMPERED\nfn main() {}\n");
                    vec![ResponseItem::function_call("d1", "done", r#"{"summary":"Attempting done after unauthorized probe tamper."}"#)]
                }
            };
            Ok(mochi::llm::ModelResponse {
                output, input_tokens: 50, output_tokens: 20, cached_tokens: 0, reasoning_tokens: 0,
                cost_usd: 0.0, incomplete_reason: None, model: String::new(), routed_model: None,
            })
        }
        async fn decide_batch(
            &self, _model: &str, _state: Value, questions: &[mochi::llm::DecisionChoice<'_>], _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), 0.99)).collect())))
        }
    }
    let t_llm = TamperingMock { calls: AtomicUsize::new(0), pdir: pdir2_hook };
    let mut exec2 = ExecutorLoop::new(&cfg2, &t_llm, vec![probe2], None)
        .with_readonly_probe_paths(vec![pdir2]);
    let tamper_err = exec2.run("Verify tamper fail-closed", &mut |_| {}).await.expect_err("unauthorized probe tamper MUST fail closed");
    assert!(
        tamper_err.downcast_ref::<ProbeTamperError>().is_some()
            || tamper_err.to_string().contains("tampered with read-only probe"),
        "expected ProbeTamperError, got: {tamper_err:#}"
    );
    Ok(())
}
