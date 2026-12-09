use anyhow::Result;
use async_trait::async_trait;
use mochi::cache::SpecCache;
use mochi::circuit::{Appeal, AppealResolution, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator};
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision};
use mochi::config::MochiConfig;
use mochi::executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome};
use mochi::llm::{LlmClient, MockLlmClient, OpenRouterClient};
use mochi::probe::{
    CheckKind, CleanupCommand, DeterministicRule, ProbeRequest, ProbeRunner, ProbeSpec,
};
use mochi::rag::{Embedder, RagStore};
use serde_json::Value;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use tempfile::tempdir;

struct DeterministicEmbedder;

impl Embedder for DeterministicEmbedder {
    fn dim(&self) -> usize {
        4
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let s = t.to_lowercase();
                let mut v = vec![0.0_f32; 4];
                if s.contains("minimal") || s.contains("linear") || s.contains("habit") {
                    v[0] += 1.0;
                }
                if s.contains("auth") || s.contains("login") {
                    v[1] += 1.0;
                }
                if s.contains("heatmap") || s.contains("streak") {
                    v[2] += 1.0;
                }
                if v.iter().all(|&x| x == 0.0) {
                    v[3] = 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / norm).collect()
            })
            .collect())
    }
}

struct CountingCloneBackend {
    calls: AtomicUsize,
}

#[async_trait]
impl CloneBackend for CountingCloneBackend {
    async fn predict(&self, _system: &str, _user: &str) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(r#"{"passed":true,"reasoning":"matches user taste"}"#.into())
    }
}

struct BugFixingSpecifier {
    appeals_seen: AtomicUsize,
}

#[async_trait]
impl SpecifierAdjudicator for BugFixingSpecifier {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        self.appeals_seen.fetch_add(1, Ordering::SeqCst);
        assert_eq!(appeal.request_id, "check_after_add");
        Ok(AppealResolution::ProbeFixed {
            updated_spec_code: "assert len(tasks) == 1".into(),
            explanation: "Adding 1 habit makes count == 1, not 0".into(),
            updated_check: Some(serde_json::json!({
                "kind": "deterministic",
                "rule": { "type": "field_equals", "pointer": "/count", "expected": 1 }
            })),
        })
    }

    async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
        Ok(ElaborationResponse {
            clarification: format!("Clarified {}", req.request_id),
        })
    }
}

#[tokio::test]
async fn integration_probe_state_cleanup_and_blake3_cache_with_rag_judge() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let adapter_path = dir.path().join("adapter.py");
    fs::write(
        &adapter_path,
        r#"
import json, sys
items = []
for line in sys.stdin:
    req = json.loads(line)
    sys.stderr.write("STDERR_NOISE_" * 20 + "\n")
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
    act = req.get("action")
    if act == "add":
        items.append(req["payload"]["name"])
    print(json.dumps({"id": req["id"], "ok": True, "output": {"items": list(items), "count": len(items)}, "metadata": {"rv": 1}}), flush=True)
"#,
    )?;

    let emb = DeterministicEmbedder;
    let mut store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    store.add_example(
        &emb,
        "Minimal linear habit layout",
        "PASS",
        "Crisp single-column layout",
        "seed",
    )?;
    let backend = CountingCloneBackend {
        calls: AtomicUsize::new(0),
    };
    let judge = CloneJudge::new(store, emb, backend, "Likes minimalism", 0.75);
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?);

    let mut spec = ProbeSpec {
        name: "habit_e2e".into(),
        adapter_cmd: vec![
            "python3".into(),
            "-u".into(),
            adapter_path.display().to_string(),
        ],
        resource_version: "v1".into(),
        requests: vec![
            ProbeRequest {
                id: "s1".into(),
                spec_code: "add hydrate".into(),
                action: "add".into(),
                payload: serde_json::json!({"name": "hydrate"}),
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/items".into(),
                        expected: serde_json::json!(["hydrate"]),
                    },
                },
            },
            ProbeRequest {
                id: "s2".into(),
                spec_code: "stateful read + cleanup".into(),
                action: "add".into(),
                payload: serde_json::json!({"name": "read"}),
                intermediate_cleanup: Some(CleanupCommand {
                    action: "reset".into(),
                    payload: Value::Null,
                }),
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/items".into(),
                        expected: serde_json::json!(["hydrate", "read"]),
                    },
                },
            },
            ProbeRequest {
                id: "s3_post_cleanup_judge".into(),
                spec_code: "post cleanup minimal layout".into(),
                action: "add".into(),
                payload: serde_json::json!({"name": "walk"}),
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: true,
                check: CheckKind::Subjective {
                    rubric: "Minimal linear habit layout".into(),
                    context: "only walk should exist after intermediate cleanup".into(),
                },
            },
        ],
    };

    let r1 = runner.run(&spec, Some(&judge)).await?;
    assert!(r1.all_passed());
    assert_eq!(r1.cache_hits, 0);

    let r2 = runner.run(&spec, Some(&judge)).await?;
    assert!(r2.all_passed());
    assert_eq!(r2.cache_hits, 3);

    spec.resource_version = "v2".into();
    let r3 = runner.run(&spec, Some(&judge)).await?;
    assert!(r3.all_passed());
    assert_eq!(r3.cache_hits, 0);
    Ok(())
}

#[tokio::test]
async fn integration_rag_escalation_feedback_and_contradiction_detection() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let emb = DeterministicEmbedder;
    let store = RagStore::open(cfg.rag_db_path(), emb.dim())?;
    let judge = CloneJudge::new(
        store,
        emb,
        CountingCloneBackend {
            calls: AtomicUsize::new(0),
        },
        "Local-first preference",
        0.75,
    );

    // 1. Unseen high-stake topic escalates.
    let first = judge
        .judge("Require user login auth screen", "", &Value::Null, true)
        .await?;
    assert!(matches!(first, ConfidenceDecision::EscalateToUser { .. }));

    // 2. User answers -> stored in sqlite-vec RAG + clone_training.jsonl.
    judge
        .record_user_verdict(
            "Require user login auth screen",
            "FAIL",
            "Local-first CLI requires zero login wall",
            cfg.training_jsonl_path(),
        )
        .await?;
    assert!(cfg.training_jsonl_path().exists());

    // 3. Similar topic is now trusted.
    let second = judge
        .judge("Add login auth modal", "", &Value::Null, true)
        .await?;
    assert!(matches!(second, ConfidenceDecision::TrustedVerdict { .. }));

    // 4. Conflicting user verdict drops confidence back below threshold -> re-escalates.
    judge
        .record_user_verdict(
            "Add login auth screen for sync",
            "PASS",
            "Sync mode needs auth",
            cfg.training_jsonl_path(),
        )
        .await?;
    let third = judge
        .judge("User login auth gate", "", &Value::Null, true)
        .await?;
    assert!(matches!(third, ConfidenceDecision::EscalateToUser { .. }));
    Ok(())
}

#[tokio::test]
async fn integration_executor_loop_three_fails_appeal_specifier_fix_and_pass() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let probe_file = dir.path().join("habit_probe.json");
    let adapter_path = dir.path().join("adapter.py");

    // Buggy Probe expects count == 0 after adding 1 habit; Executor's Adapter is actually right (count == 1).
    let probe = ProbeSpec {
        name: "habit_buggy_probe".into(),
        adapter_cmd: vec![
            "python3".into(),
            "-u".into(),
            adapter_path.display().to_string(),
        ],
        resource_version: "v1".into(),
        requests: vec![ProbeRequest {
            id: "check_after_add".into(),
            spec_code: "assert count == 0".into(),
            action: "add".into(),
            payload: serde_json::json!({"name": "hydrate"}),
            intermediate_cleanup: None,
            timeout_sec: 5,
            timeout_ms: None,
            high_stake: false,
            check: CheckKind::Deterministic {
                rule: DeterministicRule::FieldEquals {
                    pointer: "/count".into(),
                    expected: serde_json::json!(0),
                },
            },
        }],
    };
    fs::write(&probe_file, serde_json::to_string_pretty(&probe)?)?;

    let llm = MockLlmClient::new([
        // Turn 1: Freehand bash writes a real Python stdio adapter in workspace.
        r#"{"action":"bash","command":"cat <<'EOF' > adapter.py\nimport json, sys\ncount = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get('op') == 'finalize':\n        count = 0\n        print(json.dumps({'id': req['id'], 'ok': True, 'output': {'reset': True}, 'metadata': {}}), flush=True)\n        break\n    if req.get('action') == 'add':\n        count += 1\n    print(json.dumps({'id': req['id'], 'ok': True, 'output': {'count': count}, 'metadata': {}}), flush=True)\nEOF","timeout_sec":10}"#,
        // Turns 2, 3, 4: Run probe 3 times -> triggers 3-fail Circuit Breaker.
        r#"{"action":"run_probes"}"#,
        r#"{"action":"run_probes"}"#,
        r#"{"action":"run_probes"}"#,
        // Turn 5: First tries an invalid executor-fault appeal (guardrail rejects!).
        r#"{"action":"submit_appeal","appeal":{"probe_name":"habit_buggy_probe","request_id":"check_after_add","is_executor_fault":true,"flaw_description":"my bug","tried_and_failed":["retry"],"logical_proof":"my code failed"}}"#,
        // Turn 6: Submits valid logical appeal -> Specifier fixes Probe check to count == 1.
        r#"{"action":"submit_appeal","appeal":{"probe_name":"habit_buggy_probe","request_id":"check_after_add","is_executor_fault":false,"flaw_description":"Probe expects count==0 immediately after adding 1 item","tried_and_failed":["Verified adapter increments count cleanly on add"],"logical_proof":"Adding 1 item to empty state implies count == 1, contradicting expected count == 0"}}"#,
        // Turn 7: Re-runs fixed Probe -> PASS!
        r#"{"action":"run_probes"}"#,
        // Turn 8: Done.
        r#"{"action":"done","summary":"Built adapter, resolved contradictory probe via Circuit Breaker appeal, and passed all probes"}"#,
    ]);

    let specifier = BugFixingSpecifier {
        appeals_seen: AtomicUsize::new(0),
    };
    let mut events = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe], None, &specifier)
        .with_readonly_probe_paths(vec![probe_file]);

    let outcome = exec
        .run("Build habit adapter", &mut |ev| events.push(ev))
        .await?;

    assert!(matches!(outcome, ExecutorOutcome::Done { turns: 8, .. }));
    assert_eq!(specifier.appeals_seen.load(Ordering::SeqCst), 1);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ExecutorEvent::CircuitTripped { streak: 3, .. }))
    );
    assert!(events.iter().any(
        |e| matches!(e, ExecutorEvent::AppealResolved { summary } if summary.contains("ProbeFixed"))
    ));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ExecutorEvent::ProbeFinished { passed: true, .. }))
    );

    // Every LLM turn received the [Turn | Context | Cost | Time] resource meter.
    for call in llm.recorded_calls().iter().skip(1) {
        let last_user = call.messages.last().unwrap().content.as_str();
        assert!(last_user.contains("[Turn "));
        assert!(last_user.contains("Cost $0.0000"));
    }
    Ok(())
}

#[tokio::test]
async fn integration_paid_model_guardrail_blocks_before_http() {
    let client = OpenRouterClient::new("fake-key");
    let res = client
        .chat(
            "openai/gpt-4o",
            &[mochi::llm::ChatMessage::user("hello")],
            Some(8),
        )
        .await;
    assert!(res.is_err());
    assert!(res.unwrap_err().to_string().contains(":free"));
}
