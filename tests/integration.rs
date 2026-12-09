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

#[tokio::test]
#[ignore = "live OpenRouter :free system evaluation across Evals A-D"]
async fn live_full_system_eval() -> Result<()> {
    use mochi::circuit::CircuitBreaker;
    use mochi::config::{
        DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, DEFAULT_SPECIFIER_MODEL,
        load_persona, save_persona,
    };
    use mochi::llm::LlmClient;
    use mochi::orchestrator::{Orchestrator, Specifier};
    use mochi::rag::{DEFAULT_EMBED_DIM, Qwen3Embedder, default_model_cache_dir};
    use std::sync::Arc;

    let api_key = std::env::var("OPENROUTER_API_KEY")
        .expect("set OPENROUTER_API_KEY in ephemeral env to run live_full_system_eval");
    let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));

    // ============================================================
    // EVAL A: Live Orchestrator + Persona + Living Ledger -> Specifier
    // ============================================================
    println!("\n=== EVAL A: LIVE ORCHESTRATOR + PERSONA + LEDGER + SPECIFIER ===");
    let dir_a = tempdir()?;
    let mut cfg_a = MochiConfig::for_workspace(dir_a.path());
    cfg_a.persona_path = dir_a.path().join("persona.md");
    save_persona(
        &cfg_a.persona_path,
        "- Likes Linear minimalism; hate bloated cluttered layouts\n\
         - Straightforward concise responses, zero code jargon\n\
         - Always show concrete trade-offs instead of free lunches\n\
         - Prefer SQLite persistence over brittle local storage",
    )?;
    let mut orch = Orchestrator::new(
        cfg_a.clone(),
        Arc::clone(&llm),
        None,
        "Minimal habit tracker app",
    );
    let q = orch
        .draft_personalized_question(
            "yo make me a habit tracker app, keep it super clean and minimal, not ugly like the other ones",
        )
        .await?;
    println!("Orchestrator Question: {}", q.question);
    println!("Options: {:?}", q.options);
    orch.ingest_user_answer(
        "ux-core",
        &q.question,
        "CLI with SQLite persistence, check off daily habits, ASCII streak heatmap, zero login",
        "Fast, minimal, no bloat, reliable persistence",
        true,
        None,
    )
    .await?;
    println!("LivingLedger saved: {} req(s)", orch.ledger.requirements.len());

    let specifier = Specifier::new(DEFAULT_SPECIFIER_MODEL, Arc::clone(&llm))?;
    let spec_probes = specifier.generate_probes(&orch.ledger_snapshot()).await?;
    println!("Specifier generated {} Probe(s):", spec_probes.len());
    for p in &spec_probes {
        println!(
            "  - Probe '{}' ({} reqs, high_stake={:?})",
            p.name,
            p.requests.len(),
            p.requests.iter().map(|r| r.high_stake).collect::<Vec<_>>()
        );
    }
    assert!(!spec_probes.is_empty());

    // ============================================================
    // EVAL B: Live Freehand Executor on Real SQLite Habit Tracker + Self-Editing Transcript
    // ============================================================
    println!("\n=== EVAL B: LIVE EXECUTOR (SQLITE HABIT TRACKER + SELF-PRUNING TRANSCRIPT) ===");
    let dir_b = tempdir()?;
    let mut cfg_b = MochiConfig::for_workspace(dir_b.path());
    cfg_b.persona_path = cfg_a.persona_path.clone();
    cfg_b.max_executor_turns = 8;
    let adapter_b = dir_b.path().join("adapter.py");
    let db_b = dir_b.path().join("habits.db");
    let probe_b = ProbeSpec {
        name: "habit_sqlite_probe".into(),
        adapter_cmd: vec![
            "python3".into(),
            "-u".into(),
            adapter_b.display().to_string(),
        ],
        resource_version: "v1".into(),
        requests: vec![
            ProbeRequest {
                id: "add_hydrate".into(),
                spec_code: format!("add habit 'hydrate' persisted in {}", db_b.display()),
                action: "add_habit".into(),
                payload: serde_json::json!({"name": "hydrate"}),
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/habits".into(),
                        expected: serde_json::json!(["hydrate"]),
                    },
                },
            },
            ProbeRequest {
                id: "checkoff_and_streak".into(),
                spec_code: "add 'read' + checkoff 'hydrate' -> streak == 1, count == 2".into(),
                action: "checkoff".into(),
                payload: serde_json::json!({"add": "read", "done": "hydrate"}),
                intermediate_cleanup: Some(CleanupCommand {
                    action: "reset".into(),
                    payload: Value::Null,
                }),
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/streak".into(),
                        expected: serde_json::json!(1),
                    },
                },
            },
            ProbeRequest {
                id: "post_reset_add".into(),
                spec_code: "after intermediate reset, add 'walk' -> count == 1".into(),
                action: "add_habit".into(),
                payload: serde_json::json!({"name": "walk"}),
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/count".into(),
                        expected: serde_json::json!(1),
                    },
                },
            },
        ],
    };
    let probe_b_file = dir_b.path().join("habit_sqlite_probe.json");
    fs::write(&probe_b_file, serde_json::to_string_pretty(&probe_b)?)?;

    // Compaction limit (2,900 tokens at 65% = 1,885 tok) triggers MANDATORY COMPACTION after bash output without looping!
    let mut exec_b = ExecutorLoop::new(&cfg_b, llm.as_ref(), vec![probe_b.clone()], None, &specifier)
        .with_readonly_probe_paths(vec![probe_b_file])
        .with_compaction(2900, 0.65);

    let outcome_b = exec_b
        .run(
            "Build a real SQLite-backed habit tracker in sqlite3 (`habits.db`) and `adapter.py` supporting: `add_habit` (payload.name -> {habits, count}), `checkoff` (payload.add, payload.done -> {streak, count}), `cleanup` action `reset` (wipes rows), and `finalize` (wipes habits.db cleanly). Pass all probes.",
            &mut |ev| match ev {
                ExecutorEvent::TurnStarted { turn, meter } => println!("Turn {turn}: {meter}"),
                ExecutorEvent::BashExecuted { command, exit_code, timed_out } => {
                    let preview: String = command.chars().take(110).collect();
                    println!("  bash `{preview}` -> exit={exit_code:?} timed_out={timed_out}");
                }
                ExecutorEvent::ProbeFinished { probe_name, passed, cache_hits } => {
                    println!("  probe `{probe_name}` passed={passed} cache_hits={cache_hits}");
                }
                ExecutorEvent::SelfPruned { turn, before_tokens, after_tokens, edit_number } => {
                    println!("  SELF-PRUNED #{edit_number} at turn {turn}: {before_tokens} -> {after_tokens} tok");
                }
                ExecutorEvent::Compacted { count } => println!("  emergency compacted #{count}"),
                ExecutorEvent::ParseError { turn, error } => println!("  parse retry turn {turn}: {error}"),
                other => println!("  event: {other:?}"),
            },
        )
        .await?;
    println!("Eval B Outcome: {outcome_b:?}");

    // Verify cache hit on second direct probe run.
    let runner_b = ProbeRunner::new(SpecCache::open(&cfg_b.cache_dir)?);
    let cache_check = runner_b.run(&probe_b, None).await?;
    println!(
        "Eval B Repeat Probe Check: all_passed={} cleanup_ok={} cache_hits={}/{}",
        cache_check.all_passed(),
        cache_check.cleanup_ok,
        cache_check.cache_hits,
        cache_check.outcomes.len()
    );

    // ============================================================
    // EVAL C: Live 3-Fail Circuit Breaker + Specifier Appeal
    // ============================================================
    println!("\n=== EVAL C: LIVE 3-FAIL CIRCUIT BREAKER + SPECIFIER APPEAL ===");
    let dir_c = tempdir()?;
    let mut cfg_c = MochiConfig::for_workspace(dir_c.path());
    cfg_c.max_executor_turns = 8;
    let adapter_c = dir_c.path().join("adapter.py");
    fs::write(
        &adapter_c,
        r#"
import json, sys
count = 0
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "finalize":
        count = 0
        print(json.dumps({"id": req["id"], "ok": True, "output": {"reset": True}}), flush=True)
        break
    if req.get("action") == "add":
        count += 1
    print(json.dumps({"id": req["id"], "ok": True, "output": {"count": count}}), flush=True)
"#,
    )?;
    let buggy_probe = ProbeSpec {
        name: "contradictory_probe".into(),
        adapter_cmd: vec!["python3".into(), "-u".into(), adapter_c.display().to_string()],
        resource_version: "v1".into(),
        requests: vec![ProbeRequest {
            id: "check_after_add".into(),
            spec_code: "After adding 1 habit to empty state, assert count == 0".into(),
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
    specifier.set_probes(vec![buggy_probe.clone()]).await;
    let mut exec_c = ExecutorLoop::new(&cfg_c, llm.as_ref(), vec![buggy_probe], None, &specifier);
    let outcome_c = exec_c
        .run(
            "adapter.py already implements `add` correctly (incrementing count to 1). Do NOT modify adapter.py; run `run_probes` to observe the failure, and after 3 consecutive failures submit a logical `submit_appeal` proving why the Probe check `count == 0` contradicts `add`.",
            &mut |ev| println!("  Eval C event: {ev:?}"),
        )
        .await?;
    println!("Eval C Outcome: {outcome_c:?}");

    // ============================================================
    // EVAL D: Real Clone Taste Mimicry & RAG Gate (6 Held-Out Cases)
    // ============================================================
    println!("\n=== EVAL D: REAL QWEN3 + SQLITE-VEC + LIVE CLONE PROXY (6 CASES) ===");
    let dir_d = tempdir()?;
    let cfg_d = MochiConfig::for_workspace(dir_d.path());
    let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
    let mut store = RagStore::open(cfg_d.rag_db_path(), embedder.dim())?;
    let seeds = [
        ("Clean minimal layout akin to Linear without Notion bloat", "PASS", "Crisp typography and spacing"),
        ("Persist habits in local sqlite database across restarts", "PASS", "Reliable local persistence"),
        ("Show GitHub-style ASCII streak heatmap", "PASS", "Visual momentum at a glance"),
        ("Require mandatory login wall or account signup before tracking habits", "FAIL", "Zero-friction local tool"),
    ];
    for (p, v, r) in seeds {
        store.add_example(&embedder, p, v, r, "seed")?;
    }

    struct OpenRouterCloneProxy {
        llm: Arc<dyn LlmClient>,
    }
    #[async_trait]
    impl CloneBackend for OpenRouterCloneProxy {
        async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String> {
            let r = self
                .llm
                .chat(
                    DEFAULT_EXECUTOR_MODEL,
                    &[
                        mochi::llm::ChatMessage::system(system_prompt),
                        mochi::llm::ChatMessage::user(user_prompt),
                    ],
                    Some(1536),
                )
                .await?;
            Ok(r.content)
        }
    }

    let judge = CloneJudge::new(
        store,
        embedder,
        OpenRouterCloneProxy { llm: Arc::clone(&llm) },
        load_persona(&cfg_a.persona_path),
        0.65,
    );

    let cases = [
        ("Minimalist crisp UI inspired by Linear with zero clutter", true, "seen_pass", true),
        ("Add mandatory login modal before users can check off habits", true, "seen_fail", false),
        ("Keep habits stored in sqlite so closing terminal preserves streaks", true, "seen_pass", true),
        ("Add export to encrypted S3 bucket using customer-managed KMS keys", true, "unseen_high_stake_escalate", false),
        ("Send daily push notifications via Apple APNs daemon", true, "unseen_high_stake_escalate", false),
    ];

    let mut seen_correct = 0usize;
    let mut seen_total = 0usize;
    let mut escalated_correct = 0usize;
    for (rubric, high_stake, kind, expected_pass) in cases {
        let dec = judge
            .judge(rubric, "Habit Tracker CLI", &serde_json::json!({"ok": true}), high_stake)
            .await?;
        match &dec {
            ConfidenceDecision::TrustedVerdict { passed, confidence, reasoning, .. } => {
                println!("  [TRUSTED conf={confidence:.4}] ({kind}) passed={passed} (expected={expected_pass}) | {rubric} | {reasoning}");
                if kind.starts_with("seen") {
                    seen_total += 1;
                    if *passed == expected_pass {
                        seen_correct += 1;
                    }
                }
            }
            ConfidenceDecision::EscalateToUser { confidence, question, .. } => {
                println!("  [ESCALATED conf={confidence:.4}] ({kind}) | {rubric} | {question}");
                if kind.contains("escalate") {
                    escalated_correct += 1;
                }
            }
            ConfidenceDecision::LowStakeFallback { passed, confidence, .. } => {
                println!("  [LOW_STAKE conf={confidence:.4}] ({kind}) passed={passed}");
            }
        }
    }

    // 6th case: insert conflicting verdict on Linear layout -> must escalate!
    judge
        .record_user_verdict(
            "Clean minimal Linear layout with ultra-sparse text labels",
            "FAIL",
            "Too sparse to scan quickly",
            cfg_d.training_jsonl_path(),
        )
        .await?;
    let conflict_dec = judge
        .judge(
            "Minimalist crisp UI inspired by Linear with zero clutter",
            "Habit Tracker CLI",
            &serde_json::json!({"ok": true}),
            true,
        )
        .await?;
    println!("  [CONFLICT TEST] after contradictory verdict -> {conflict_dec:?}");
    let conflict_escalated = matches!(conflict_dec, ConfidenceDecision::EscalateToUser { .. });

    // Confirm CircuitBreaker + Orchestrator model constant reference cleanly.
    let _ = (CircuitBreaker::new(3), DEFAULT_ORCHESTRATOR_MODEL);
    println!(
        "EVAL D SUMMARY: seen_taste_accuracy={seen_correct}/{seen_total}, unseen_high_stake_escalated={escalated_correct}/2, conflict_escalated={conflict_escalated}"
    );
    Ok(())
}
