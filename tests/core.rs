mod common;

use anyhow::Result;
use async_trait::async_trait;
use common::BasisEmbedder;
use crossterm::event::{KeyCode, KeyModifiers};
use mochi::cache::{CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code, now_unix_secs};
use mochi::circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator};
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision, parse_clone_verdict};
use mochi::config::{DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, MochiConfig, UserSettings, load_persona, mask_api_key, save_persona, validate_model_id};
use mochi::embedder::Embedder;
use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
use mochi::llm::{ChatMessage, LlmClient, MockLlmClient, OpenRouterClient, ResourceMeter};
use mochi::orchestrator::Orchestrator;
use mochi::probe::{DeterministicRule, eval_deterministic};
use mochi::prompts::{executor_system_prompt, extract_json_value, orchestrator_draft_prompt, strip_think_tags};
use mochi::rag::RagStore;
use mochi::shell::{run_bash, run_bash_ms, snapshot_probe_hashes, truncate_head_tail, verify_probe_hashes};
use mochi::specifier::Specifier;
use mochi::transcript::Transcript;
use mochi::tui_state::{AppState, PaneFocus, UiCommand};
use std::fs;
use std::sync::{Arc, Mutex};
use tempfile::tempdir;

#[test]
fn config_allows_any_openrouter_model_and_rejects_empty() {
    assert!(validate_model_id(DEFAULT_ORCHESTRATOR_MODEL).is_ok());
    assert!(validate_model_id("anthropic/claude-sonnet-4").is_ok());
    assert!(validate_model_id("openai/gpt-4.1").is_ok());
    assert!(validate_model_id("qwen/qwen3-coder").is_ok());
    assert!(validate_model_id("").is_err());
    assert!(validate_model_id("   ").is_err());
    assert!(validate_model_id("bad model with spaces").is_err());

    let s = UserSettings {
        orchestrator_model: "anthropic/claude-sonnet-4".into(),
        specifier_model: "openai/gpt-4.1".into(),
        executor_model: "qwen/qwen3-coder".into(),
        ..UserSettings::default()
    };
    assert!(s.validate().is_ok());
}

#[test]
fn config_global_user_store_and_workspace_isolation() -> Result<()> {
    let ws = tempdir()?;
    let mut cfg = MochiConfig::for_workspace(ws.path());
    assert_eq!(cfg.rag_db_path(), ws.path().join(".mochi/rag.db"));
    assert_eq!(cfg.rag_index_path(), ws.path().join(".mochi/rag.usearch"));

    cfg = cfg.with_global_user_store();
    assert!(cfg.rag_db_path().ends_with("rag.db"));
    assert!(cfg.rag_index_path().ends_with("rag.usearch"));
    assert_eq!(cfg.rag_db_path().parent(), Some(UserSettings::data_dir().as_path()));

    let cfg_path = ws.path().join("cfg.json");
    let persona_path = ws.path().join("persona.md");
    let s = UserSettings { openrouter_api_key: Some("sk-or-v1-secretkey9876".into()), ..UserSettings::default() };
    s.save_to(&cfg_path)?;
    let loaded = UserSettings::load_from(&cfg_path)?;
    assert_eq!(loaded.resolve_api_key().as_deref(), Some("sk-or-v1-secretkey9876"));
    assert_eq!(mask_api_key("sk-or-v1-secretkey9876"), "sk-or-v1...9876");

    save_persona(&persona_path, "- Minimalist\n- Show trade-offs")?;
    assert!(load_persona(&persona_path).contains("Minimalist"));
    Ok(())
}

#[tokio::test]
async fn llm_resource_meter_tracks_cost_and_client_accepts_paid_models() -> Result<()> {
    let mock = MockLlmClient::new([r#"{"ok":true}"#]);
    let resp = mock.chat("anthropic/claude-sonnet-4", &[ChatMessage::user("hi")], Some(32)).await?;
    assert_eq!(resp.model, "anthropic/claude-sonnet-4");
    assert_eq!(mock.recorded_calls().len(), 1);

    let client = OpenRouterClient::new("");
    let err = client.chat("openai/gpt-4.1", &[ChatMessage::user("hi")], Some(8)).await.unwrap_err();
    assert!(err.to_string().contains("OPENROUTER_API_KEY is empty"));

    let mut meter = ResourceMeter::new(20, 1_000_000);
    meter.turn = 2;
    meter.context_tokens = 4_210;
    meter.add_cost(0.0125);
    assert!(meter.format().contains("Cost $0.0125"));
    assert!(meter.format().contains("4,210/1,000,000"));
    Ok(())
}

#[test]
fn ledger_and_cache_canonical_and_in_ram() -> Result<()> {
    let dir = tempdir()?;
    let mut ledger = LivingLedger::new("Habit tracker");
    ledger.upsert(Requirement {
        id: "r1".into(), summary: "Streaks".into(), rationale: "Core".into(),
        context: "Minimal".into(), high_stake: true, status: RequirementStatus::Pending, probe_name: None,
    });
    assert!(ledger.set_status("r1", RequirementStatus::Pass));
    ledger.save(dir.path().join("ledger.json"))?;
    assert_eq!(LivingLedger::load(dir.path().join("ledger.json"))?.requirements.len(), 1);

    let j1 = serde_json::json!({"b": 2, "a": {"y": true, "x": 1}});
    let j2 = serde_json::json!({"a": {"x": 1, "y": true}, "b": 2});
    assert_eq!(canonicalize_json(&j1), canonicalize_json(&j2));

    let k1 = compute_hash(&CacheKeyInput {
        probe_code: &normalize_spec_code("assert  ok == true"),
        stdin: &canonicalize_json(&j1), stdout: "ok", metadata: "v1",
    });
    let k2 = compute_hash(&CacheKeyInput {
        probe_code: &normalize_spec_code("assert ok == true"),
        stdin: &canonicalize_json(&j2), stdout: "ok", metadata: "v1",
    });
    assert_eq!(k1, k2);

    let cache = SpecCache::open(dir.path().join(".spec_cache"))?;
    cache.put(&CacheEntry { key_hash: k1.clone(), passed: true, summary: "ok".into(), judge_confidence: None, cached_at_unix: now_unix_secs() })?;
    let hit = cache.get(&k1)?.expect("cache hit");
    assert!(hit.passed);
    assert_eq!(cache.count()?, 1);
    Ok(())
}

#[test]
fn prompts_strip_think_and_deterministic_eval() -> Result<()> {
    assert_eq!(strip_think_tags("a<think>b</think>c"), "ac");
    let v = extract_json_value("<think>hmm</think>\n```json\n[1,2]\n```")?;
    assert_eq!(v.as_array().map(|a| a.len()), Some(2));
    assert!(orchestrator_draft_prompt("Linear").contains("trade-offs"));
    assert!(executor_system_prompt("Linear", "[]").contains("transcript.jsonl"));

    let out = serde_json::json!({"items": ["a"], "status": "ok"});
    assert!(eval_deterministic(&DeterministicRule::OkOnly, &out).0);
    assert!(eval_deterministic(&DeterministicRule::FieldEquals { pointer: "/status".into(), expected: "ok".into() }, &out).0);
    assert!(!eval_deterministic(&DeterministicRule::Contains { substring: "missing".into() }, &out).0);
    Ok(())
}

struct RecordingClone { seen_prompts: Mutex<Vec<String>> }
#[async_trait]
impl CloneBackend for RecordingClone {
    async fn predict(&self, _sys: &str, user_prompt: &str) -> Result<String> {
        self.seen_prompts.lock().unwrap().push(user_prompt.to_string());
        Ok("I hate Notion bloat and want single-screen Linear minimalism.".into())
    }
}

#[tokio::test]
async fn orchestrator_two_step_clone_personalization_and_multi_turn_history() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let llm = Arc::new(MockLlmClient::new([
        r#"{"question":"What parts of Notion feel cluttered for your workflow?","options":["Nested databases","Sidebars"],"multi_select":true,"allow_custom":true,"ledger_updates":[{"id":"ux-1","summary":"Minimal UI","rationale":"User avoids bloat","context":"not like Notion","high_stake":true}]}"#,
        r#"{"question":"I remember you dislike heavy Notion sidebars—should this stay a single clean screen like Linear, or allow collapsible views?","options":["Single clean screen","Collapsible sidebar"],"multi_select":false,"allow_custom":true,"ledger_updates":[]}"#,
    ]));
    let clone = Arc::new(RecordingClone { seen_prompts: Mutex::new(Vec::new()) });
    let mut orch = Orchestrator::new(cfg.clone(), Arc::clone(&llm) as Arc<dyn LlmClient>, Some(clone.clone()), "Habit tracker");

    let q = orch.draft_personalized_question("Clean and minimal, not like Notion").await?;
    assert!(q.question.contains("Linear"));
    assert!(q.clone_prediction.as_deref().unwrap().contains("Linear"));
    assert_eq!(orch.history().len(), 2);
    // Step 2: verify Clone received the DRAFTED direct question, NOT the raw initial message!
    {
        let seen = clone.seen_prompts.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].contains("What parts of Notion feel cluttered"));
    }

    let mut store = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    orch.ingest_user_answer(
        "ux-2", &q.question, "Single clean screen", "Matches Linear taste", true,
        Some((&mut store, &BasisEmbedder, &cfg.training_jsonl_path(), "habit-tracker", "chat-1")),
    ).await?;
    assert_eq!(orch.ledger.requirements.len(), 2);
    assert_eq!(store.count()?, 1);
    Ok(())
}

#[tokio::test]
async fn specifier_adjudicates_and_circuit_breaker_trips() -> Result<()> {
    struct NoopAdj;
    #[async_trait]
    impl SpecifierAdjudicator for NoopAdj {
        async fn adjudicate(&self, _: &Appeal) -> Result<AppealResolution> { unreachable!() }
        async fn elaborate(&self, r: &ElaborationRequest) -> Result<ElaborationResponse> {
            Ok(ElaborationResponse { clarification: format!("ok {}", r.request_id) })
        }
    }
    let mut cb = CircuitBreaker::new(3);
    assert!(matches!(cb.record_outcome("p", "r", false, "e1"), CircuitState::Closed { streak: 1 }));
    assert!(matches!(cb.record_outcome("p", "r", false, "e2"), CircuitState::Closed { streak: 2 }));
    assert!(matches!(cb.record_outcome("p", "r", false, "e3"), CircuitState::Tripped { streak: 3, .. }));
    let rejected = cb.adjudicate_appeal(&Appeal {
        probe_name: "p".into(), request_id: "r".into(), is_executor_fault: true,
        flaw_description: "bug".into(), tried_and_failed: vec!["x".into()], logical_proof: "valid proof text".into(),
    }, &NoopAdj).await?;
    assert!(matches!(rejected, AppealResolution::RejectedExecutorFault { .. }));

    let llm = Arc::new(MockLlmClient::new([
        r#"{"resolution":"probe_fixed","updated_spec_code":"len==1","explanation":"fixed","updated_check":{"kind":"deterministic","rule":{"type":"ok_only"}}}"#,
        "Clarified r1",
    ]));
    let spec = Specifier::new(DEFAULT_ORCHESTRATOR_MODEL, llm)?;
    let res = spec.adjudicate(&Appeal {
        probe_name: "p".into(), request_id: "r1".into(), is_executor_fault: false,
        flaw_description: "wrong".into(), tried_and_failed: vec!["tried".into()], logical_proof: "contradiction proven".into(),
    }).await?;
    assert!(matches!(res, AppealResolution::ProbeFixed { .. }));
    assert_eq!(spec.elaborate(&ElaborationRequest { probe_name: "p".into(), request_id: "r1".into(), question: "?".into() }).await?.clarification, "Clarified r1");
    Ok(())
}

#[tokio::test]
async fn shell_timeout_probe_tamper_and_transcript_rollback() -> Result<()> {
    let dir = tempdir()?;
    let probe_path = dir.path().join("spec.json");
    fs::write(&probe_path, "{\"name\":\"ro\"}")?;
    let hashes = snapshot_probe_hashes(std::slice::from_ref(&probe_path))?;
    assert!(verify_probe_hashes(&hashes).is_ok());
    fs::write(&probe_path, "{\"name\":\"tampered\"}")?;
    assert!(verify_probe_hashes(&hashes).is_err());

    let to = run_bash_ms(dir.path(), "sleep 2", 120, 10).await?;
    assert!(to.timed_out);
    assert!(run_bash(dir.path(), "echo ok", 5, 10).await?.format_compact().contains("ok"));
    assert!(truncate_head_tail(&"a".repeat(200), 10, 10).contains("truncated"));

    let tpath = dir.path().join(".mochi/transcript.jsonl");
    let mut t = Transcript::new("PROTECTED SYS", Some(tpath.clone()))?;
    t.push(ChatMessage::user("goal"))?;
    t.push(ChatMessage::user("verbose output ".repeat(80)))?;
    fs::write(&tpath, "not valid json\n")?;
    assert!(t.sync_from_disk().is_err());
    assert!(fs::read_to_string(&tpath)?.contains("PROTECTED SYS"));

    let cfg = MochiConfig::for_workspace(dir.path());
    let mut ui = AppState::from_config(&cfg, &UserSettings::default(), dir.path().join("cfg.json"));
    assert!(ui.wizard.active);
    ui.handle_key(KeyCode::Esc, KeyModifiers::NONE);
    assert!(!ui.wizard.active);
    ui.handle_key(KeyCode::Tab, KeyModifiers::NONE);
    assert_eq!(ui.focus, PaneFocus::Ledger);
    ui.handle_key(KeyCode::Tab, KeyModifiers::NONE);
    ui.handle_key(KeyCode::Tab, KeyModifiers::NONE);
    for c in "/spec".chars() { ui.handle_key(KeyCode::Char(c), KeyModifiers::NONE); }
    let _ = ui.handle_key(KeyCode::Enter, KeyModifiers::NONE);
    ui.ledger.project_goal = "Build app".into();
    for c in "/spec".chars() { ui.handle_key(KeyCode::Char(c), KeyModifiers::NONE); }
    assert!(matches!(ui.handle_key(KeyCode::Enter, KeyModifiers::NONE), Some(UiCommand::GenerateProbes(_))));

    assert!(parse_clone_verdict(r#"{"passed":true,"reasoning":"clean"}"#).0);
    let _ = (CloneJudge::new(RagStore::open_in_memory(8)?, BasisEmbedder, RecordingClone { seen_prompts: Mutex::new(Vec::new()) }, "p", 0.65), ConfidenceDecision::LowStakeFallback { passed: true, reasoning: "ok".into(), confidence: 0.2 }, DEFAULT_EXECUTOR_MODEL);
    Ok(())
}
