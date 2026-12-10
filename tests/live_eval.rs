use anyhow::Result;
use async_trait::async_trait;
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision};
use mochi::config::{DEFAULT_EXECUTOR_MODEL, DEFAULT_ORCHESTRATOR_MODEL, DEFAULT_SPECIFIER_MODEL, MochiConfig, load_persona, save_persona};
use mochi::embedder::{DEFAULT_EMBED_DIM, Embedder, Qwen3Embedder, default_model_cache_dir};
use mochi::executor::{ExecutorEvent, ExecutorLoop};
use mochi::llm::{LlmClient, OpenRouterClient};
use mochi::orchestrator::{Orchestrator, UserAnswer};
use mochi::probe::{CheckKind, CleanupCommand, DeterministicRule, ProbeRequest, ProbeSpec};
use mochi::rag::RagStore;
use mochi::specifier::Specifier;
use serde_json::Value;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

#[tokio::test]
#[ignore = "live OpenRouter :free system evaluation"]
async fn live_full_system_eval() -> Result<()> {
    let api_key = std::env::var("OPENROUTER_API_KEY").expect("set OPENROUTER_API_KEY to run live_full_system_eval");
    let llm: Arc<dyn LlmClient> = Arc::new(OpenRouterClient::new(api_key));

    let dir_a = tempdir()?;
    let mut cfg_a = MochiConfig::for_workspace(dir_a.path());
    cfg_a.persona_path = dir_a.path().join("PERSONA.md");
    save_persona(&cfg_a.persona_path, "- Likes Linear minimalism\n- Zero code jargon\n- Show concrete trade-offs")?;

    let mut orch = Orchestrator::new(cfg_a.clone(), Arc::clone(&llm), None, "Minimal habit tracker app");
    let q = orch.draft_personalized_question("yo make me a habit tracker app, keep it super clean and minimal, not ugly like Notion").await?;
    println!("Orchestrator Q: {}", q.question);
    let ans = UserAnswer::from_choice("CLI with SQLite persistence, zero login", Some("Fast and minimal".into()));
    let turn = orch.ingest_user_answer(&q, &ans, None, None, "habit-tracker", "live").await?;

    let specifier = Specifier::new(DEFAULT_SPECIFIER_MODEL, Arc::clone(&llm))?;
    let mut spec_sess = mochi::specifier::SpecifierSession::new(cfg_a.clone(), Arc::clone(&llm))?;
    let (_, probes) = spec_sess.ingest_orchestrator_turn(&turn.message_for_specifier, 6, &mut |_| {}).await?;
    println!("Specifier created {} probes (default orch={DEFAULT_ORCHESTRATOR_MODEL})", probes.len());
    assert!(!probes.is_empty());

    let dir_b = tempdir()?;
    let mut cfg_b = MochiConfig::for_workspace(dir_b.path());
    cfg_b.persona_path = cfg_a.persona_path.clone();
    cfg_b.max_executor_turns = 8;
    let adapter_b = dir_b.path().join("adapter.py");
    let probe_b = ProbeSpec {
        name: "habit_sqlite_probe".into(),
        adapter_cmd: vec!["python3".into(), "-u".into(), adapter_b.display().to_string()],
        resource_version: "v1".into(),
        requests: vec![ProbeRequest {
            id: "add_hydrate".into(), spec_code: "add habit hydrate".into(), action: "add_habit".into(),
            payload: serde_json::json!({"name": "hydrate"}),
            intermediate_cleanup: Some(CleanupCommand { action: "reset".into(), payload: Value::Null }),
            timeout_sec: 5, timeout_ms: None, high_stake: false,
            check: CheckKind::Deterministic { rule: DeterministicRule::FieldEquals { pointer: "/habits".into(), expected: serde_json::json!(["hydrate"]) } },
        }],
        probe_binary: None, probe_source_hash: None,
    };
    let pf = dir_b.path().join("probe.json");
    fs::write(&pf, serde_json::to_string_pretty(&probe_b)?)?;
    let mut exec = ExecutorLoop::new(&cfg_b, llm.as_ref(), vec![probe_b], None, &specifier).with_readonly_probe_paths(vec![pf]);
    let out = exec.run("Build adapter.py handling add_habit, cleanup reset, finalize.", &mut |ev| {
        if let ExecutorEvent::TurnStarted { turn, meter } = ev { println!("Turn {turn}: {meter}"); }
    }).await?;
    println!("Live Executor Outcome: {out:?}");

    struct Proxy { llm: Arc<dyn LlmClient> }
    #[async_trait]
    impl CloneBackend for Proxy {
        async fn predict(&self, sys: &str, user: &str) -> Result<String> {
            let msgs = [mochi::llm::ChatMessage::system(sys), mochi::llm::ChatMessage::user(user)];
            Ok(self.llm.chat(mochi::llm::ChatRequest::new(DEFAULT_EXECUTOR_MODEL, &msgs).with_max_tokens(1024)).await?.content)
        }
    }
    let dir_d = tempdir()?;
    let embedder = Qwen3Embedder::try_new(default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
    let mut store = RagStore::open(dir_d.path().join("rag.db"), embedder.dim())?;
    store.add_example(&embedder, "Clean minimal layout akin to Linear", "PASS", "Crisp typography", "seed")?;
    store.compact_index()?;
    let judge = CloneJudge::new(store, embedder, Proxy { llm }, load_persona(&cfg_a.persona_path), 0.65);
    let dec = judge.judge("Minimalist Linear UI", "Habit CLI", &serde_json::json!({"ok": true}), true).await?;
    assert!(matches!(dec, ConfidenceDecision::TrustedVerdict { passed: true, .. }));
    Ok(())
}
