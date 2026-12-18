use anyhow::Result;
use async_trait::async_trait;
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision};
use mochi::config::{DEFAULT_EXECUTOR_MODEL, DEFAULT_COMPANION_MODEL, MochiConfig, load_persona, save_persona};
use mochi::embedder::{DEFAULT_EMBED_DIM, default_model_cache_dir};
use mochi::embedder_policy::open_configured_embedder;
use mochi::executor::{ExecutorEvent, ExecutorLoop};
use mochi::llm::{LlmClient, ProviderClient};
use mochi::companion::{Companion, UserAnswer};
use mochi::probe_hub::ProbeHub;
use mochi::rag::RagStore;
use mochi::rust_probe::load_rust_probe_caged;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

#[tokio::test]
#[ignore = "live OpenRouter :free system evaluation"]
async fn live_full_system_eval() -> Result<()> {
    let api_key = std::env::var("OPENROUTER_API_KEY").expect("set OPENROUTER_API_KEY to run live_full_system_eval");
    let llm: Arc<dyn LlmClient> = Arc::new(ProviderClient::new(api_key));

    let dir_a = tempdir()?;
    let mut cfg_a = MochiConfig::for_workspace(dir_a.path());
    cfg_a.persona_path = dir_a.path().join("PERSONA.md");
    save_persona(&cfg_a.persona_path, "- Likes Linear minimalism\n- Zero code jargon\n- Show concrete trade-offs")?;

    let mut orch = Companion::new(cfg_a.clone(), Arc::clone(&llm), None);
    let q = orch.handle_user_message("yo make me a habit tracker app, keep it super clean and minimal, not ugly like Notion", None, None).await?.question.expect("question");
    println!("Companion Q: {}", q.question);
    let ans = UserAnswer::from_choice("CLI with SQLite persistence, zero login", Some("Fast and minimal".into()));
    let turn = orch.ingest_user_answer(&q, &ans, None, None, "habit-tracker", "live").await?;

    let mut planner = Companion::new(cfg_a.clone(), Arc::clone(&llm), None).with_headless(true);
    let (_, probes) = planner.run_headless_plan(&format!("Build habit tracker: {}", turn.response), |_| {}).await?;
    println!("Companion+Specifiers created {} probes (default comp={DEFAULT_COMPANION_MODEL})", probes.len());
    assert!(!probes.is_empty());

    let dir_b = tempdir()?;
    let mut cfg_b = MochiConfig::for_workspace(dir_b.path());
    cfg_b.persona_path = cfg_a.persona_path.clone();
    cfg_b.max_executor_turns = 8;
    let specifier = ProbeHub::new().adjudicator(cfg_b.clone(), Arc::clone(&llm));
    let pdir = cfg_b.probes_dir().join("habit_sqlite_probe");
    fs::create_dir_all(pdir.join("public"))?;
    fs::write(pdir.join("probe.rs"), r####"//! @id: habit-sqlite
//! @summary: Adding hydrate returns hydrate in habits list
//! @rationale: Core habit creation check
//! @context: Live smoke probe
//! @stake: 5
use std::io::{self, Read};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"habit_sqlite_probe","spec_code":"observed contains expected habit name"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        if !s.contains("hydrate") { std::process::exit(1); }
    }
}"####)?;
    fs::write(
        pdir.join("public/add_hydrate.json"),
        r#"{"action":"add_habit","payload":{"name":"hydrate"},"expected":{"name":"hydrate"},"intermediate_cleanup":{"action":"reset","payload":null},"timeout_sec":5,"stake":5}"#,
    )?;
    let probe_b = load_rust_probe_caged(&pdir, &cfg_b.cache_dir.join("probe_bins"), None, true)?;
    let mut exec = ExecutorLoop::new(&cfg_b, llm.as_ref(), vec![probe_b], None, &specifier);
    let out = exec.run("Build executable Adapter at adapters/habit_sqlite_probe handling add_habit, cleanup reset, finalize.", &mut |ev| {
        if let ExecutorEvent::TurnStarted { turn, meter } = ev { println!("Turn {turn}: {meter}"); }
    }).await?;
    println!("Live Executor Outcome: {out:?}");

    struct Proxy { llm: Arc<dyn LlmClient> }
    #[async_trait]
    impl CloneBackend for Proxy {
        async fn predict(&self, sys: &str, user: &str) -> Result<String> {
            let input = [mochi::llm::ResponseItem::user(user)];
            Ok(self.llm.respond(mochi::llm::ResponseRequest::new(DEFAULT_EXECUTOR_MODEL, &input).with_instructions(sys).with_max_output_tokens(1024)).await?.output_text())
        }
    }
    let dir_d = tempdir()?;
    let embedder = open_configured_embedder(&default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
    let mut store = RagStore::open(dir_d.path().join("rag.db"), embedder.dim())?;
    store.add_message(embedder.as_ref(), "global", "default", "Clean minimal layout akin to Linear", "PASS", "Crisp typography", "seed")?;
    store.compact_index()?;
    let judge = CloneJudge::new(store, mochi::ragd::SharedEmbedder::default_shared(DEFAULT_EMBED_DIM), Proxy { llm }, load_persona(&cfg_a.persona_path), 0.65);
    let dec = judge.judge("Minimalist Linear UI", "Habit CLI", &serde_json::json!({"ok": true}), true).await?;
    assert!(matches!(dec, ConfidenceDecision::TrustedVerdict { passed: true, .. }));
    Ok(())
}
