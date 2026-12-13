use anyhow::Result;
use mochi::cache::SpecCache;
use mochi::cli_stateful::{PendingCliState, SavedEscalation, stateful_answer, stateful_ask, stateful_resolve};
use mochi::clone_data::dataset_breakdown;
use mochi::config::{DeciderKind, MochiConfig, UserSettings};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use std::sync::Arc;
use tempfile::tempdir;

#[tokio::test]
async fn stateful_cli_ask_answer_and_judge_resolve_roundtrip() -> Result<()> {
    let dir = tempdir()?;
    let mut cfg = MochiConfig::for_workspace(dir.path());
    cfg.decider_kind = DeciderKind::Llm;
    let settings = UserSettings { decider_kind: DeciderKind::Llm, ..Default::default() };

    let llm = Arc::new(MockLlmClient::new([
        // 1. stateful_ask -> Companion calls forward_to_specifier, acknowledges briefly, then drafts Q1
        ResponseItem::function_call("fwd1", "forward_to_specifier", r#"{"requirement":"Build a minimal habit tracker"}"#),
        ResponseItem::assistant("Got it — sent directly to SpecifierOrchestrator."),
        ResponseItem::function_call("q1", "ask_question", r#"{"question":"Which layout feels cleanest?","options":["Single-screen grid","Split dashboard"],"multi_select":false,"note_prompt":"Why does that layout feel right?"}"#),
        // 2. stateful_answer (Form 1) -> Companion drafts Q2 after packing Q1+A1+<think>
        ResponseItem::function_call("q2", "ask_question", r#"{"question":"How should streaks appear?","options":["Inline 7-day dots","Hidden toggle"],"multi_select":false,"note_prompt":"Why?"}"#),
        // 3. stateful_resolve -> LLM decider parses user verdict -> PASS
        ResponseItem::assistant("PASS"),
    ]));

    // Step 1: `mochi ask` (Form 2) acknowledges, forwards raw Turn #0 directly (NOT Q1!), and saves Q1 locally
    let r1 = stateful_ask(&cfg, &settings, Arc::clone(&llm) as Arc<dyn LlmClient>, None, "Build a minimal habit tracker", false).await?;
    assert!(r1.acknowledgement.as_deref().unwrap_or("").contains("Got it"));
    assert_eq!(r1.question.as_ref().unwrap().question, "Which layout feels cleanest?");
    let saved1 = PendingCliState::load(&cfg);
    assert_eq!(saved1.pending_question.as_ref().unwrap().options.len(), 2);
    assert_eq!(saved1.pending_specifier_turns.len(), 1);
    assert!(saved1.pending_specifier_turns[0].contains("Build a minimal habit tracker"));
    assert!(!saved1.pending_specifier_turns[0].contains("Which layout feels cleanest?"), "Unanswered Q1 must NOT be sent to SpecifierOrchestrator early");

    // Step 2: `mochi answer "1" --note "..."` (Form 1) packs full Q1+A1+<think> pair for SpecifierOrchestrator and drafts Q2
    let r2 = stateful_answer(
        &cfg, &settings, Arc::clone(&llm) as Arc<dyn LlmClient>, None,
        "1", Some("Zero clutter keeps daily check-ins effortless".into()), false,
    ).await?;
    assert_eq!(r2.question.as_ref().unwrap().question, "How should streaks appear?");
    let saved2 = PendingCliState::load(&cfg);
    assert_eq!(saved2.pending_specifier_turns.len(), 2);
    assert!(saved2.pending_specifier_turns[1].contains("Which layout feels cleanest?") && saved2.pending_specifier_turns[1].contains("Single-screen grid") && saved2.pending_specifier_turns[1].contains("Zero clutter"));
    let bd = dataset_breakdown(&cfg.training_jsonl_path())?;
    assert_eq!(bd.companion_qa, 1);
    assert_eq!(bd.with_causal_think, 1);

    // Step 3: Pending Judge escalation -> `mochi resolve` parses via Decider, caches in SpecCache, records to QLoRA dataset
    let mut st = PendingCliState::load(&cfg);
    st.pending_escalation = Some(SavedEscalation {
        kind: "judge".into(), probe_name: "ui_probe".into(), request_id: "spacing".into(),
        question: "Does the layout breathe nicely?".into(), contradiction: "Linear minimalism".into(),
        cache_key: Some("blake3:test-key-1".into()), media_paths: vec![],
    });
    st.save(&cfg)?;

    let res_msg = stateful_resolve(
        &cfg, &settings, Arc::clone(&llm) as Arc<dyn LlmClient>,
        "Looks great, ship it!", Some("Clean vertical rhythm".into()), false,
    ).await?;
    assert!(res_msg.contains("PASS"));
    assert!(PendingCliState::load(&cfg).pending_escalation.is_none());

    // Verify SpecCache now holds the cached PASS verdict so Executor won't re-ask!
    let cached = SpecCache::open(&cfg.cache_dir)?.get("blake3:test-key-1")?;
    assert_eq!(cached.map(|c| c.passed), Some(true));
    let bd2 = dataset_breakdown(&cfg.training_jsonl_path())?;
    assert_eq!(bd2.escalation_verdict, 1);
    Ok(())
}
