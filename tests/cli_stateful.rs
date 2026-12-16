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

    let guard_q_ok = ResponseItem::function_call(
        "gv_q",
        "record_guard_verdict",
        r#"{"question_leverage":true,"question_clarity":true,"note_prompt_quality":true,"note":"clean high-leverage user question"}"#,
    );
    let fold_q1 = ResponseItem::function_call(
        "uf_q1",
        "update_intent_state",
        r#"{"goals":["Build a minimal habit tracker"],"requirements":[],"prohibitions":[],"non_goals":[],"artifacts":[],"superseded":[]}"#,
    );
    let fold_q2 = ResponseItem::function_call(
        "uf_q2",
        "update_intent_state",
        r#"{"goals":["Build a minimal habit tracker"],"requirements":["Single-screen grid layout"],"prohibitions":[],"non_goals":[],"artifacts":[],"superseded":[]}"#,
    );
    let llm = Arc::new(MockLlmClient::new([
        // 1. stateful_ask -> Companion asks clarifying Q1 directly (folds Turn 1 + DeciderKind::Llm invokes record_guard_verdict)
        ResponseItem::function_call("q1", "ask_question", r#"{"question":"Which layout feels cleanest?","options":["Single-screen grid","Split dashboard"],"multi_select":false,"note_prompt":"Why does that layout feel right?","reason":"clarify primary screen layout preference before planning"}"#),
        fold_q1,
        guard_q_ok.clone(),
        // 2. stateful_answer (Form 1) -> Companion ingests Q1+A1+<think>, folds intent state, and drafts Q2
        ResponseItem::function_call("q2", "ask_question", r#"{"question":"How should streaks appear?","options":["Inline 7-day dots","Hidden toggle"],"multi_select":false,"note_prompt":"Why does that streak display fit your routine?","reason":"clarify streak visibility preference for tracker UI"}"#),
        fold_q2,
        guard_q_ok,
        // 3. stateful_resolve -> LLM decider parses user verdict -> PASS
        ResponseItem::function_call("dv1", "decide_verdict", r#"{"passed":true,"reasoning":"User approved clean vertical rhythm"}"#),
    ]));

    // Step 1: `mochi ask` asks clarifying Q1 and persists pending question locally
    let r1 = stateful_ask(&cfg, &settings, Arc::clone(&llm) as Arc<dyn LlmClient>, None, "Build a minimal habit tracker", false).await?;
    assert_eq!(r1.question.as_ref().unwrap().question, "Which layout feels cleanest?");
    let saved1 = PendingCliState::load(&cfg);
    assert_eq!(saved1.pending_question.as_ref().unwrap().options.len(), 2);

    // Step 2: `mochi answer "1" --note "..."` (Form 1) records Q1+A1+<think> to QLoRA dataset & drafts Q2
    let r2 = stateful_answer(
        &cfg, &settings, Arc::clone(&llm) as Arc<dyn LlmClient>, None,
        "1", Some("Zero clutter keeps daily check-ins effortless".into()), false,
    ).await?;
    assert_eq!(r2.question.as_ref().unwrap().question, "How should streaks appear?");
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
