use anyhow::Result;
use mochi::cli::run_log_cmd;
use mochi::companion::Companion;
use mochi::config::{DeciderKind, MochiConfig};
use mochi::executor::{ExecutorLoop, ExecutorOutcome};
use mochi::ledger::LivingLedger;
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem, ResponseRequest};
use mochi::protocol::{DelegationPacket, EscalationPacket, FollowUpPacket, UserIntentState};
use mochi::rust_probe::load_rust_probe;
use mochi::system_log::{
    GuardEventRecord, ResourceProfile, SystemEventKind, SystemLog, SystemLogLlmClient,
    TokenUsageTotals, read_system_log, read_system_log_filtered, summarize_system_log,
};
use mochi::tool_guard::{
    GUARD_PASS_THRESHOLD, GuardAgent, GuardContext, UserIntentTracker, guard_bash,
    guard_commit_probe_plan, guard_web_fetch, guard_web_search,
};
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::{Arc, Mutex};
use tempfile::tempdir;

struct NoopSpec;
#[async_trait::async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
        Ok(AppealResolution::DemandElaboration {
            guidance: "fix".into(),
        })
    }
}

#[test]
fn toml_protocol_roundtrip_core_vs_conditional_and_sentinel_rejection() -> Result<()> {
    // 1. Clean DelegationPacket with legitimately empty conditional fields passes Stage 1 & roundtrips TOML losslessly.
    let clean_json = json!({
        "mission": {
            "objective": "Verify streaming delta output matches OpenAI schema",
            "why": "Clients crash when tool-call deltas emit null arguments"
        },
        "situation": {
            "known_facts": ["Streaming parser lives under vllm/entrypoints/openai/"],
            "hypotheses": [],
            "artifacts": ["vllm/entrypoints/openai/serving_chat.py"]
        },
        "boundaries": {
            "requirements": ["Emit valid incremental JSON deltas"],
            "prohibitions": [],
            "non_goals": []
        },
        "acceptance": {
            "expected_output": "Compiled streaming_fix.rs Probe",
            "done_when": ["Probe fails on current buggy code", "Probe passes on valid incremental deltas"]
        },
        "contingency": {
            "if_blocked": null
        }
    });
    let pkt = DelegationPacket::parse_and_validate_stage1(&clean_json)
        .expect("legitimately empty conditional fields must pass Stage 1");
    let toml_str = pkt.to_toml_string()?;
    assert!(toml_str.contains("[mission]") && toml_str.contains("[boundaries]"));
    let parsed_back = DelegationPacket::from_toml_str(&toml_str)?;
    assert_eq!(parsed_back.mission.objective, pkt.mission.objective);
    assert_eq!(parsed_back.situation.artifacts, pkt.situation.artifacts);
    assert!(parsed_back.boundaries.prohibitions.is_empty());
    assert!(parsed_back.contingency.if_blocked.is_none());

    // 2. Hostile fake-empty sentinels ("none", "N/A", "TBD") MUST be rejected!
    let mut padded_sentinel = clean_json.clone();
    padded_sentinel["boundaries"]["prohibitions"] = json!(["none"]);
    let errs = DelegationPacket::parse_and_validate_stage1(&padded_sentinel).unwrap_err();
    assert!(
        errs.iter().any(|e| e.to_ascii_lowercase().contains("placeholder") || e.contains("[]")),
        "fake-empty sentinel must fail Stage 1, got: {errs:?}"
    );

    // 3. Schema-echo boilerplate MUST be rejected!
    let mut echo_pkt = clean_json.clone();
    echo_pkt["mission"]["objective"] = json!("Concrete end-state or question (WHAT, not HOW).");
    let errs_echo = DelegationPacket::parse_and_validate_stage1(&echo_pkt).unwrap_err();
    assert!(!errs_echo.is_empty(), "schema-echo objective must be rejected");

    // 4. Prose sentences stuffed into `situation.artifacts` MUST be rejected!
    let mut bad_art = clean_json.clone();
    bad_art["situation"]["artifacts"] =
        json!(["Look at the repository files to understand how streaming works in general."]);
    let errs_art = DelegationPacket::parse_and_validate_stage1(&bad_art).unwrap_err();
    assert!(
        errs_art.iter().any(|e| e.contains("artifacts")),
        "prose in artifacts must fail Stage 1, got: {errs_art:?}"
    );

    // 5. Empty core requirements or done_when MUST fail Stage 1!
    let mut empty_req = clean_json.clone();
    empty_req["boundaries"]["requirements"] = json!([]);
    empty_req["acceptance"]["done_when"] = json!([]);
    let errs_core = DelegationPacket::parse_and_validate_stage1(&empty_req).unwrap_err();
    assert!(errs_core.len() >= 2, "missing core arrays must fail: {errs_core:?}");

    // 6. FollowUpPacket & EscalationPacket TOML roundtrip + `is_executor_fault: true` rejection
    let fup_json = json!({
        "delta": {
            "objective": "Confirm exact SSE chunk terminator for tool_calls",
            "rationale": "Initial report covered text chunks only",
            "new_facts": [],
            "requirements": ["Include verbatim SSE wire example"],
            "prohibitions": []
        }
    });
    let fup = FollowUpPacket::parse_and_validate_stage1(&fup_json).expect("valid FollowUpPacket");
    let fup_toml = fup.to_toml_string()?;
    assert_eq!(FollowUpPacket::from_toml_str(&fup_toml)?.delta.objective, fup.delta.objective);

    let esc_bad = json!({
        "situation": {
            "probe_name": "stream",
            "request_id": "r1",
            "is_executor_fault": true,
            "summary": "My own parser crashed on empty chunk"
        },
        "background": {
            "commands_run": ["mochi probe run"],
            "tried_and_failed": ["rerun with non-empty chunk"],
            "observed_evidence": "stderr: expected count=0, adapter returned {\"count\": 1}"
        },
        "assessment": { "flaw_analysis": "Adding 1 item produces count=1 which contradicts probe expectation count=0" },
        "recommendation": { "requested_resolution": "Update probe check to expect count=1 after one add" }
    });
    assert!(
        EscalationPacket::parse_and_validate_stage1(&esc_bad).is_err(),
        "is_executor_fault=true must fail Stage 1"
    );

    let mut esc_good = esc_bad;
    esc_good["situation"]["is_executor_fault"] = json!(false);
    let esc = EscalationPacket::parse_and_validate_stage1(&esc_good).expect("valid SBAR packet");
    let esc_toml = esc.to_toml_string()?;
    assert_eq!(EscalationPacket::from_toml_str(&esc_toml)?.situation.probe_name, "stream");
    Ok(())
}

#[tokio::test]
async fn companion_multi_turn_intent_tracker_preserves_prohibitions_and_blocks_omissions() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);

    // Multi-turn UserIntentTracker fold: Turn 1 adds prohibition, Turn 2 overrides output format
    let fold_reply = ResponseItem::function_call(
        "uf1",
        "update_intent_state",
        json!({
            "goals": ["Build offline reporting CLI"],
            "requirements": ["Emit JSON output"],
            "prohibitions": ["Do not use external CDN scripts", "Do not read solutions online"],
            "non_goals": ["No web UI"],
            "artifacts": [],
            "superseded": ["CSV output (replaced by JSON in Turn 2)"]
        })
        .to_string(),
    );
    let mock_fold = MockLlmClient::new([fold_reply]);
    let mut tracker = UserIntentTracker::load_or_new(&cfg.conversation_dir);
    let turns = vec![
        "Build offline reporting CLI with CSV output. Do not use external CDN scripts. Do not read solutions online.".to_string(),
        "Actually switch from CSV to JSON output, no web UI.".to_string(),
    ];
    let state = tracker.sync(&cfg, &mock_fold, &turns, &[]).await.clone();
    assert_eq!(state.last_folded_turn, 2);
    assert!(state.prohibitions.iter().any(|p| p.contains("external CDN")));
    assert!(state.superseded.iter().any(|s| s.contains("CSV")));
    // Persisted cleanly to disk as canonical TOML and reloads losslessly!
    let disk_toml = fs::read_to_string(cfg.conversation_dir.join("intent_state.toml"))?;
    let reloaded = UserIntentState::from_toml_str(&disk_toml)?;
    assert_eq!(reloaded.prohibitions, state.prohibitions);
    assert_eq!(reloaded.superseded, state.superseded);

    // Stage-2 commit_probe_plan guard receives bounded `intent_state.toml` and blocks when prohibitions are omitted,
    // then approves when prohibitions are carried cleanly!
    let mut block_omission = HashMap::new();
    block_omission.insert("missing_required_content".into(), 0.18f32);
    block_omission.insert("unverified_diagnosis_or_how".into(), 0.90f32);
    block_omission.insert("over_split".into(), 0.90f32);
    block_omission.insert("process_step_probe".into(), 0.92f32);
    block_omission.insert("padded_or_fabricated_section".into(), 0.92f32);
    block_omission.insert("weak_acceptance".into(), 0.91f32);
    let mut allow_all = HashMap::new();
    allow_all.insert("missing_required_content".into(), 0.94f32);
    allow_all.insert("unverified_diagnosis_or_how".into(), 0.93f32);
    allow_all.insert("over_split".into(), 0.91f32);
    allow_all.insert("process_step_probe".into(), 0.94f32);
    allow_all.insert("padded_or_fabricated_section".into(), 0.95f32);
    allow_all.insert("weak_acceptance".into(), 0.92f32);

    let gctx = GuardContext {
        agent: "companion".into(),
        contract_toml: disk_toml,
        latest_user_message: turns[1].clone(),
        ..Default::default()
    };
    let guard_llm = MockLlmClient::new(Vec::<ResponseItem>::new())
        .with_guard_maps([Ok(Some(block_omission)), Ok(Some(allow_all))]);

    let bad_plan = json!({
        "upsert_probes": [{
            "probe_name": "report_cli",
            "probe_id": "report-cli",
            "stake": 8,
            "mission": {"objective": "Build offline reporting CLI emitting JSON", "why": "User requested JSON reports"},
            "situation": {"known_facts": [], "hypotheses": [], "artifacts": []},
            "boundaries": {"requirements": ["Emit JSON output"], "prohibitions": [], "non_goals": ["No web UI"]},
            "acceptance": {"expected_output": "report_cli.rs Probe", "done_when": ["JSON schema passes"]},
            "contingency": {"if_blocked": null}
        }],
        "remove_probes": [],
        "summary": "Plan offline JSON report CLI"
    });
    let v_blocked = guard_commit_probe_plan(&cfg, &guard_llm, &gctx, &bad_plan).await;
    assert!(!v_blocked.passed, "omitted user prohibitions must be blocked");
    assert_eq!(v_blocked.stage, 2);
    assert!(v_blocked.failed_modes.contains(&"missing_required_content".to_string()));
    assert!(v_blocked.feedback.contains("missing_required_content"));

    let mut fixed_plan = bad_plan;
    fixed_plan["upsert_probes"][0]["boundaries"]["prohibitions"] =
        json!(["Do not use external CDN scripts", "Do not read solutions online"]);
    let v_ok = guard_commit_probe_plan(&cfg, &guard_llm, &gctx, &fixed_plan).await;
    assert!(v_ok.passed, "carrying active prohibitions cleanly must pass: {}", v_ok.feedback);
    Ok(())
}

#[tokio::test]
async fn tool_guard_enforces_companion_bash_scope_fail_closed_and_llm_fallback() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let gctx = GuardContext {
        agent: "companion".into(),
        latest_user_message: "Fix streaming bug in repo".into(),
        ..Default::default()
    };

    // 1. Stage 1 blocks missing/too-short/sentinel bash reason immediately (0ms, 0 LLM calls)
    let noop_llm = MockLlmClient::new(Vec::<ResponseItem>::new());
    let v_short = guard_bash(GuardAgent::Companion, &cfg, &noop_llm, &gctx, "ls -la", 10, "check").await;
    assert!(!v_short.passed && v_short.stage == 1);
    assert_eq!(noop_llm.recorded_calls().len(), 0);

    // 2. Stage 2 blocks Companion bash when inspecting source code -> bash NEVER runs!
    let mut reject_scope = HashMap::new();
    reject_scope.insert("reason_strictness".into(), 0.20f32);
    reject_scope.insert("scope_violation".into(), 0.12f32);
    reject_scope.insert("command_reason_mismatch".into(), 0.85f32);

    let side_effect = ws.join("must_not_exist.txt");
    let comp_llm = Arc::new(
        MockLlmClient::new([
            ResponseItem::function_call(
                "b_bad",
                "bash",
                json!({
                    "command": format!("echo leaked > '{}'", side_effect.display()),
                    "timeout_sec": 10,
                    "reason": "exploring codebase to get an overall view of the repo"
                })
                .to_string(),
            ),
            ResponseItem::assistant("Understood — I will delegate codebase exploration instead."),
        ])
        .with_guard_maps_for("bash", [Ok(Some(reject_scope))]),
    );
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&comp_llm) as Arc<dyn LlmClient>, None);
    let out = comp.handle_user_message("Fix streaming bug", None, None).await?;
    assert!(out.reply.as_deref().unwrap_or("").contains("delegate"));
    assert!(!side_effect.exists(), "blocked bash call must NEVER execute side effects");
    let turn2 = serde_json::to_string(&comp_llm.recorded_calls()[1].input)?;
    assert!(
        turn2.contains("scope_violation") && turn2.contains("reason_strictness"),
        "surgical failure-mode reinforcements must be returned to Companion: {turn2}"
    );

    // 3. Fail-closed on Noul API error AND on missing mode score!
    let err_llm = MockLlmClient::new(Vec::<ResponseItem>::new())
        .with_guard_maps([Err("simulated 503 upstream outage".into())]);
    let v_err = guard_bash(
        GuardAgent::Executor,
        &cfg,
        &err_llm,
        &gctx,
        "cargo test",
        30,
        "run unit tests to verify fix",
    )
    .await;
    assert!(!v_err.passed && v_err.stage == 2 && v_err.failed_modes.contains(&"guard_error".to_string()));

    let mut incomplete_map = HashMap::new();
    incomplete_map.insert("reason_vague_or_off_scope".into(), 0.95f32); // intentionally omits other required modes!
    let inc_llm = MockLlmClient::new(Vec::<ResponseItem>::new()).with_guard_maps([Ok(Some(incomplete_map))]);
    let v_inc = guard_bash(
        GuardAgent::Executor,
        &cfg,
        &inc_llm,
        &gctx,
        "cargo test",
        30,
        "run unit tests to verify fix",
    )
    .await;
    assert!(!v_inc.passed, "missing failure-mode scores must fail closed");

    // 4. Structured LLM fallback (`DeciderKind::Llm` / FreeLLMApi `Ok(None)`):
    //    - Rejects when any boolean mode is false
    //    - Approves when all boolean modes are true
    //    - Fails closed on malformed JSON
    let mut llm_cfg = cfg.clone();
    llm_cfg.decider_kind = DeciderKind::Llm;
    let fallback_llm = MockLlmClient::new([
        ResponseItem::function_call(
            "gv1",
            "record_guard_verdict",
            r#"{"reason_vague_or_off_scope":false,"command_reason_mismatch":true,"hygiene_or_timer_misuse":true,"constraint_violation":true,"note":"reason is vague"}"#,
        ),
        ResponseItem::function_call(
            "gv2",
            "record_guard_verdict",
            r#"{"reason_vague_or_off_scope":true,"command_reason_mismatch":true,"hygiene_or_timer_misuse":true,"constraint_violation":true,"note":"specific and in scope"}"#,
        ),
        ResponseItem::assistant("not a tool call"),
    ])
    .with_default_guard_score(None);

    let fb1 = guard_bash(
        GuardAgent::Executor,
        &llm_cfg,
        &fallback_llm,
        &gctx,
        "cargo test",
        30,
        "running tests to verify fix",
    )
    .await;
    assert!(!fb1.passed && fb1.backend == "llm_structured_verdict");
    assert_eq!(fb1.failed_modes, vec!["reason_vague_or_off_scope"]);

    let fb2 = guard_bash(
        GuardAgent::Executor,
        &llm_cfg,
        &fallback_llm,
        &gctx,
        "cargo test",
        30,
        "run cargo test to verify parser fix",
    )
    .await;
    assert!(fb2.passed && fb2.backend == "llm_structured_verdict");

    let fb3 = guard_bash(
        GuardAgent::Executor,
        &llm_cfg,
        &fallback_llm,
        &gctx,
        "cargo test",
        30,
        "run cargo test to verify parser fix",
    )
    .await;
    assert!(!fb3.passed, "malformed LLM fallback verdict must fail closed");
    Ok(())
}

#[tokio::test]
async fn probe_constraints_header_propagates_to_executor_and_web_research_guards() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_src = r##"//! @id: offline-calc
//! @summary: Verify calculator runs purely locally
//! @rationale: Enforce strict offline constraint
//! @context: Calculator check
//! @stake: 8
//! @constraints: Offline only; do not search online solutions
fn main() {
    if std::env::args().nth(1).as_deref() == Some("--describe") {
        println!("{}", r#"{"name":"offline_calc","requests":[]}"#);
    }
}
"##;
    let probe_path = cfg.probes_dir().join("offline_calc.rs");
    fs::write(&probe_path, probe_src)?;

    // 1. LivingLedger accepts `//! @constraints:` without error and load_rust_probe extracts it cleanly!
    let (_ledger, errs) = LivingLedger::reconcile_from_probes_dir(&cfg.probes_dir(), &LivingLedger::new())?;
    assert!(errs.is_empty(), "LivingLedger must accept //! @constraints:, got: {errs:?}");
    let spec = load_rust_probe(&probe_path, &ws, &cfg.cache_dir.join("probe_bins"))?;
    assert_eq!(
        spec.constraints,
        vec![
            "Offline only".to_string(),
            "do not search online solutions".to_string()
        ]
    );

    // 2. ExecutorLoop receives the exact Probe `//! @constraints:` in its system prompt!
    let exec_llm = MockLlmClient::new([ResponseItem::function_call(
        "d1",
        "done",
        json!({"summary": "Verified offline_calc cleanly", "reason": "zero failing requests on offline_calc"}).to_string(),
    )]);
    let mut exec = ExecutorLoop::new(&cfg, &exec_llm, vec![spec], None, &NoopSpec);
    let outcome = exec.run("Run offline calc", &mut |_| {}).await?;
    assert!(matches!(outcome, ExecutorOutcome::Done { .. }));
    let sys_inst = exec_llm.recorded_calls()[0].instructions.clone().unwrap_or_default();
    assert!(
        sys_inst.contains("Offline only") && sys_inst.contains("do not search online solutions"),
        "Executor system prompt must include Probe @constraints: {sys_inst}"
    );

    // 3. WebResearchAgent `web_search` and `web_fetch` guards block constraint-violating lookups!
    let mut reject_constraint = HashMap::new();
    reject_constraint.insert("violates_prohibitions".into(), 0.08f32);
    reject_constraint.insert("off_mission_or_redundant".into(), 0.90f32);
    let mut reject_fetch = HashMap::new();
    reject_fetch.insert("violates_prohibitions".into(), 0.05f32);
    reject_fetch.insert("low_relevance_fetch".into(), 0.90f32);
    let web_gctx = GuardContext {
        agent: "web_research".into(),
        contract_toml: "[boundaries]\nprohibitions = [\"Do not search online solutions\"]\n".into(),
        ..Default::default()
    };
    let web_llm = MockLlmClient::new(Vec::<ResponseItem>::new())
        .with_guard_maps([Ok(Some(reject_constraint)), Ok(Some(reject_fetch))]);
    let vs = guard_web_search(
        &cfg,
        &web_llm,
        &web_gctx,
        "vllm deepseek streaming benchmark solution",
        "find ready-made solution for task",
        &[],
    )
    .await;
    assert!(!vs.passed && vs.failed_modes.contains(&"violates_prohibitions".to_string()));
    let vf = guard_web_fetch(
        &cfg,
        &web_llm,
        &web_gctx,
        &["https://example.com/solution".into()],
        "read ready-made solution page",
        &[],
    )
    .await;
    assert!(!vf.passed && vf.failed_modes.contains(&"violates_prohibitions".to_string()));
    Ok(())
}

#[tokio::test]
async fn unified_system_log_records_all_events_streams_bounded_and_summarizes_cli() -> Result<()> {
    let tmp = tempdir()?;
    let primary = tmp.path().join("logs/system.jsonl");
    let mirror = tmp.path().join("mirror/system.jsonl");
    let log = Arc::new(SystemLog::new(Some(primary.clone()), None));
    log.add_mirror(mirror.clone())?;

    // Emit diverse system-wide events (startup, settings, TUI, download, ToolExec, shutdown)
    log.record(
        Some("proj-1"),
        Some("conv-1"),
        SystemEventKind::Startup {
            mode: "run".into(),
            version: "0.1.0".into(),
            workspace: "/tmp/ws".into(),
            init_ms: 11,
            settings_ms: 2,
            git_init_ms: 4,
        },
    );
    log.record(
        None,
        None,
        SystemEventKind::SettingsChanged {
            field: "provider".into(),
            old_summary: "openrouter".into(),
            new_summary: "freellmapi".into(),
            source: "cli".into(),
        },
    );
    log.record(
        Some("proj-1"),
        Some("conv-1"),
        SystemEventKind::TuiEvent {
            action: "switch_view".into(),
            tab: "Probes".into(),
            detail: "Chat->Probes".into(),
        },
    );
    log.record(
        None,
        None,
        SystemEventKind::DownloadEvent {
            target: "model.gguf".into(),
            url: "https://example.invalid/model.gguf".into(),
            status: "ok".into(),
            bytes: 1024,
            duration_ms: 45,
            detail: "cached".into(),
        },
    );

    // Exercise SystemLogLlmClient across respond + decide_noul_batch + record_guard_event + emit_summary
    let mock_inner = Arc::new(
        MockLlmClient::new([ResponseItem::assistant("ok")])
            .with_guard_maps([Ok(Some(HashMap::from([("mode_a".into(), 0.91f32)])))]),
    );
    let client = SystemLogLlmClient::with_shared_and_log(
        mock_inner,
        Arc::new(Mutex::new(TokenUsageTotals::default())),
        Arc::clone(&log),
    )
    .with_run_context(
        std::time::Instant::now(),
        "freellmapi:auto".into(),
        tmp.path().to_path_buf(),
        Some("proj-1".into()),
        Some("conv-1".into()),
    );
    let req_items = [ResponseItem::user("hello")];
    let _ = client
        .respond(ResponseRequest::new("freellmapi:auto", &req_items).with_session_id("mochi:p:c:companion:main"))
        .await?;
    let dec = client
        .decide_noul_batch(
            "perplexity/pplx-decider-v1.3:free",
            json!("state"),
            &[("mode_a", "valid?", "yes", "no")],
            Some("mochi:p:c:tool_guard:companion_bash"),
        )
        .await?;
    assert!(dec.as_ref().and_then(|m| m.get("mode_a")).copied().unwrap_or(0.0) >= GUARD_PASS_THRESHOLD);
    client.record_guard_event(GuardEventRecord {
        agent: "companion".into(),
        tool: "bash".into(),
        stage: 2,
        passed: false,
        threshold: GUARD_PASS_THRESHOLD,
        scores: BTreeMap::from([("out_of_scope_for_role".into(), 0.14)]),
        failed_modes: vec!["out_of_scope_for_role".into()],
        latency_ms: 32,
        backend: "noul_batch".into(),
        reason_excerpt: "exploring repo".into(),
    });
    let summary = client.emit_summary(
        "done".into(),
        "freellmapi:auto".into(),
        1,
        0,
        1,
        1,
        std::time::Instant::now(),
        10,
        20,
        tmp.path(),
    );
    assert_eq!(summary.decider_calls, 1);
    assert_eq!(summary.guard_summary.stage2_blocked, 1);
    log.record(
        None,
        None,
        SystemEventKind::Shutdown {
            exit_code: 0,
            wall_ms: 55,
            resources: ResourceProfile::default(),
        },
    );

    // Append a corrupt truncated line to prove bounded reader skips malformed lines safely
    use std::io::Write;
    let mut f = fs::OpenOptions::new().append(true).open(&primary)?;
    writeln!(f, "{{\"seq\":999,\"broken\":")?;

    // Primary and mirror files hold identical complete structured events
    let primary_evs = read_system_log(&primary)?;
    let mirror_evs = read_system_log(&mirror)?;
    assert_eq!(primary_evs.len(), mirror_evs.len());
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::Startup { init_ms: 11, .. })));
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::DeciderCall { .. })));
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::ToolGuard(_))));
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::TuiEvent { .. })));
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::DownloadEvent { .. })));
    assert!(primary_evs.iter().any(|e| matches!(e.kind, SystemEventKind::Shutdown { .. })));

    // Bounded filtered tail read works cleanly
    let guard_only = read_system_log_filtered(&primary, Some("tool_guard"), Some("companion"), Some(5))?;
    assert_eq!(guard_only.len(), 1);
    let last_two = read_system_log_filtered(&primary, None, None, Some(2))?;
    assert_eq!(last_two.len(), 2);

    // Aggregate summary and CLI `mochi log` command run cleanly
    let agg = summarize_system_log(&primary_evs);
    assert_eq!(agg["startup_ms"].as_u64(), Some(11));
    assert_eq!(agg["decider_calls"].as_u64(), Some(1));
    assert_eq!(agg["guard_summary"]["stage2_blocked"].as_u64(), Some(1));
    run_log_cmd(10, None, None, true, true, Some(&primary))?;
    run_log_cmd(5, Some("tool_guard"), Some("companion"), false, false, Some(&primary))?;
    Ok(())
}
