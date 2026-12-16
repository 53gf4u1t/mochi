use anyhow::Result;
use mochi::{
    circuit::Appeal,
    config::MochiConfig,
    executor::{ExecutorLoop, ExecutorOutcome},
    llm::{MockLlmClient, ResponseItem},
    probe::ProbeSpec,
    probe_hub::ProbeHub,
    scheduler::{CronExpr, ScheduleManager, ScheduleStore, ScheduleTrigger},
    tools::{companion_tools, executor_tools, exploiter_tools, specifier_tools},
};
use serde_json::json;
use std::str::FromStr;
use tempfile::tempdir;

#[test]
fn cron_parser_handles_standard_expressions_leap_years_and_rejects_invalid() -> Result<()> {
    // Every 5 minutes
    let e = CronExpr::parse("*/5 * * * *")?;
    let base = jiff::Timestamp::from_str("2026-06-15T10:02:30Z")?;
    let next = e.next_fire_after(base)?;
    assert_eq!(next.to_string(), "2026-06-15T10:05:00Z");

    // Sunday = 7 wraps to 0
    let sun = CronExpr::parse("0 9 * * 7")?;
    let sat = jiff::Timestamp::from_str("2026-06-13T10:00:00Z")?; // 2026-06-13 is Saturday
    let next_sun = sun.next_fire_after(sat)?;
    assert_eq!(next_sun.to_string(), "2026-06-14T09:00:00Z");

    // Leap day Feb 29 jumps to 2028
    let leap = CronExpr::parse("30 12 29 2 *")?;
    let y26 = jiff::Timestamp::from_str("2026-01-01T00:00:00Z")?;
    assert_eq!(leap.next_fire_after(y26)?.to_string(), "2028-02-29T12:30:00Z");

    // Impossible date Feb 31 fails closed
    assert!(CronExpr::parse("0 0 31 2 *").is_err());
    // Wrong field count or step 0 fails closed
    assert!(CronExpr::parse("*/5 * * *").is_err());
    assert!(CronExpr::parse("*/0 * * * *").is_err());
    assert!(CronExpr::parse("60 * * * *").is_err());
    Ok(())
}

#[test]
fn schedule_tool_capability_boundaries_are_strict() {
    assert!(companion_tools(false, true).iter().any(|t| t.name == "schedule"));
    assert!(executor_tools().iter().any(|t| t.name == "schedule"));
    assert!(mochi::research::research_tools().iter().any(|t| t.name == "schedule"));

    // Specifier, Exploiter, WebResearch, SystemEnhancer MUST NOT get schedule
    assert!(!specifier_tools().iter().any(|t| t.name == "schedule"));
    assert!(!exploiter_tools().iter().any(|t| t.name == "schedule"));
    assert!(!mochi::web_research::worker_web_tools().iter().any(|t| t.name == "schedule"));
    assert!(!mochi::tools::system_enhancer_tools(true).iter().any(|t| t.name == "schedule"));
}

#[tokio::test]
async fn schedule_manager_validates_fires_early_cancels_and_persists_daemons() -> Result<()> {
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");

    // 1. Non-daemon manager (Executor) rejects is_daemon: true, invalid triggers, and past wake_at.
    let mut exec_sched = ScheduleManager::new(data_dir.clone(), "executor", None, None, false);
    let err_daemon = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": null, "wake_at": null, "cron": "*/5 * * * *",
        "prompt": "check", "timer_condition": null, "max_iterations": null, "exact_timing": null,
        "schedule_id": null, "is_daemon": true
    }).to_string());
    assert!(err_daemon.contains("restricted to Companion"), "got: {err_daemon}");

    let err_multi = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 5, "wake_at": null, "cron": "*/5 * * * *",
        "prompt": "check", "timer_condition": null, "max_iterations": null, "exact_timing": null,
        "schedule_id": null
    }).to_string());
    assert!(err_multi.contains("exactly one"), "got: {err_multi}");

    let err_past = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": null, "wake_at": "2020-01-01T00:00:00Z", "cron": null,
        "prompt": "check", "timer_condition": null, "max_iterations": null, "exact_timing": null,
        "schedule_id": null
    }).to_string());
    assert!(err_past.contains("strictly in the future"), "got: {err_past}");

    // 2. Real one-shot duration timer fires asynchronously.
    let ok1 = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 1, "wake_at": null, "cron": null,
        "prompt": "check build logs", "timer_condition": "never", "max_iterations": null,
        "exact_timing": null, "schedule_id": null
    }).to_string());
    assert!(ok1.starts_with("ok (sched-1"), "got: {ok1}");
    assert_eq!(exec_sched.active_count(), 1);
    let fired = exec_sched.wait_for_next().await.expect("timer must fire");
    assert_eq!(fired.schedule_id, "sched-1");
    assert_eq!(fired.prompt, "check build logs");
    assert_eq!(exec_sched.active_count(), 0);

    // 3. timer_condition early-cancellation on matching event.
    let ok2 = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 60, "wake_at": null, "cron": null,
        "prompt": "fallback check", "timer_condition": "web_research", "max_iterations": null,
        "exact_timing": null, "schedule_id": null
    }).to_string());
    assert!(ok2.starts_with("ok (sched-2"), "got: {ok2}");
    assert!(exec_sched.notify_event("other_sender").is_empty());
    assert_eq!(exec_sched.notify_event("web_research"), vec!["sched-2".to_string()]);
    assert_eq!(exec_sched.active_count(), 0);

    // 4. Companion daemon schedule persists across restarts and respects max_iterations.
    let mut comp_sched = ScheduleManager::new(
        data_dir.clone(),
        "companion",
        Some("conv-1".into()),
        Some("/ws".into()),
        true,
    );
    let ok_d = comp_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": null, "wake_at": null, "cron": "*/5 * * * *",
        "prompt": "morning digest", "timer_condition": null, "max_iterations": 1,
        "exact_timing": true, "schedule_id": null, "is_daemon": true
    }).to_string());
    assert!(ok_d.contains("daemon persisted"), "got: {ok_d}");
    let store = ScheduleStore::new(data_dir.clone());
    let persisted = store.list_all()?;
    assert_eq!(persisted.len(), 1);
    assert!(matches!(persisted[0].trigger, ScheduleTrigger::Cron { max_iterations: Some(1), .. }));
    let due_at = persisted[0].next_fire_ms + 1000;
    let popped = store.pop_due_daemons(due_at)?;
    assert_eq!(popped.len(), 1);
    assert_eq!(popped[0].prompt, "morning digest");
    // max_iterations=1 exhausted -> pruned from disk!
    assert!(store.list_all()?.is_empty());
    Ok(())
}

#[tokio::test]
async fn executor_sleeps_on_schedule_and_wakes_with_notification() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;

    let llm = std::sync::Arc::new(MockLlmClient::new(vec![
        // Turn 1: Executor submits Turn-1 plan + recon bash in parallel.
        vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", json!({"command": "echo check", "timeout_sec": 5, "reason": "check initial workspace status"}).to_string()),
        ],
        // Turn 2: Executor sets a 1s async timer and sleeps automatically.
        vec![ResponseItem::FunctionCall {
            call_id: "s1".into(),
            name: "schedule".into(),
            arguments: json!({
                "action": "set", "duration_sec": 1,
                "prompt": "verify background task finished", "timer_condition": "never",
                "reason": "wait 1s asynchronously for background verification"
            })
            .to_string(),
        }],
        // Turn 3: Woken with `[Schedule sched-1 fired]`, submits Turn-2 plan + `done`.
        vec![
            ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::FunctionCall {
                call_id: "d1".into(),
                name: "done".into(),
                arguments: json!({"summary": "Woke from schedule and finished cleanly.", "reason": "scheduled task check completed with zero pending work"}).to_string(),
            },
        ],
    ]));
    let hub = ProbeHub::new();
    let spec = hub.adjudicator(cfg.clone(), std::sync::Arc::clone(&llm) as std::sync::Arc<dyn mochi::llm::LlmClient>);
    let probes: Vec<ProbeSpec> = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, llm.as_ref(), probes, None, &spec);
    let mut events = Vec::new();
    let out = exec.run("Test schedule wake", &mut |e| events.push(e)).await?;
    assert!(matches!(out, ExecutorOutcome::Done { .. }), "got: {out:?}");

    // Confirm Turn 3's LLM input contained the automatic `[Schedule sched-1 fired]` wakeup!
    let calls = llm.recorded_calls();
    assert_eq!(calls.len(), 3);
    assert!(
        calls[2].input.iter().any(|it| it.text().contains("Schedule sched-1 fired")),
        "Turn 3 must include wakeup notification"
    );
    let turn3_json = serde_json::to_string(&calls[2].input)?;
    assert!(
        turn3_json.contains("[Schedule sched-1 fired") && turn3_json.contains("verify background task finished"),
        "Executor Turn 3 must receive automatic schedule wakeup notification"
    );
    let _ = Appeal {
        probe_name: String::new(),
        request_id: String::new(),
        is_executor_fault: false,
        flaw_description: String::new(),
        tried_and_failed: vec![],
        commands_run: vec![],
        observed_evidence: String::new(),
        logical_proof: String::new(),
        requested_resolution: String::new(),
    };
    Ok(())
}
