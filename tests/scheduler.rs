use anyhow::Result;
use mochi::{
    config::MochiConfig,
    executor::{ExecutorLoop, ExecutorOutcome},
    llm::{MockLlmClient, ResponseItem},
    probe::ProbeSpec,
    scheduler::{CronExpr, ScheduleManager, ScheduleStore, ScheduleTrigger},
    tools::{executor_tools, hardener_tools, specifier_tools, system_enhancer_tools},
};
use serde_json::json;
use std::str::FromStr;
use tempfile::tempdir;

#[test]
fn cron_parser_handles_standard_expressions_leap_years_and_rejects_invalid() -> Result<()> {
    let e = CronExpr::parse("*/5 * * * *")?;
    let base = jiff::Timestamp::from_str("2026-06-15T10:02:30Z")?;
    let next = e.next_fire_after(base)?;
    assert_eq!(next.to_string(), "2026-06-15T10:05:00Z");

    let sun = CronExpr::parse("0 9 * * 7")?;
    let sat = jiff::Timestamp::from_str("2026-06-13T10:00:00Z")?;
    let next_sun = sun.next_fire_after(sat)?;
    assert_eq!(next_sun.to_string(), "2026-06-14T09:00:00Z");

    let leap = CronExpr::parse("30 12 29 2 *")?;
    let y26 = jiff::Timestamp::from_str("2026-01-01T00:00:00Z")?;
    assert_eq!(leap.next_fire_after(y26)?.to_string(), "2028-02-29T12:30:00Z");

    assert!(CronExpr::parse("0 0 31 2 *").is_err());
    assert!(CronExpr::parse("*/5 * * *").is_err());
    assert!(CronExpr::parse("*/0 * * * *").is_err());
    assert!(CronExpr::parse("60 * * * *").is_err());
    Ok(())
}

#[test]
fn schedule_tool_capability_boundaries_are_strict() {
    assert!(specifier_tools(false, true).iter().any(|t| t.name == "schedule"));
    assert!(specifier_tools(true, false).iter().any(|t| t.name == "schedule"));
    assert!(executor_tools(true).iter().any(|t| t.name == "schedule"));

    // Hardener, WebResearch, SystemEnhancer MUST NOT get schedule
    assert!(!hardener_tools().iter().any(|t| t.name == "schedule"));
    assert!(!mochi::web_research::worker_web_tools().iter().any(|t| t.name == "schedule"));
    assert!(!system_enhancer_tools(true).iter().any(|t| t.name == "schedule"));
}

#[tokio::test]
async fn schedule_manager_validates_fires_early_cancels_and_persists_daemons() -> Result<()> {
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");

    // 1. Validation rejects multiple triggers and past wake_at.
    let mut exec_sched = ScheduleManager::new(data_dir.clone(), "executor", None, None);
    let err_multi = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 5, "cron": "*/5 * * * *", "prompt": "check"
    }).to_string());
    assert!(err_multi.contains("exactly one"), "got: {err_multi}");

    let err_past = exec_sched.handle_tool_call(&json!({
        "action": "set", "wake_at": "2020-01-01T00:00:00Z", "prompt": "check"
    }).to_string());
    assert!(err_past.contains("strictly in the future"), "got: {err_past}");

    // 2. Real one-shot duration timer fires asynchronously.
    let ok1 = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 1, "prompt": "check build logs", "timer_condition": "never"
    }).to_string());
    assert!(ok1.starts_with("ok (sched-1"), "got: {ok1}");
    assert_eq!(exec_sched.active_count(), 1);
    let fired = exec_sched.wait_for_next().await.expect("timer must fire");
    assert_eq!(fired.schedule_id, "sched-1");
    assert_eq!(fired.prompt, "check build logs");
    assert_eq!(exec_sched.active_count(), 0);

    // 3. timer_condition early-cancellation on matching event.
    let ok2 = exec_sched.handle_tool_call(&json!({
        "action": "set", "duration_sec": 60, "prompt": "fallback check", "timer_condition": "web_research"
    }).to_string());
    assert!(ok2.starts_with("ok (sched-2"), "got: {ok2}");
    assert!(exec_sched.notify_event("other_sender").is_empty());
    assert_eq!(exec_sched.notify_event("web_research"), vec!["sched-2".to_string()]);
    assert_eq!(exec_sched.active_count(), 0);

    // 4. Unified daemon schedule persists across restarts and respects max_iterations.
    let mut spec_sched = ScheduleManager::new(
        data_dir.clone(),
        "specifier",
        Some("conv-1".into()),
        Some("/ws".into()),
    );
    let ok_d = spec_sched.handle_tool_call(&json!({
        "action": "set", "cron": "*/5 * * * *", "prompt": "morning digest",
        "max_iterations": 1, "exact_timing": true, "is_daemon": true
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
        // Turn 1: Executor submits lightweight plan + recon bash in parallel.
        vec![
            ResponseItem::function_call("p1", "plan", json!({"plan": "Check workspace, set 1s timer, then finish."}).to_string()),
            ResponseItem::function_call("b1", "bash", json!({"command": "echo check", "timeout_sec": 5}).to_string()),
        ],
        // Turn 2: Executor sets a 1s async timer and sleeps automatically.
        vec![ResponseItem::FunctionCall {
            call_id: "s1".into(),
            name: "schedule".into(),
            arguments: json!({
                "action": "set", "duration_sec": 1,
                "prompt": "verify background task finished", "timer_condition": "never"
            }).to_string(),
        }],
        // Turn 3: Woken with `[Schedule sched-1 fired]`, calls `done`.
        vec![ResponseItem::FunctionCall {
            call_id: "d1".into(),
            name: "done".into(),
            arguments: json!({"summary": "Woke from schedule and finished cleanly."}).to_string(),
        }],
    ]));
    let probes: Vec<ProbeSpec> = Vec::new();
    let mut exec = ExecutorLoop::new(&cfg, llm.as_ref(), probes, None);
    let mut events = Vec::new();
    let out = exec.run("Test schedule wake", &mut |e| events.push(e)).await?;
    assert!(matches!(out, ExecutorOutcome::Passed { .. }), "got: {out:?}");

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
    Ok(())
}
