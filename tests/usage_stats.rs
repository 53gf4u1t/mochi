use jiff::{civil::date, tz::Offset};
use mochi::{
    session::SessionStore,
    system_log::{LlmCallTrace, SystemEvent, SystemEventKind, default_log_path},
    usage_card::{
        export_share_card, format_cost, format_duration_ms, format_tokens, render_cli_dashboard,
        render_share_card_svg, render_share_card_text,
    },
    usage_stats::{UsageFilter, UsageRange, UsageStore, load_usage_report},
};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

fn utc_ms(y: i16, m: i8, d: i8, h: i8, min: i8, s: i8) -> u64 {
    let dt = date(y, m, d).at(h, min, s, 0);
    Offset::UTC
        .to_timestamp(dt)
        .expect("valid UTC timestamp")
        .as_millisecond() as u64
}

#[allow(clippy::too_many_arguments)]
fn make_llm_event(
    seq: u64,
    ts_ms: u64,
    project_id: Option<&str>,
    conversation_id: Option<&str>,
    session: &str,
    model: &str,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    reasoning_tokens: usize,
    cost_usd: f64,
    latency_ms: u64,
) -> SystemEvent {
    let cache_hit_pct = if input_tokens == 0 {
        0.0
    } else {
        (cached_tokens as f64 / input_tokens as f64) * 100.0
    };
    SystemEvent {
        seq,
        ts_ms,
        ts: jiff::Timestamp::from_millisecond(ts_ms as i64)
            .expect("valid ts")
            .to_string(),
        uptime_ms: 1000,
        project_id: project_id.map(str::to_string),
        conversation_id: conversation_id.map(str::to_string),
        kind: SystemEventKind::LlmCall(LlmCallTrace {
            call_seq: seq as usize,
            session: session.to_string(),
            session_id: format!("mochi:test:s:{session}"),
            model: model.to_string(),
            latency_ms,
            input_items: 4,
            input_tokens,
            cached_tokens,
            cache_hit_pct,
            output_tokens,
            reasoning_tokens,
            cost_usd,
            prefix_stable: Some(true),
            error: None,
        }),
    }
}

fn make_user_msg_event(
    seq: u64,
    ts_ms: u64,
    project_id: Option<&str>,
    conversation_id: Option<&str>,
) -> SystemEvent {
    SystemEvent {
        seq,
        ts_ms,
        ts: jiff::Timestamp::from_millisecond(ts_ms as i64)
            .expect("valid ts")
            .to_string(),
        uptime_ms: 1000,
        project_id: project_id.map(str::to_string),
        conversation_id: conversation_id.map(str::to_string),
        kind: SystemEventKind::UserMessage {
            channel: "tui".into(),
            chars: 42,
            attachments: 0,
        },
    }
}

fn append_events(path: &Path, events: &[SystemEvent]) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).expect("create log dir");
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open log");
    for ev in events {
        let line = serde_json::to_string(ev).expect("serialize event");
        writeln!(f, "{line}").expect("write event");
    }
    f.flush().expect("flush log");
}

#[test]
fn backfill_multi_day_multi_project_multi_model_and_scoping() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let data_dir = tmp.path();
    let sessions = SessionStore::new(data_dir.to_path_buf());

    // Create two real projects & conversations in SessionStore to verify title resolution.
    let ws_a = tmp.path().join("ws-alpha");
    let ws_b = tmp.path().join("ws-beta");
    fs::create_dir_all(&ws_a).unwrap();
    fs::create_dir_all(&ws_b).unwrap();
    let proj_a = sessions.ensure_project(&ws_a).expect("project A");
    let proj_b = sessions.ensure_project(&ws_b).expect("project B");
    let conv_heavy_tokens = sessions
        .create_conversation(&proj_a.id, Some("Architecture Deep Dive"))
        .expect("conv heavy");
    let conv_many_turns = sessions
        .create_conversation(&proj_a.id, Some("Iterative Bug Hunt"))
        .expect("conv turns");
    let conv_b = sessions
        .create_conversation(&proj_b.id, Some("Beta Migration"))
        .expect("conv b");

    let log_path = default_log_path(data_dir);
    let events = vec![
        // Day 1 (2026-06-10): Project A, conv_heavy_tokens -> huge tokens, only 1 user message
        make_user_msg_event(1, utc_ms(2026, 6, 10, 10, 0, 0), Some(&proj_a.id), Some(&conv_heavy_tokens.id)),
        make_llm_event(
            2,
            utc_ms(2026, 6, 10, 10, 1, 0),
            Some(&proj_a.id),
            Some(&conv_heavy_tokens.id),
            "Specifier",
            "gpt-5.4",
            10_000,
            5_000,
            2_000,
            500,
            0.25,
            3_000,
        ),
        make_llm_event(
            3,
            utc_ms(2026, 6, 10, 10, 5, 0),
            Some(&proj_a.id),
            Some(&conv_heavy_tokens.id),
            "Executor-1",
            "claude-sonnet-4",
            8_000,
            6_000,
            1_000,
            0,
            0.15,
            2_500,
        ),
        // Day 2 (2026-06-11): Project A, conv_many_turns -> 4 user turns, fewer total tokens
        make_user_msg_event(4, utc_ms(2026, 6, 11, 14, 0, 0), Some(&proj_a.id), Some(&conv_many_turns.id)),
        make_user_msg_event(5, utc_ms(2026, 6, 11, 14, 10, 0), Some(&proj_a.id), Some(&conv_many_turns.id)),
        make_user_msg_event(6, utc_ms(2026, 6, 11, 14, 20, 0), Some(&proj_a.id), Some(&conv_many_turns.id)),
        make_user_msg_event(7, utc_ms(2026, 6, 11, 14, 30, 0), Some(&proj_a.id), Some(&conv_many_turns.id)),
        make_llm_event(
            8,
            utc_ms(2026, 6, 11, 14, 31, 0),
            Some(&proj_a.id),
            Some(&conv_many_turns.id),
            "HARDENER-probe-0",
            "gpt-5.4",
            2_000,
            1_000,
            500,
            100,
            0.05,
            1_200,
        ),
        // Day 3 (2026-06-12): Project B -> huge single call (peak call globally, peak day globally)
        make_user_msg_event(9, utc_ms(2026, 6, 12, 16, 0, 0), Some(&proj_b.id), Some(&conv_b.id)),
        make_llm_event(
            10,
            utc_ms(2026, 6, 12, 16, 2, 0),
            Some(&proj_b.id),
            Some(&conv_b.id),
            "web_research",
            "gemini-2.5-pro",
            20_000,
            10_000,
            5_000,
            1_200,
            0.55,
            4_500,
        ),
    ];
    append_events(&log_path, &events);

    // Use UTC (0 offset) explicitly for deterministic day bucketing across any host TZ.
    let mut store = UsageStore::open(data_dir).expect("open store");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(data_dir.join("usage.db"))
            .expect("stat usage.db")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "usage.db must be created with 0600 permissions");
    }

    let sync = store
        .sync_from_log_with_tz(&log_path, Some(&sessions), Some(0))
        .expect("sync");
    assert_eq!(sync.events_processed, 10);
    assert_eq!(sync.llm_calls_added, 4);
    assert_eq!(sync.user_messages_added, 6);
    assert_eq!(sync.skipped_lines, 0);
    assert!(!sync.reset_occurred);

    // Global All-Time Report
    let global = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 12)),
        })
        .expect("global report");

    assert_eq!(global.scope_label, "All Projects");
    assert_eq!(global.input_tokens, 40_000);
    assert_eq!(global.cached_tokens, 22_000);
    assert_eq!(global.output_tokens, 8_500);
    assert_eq!(global.total_tokens, 48_500);
    assert_eq!(global.reasoning_tokens, 1_800);
    assert_eq!(global.llm_calls, 4);
    assert!((global.cache_hit_pct - 55.0).abs() < 1e-6);
    assert!((global.cost_usd - 1.00).abs() < 1e-6);
    assert!(
        global.estimated_cache_savings_usd.is_finite() && global.estimated_cache_savings_usd > 0.0
    );
    assert_eq!(global.active_ms, 11_200);
    assert_eq!(global.active_days, 3);
    assert_eq!(global.total_chats, 3);

    // Peak Day globally is 2026-06-12 (25,000 tokens)
    let peak_day = global.peak_day.as_ref().expect("peak day");
    assert_eq!(peak_day.day, "2026-06-12");
    assert_eq!(peak_day.total_tokens, 25_000);
    assert_eq!(peak_day.top_model, "gemini-2.5-pro");

    // Peak Call globally is call #10 (25,000 tokens)
    let peak_call = global.peak_call.as_ref().expect("peak call");
    assert_eq!(peak_call.total_tokens, 25_000);
    assert_eq!(peak_call.model, "gemini-2.5-pro");
    assert_eq!(peak_call.role, "research");

    // Longest chat by tokens globally is conv_b (25,000), while longest by turns is conv_many_turns (4 msgs)!
    assert_eq!(
        global.longest_chat_by_tokens.as_ref().unwrap().title,
        "Beta Migration"
    );
    assert_eq!(
        global.longest_chat_by_turns.as_ref().unwrap().title,
        "Iterative Bug Hunt"
    );
    assert_eq!(global.longest_chat_by_turns.as_ref().unwrap().user_messages, 4);
    assert_eq!(
        global.longest_chat_by_turns.as_ref().unwrap().duration_ms,
        31 * 60 * 1000
    );

    // Top models sorted DESC by total_tokens: gemini-2.5-pro (25k) > gpt-5.4 (14.5k) > claude-sonnet-4 (9k)
    assert_eq!(global.top_models.len(), 3);
    assert_eq!(global.top_models[0].model, "gemini-2.5-pro");
    assert_eq!(global.top_models[1].model, "gpt-5.4");
    assert_eq!(global.top_models[2].model, "claude-sonnet-4");
    let share_sum: f64 = global.top_models.iter().map(|m| m.share_pct).sum();
    assert!((share_sum - 100.0).abs() < 1e-6);

    // Role normalization check
    let role_names: Vec<&str> = global.by_role.iter().map(|r| r.role.as_str()).collect();
    assert_eq!(role_names, vec!["research", "specifier", "executor", "hardener"]);

    // Project A scoped report excludes Project B completely
    let rep_a = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: Some(proj_a.id.clone()),
            scope_label: Some(proj_a.name.clone()),
            today: Some(date(2026, 6, 12)),
        })
        .expect("project A report");
    assert_eq!(rep_a.scope_label, proj_a.name);
    assert_eq!(rep_a.total_tokens, 23_500);
    assert_eq!(rep_a.llm_calls, 3);
    assert_eq!(rep_a.total_chats, 2);
    assert_eq!(
        rep_a.longest_chat_by_tokens.as_ref().unwrap().title,
        "Architecture Deep Dive"
    );
    assert_eq!(
        rep_a.longest_chat_by_turns.as_ref().unwrap().title,
        "Iterative Bug Hunt"
    );
    assert_eq!(rep_a.peak_day.as_ref().unwrap().day, "2026-06-10");
    assert_eq!(rep_a.peak_call.as_ref().unwrap().total_tokens, 12_000);
    assert_eq!(rep_a.peak_call.as_ref().unwrap().model, "gpt-5.4");

    // End-to-end single entry point `load_usage_report` resolves project name automatically
    let via_entry = load_usage_report(
        data_dir,
        UsageFilter {
            range: UsageRange::All,
            project_id: Some(proj_b.id.clone()),
            scope_label: None,
            today: Some(date(2026, 6, 12)),
        },
    )
    .expect("load_usage_report");
    assert_eq!(via_entry.scope_label, proj_b.name);
    assert_eq!(via_entry.total_tokens, 25_000);
}

#[test]
fn incremental_sync_never_double_counts_and_handles_partial_trailing_line() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());
    let mut store = UsageStore::open(tmp.path()).expect("open");

    // Batch 1
    let ev1 = make_llm_event(
        1,
        utc_ms(2026, 6, 10, 12, 0, 0),
        Some("proj-1"),
        Some("conv-1"),
        "specifier",
        "gpt-5.4",
        1_000,
        200,
        300,
        0,
        0.10,
        500,
    );
    append_events(&log_path, &[ev1]);

    let s1 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync 1");
    assert_eq!(s1.llm_calls_added, 1);

    // Repeat sync with no new bytes -> 0 processed, identical totals
    let s1_repeat = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync repeat");
    assert_eq!(s1_repeat.events_processed, 0);
    assert_eq!(s1_repeat.llm_calls_added, 0);

    // Simulate concurrent writer mid-line (write first half of JSON without '\n')
    let ev2 = make_llm_event(
        2,
        utc_ms(2026, 6, 10, 12, 5, 0),
        Some("proj-1"),
        Some("conv-1"),
        "executor",
        "gpt-5.4",
        2_000,
        1_000,
        400,
        0,
        0.20,
        700,
    );
    let ev2_json = serde_json::to_string(&ev2).unwrap();
    let split_at = ev2_json.len() / 2;
    {
        let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
        f.write_all(&ev2_json.as_bytes()[..split_at]).unwrap();
        f.flush().unwrap();
    }

    let s_partial = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync partial");
    assert_eq!(s_partial.llm_calls_added, 0);
    assert_eq!(s_partial.skipped_lines, 0, "partial trailing line must not be discarded");
    assert_eq!(s_partial.byte_offset, s1.byte_offset, "cursor must wait for line completion");

    // Writer finishes the second half + '\n' plus event 3
    let ev3 = make_llm_event(
        3,
        utc_ms(2026, 6, 10, 12, 6, 0),
        Some("proj-1"),
        Some("conv-1"),
        "Enhancer-1",
        "gpt-5.4",
        500,
        0,
        100,
        0,
        0.05,
        300,
    );
    {
        let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
        f.write_all(&ev2_json.as_bytes()[split_at..]).unwrap();
        f.write_all(b"\n").unwrap();
        writeln!(f, "{}", serde_json::to_string(&ev3).unwrap()).unwrap();
        f.flush().unwrap();
    }

    let s2 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync 2");
    assert_eq!(s2.llm_calls_added, 2);
    assert_eq!(s2.skipped_lines, 0);
    assert!(!s2.reset_occurred);

    let rep = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 10)),
        })
        .expect("report");
    assert_eq!(rep.llm_calls, 3);
    assert_eq!(rep.input_tokens, 3_500);
    assert_eq!(rep.output_tokens, 800);
    assert_eq!(rep.total_tokens, 4_300);
    assert!((rep.cost_usd - 0.35).abs() < 1e-6);
    let role_names: Vec<&str> = rep.by_role.iter().map(|r| r.role.as_str()).collect();
    assert_eq!(role_names, vec!["executor", "specifier", "enhancer"]);
}

#[test]
fn log_rotation_and_truncation_reset_stale_rollups() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());
    let mut store = UsageStore::open(tmp.path()).expect("open");

    // Initial large log (5 events)
    let initial: Vec<SystemEvent> = (1..=5)
        .map(|i| {
            make_llm_event(
                i,
                utc_ms(2026, 6, 10, 10, i as i8, 0),
                Some("proj-old"),
                Some("conv-old"),
                "specifier",
                "old-model",
                5_000,
                1_000,
                1_000,
                0,
                0.50,
                1_000,
            )
        })
        .collect();
    append_events(&log_path, &initial);
    let s1 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync 1");
    assert_eq!(s1.llm_calls_added, 5);

    // Case A: Atomic file replacement (inode rotation) with fresh data (even if longer or shorter)
    let rotated_tmp = log_path.with_extension("jsonl.new");
    let fresh_events = vec![make_llm_event(
        1,
        utc_ms(2026, 6, 15, 9, 0, 0),
        Some("proj-new"),
        Some("conv-new"),
        "executor",
        "fresh-model",
        1_200,
        600,
        300,
        0,
        0.12,
        400,
    )];
    append_events(&rotated_tmp, &fresh_events);
    fs::rename(&rotated_tmp, &log_path).expect("rename rotated log");

    let s2 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync after rotate");
    assert!(s2.reset_occurred, "inode rotation must trigger full rollup reset");
    assert_eq!(s2.llm_calls_added, 1);

    let rep2 = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 15)),
        })
        .expect("report after rotate");
    assert_eq!(rep2.llm_calls, 1);
    assert_eq!(rep2.total_tokens, 1_500);
    assert_eq!(rep2.top_models.len(), 1);
    assert_eq!(rep2.top_models[0].model, "fresh-model");

    // Case B: In-place truncation (same inode, file_len < stored byte_offset)
    {
        let mut f = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&log_path)
            .expect("truncate log");
        let tiny = make_llm_event(
            1,
            utc_ms(2026, 6, 16, 8, 0, 0),
            Some("p"),
            None,
            "c",
            "m",
            70,
            0,
            30,
            0,
            0.01,
            100,
        );
        writeln!(f, "{}", serde_json::to_string(&tiny).unwrap()).unwrap();
        f.flush().unwrap();
    }
    let s3 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync after truncate");
    assert!(s3.reset_occurred, "file truncation must trigger rollup reset");
    assert_eq!(s3.llm_calls_added, 1);

    let rep3 = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 16)),
        })
        .expect("report after truncate");
    assert_eq!(rep3.total_tokens, 100);
    assert_eq!(rep3.llm_calls, 1);

    // Case C: Truncate to 0 bytes -> wipes all stale counts
    OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&log_path)
        .expect("truncate to zero");
    let s4 = store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync empty");
    assert!(s4.reset_occurred);
    assert_eq!(s4.byte_offset, 0);
    let rep4 = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 16)),
        })
        .expect("report empty");
    assert_eq!(rep4.total_tokens, 0);
    assert_eq!(rep4.llm_calls, 0);
    assert!(rep4.peak_day.is_none());
    assert!(rep4.peak_call.is_none());
}

#[test]
fn bounded_line_cap_and_corrupt_lines_resilience() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());
    fs::create_dir_all(log_path.parent().unwrap()).unwrap();

    let ev_before = make_llm_event(
        1,
        utc_ms(2026, 6, 10, 10, 0, 0),
        Some("proj-res"),
        Some("conv-res"),
        "specifier",
        "gpt-5.4",
        1_000,
        500,
        250,
        0,
        0.08,
        400,
    );
    let ev_after = make_llm_event(
        2,
        utc_ms(2026, 6, 10, 11, 0, 0),
        Some("proj-res"),
        Some("conv-res"),
        "executor",
        "gpt-5.4",
        3_000,
        1_500,
        750,
        0,
        0.22,
        600,
    );

    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .unwrap();
        writeln!(f, "{}", serde_json::to_string(&ev_before).unwrap()).unwrap();
        // Inject >2.15 MiB single corrupt line (exceeds MAX_LINE_BYTES = 2 MiB)
        let chunk = vec![b'X'; 64 * 1024];
        for _ in 0..35 {
            f.write_all(&chunk).unwrap();
        }
        f.write_all(b"\n").unwrap();
        // Inject invalid JSON line
        writeln!(f, "{{not valid json at all").unwrap();
        // Inject invalid UTF-8 line
        f.write_all(&[0xff, 0xfe, 0xfd, b'\n']).unwrap();
        // Valid event after all corrupt lines
        writeln!(f, "{}", serde_json::to_string(&ev_after).unwrap()).unwrap();
        f.flush().unwrap();
    }

    let mut store = UsageStore::open(tmp.path()).expect("open");
    let stats = store
        .sync_from_log_with_tz(&log_path, None, Some(0))
        .expect("sync must skip corrupt and oversized lines cleanly");
    assert_eq!(stats.llm_calls_added, 2);
    assert_eq!(stats.skipped_lines, 3);

    let rep = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 10)),
        })
        .expect("report");
    assert_eq!(rep.llm_calls, 2);
    assert_eq!(rep.total_tokens, 5_000);
    assert!((rep.cost_usd - 0.30).abs() < 1e-6);
}

#[test]
fn streak_edge_cases_and_timezone_rollover_boundary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());

    // Active days: Jun 1..=4 (4-day streak), Jun 10..=12 (3-day streak)
    let active_days = [
        (2026, 6, 1),
        (2026, 6, 2),
        (2026, 6, 3),
        (2026, 6, 4),
        (2026, 6, 10),
        (2026, 6, 11),
        (2026, 6, 12),
    ];
    let events: Vec<SystemEvent> = active_days
        .iter()
        .enumerate()
        .map(|(i, &(y, m, d))| {
            make_llm_event(
                i as u64 + 1,
                utc_ms(y, m, d, 12, 0, 0),
                Some("proj-s"),
                None,
                "specifier",
                "gpt-5.4",
                500,
                0,
                100,
                0,
                0.02,
                200,
            )
        })
        .collect();
    append_events(&log_path, &events);

    let mut store = UsageStore::open(tmp.path()).expect("open");
    store.sync_from_log_with_tz(&log_path, None, Some(0)).expect("sync");

    // Case 1: Active today (today = 2026-06-12) -> current streak includes today (3), longest is 4
    let r_today = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 12)),
        })
        .unwrap();
    assert_eq!(r_today.current_streak, 3);
    assert_eq!(r_today.longest_streak, 4);
    assert_eq!(r_today.longest_streak_start.as_deref(), Some("2026-06-01"));
    assert_eq!(r_today.longest_streak_end.as_deref(), Some("2026-06-04"));
    assert_eq!(r_today.all_time_active_days, 7);

    // Case 2: Yesterday active, today inactive (today = 2026-06-13) -> current streak still alive (3)!
    let r_yesterday = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 13)),
        })
        .unwrap();
    assert_eq!(r_yesterday.current_streak, 3);
    assert_eq!(r_yesterday.longest_streak, 4);

    // Case 3: 2-day gap (today = 2026-06-14) -> current streak resets to 0, longest preserved!
    let r_gap = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 14)),
        })
        .unwrap();
    assert_eq!(r_gap.current_streak, 0);
    assert_eq!(r_gap.longest_streak, 4);
    assert_eq!(r_gap.longest_streak_start.as_deref(), Some("2026-06-01"));
    assert_eq!(r_gap.longest_streak_end.as_deref(), Some("2026-06-04"));

    // Case 4: Timezone day-rollover boundary (same UTC instant: 2026-06-15T03:00:00Z)
    let ts_boundary = utc_ms(2026, 6, 15, 3, 0, 0);
    let boundary_ev = make_llm_event(
        1,
        ts_boundary,
        Some("tz-proj"),
        None,
        "specifier",
        "gpt-5.4",
        1_000,
        0,
        200,
        0,
        0.04,
        200,
    );

    let tmp_west = tempfile::tempdir().unwrap();
    let log_west = default_log_path(tmp_west.path());
    append_events(&log_west, std::slice::from_ref(&boundary_ev));
    let mut store_west = UsageStore::open(tmp_west.path()).unwrap();
    // UTC-08:00 -> 2026-06-14 19:00 local
    store_west
        .sync_from_log_with_tz(&log_west, None, Some(-8 * 3600))
        .unwrap();
    let rep_west = store_west
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 15)),
        })
        .unwrap();
    assert_eq!(rep_west.peak_day.as_ref().unwrap().day, "2026-06-14");

    let tmp_east = tempfile::tempdir().unwrap();
    let log_east = default_log_path(tmp_east.path());
    append_events(&log_east, std::slice::from_ref(&boundary_ev));
    let mut store_east = UsageStore::open(tmp_east.path()).unwrap();
    // UTC+09:00 -> 2026-06-15 12:00 local
    store_east
        .sync_from_log_with_tz(&log_east, None, Some(9 * 3600))
        .unwrap();
    let rep_east = store_east
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(date(2026, 6, 15)),
        })
        .unwrap();
    assert_eq!(rep_east.peak_day.as_ref().unwrap().day, "2026-06-15");
}

#[test]
fn heatmap_alignment_future_flags_and_quartile_levels() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());

    // Anchor today on Wednesday 2026-06-17 (Mon=0, Tue=1, Wed=2; Thu..Sun are future!)
    let today = date(2026, 6, 17);
    let volumes: [(i8, usize); 8] = [
        (1, 100),
        (2, 500),
        (3, 1_000),
        (4, 2_000),
        (5, 5_000),
        (6, 10_000),
        (7, 25_000),
        (8, 50_000),
    ];
    let events: Vec<SystemEvent> = volumes
        .iter()
        .enumerate()
        .map(|(i, &(day, tok))| {
            make_llm_event(
                i as u64 + 1,
                utc_ms(2026, 6, day, 12, 0, 0),
                Some("proj-hm"),
                None,
                "specifier",
                "gpt-5.4",
                tok,
                0,
                0,
                0,
                0.01,
                100,
            )
        })
        .collect();
    append_events(&log_path, &events);

    let mut store = UsageStore::open(tmp.path()).unwrap();
    store.sync_from_log_with_tz(&log_path, None, Some(0)).unwrap();
    let rep = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: None,
            scope_label: None,
            today: Some(today),
        })
        .unwrap();

    let hm = &rep.heatmap;
    assert_eq!(hm.weeks, 52);
    assert_eq!(hm.cells.len(), 364);
    assert_eq!(hm.end_date, "2026-06-21", "must end on Sunday of today's week");
    assert_eq!(hm.cells[0].weekday, 0, "first cell must be Monday");
    assert_eq!(hm.cells[363].weekday, 6, "last cell must be Sunday");
    assert!(!hm.month_labels.is_empty());

    // Check weekday invariant across all 364 cells
    for (idx, cell) in hm.cells.iter().enumerate() {
        assert_eq!(cell.weekday as usize, idx % 7);
    }

    // Last week: Mon..Wed (0..=2) are not future, Thu..Sun (3..=6) are in_future == true
    for dow in 0..=2 {
        let c = hm.cell(51, dow).unwrap();
        assert!(!c.in_future, "day {dow} of last week should not be in future");
    }
    for dow in 3..=6 {
        let c = hm.cell(51, dow).unwrap();
        assert!(c.in_future, "day {dow} of last week must be marked in_future");
        assert_eq!(c.level, 0);
    }

    // Verify all 4 non-zero intensity buckets (1..=4) appear and zero days have level 0
    let mut seen_levels = [false; 5];
    for c in &hm.cells {
        assert!(c.level <= 4);
        if c.total_tokens == 0 {
            assert_eq!(c.level, 0);
        } else {
            assert!((1..=4).contains(&c.level));
        }
        seen_levels[c.level as usize] = true;
    }
    assert_eq!(seen_levels, [true, true, true, true, true]);
}

#[test]
fn svg_escaping_blocks_xml_injection_and_renderers_export_cleanly() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = default_log_path(tmp.path());
    let sessions = SessionStore::new(tmp.path().to_path_buf());
    let ws = tmp.path().join("xss-ws");
    fs::create_dir_all(&ws).unwrap();
    let proj = sessions.ensure_project(&ws).unwrap();

    let payload = "<script>alert(\"xss\")</script>&'<>";
    let conv = sessions
        .create_conversation(&proj.id, Some(payload))
        .unwrap();

    let ev = make_llm_event(
        1,
        utc_ms(2026, 6, 15, 12, 0, 0),
        Some(&proj.id),
        Some(&conv.id),
        "role<bad>&\"\x07",
        payload,
        12_000,
        4_000,
        3_000,
        500,
        0.42,
        125_000,
    );
    let msg = make_user_msg_event(
        2,
        utc_ms(2026, 6, 15, 12, 2, 0),
        Some(&proj.id),
        Some(&conv.id),
    );
    append_events(&log_path, &[ev, msg]);

    let mut store = UsageStore::open(tmp.path()).unwrap();
    store
        .sync_from_log_with_tz(&log_path, Some(&sessions), Some(0))
        .unwrap();
    let rep = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: Some(proj.id.clone()),
            scope_label: Some(format!("{payload}\x07\n")),
            today: Some(date(2026, 6, 15)),
        })
        .unwrap();

    // SVG security & well-formedness checks
    let svg = render_share_card_svg(&rep);
    assert!(svg.starts_with("<svg "));
    assert!(svg.ends_with("</svg>"));
    assert!(
        !svg.to_ascii_lowercase().contains("<script"),
        "SVG must never contain unescaped <script> tag"
    );
    assert!(
        svg.contains("&lt;script&gt;"),
        "SVG must contain XML-escaped &lt;script&gt;"
    );
    assert!(svg.contains("&amp;"), "SVG must escape ampersands");
    assert!(
        !svg.chars().any(|c| c.is_control() && !matches!(c, '\t' | '\n' | '\r')),
        "SVG must contain zero illegal XML 1.0 control characters"
    );
    // Ensure zero external HTTP URLs outside SVG XML namespace
    let without_xmlns = svg.replace("http://www.w3.org/2000/svg", "");
    assert!(
        !without_xmlns.contains("http://") && !without_xmlns.contains("https://"),
        "SVG must be strictly self-contained with zero external URLs"
    );

    // CLI dashboard (colored vs plain)
    let cli_color = render_cli_dashboard(&rep, true);
    assert!(cli_color.contains("\x1b["));
    assert!(cli_color.contains("Mochi Usage"));
    let cli_plain = render_cli_dashboard(&rep, false);
    assert!(!cli_plain.contains("\x1b["));
    assert!(cli_plain.contains("Less · ░ ▒ ▓ █ More"));

    // Markdown share card
    let md = render_share_card_text(&rep);
    assert!(!md.contains("\x1b["));
    assert!(md.contains("**Mochi Usage**"));
    assert!(md.contains("15.0K"));
    assert!(md.contains("$0.42"));

    // Export both .svg and .md atomically
    let svg_path = tmp.path().join("exports").join("card.SVG");
    let md_path = tmp.path().join("exports").join("card.md");
    export_share_card(&rep, &svg_path).expect("export svg");
    export_share_card(&rep, &md_path).expect("export md");
    assert_eq!(fs::read_to_string(&svg_path).unwrap(), svg);
    assert_eq!(fs::read_to_string(&md_path).unwrap(), md);
}

#[test]
fn formatting_helpers_range_parsing_and_missing_log_empty_report() {
    assert_eq!(format_tokens(0), "0");
    assert_eq!(format_tokens(950), "950");
    assert_eq!(format_tokens(418_200), "418.2K");
    assert_eq!(format_tokens(12_400_000), "12.4M");
    assert_eq!(format_tokens(2_500_000_000), "2.5B");

    assert_eq!(format_cost(0.0), "$0.00");
    assert_eq!(format_cost(-5.0), "$0.00");
    assert_eq!(format_cost(f64::NAN), "$0.00");
    assert_eq!(format_cost(0.004), "$0.004");
    assert_eq!(format_cost(1.42), "$1.42");

    assert_eq!(format_duration_ms(42_000), "42s");
    assert_eq!(format_duration_ms((14 * 60 + 5) * 1000), "14m 05s");
    assert_eq!(format_duration_ms((3 * 3600 + 12 * 60) * 1000), "3h 12m");

    assert_eq!(UsageRange::parse("7d").unwrap(), UsageRange::Days7);
    assert_eq!(UsageRange::parse("30D").unwrap(), UsageRange::Days30);
    assert_eq!(UsageRange::parse("90d").unwrap(), UsageRange::Days90);
    assert_eq!(UsageRange::parse("1y").unwrap(), UsageRange::Year1);
    assert_eq!(UsageRange::parse("all").unwrap(), UsageRange::All);
    assert!(UsageRange::parse("bogus").is_err());
    assert_eq!(UsageRange::all_variants().len(), 5);

    // Missing log file returns empty SyncStats & renders cleanly without panic
    let tmp = tempfile::tempdir().unwrap();
    let rep = load_usage_report(tmp.path(), UsageFilter::default()).expect("empty report");
    assert_eq!(rep.total_tokens, 0);
    assert_eq!(rep.estimated_cache_savings_usd, 0.0);
    assert_eq!(rep.current_streak, 0);
    assert!(render_cli_dashboard(&rep, false).contains("No usage recorded yet"));
    assert!(render_share_card_svg(&rep).starts_with("<svg "));
}

#[test]
fn range_filtering_and_deferred_title_refresh() {
    let tmp = tempfile::tempdir().unwrap();
    let sessions = SessionStore::new(tmp.path().to_path_buf());
    let ws = tmp.path().join("ws-range");
    fs::create_dir_all(&ws).unwrap();
    let proj = sessions.ensure_project(&ws).unwrap();
    let conv_old = sessions
        .create_conversation(&proj.id, Some("Legacy Refactor"))
        .unwrap();
    let conv_recent = sessions
        .create_conversation(&proj.id, Some("New Conversation"))
        .unwrap();

    let log_path = default_log_path(tmp.path());
    append_events(
        &log_path,
        &[
            // 40 days before today (2026-05-03): larger call, outside 7d window
            make_llm_event(
                1,
                utc_ms(2026, 5, 3, 12, 0, 0),
                Some(&proj.id),
                Some(&conv_old.id),
                "specifier",
                "claude-opus-4",
                50_000,
                10_000,
                10_000,
                0,
                1.50,
                8_000,
            ),
            // 2 days before today (2026-06-10): smaller call, inside 7d window
            make_llm_event(
                2,
                utc_ms(2026, 6, 10, 12, 0, 0),
                Some(&proj.id),
                Some(&conv_recent.id),
                "executor",
                "gpt-5.4",
                3_000,
                1_500,
                500,
                0,
                0.08,
                1_000,
            ),
        ],
    );

    let mut store = UsageStore::open(tmp.path()).unwrap();
    // Initial sync with SessionStore while conv_recent still has default "New Conversation" title
    store
        .sync_from_log_with_tz(&log_path, Some(&sessions), Some(0))
        .unwrap();

    // Rename conversation in SessionStore, then re-sync with zero new log bytes
    sessions
        .rename_conversation(&proj.id, &conv_recent.id, "Fresh Feature Ship")
        .unwrap();
    let s_refresh = store
        .sync_from_log_with_tz(&log_path, Some(&sessions), Some(0))
        .unwrap();
    assert_eq!(s_refresh.events_processed, 0);

    // Query 7d window anchored at 2026-06-12: excludes 2026-05-03 from totals, peak_day, peak_call, chats!
    let r7 = store
        .query_report(&UsageFilter {
            range: UsageRange::Days7,
            project_id: Some(proj.id.clone()),
            scope_label: Some(proj.name.clone()),
            today: Some(date(2026, 6, 12)),
        })
        .unwrap();
    assert_eq!(r7.total_tokens, 3_500);
    assert_eq!(r7.llm_calls, 1);
    assert_eq!(r7.total_chats, 1);
    assert_eq!(r7.peak_day.as_ref().unwrap().day, "2026-06-10");
    assert_eq!(r7.peak_call.as_ref().unwrap().total_tokens, 3_500);
    assert_eq!(r7.peak_call.as_ref().unwrap().model, "gpt-5.4");
    assert_eq!(
        r7.longest_chat_by_tokens.as_ref().unwrap().title,
        "Fresh Feature Ship",
        "placeholder title must refresh from SessionStore on re-sync"
    );
    // All-time active days still sees both days across history
    assert_eq!(r7.all_time_active_days, 2);

    // Verify colored dashboard aligns non-heatmap lines identically to plain dashboard when ANSI stripped
    let strip_ansi = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for esc in chars.by_ref() {
                    if esc == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    };
    let colored = strip_ansi(&render_cli_dashboard(&r7, true));
    let plain = render_cli_dashboard(&r7, false);
    for (cl, pl) in colored.lines().zip(plain.lines()) {
        if !pl.contains('·') && !pl.contains('░') && !pl.contains('█') {
            assert_eq!(cl, pl, "colored output must match plain alignment when ANSI stripped");
        }
    }
}

#[test]
fn failed_zero_token_calls_ignored_session_scope_fallback_and_tui_stats_modal() {
    use mochi::config::{MochiConfig, UserSettings};
    use mochi::tui_state::{AppState, UiCommand, UiUpdate};
    use opentui::input::{KeyCode, Modifiers};

    let tmp = tempfile::tempdir().unwrap();
    let log_path = default_log_path(tmp.path());

    // 1. Failed zero-token call on 2026-06-14 must NOT inflate active days, streaks, or calls.
    let failed_call = SystemEvent {
        seq: 1,
        ts_ms: utc_ms(2026, 6, 14, 10, 0, 0),
        ts: "2026-06-14T10:00:00Z".into(),
        uptime_ms: 100,
        project_id: Some("proj-a".into()),
        conversation_id: Some("conv-err".into()),
        kind: SystemEventKind::LlmCall(LlmCallTrace {
            call_seq: 1,
            session: "specifier".into(),
            session_id: "mochi:proj-a:conv-err:specifier:1".into(),
            model: "gpt-5.4".into(),
            latency_ms: 150,
            input_items: 2,
            input_tokens: 0,
            cached_tokens: 0,
            cache_hit_pct: 0.0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cost_usd: 0.0,
            prefix_stable: None,
            error: Some("HTTP 401 unauthorized".into()),
        }),
    };
    // 2. Successful call with missing top-level project_id/conversation_id recovers scope from session_id.
    let recovered = SystemEvent {
        seq: 2,
        ts_ms: utc_ms(2026, 6, 15, 11, 0, 0),
        ts: "2026-06-15T11:00:00Z".into(),
        uptime_ms: 200,
        project_id: None,
        conversation_id: None,
        kind: SystemEventKind::LlmCall(LlmCallTrace {
            call_seq: 2,
            session: "executor".into(),
            session_id: "mochi:proj-sid:conv-sid:executor:1".into(),
            model: "claude-sonnet".into(),
            latency_ms: 400,
            input_items: 3,
            input_tokens: 2_000,
            cached_tokens: 1_000,
            cache_hit_pct: 50.0,
            output_tokens: 500,
            reasoning_tokens: 0,
            cost_usd: 0.08,
            prefix_stable: Some(true),
            error: None,
        }),
    };
    append_events(&log_path, &[failed_call, recovered]);

    let mut store = UsageStore::open(tmp.path()).unwrap();
    let sync = store.sync_from_log_with_tz(&log_path, None, Some(0)).unwrap();
    assert_eq!(sync.llm_calls_added, 1, "zero-token failed call must be skipped");

    let rep = store
        .query_report(&UsageFilter {
            range: UsageRange::All,
            project_id: Some("proj-sid".into()),
            scope_label: None,
            today: Some(date(2026, 6, 15)),
        })
        .unwrap();
    assert_eq!(rep.llm_calls, 1);
    assert_eq!(rep.total_tokens, 2_500);
    assert_eq!(rep.current_streak, 1);
    assert_eq!(rep.all_time_active_days, 1);
    assert_eq!(rep.peak_chat.as_ref().unwrap().conversation_id, "conv-sid");

    // 3. TUI /stats modal key transitions: open via slash, switch range, toggle project, scrub, export, Esc close.
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    let cfg = MochiConfig::for_workspace(&ws);
    let mut app = AppState::from_config_with_data_dir(
        &cfg,
        &UserSettings::default(),
        tmp.path().join("config.toml"),
        tmp.path().to_path_buf(),
    );
    app.wizard.active = false;
    app.input = "/stats".into();
    let cmd = app.submit_chat_input();
    assert!(matches!(cmd, Some(UiCommand::LoadStats { range: UsageRange::All, project_only: false })));
    assert!(app.stats_modal.open && app.has_blocking_modal());

    app.apply_update(UiUpdate::StatsLoaded(Ok(Box::new(rep))));
    assert!(!app.stats_modal.loading && app.stats_modal.report.is_some());

    assert!(matches!(
        app.handle_key(KeyCode::Char('1'), Modifiers::NONE),
        Some(UiCommand::LoadStats { range: UsageRange::Days7, project_only: false })
    ));
    assert!(matches!(
        app.handle_key(KeyCode::Char('p'), Modifiers::NONE),
        Some(UiCommand::LoadStats { range: UsageRange::Days7, project_only: true })
    ));
    let prev_w = app.stats_modal.cursor_week;
    assert!(app.handle_key(KeyCode::Left, Modifiers::NONE).is_none());
    assert_eq!(app.stats_modal.cursor_week, prev_w.saturating_sub(1));
    assert!(matches!(
        app.handle_key(KeyCode::Char('e'), Modifiers::NONE),
        Some(UiCommand::ExportStatsCard { open_after: false, .. })
    ));
    assert!(app.handle_key(KeyCode::Escape, Modifiers::NONE).is_none());
    assert!(!app.stats_modal.open);
}
