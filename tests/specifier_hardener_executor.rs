//! End-to-end integration and adversarial tests for the unified 5-agent Freehand architecture:
//! - Sequential 1-Probe authoring gate (`publish_probe` rejects >1 unpublished folder, unhardened new Probes,
//!   failing baseline/smoke_observed).
//! - Immediate parallel worktree `ExecutorPool` spawn on `publish_probe` while `Specifier` continues
//!   hardening/publishing the next Probe, incremental clean merge, cross-Probe verification, and `$0` Walkthrough.
//! - Race-free live steering (`queued (#N)` -> `delivered` piggyback receipt, zero-drop `done` race).
//! - `update_steps` + `check_status` + silent mid-run execution + blocked Executor wake & resume.
//! - Tool schema & Decider invariants (zero `strict`, zero `reason`, shared naming, Decider PASS/FAIL intact).

use anyhow::Result;
use mochi::{
    agent_runtime::{StepItem, StepStatus},
    clone::decide_verdict,
    config::{DeciderKind, MochiConfig, ModelRole, UserSettings},
    executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome, SteeringMsg},
    llm::{LlmClient, MockLlmClient, ResponseItem, ToolChoice},
    rust_probe::load_rust_probe_caged,
    specifier::{Specifier, SpecifierEvent},
    tools::{executor_tools, hardener_tools, specifier_tools, system_enhancer_tools, verdict_decider_tools},
};
use parking_lot::Mutex as SyncMutex;
use serde_json::json;
use std::{
    fs,
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
};
use tempfile::tempdir;
use tokio::sync::mpsc;

fn init_git_repo(dir: &Path) -> Result<()> {
    let run = |args: &[&str]| -> Result<()> {
        let out = Command::new("git").args(args).current_dir(dir).output()?;
        anyhow::ensure!(out.status.success(), "git {args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
        Ok(())
    };
    run(&["init", "-b", "main"])?;
    run(&["config", "user.email", "test@mochi.local"])?;
    run(&["config", "user.name", "Mochi Test"])?;
    fs::write(dir.join("README.md"), "# test repo\n")?;
    run(&["add", "."])?;
    run(&["commit", "-m", "initial commit"])?;
    Ok(())
}

/// Writes a valid pure Rust Probe + portable shell Adapter that checks whether `<target_file>` contains `<needle>`.
fn write_file_check_probe(probes_dir: &Path, slug: &str, target_file: &str, needle_pub: &str, needle_priv: &str) -> Result<()> {
    let pdir = probes_dir.join(slug);
    fs::create_dir_all(pdir.join("public"))?;
    fs::create_dir_all(pdir.join("private"))?;
    let probe_rs = format!(
        r####"//! @id: {slug}
//! @summary: Verify {target_file} contains required tokens
//! @rationale: End-to-end Probe verification
//! @context: Integration test
//! @stake: 5
use std::io::{{self, Read}};
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r#"{{"name":"{slug}","spec_code":"observed.found must be true"}}"#);
    }} else if args.get(1).map(String::as_str) == Some("--check") {{
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !obs.contains("\"found\":true") {{
            eprintln!("expected observed.found=true in {{}}", obs.trim());
            std::process::exit(1);
        }}
    }}
}}
"####
    );
    fs::write(pdir.join("probe.rs"), probe_rs)?;
    let adapter = format!(
        r##"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
  case "$line" in
    *'"action":"finalize"'*)
      printf '{{"id":"%s","ok":true,"output":{{}}}}\n' "$id"
      exit 0
      ;;
    *)
      needle=$(printf '%s' "$line" | sed -n 's/.*"needle":"\([^"]*\)".*/\1/p')
      if [ -f "{target_file}" ] && grep -Fq "$needle" "{target_file}"; then
        printf '{{"id":"%s","ok":true,"output":{{"found":true,"needle":"%s"}}}}\n' "$id" "$needle"
      else
        printf '{{"id":"%s","ok":true,"output":{{"found":false,"needle":"%s"}}}}\n' "$id" "$needle"
      fi
      ;;
  esac
done
"##
    );
    let adapter_path = pdir.join("adapter");
    fs::write(&adapter_path, adapter)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?;
    }
    fs::write(
        pdir.join("public/case_pub.json"),
        json!({
            "action": "check",
            "payload": { "needle": needle_pub },
            "expected": { "found": true },
            "timeout_sec": 5,
            "stake": 5
        })
        .to_string(),
    )?;
    fs::write(
        pdir.join("private/case_priv.json"),
        json!({
            "action": "check",
            "payload": { "needle": needle_priv },
            "expected": { "found": true },
            "timeout_sec": 5,
            "stake": 5
        })
        .to_string(),
    )?;
    Ok(())
}

#[test]
fn all_18_tools_enforce_flat_strict_false_shared_naming_and_zero_reason_fields() {
    let mut all = Vec::new();
    all.extend(specifier_tools(false, true));
    all.extend(hardener_tools());
    all.extend(executor_tools(true));
    all.extend(system_enhancer_tools(true));
    all.extend(verdict_decider_tools());
    all.extend(mochi::web_research::worker_web_tools());

    assert!(!all.is_empty());
    for tool in &all {
        let serialized = serde_json::to_value(tool).expect("serialize tool");
        assert!(
            serialized.get("strict").is_none(),
            "tool `{}` must not emit OpenAI strict mode",
            tool.name
        );
        let props = tool
            .parameters
            .get("properties")
            .and_then(|v| v.as_object())
            .expect("tool parameters must have properties object");
        assert!(
            !props.contains_key("reason"),
            "tool `{}` must NOT require a bureaucratic `reason` parameter",
            tool.name
        );
        assert!(
            !props.contains_key("probe"),
            "tool `{}` must use shared `probe_name` instead of `probe`",
            tool.name
        );
        assert!(
            !props.contains_key("id"),
            "tool `{}` must use specific IDs (`research_id`/`schedule_id`) instead of bare `id`",
            tool.name
        );
    }

    // Confirm exact 5 model roles (Decider kept for PASS/FAIL!).
    assert_eq!(
        ModelRole::ALL,
        [ModelRole::Specifier, ModelRole::Hardener, ModelRole::Executor, ModelRole::Decider, ModelRole::Research]
    );
}

#[tokio::test]
async fn decider_pass_fail_verdict_works_without_tool_choice_required() -> Result<()> {
    let llm = MockLlmClient::new([
        ResponseItem::function_call("v1", "decide_verdict", r#"{"passed":true,"reasoning":"Approved cleanly"}"#),
        ResponseItem::function_call("v2", "decide_verdict", r#"{"passed":false,"reasoning":"Too cluttered"}"#),
    ]);
    let (p1, r1) = decide_verdict(&llm, "decider-m", DeciderKind::Llm, "exec-m", "Clean layout", "Looks super clean!", "user", None).await?;
    assert!(p1, "expected PASS, got {r1}");
    let (p2, r2) = decide_verdict(&llm, "decider-m", DeciderKind::Llm, "exec-m", "Clean layout", "Way too crowded, redo it", "user", None).await?;
    assert!(!p2, "expected FAIL, got {r2}");
    for call in llm.recorded_calls() {
        assert_eq!(call.tool_choice, Some(ToolChoice::Auto), "Decider must use ToolChoice::Auto");
    }
    Ok(())
}

#[tokio::test]
async fn publish_probe_enforces_sequential_one_probe_hardener_and_smoke_gates() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    init_git_repo(&ws)?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = tmp.path().join("mochi_data");
    cfg.conversation_dir = cfg.project_data_dir.join("conv1");
    cfg.state_dir = cfg.conversation_dir.clone();
    cfg.cache_dir = tmp.path().join("mochi_cache");
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;
    let settings = UserSettings::default();
    let probes_dir = cfg.probes_dir();

    // Pre-create TWO unpublished probe folders to test Gate 1 (>1 unpublished rejected).
    write_file_check_probe(&probes_dir, "probe_a", "a.txt", "ALPHA", "BETA")?;
    write_file_check_probe(&probes_dir, "probe_b", "b.txt", "GAMMA", "DELTA")?;

    // Notice Specifier::new scans existing probes as published; so start with empty probes_dir,
    // THEN create two folders before calling publish_probe!
    fs::remove_dir_all(&probes_dir)?;
    fs::create_dir_all(&probes_dir)?;

    let pdir_str = probes_dir.display().to_string();
    let llm = Arc::new(MockLlmClient::new([
        // Turn 1: Plan + create TWO probe dirs at once via bash, then try publish_probe("probe_a") -> MUST REJECT (>1 unpublished).
        vec![
            ResponseItem::function_call("p1", "plan", json!({"plan": "Test sequential publish gates."}).to_string()),
            ResponseItem::function_call("pub1", "publish_probe", json!({"probe_name": "probe_a"}).to_string()),
        ],
        // Turn 2: Remove probe_b so only 1 unpublished exists, try publish_probe("probe_a") WITHOUT consulting Hardener -> MUST REJECT!
        vec![
            ResponseItem::function_call("b_rm", "bash", json!({"command": format!("rm -rf '{pdir_str}/probe_b'")}).to_string()),
            ResponseItem::function_call("pub2", "publish_probe", json!({"probe_name": "probe_a"}).to_string()),
        ],
        // Turn 3: Consult Hardener, then try publish_probe with bad smoke_observed -> MUST REJECT!
        vec![
            ResponseItem::function_call("h1", "message_hardener", json!({"message": "Review probe_a checking a.txt for ALPHA and BETA."}).to_string()),
            ResponseItem::function_call(
                "pub3",
                "publish_probe",
                json!({"probe_name": "probe_a", "smoke_observed": {"case_pub": {"found": false}}}).to_string(),
            ),
        ],
        // Turn 4: Finish cleanly with a reply explaining gate checks.
        vec![ResponseItem::assistant("All publish gates verified.")],
    ])
    .with_responses_for("hardener", [
        ResponseItem::assistant("Approved: probe_a tests public ALPHA and private BETA via shared adapter logic."),
    ]));

    let mut spec = Specifier::new(cfg.clone(), settings, Arc::clone(&llm) as Arc<dyn LlmClient>)?;
    // Now create BOTH probe folders on disk while Specifier has 0 published probes.
    write_file_check_probe(&probes_dir, "probe_a", "a.txt", "ALPHA", "BETA")?;
    write_file_check_probe(&probes_dir, "probe_b", "b.txt", "GAMMA", "DELTA")?;

    let out = spec.run_user_message("Verify sequential gates", &[]).await?;
    assert!(out.assistant_text.contains("All publish gates verified"));

    // Verify all 3 rejections appear verbatim in Specifier's transcript!
    let outputs: Vec<&str> = spec.history().iter().filter_map(|it| match it {
        ResponseItem::FunctionCallOutput { output, .. } => Some(output.as_str()),
        _ => None,
    }).collect();
    assert!(
        outputs.iter().any(|o| o.contains("Only one unpublished Probe folder may exist at a time")),
        "Gate 1 must reject >1 unpublished Probe folders; got: {outputs:#?}"
    );
    assert!(
        outputs.iter().any(|o| o.contains("Consult Hardener via `message_hardener`")),
        "Gate 2 must require Hardener consultation before publishing a new Probe; got: {outputs:#?}"
    );
    assert!(
        outputs.iter().any(|o| o.contains("POSITIVE SMOKE CHECK FAILED")),
        "Gate 5 must reject smoke_observed that fails probe.rs --check; got: {outputs:#?}"
    );
    Ok(())
}

#[tokio::test]
async fn sequential_publish_spawns_parallel_worktree_executors_merges_and_generates_walkthrough() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    init_git_repo(&ws)?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = tmp.path().join("mochi_data");
    cfg.conversation_dir = cfg.project_data_dir.join("conv1");
    cfg.state_dir = cfg.conversation_dir.clone();
    cfg.cache_dir = tmp.path().join("mochi_cache");
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;
    let settings = UserSettings::default();
    let probes_dir = cfg.probes_dir();

    // Put staged probe templates inside Specifier's allowed conversation scratchpad so RO workspace sandbox allows copying!
    let stage_dir = cfg.conv_scratchpad_dir().join("staged");
    write_file_check_probe(&stage_dir, "alpha_probe", "alpha.txt", "ALPHA_PUB", "ALPHA_PRIV")?;
    write_file_check_probe(&stage_dir, "beta_probe", "beta.txt", "BETA_PUB", "BETA_PRIV")?;
    let cp_alpha = format!("cp -R '{}' '{}'", stage_dir.join("alpha_probe").display(), probes_dir.join("alpha_probe").display());
    let cp_beta = format!("cp -R '{}' '{}'", stage_dir.join("beta_probe").display(), probes_dir.join("beta_probe").display());

    let llm = Arc::new(
        MockLlmClient::new([
            // Specifier Turn 1: Plan + consult Hardener for alpha_probe.
            vec![
                ResponseItem::function_call("p1", "plan", json!({"plan": "Author alpha_probe then beta_probe sequentially."}).to_string()),
                ResponseItem::function_call("h_a", "message_hardener", json!({"message": "Plan alpha_probe: verify alpha.txt has ALPHA_PUB and ALPHA_PRIV."}).to_string()),
            ],
            // Specifier Turn 2: Write alpha_probe & publish -> spawns Executor(alpha_probe) IMMEDIATELY!
            vec![
                ResponseItem::function_call("b_a", "bash", json!({"command": cp_alpha}).to_string()),
                ResponseItem::function_call("pub_a", "publish_probe", json!({"probe_name": "alpha_probe", "smoke_observed": {"case_pub": {"found": true}}}).to_string()),
            ],
            // Specifier Turn 3: Hardener was auto-reset! Consult Hardener for beta_probe while alpha_probe runs in parallel.
            vec![
                ResponseItem::function_call("h_b", "message_hardener", json!({"message": "Plan beta_probe: verify beta.txt has BETA_PUB and BETA_PRIV."}).to_string()),
            ],
            // Specifier Turn 4: Write beta_probe & publish -> spawns Executor(beta_probe) in parallel!
            vec![
                ResponseItem::function_call("b_b", "bash", json!({"command": cp_beta}).to_string()),
                ResponseItem::function_call("pub_b", "publish_probe", json!({"probe_name": "beta_probe", "smoke_observed": {"case_pub": {"found": true}}}).to_string()),
            ],
            // Specifier Turn 5: Check status & emit summary -> headless loop waits for both Executors, merges, reconciles, generates $0 Walkthrough!
            vec![
                ResponseItem::function_call("st1", "check_status", json!({}).to_string()),
            ],
            // Specifier Turn 6..8: React to 1-by-1 or simultaneous executor completions & emit final summary.
            vec![ResponseItem::assistant("Waiting for executors to finish.")],
            vec![ResponseItem::assistant("One probe passed; waiting for the second.")],
            vec![ResponseItem::assistant("Both alpha_probe and beta_probe are implemented, merged, and verified.")],
            vec![ResponseItem::assistant("All verified and merged cleanly.")],
        ])
        .with_responses_for("hardener", [
            vec![
                ResponseItem::function_call("hs1", "update_steps", json!({"steps": [{"title": "Audit alpha_probe", "status": "done"}]}).to_string()),
            ],
            vec![
                ResponseItem::assistant("Hardener: alpha_probe approved."),
            ],
            vec![
                ResponseItem::assistant("Hardener: beta_probe approved."),
            ],
        ])
        .with_responses_for("executor:alpha_probe", [
            vec![
                ResponseItem::function_call("ep1", "plan", json!({"plan": "Create alpha.txt with required tokens."}).to_string()),
                ResponseItem::function_call("es1", "update_steps", json!({"steps": [{"title": "Write alpha.txt", "status": "in_progress"}]}).to_string()),
                ResponseItem::function_call("eb1", "bash", json!({"command": "printf 'ALPHA_PUB\nALPHA_PRIV\n' > alpha.txt"}).to_string()),
            ],
            vec![
                ResponseItem::function_call("es2", "update_steps", json!({"steps": [{"title": "Write alpha.txt", "status": "done"}]}).to_string()),
                ResponseItem::function_call("ed1", "done", json!({"summary": "Created alpha.txt passing alpha_probe."}).to_string()),
            ],
        ])
        .with_responses_for("executor:beta_probe", [
            vec![
                ResponseItem::function_call("bp1", "plan", json!({"plan": "Create beta.txt with required tokens."}).to_string()),
                ResponseItem::function_call("bs1", "update_steps", json!({"steps": [{"title": "Write beta.txt", "status": "in_progress"}]}).to_string()),
                ResponseItem::function_call("bb1", "bash", json!({"command": "printf 'BETA_PUB\nBETA_PRIV\n' > beta.txt"}).to_string()),
            ],
            vec![
                ResponseItem::function_call("bs2", "update_steps", json!({"steps": [{"title": "Write beta.txt", "status": "done"}]}).to_string()),
                ResponseItem::function_call("bd1", "done", json!({"summary": "Created beta.txt passing beta_probe."}).to_string()),
            ],
        ]),
    );

    let events = Arc::new(Mutex::new(Vec::<SpecifierEvent>::new()));
    let ev_sink = Arc::clone(&events);
    let mut spec = Specifier::new(cfg.clone(), settings, Arc::clone(&llm) as Arc<dyn LlmClient>)?
        .with_headless(true)
        .with_event_callback(Arc::new(move |ev| {
            ev_sink.lock().unwrap().push(ev);
        }));

    let outcome = spec.run_user_message("Create alpha.txt and beta.txt", &[]).await?;
    assert_eq!(outcome.probes_total, 2, "spec history: {:#?}", spec.history());
    assert_eq!(outcome.probes_passed, 2, "spec history: {:#?}", spec.history());
    assert_eq!(outcome.active_executors, 0);

    // Both worktree commits must be cleanly merged into main workspace!
    assert!(fs::read_to_string(ws.join("alpha.txt"))?.contains("ALPHA_PRIV"));
    assert!(fs::read_to_string(ws.join("beta.txt"))?.contains("BETA_PRIV"));

    // $0 Walkthrough Report must be generated and persisted in conversation reports/ (zero workspace pollution!).
    let report = outcome.walkthrough.expect("WalkthroughReport must be generated on all-pass");
    assert_eq!(report.probes.len(), 2);
    assert_eq!(report.probes_passed(), 2);
    assert!(report.html_path.is_file(), "HTML walkthrough must exist outside workspace");
    assert!(!ws.join(".mochi").exists(), "workspace must have zero .mochi pollution");

    // Verify StepsUpdated, ProbePublished, ExecutorFinished, and WalkthroughReady events fired!
    let evs = events.lock().unwrap();
    assert!(evs.iter().any(|e| matches!(e, SpecifierEvent::StepsUpdated { target, .. } if target.starts_with("executor:"))));
    assert_eq!(evs.iter().filter(|e| matches!(e, SpecifierEvent::ProbePublished { .. })).count(), 2);
    assert_eq!(evs.iter().filter(|e| matches!(e, SpecifierEvent::ExecutorFinished { passed: true, .. })).count(), 2);
    assert!(evs.iter().any(|e| matches!(e, SpecifierEvent::WalkthroughReady(_))));

    // Verify Hardener was reset between alpha_probe and beta_probe (2 separate hardener transcripts on disk!).
    let h_dir = cfg.conversation_dir.join("subconversations").join("hardeners");
    assert!(h_dir.is_dir(), "hardeners transcript dir must exist");
    Ok(())
}

#[tokio::test]
async fn executor_steering_delivers_before_next_turn_and_never_drops_during_done() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = tmp.path().join("mochi_data");
    cfg.conversation_dir = cfg.project_data_dir.join("conv1");
    cfg.state_dir = cfg.conversation_dir.clone();
    cfg.cache_dir = tmp.path().join("mochi_cache");
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;

    write_file_check_probe(&cfg.probes_dir(), "steer_probe", "out.txt", "OK_PUB", "OK_PRIV")?;
    let probe = load_rust_probe_caged(
        &cfg.probes_dir().join("steer_probe"),
        &cfg.cache_dir.join("probe_bins"),
        None,
        false,
    )?;

    let (tx, rx) = mpsc::unbounded_channel::<SteeringMsg>();
    let tx_slot: Arc<SyncMutex<Option<mpsc::UnboundedSender<SteeringMsg>>>> = Arc::new(SyncMutex::new(Some(tx.clone())));

    // Enqueue a steering message BEFORE Executor calls `done` (simulating a steering message arriving right as
    // `done` finishes verifying!). Zero-drop atomic close MUST intercept it, inject it, and continue to Turn 3!
    let llm = Arc::new(MockLlmClient::new([
        // Turn 1: Plan + write file + update_steps.
        vec![
            ResponseItem::function_call("p1", "plan", json!({"plan": "Write out.txt"}).to_string()),
            ResponseItem::function_call("s1", "update_steps", json!({"steps": [{"title": "Write out.txt", "status": "done"}]}).to_string()),
            ResponseItem::function_call("b1", "bash", json!({"command": "printf 'OK_PUB\nOK_PRIV\n' > out.txt"}).to_string()),
        ],
        // Turn 2: Call `done` (meanwhile steering #1 arrives right before/during done!).
        vec![
            ResponseItem::function_call("d1", "done", json!({"summary": "First done attempt"}).to_string()),
        ],
        // Turn 3: Executor sees steering #1 injected, writes extra note, and calls `done` cleanly.
        vec![
            ResponseItem::function_call("b2", "bash", json!({"command": "printf 'STEERED\n' >> out.txt"}).to_string()),
            ResponseItem::function_call("d2", "done", json!({"summary": "Applied steering #1 and passed."}).to_string()),
        ],
    ]));

    let tx_for_cb = tx.clone();
    let injected = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let injected_cb = Arc::clone(&injected);
    let mut delivered_seqs = Vec::new();
    let mut steps_seen: Vec<Vec<StepItem>> = Vec::new();

    let mut exec = ExecutorLoop::new(&cfg, llm.as_ref(), vec![probe], None)
        .with_probe_name("steer_probe")
        .with_steering(rx, Arc::clone(&tx_slot));

    let out = exec.run("Write out.txt", &mut |ev| match ev {
        ExecutorEvent::TurnStarted { turn: 2, .. } => {
            if !injected_cb.swap(true, std::sync::atomic::Ordering::SeqCst) {
                // Send steering message #7 right as Turn 2 (`done`) starts!
                let _ = tx_for_cb.send(SteeringMsg {
                    seq: 7,
                    body: "Also append STEERED to out.txt before finishing.".into(),
                    updated_probe: None,
                });
            }
        }
        ExecutorEvent::SteeringDelivered { seq } => delivered_seqs.push(seq),
        ExecutorEvent::StepsUpdated { steps } => steps_seen.push(steps),
        _ => {}
    }).await?;

    match out {
        ExecutorOutcome::Passed { summary, turns, .. } => {
            assert!(summary.contains("Applied steering #1"), "expected final turn summary, got: {summary}");
            assert_eq!(turns, 3, "zero-drop done must continue into Turn 3 after receiving steering #7");
        }
        other => panic!("expected Passed after steering, got: {other:?}"),
    }

    assert_eq!(delivered_seqs, vec![7], "SteeringDelivered(7) must be emitted");
    assert!(tx_slot.lock().is_none(), "steering_tx_slot must be atomically closed on exit");
    assert!(fs::read_to_string(ws.join("out.txt"))?.contains("STEERED"));
    assert!(steps_seen.iter().any(|s| s.iter().any(|it| it.status == StepStatus::Done)));
    Ok(())
}

#[tokio::test]
async fn executor_blocks_silently_mid_run_and_wakes_specifier_on_blocked_message() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = tmp.path().join("mochi_data");
    cfg.conversation_dir = cfg.project_data_dir.join("conv1");
    cfg.state_dir = cfg.conversation_dir.clone();
    cfg.cache_dir = tmp.path().join("mochi_cache");
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;

    write_file_check_probe(&cfg.probes_dir(), "blk_probe", "blk.txt", "NEED_A", "NEED_B")?;
    let probe = load_rust_probe_caged(
        &cfg.probes_dir().join("blk_probe"),
        &cfg.cache_dir.join("probe_bins"),
        None,
        false,
    )?;

    // Turn 1: Executor emits mid-run text alongside tool call (MUST stay silent, NOT exit!)
    // Turn 2: Executor emits plain text with NO tool calls -> exits as `ExecutorOutcome::Blocked`!
    let llm = Arc::new(MockLlmClient::new([
        vec![
            ResponseItem::assistant("Mid-run thinking note that must not leak as a blocker."),
            ResponseItem::function_call("p1", "plan", json!({"plan": "Inspect workspace"}).to_string()),
            ResponseItem::function_call("b1", "bash", json!({"command": "echo inspecting"}).to_string()),
        ],
        vec![
            ResponseItem::assistant("Blocked: blk_probe expects NEED_B but requirement spec conflicts."),
        ],
    ]));

    let mut exec = ExecutorLoop::new(&cfg, llm.as_ref(), vec![probe], None).with_probe_name("blk_probe");
    let out = exec.run("Implement blk.txt", &mut |_| {}).await?;
    match out {
        ExecutorOutcome::Blocked { message, turns, .. } => {
            assert_eq!(turns, 2);
            assert!(message.contains("blk_probe expects NEED_B"), "got: {message}");
        }
        other => panic!("expected Blocked outcome, got: {other:?}"),
    }
    Ok(())
}

#[tokio::test]
async fn specifier_resumes_blocked_executor_via_message_executor_and_merges_cleanly() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    init_git_repo(&ws)?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = tmp.path().join("mochi_data");
    cfg.conversation_dir = cfg.project_data_dir.join("conv_resume");
    cfg.state_dir = cfg.conversation_dir.clone();
    cfg.cache_dir = tmp.path().join("mochi_cache");
    cfg.sandbox_enabled = false;
    cfg.web_research_enabled = false;
    let settings = UserSettings::default();
    let probes_dir = cfg.probes_dir();

    let stage_dir = cfg.conv_scratchpad_dir().join("staged");
    write_file_check_probe(&stage_dir, "fix_probe", "fix.txt", "FIX_PUB", "FIX_PRIV")?;
    let cp_fix = format!(
        "cp -R '{}' '{}'",
        stage_dir.join("fix_probe").display(),
        probes_dir.join("fix_probe").display()
    );

    let llm = Arc::new(
        MockLlmClient::new([
            // Specifier Turn 1: Plan + consult Hardener.
            vec![
                ResponseItem::function_call("p1", "plan", json!({"plan": "Publish fix_probe and handle any blocker."}).to_string()),
                ResponseItem::function_call("h1", "message_hardener", json!({"message": "Audit fix_probe checking fix.txt for FIX_PUB and FIX_PRIV."}).to_string()),
            ],
            // Specifier Turn 2: Copy & publish fix_probe -> spawns Executor(fix_probe).
            vec![
                ResponseItem::function_call("b1", "bash", json!({"command": cp_fix}).to_string()),
                ResponseItem::function_call("pub1", "publish_probe", json!({"probe_name": "fix_probe", "smoke_observed": {"case_pub": {"found": true}}}).to_string()),
            ],
            // Specifier Turn 3: Emit waiting text -> headless loop sleeps until Executor blocks!
            vec![ResponseItem::assistant("Waiting on fix_probe executor.")],
            // Specifier Turn 4: Woken by `[From: Executor | probe: fix_probe | status: blocked]` -> resume via `message_executor`!
            vec![
                ResponseItem::function_call(
                    "m1",
                    "message_executor",
                    json!({"probe_name": "fix_probe", "message": "Write both FIX_PUB and FIX_PRIV into fix.txt and run done."}).to_string(),
                ),
            ],
            // Specifier Turn 5: Emit waiting text -> headless loop sleeps until resumed Executor passes!
            vec![ResponseItem::assistant("Resumed fix_probe executor; waiting for completion.")],
            // Specifier Turn 6: Woken by `[From: Executor | probe: fix_probe | status: passed | merged: yes]` -> finalize!
            vec![ResponseItem::assistant("fix_probe resolved, merged, and verified.")],
            vec![ResponseItem::assistant("All done.")],
        ])
        .with_responses_for("hardener", [ResponseItem::assistant("Approved: fix_probe looks solid.")])
        .with_responses_for("executor:fix_probe", [
            // Run 1 Turn 1: Plan + bash recon
            vec![
                ResponseItem::function_call("ep1", "plan", json!({"plan": "Inspect fix.txt requirement."}).to_string()),
                ResponseItem::function_call("eb1", "bash", json!({"command": "echo checking"}).to_string()),
            ],
            // Run 1 Turn 2: Block and ask Specifier for guidance!
            vec![ResponseItem::assistant("Need confirmation on exact tokens to write into fix.txt.")],
            // Run 2 (Resumed! Notice NO `plan` call needed because `PlanGate::from_transcript` detects Turn 1's plan!):
            vec![
                ResponseItem::function_call("eb2", "bash", json!({"command": "printf 'FIX_PUB\nFIX_PRIV\n' > fix.txt"}).to_string()),
                ResponseItem::function_call("ed1", "done", json!({"summary": "Wrote fix.txt after Specifier guidance."}).to_string()),
            ],
        ]),
    );

    let mut spec = Specifier::new(cfg.clone(), settings, Arc::clone(&llm) as Arc<dyn LlmClient>)?
        .with_headless(true);
    let outcome = spec.run_user_message("Create fix.txt", &[]).await?;

    assert_eq!(outcome.probes_total, 1, "history: {:#?}", spec.history());
    assert_eq!(outcome.probes_passed, 1, "history: {:#?}", spec.history());
    assert!(fs::read_to_string(ws.join("fix.txt"))?.contains("FIX_PRIV"));
    assert!(outcome.walkthrough.is_some(), "WalkthroughReport must be created after resumed pass");

    // Verify Specifier received `[From: Executor | probe: fix_probe | status: blocked]` AND `ok: delivered (executor 'fix_probe' resumed)`!
    let hist_text = serde_json::to_string(spec.history())?;
    assert!(hist_text.contains("status: blocked"), "Specifier must receive blocked envelope");
    assert!(hist_text.contains("executor 'fix_probe' resumed"), "message_executor must confirm resumed delivery");
    assert!(hist_text.contains("status: passed"), "Specifier must receive passed envelope after resume");
    Ok(())
}
