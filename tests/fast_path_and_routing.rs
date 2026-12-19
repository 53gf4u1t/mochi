use anyhow::Result;
use mochi::config::MochiConfig;
use mochi::ledger::{LivingLedger, RequirementStatus};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::companion::{Companion, DispatchedPlan, PENDING_WIRE_NOTE, PlanDispatchCallback, UserAnswer};
use mochi::probe::{ProbeReport, RequestOutcome};
use mochi::system_log::SystemLogLlmClient;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tempfile::tempdir;

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().expect("git");
    assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
}

fn init_git_repo_with_val(dir: &Path, val: &str) {
    fs::write(dir.join("value.txt"), val).unwrap();
    git(dir, &["init", "-b", "main"]);
    git(dir, &["config", "user.name", "Test"]);
    git(dir, &["config", "user.email", "t@test"]);
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-m", "init"]);
}

fn val_probe_src() -> &'static str {
    r##"//! @id: calc-val
//! @summary: Verify value.txt equals expected val
//! @rationale: Keep configured numeric output exact
//! @context: Reads value.txt via calc adapter
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--describe") {
        println!("{}", r#"{"name":"calc","spec_code":"observed.val == expected.val"}"#);
    } else if args.iter().any(|a| a == "--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let needle_exp = s.split("\"expected\":{\"val\":\"").nth(1).and_then(|t| t.split('"').next()).unwrap_or("");
        let needle_obs = s.split("\"observed\":{\"val\":\"").nth(1).and_then(|t| t.split('"').next()).unwrap_or("");
        if !needle_exp.is_empty() && needle_exp == needle_obs { println!("ok"); } else { eprintln!("expected {needle_exp}, got {needle_obs}"); std::process::exit(1); }
    }
}
"##
}

fn calc_adapter_py() -> &'static str {
    "#!/usr/bin/env python3\nimport json,sys,pathlib\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n p=pathlib.Path('value.txt')\n v=p.read_text().strip() if p.is_file() else ''\n print(json.dumps({'id':r['id'],'ok':True,'output':{'val':v}}),flush=True)\n"
}

fn write_val_probe_folder(probes_dir: &Path, expected: &str) {
    let dir = probes_dir.join("calc");
    fs::create_dir_all(dir.join("public")).unwrap();
    fs::write(dir.join("probe.rs"), val_probe_src()).unwrap();
    fs::write(dir.join("adapter"), calc_adapter_py()).unwrap();
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(dir.join("adapter"), fs::Permissions::from_mode(0o755)).unwrap(); }
    fs::write(dir.join("public/r1.json"), format!(r#"{{"action":"read","payload":{{}},"expected":{{"val":"{expected}"}}}}"#)).unwrap();
}

fn write_val_probe_cmd(probes_dir: &Path, expected: &str) -> String {
    let dir = probes_dir.join("calc");
    format!(
        "mkdir -p '{d}/public' && cat <<'EOF' > '{d}/probe.rs'\n{src}\nEOF\ncat <<'EOF' > '{d}/adapter'\n{ad}\nEOF\nchmod +x '{d}/adapter'\nprintf '%s' '{{\"action\":\"read\",\"payload\":{{}},\"expected\":{{\"val\":\"{expected}\"}}}}' > '{d}/public/r1.json'",
        d = dir.display(),
        src = val_probe_src(),
        ad = calc_adapter_py(),
    )
}

#[test]
fn living_ledger_records_probe_reports_and_preserves_across_reconcile() -> Result<()> {
    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    fs::create_dir_all(cfg.probes_dir())?;
    write_val_probe_folder(&cfg.probes_dir(), "42");

    let rep = ProbeReport {
        probe_name: "calc".into(),
        outcomes: vec![RequestOutcome {
            request_id: "r1".into(), passed: true, from_cache: false, escalated: false, is_private: false,
            adapter_error: false, skipped: false,
            confidence: None, summary: "ok".into(), raw_stdout: "{}".into(), observed_preview: None, cache_key: None, media_paths: vec![],
            escalation_prompt: None, escalation_request_id: None,
        }],
        cleanup_ok: true, cleanup_error: None, cache_hits: 0, elapsed_ms: 1_250,
    };
    assert!(rep.format_summary().contains("elapsed=1.2s") || rep.format_summary().contains("elapsed=1.3s"), "summary={}", rep.format_summary());
    assert!(mochi::probe::slow_probe_warning(45_000, 5).is_none());
    let slow_w = mochi::probe::slow_probe_warning(62_300, 11).expect("expected >45s slow probe warning");
    assert!(slow_w.contains("62.3s") && slow_w.contains("11 case(s)") && slow_w.contains("persistent process"));
    LivingLedger::record_reports_to_file(&cfg.ledger_path(), &cfg.probes_dir(), &[rep])?;
    let loaded = LivingLedger::load(cfg.ledger_path())?;
    assert_eq!(loaded.requirements[0].status, RequirementStatus::Pass);
    assert!(loaded.probe_results["calc"].passed);
    assert!(loaded.probe_results["calc"].requests["r1"].passed);

    // Reconcile preserves probe_results for surviving probes and drops removed ones
    let (rec, errs) = LivingLedger::reconcile_from_probes_dir(&cfg.probes_dir(), &loaded)?;
    assert!(errs.is_empty());
    assert!(rec.probe_results["calc"].passed);
    fs::remove_dir_all(cfg.probes_dir().join("calc"))?;
    let (rec2, _) = LivingLedger::reconcile_from_probes_dir(&cfg.probes_dir(), &rec)?;
    assert!(rec2.probe_results.is_empty());
    Ok(())
}

fn mdp_json(objective: &str, why: &str, expected: &str, done_when: &str) -> serde_json::Value {
    json!({
        "objective": objective,
        "why": why,
        "known_facts": [],
        "hypotheses": [],
        "artifacts": [],
        "requirements": [objective],
        "prohibitions": [],
        "non_goals": [],
        "expected_output": expected,
        "done_when": [done_when]
    })
}

fn probe_item_json(name: &str, _id: &str, stake: u8, objective: &str) -> serde_json::Value {
    let expected = format!("{name}.rs probe");
    let done = format!("{name} passes");
    let mut obj = mdp_json(objective, "Match user specification", &expected, &done);
    let map = obj.as_object_mut().unwrap();
    map.remove("prohibitions");
    map.insert("probe_name".into(), json!(name));
    map.insert("stake".into(), json!(stake));
    obj
}

#[tokio::test]
async fn fast_path_is_forbidden_when_no_probes_exist_yet() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws"); fs::create_dir_all(&ws)?;
    init_git_repo_with_val(&ws, "0");
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;

    let write_cmd = write_val_probe_cmd(&cfg.probes_dir(), "42");
    let mut fp_bad = mdp_json("edit value.txt", "quick tweak", "updated value.txt", "value.txt updated");
    fp_bad.as_object_mut().unwrap().insert("summary".into(), json!("quick tweak"));
    let mock = Arc::new(MockLlmClient::new([
        // Companion attempts fast path with 0 Probes -> MUST be rejected!
        mochi::llm::MockReply::from(ResponseItem::function_call("fp0", "dispatch_direct_executor", fp_bad.to_string())),
        // Falls back cleanly to commit_probe_plan
        mochi::llm::MockReply::from(ResponseItem::function_call("cp1", "commit_probe_plan", json!({"upsert_probes": [probe_item_json("calc", "calc-val", 8, "Verify value.txt == 42")], "remove_probes": [], "prohibitions": [], "summary": "plan calc"}).to_string())),
        // Specifier authors calc.rs
        vec![
            ResponseItem::function_call("sp0", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("s1", "bash", json!({"command": write_cmd, "timeout_sec": 10, "reason": "write calc probe source"}).to_string()),
        ].into(),
        vec![
            ResponseItem::function_call("sp2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Published initial calc probe checking 42", "baseline_already_passing": false, "smoke_observed": {"r1": {"val": "42"}}}).to_string()),
        ].into(),
    ]));
    let mut comp = Companion::new(cfg, mock as Arc<dyn LlmClient>, None).with_headless(true);
    let (_, probes) = comp.run_headless_plan("Check value.txt is 42", |_| {}).await?;
    assert_eq!(probes.len(), 1);
    assert!(comp.take_fast_path_summary().is_none());
    Ok(())
}

#[tokio::test]
async fn fast_path_clean_pass_merges_isolated_branch_and_skips_specifier() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws"); fs::create_dir_all(&ws)?;
    init_git_repo_with_val(&ws, "42");
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fp".into()); cfg.conversation_id = Some("c_clean".into());
    write_val_probe_folder(&cfg.probes_dir(), "42");

    let mut fp_ok = mdp_json("Create note.txt with hello", "Add note without breaking calc", "note.txt", "note.txt contains hello and calc passes");
    fp_ok.as_object_mut().unwrap().insert("summary".into(), json!("Add note.txt"));
    let mock = Arc::new(MockLlmClient::new([
        // Companion chooses fast path
        ResponseItem::function_call("fp1", "dispatch_direct_executor", fp_ok.to_string()),
        // Fast-Path Executor runs in isolated git branch
        ResponseItem::function_call("fe1", "bash", json!({"command": "echo hello > note.txt", "timeout_sec": 10, "reason": "create note.txt deliverable"}).to_string()),
        ResponseItem::function_call("fe2", "done", json!({"summary": "Created note.txt with hello", "reason": "deliverable written and ready for probe verification"}).to_string()),
    ]));
    let counting = Arc::new(SystemLogLlmClient::new(mock as Arc<dyn LlmClient>));
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, None).with_headless(true);
    let (summary, probes) = comp.run_headless_plan("Add note.txt with hello", |_| {}).await?;
    assert!(summary.contains("FAST PATH COMPLETE"));
    assert!(comp.take_fast_path_summary().is_some());
    assert_eq!(probes.len(), 1);
    assert_eq!(fs::read_to_string(ws.join("note.txt"))?.trim(), "hello");

    // Zero Specifier or Exploiter calls were made; LivingLedger recorded latest PASS
    let traces = counting.traces();
    assert!(!traces.iter().any(|t| t.session == "specifier" || t.session == "exploiter"));
    let ledger_after = LivingLedger::load(cfg.ledger_path())?;
    assert!(ledger_after.probe_results["calc"].passed, "expected calc passed in ledger, got: {:?}", ledger_after.probe_results["calc"]);
    // Worktree & temp branch cleaned up completely
    let wt_list = String::from_utf8_lossy(&Command::new("git").arg("-C").arg(&ws).args(["worktree", "list"]).output()?.stdout).to_string();
    assert_eq!(wt_list.lines().count(), 1);
    Ok(())
}

#[tokio::test]
async fn fast_path_reject_resumes_warm_executor_and_accept_launches_pure_specifier() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws"); fs::create_dir_all(&ws)?;
    init_git_repo_with_val(&ws, "42");
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fp".into()); cfg.conversation_id = Some("c_rev".into());
    fs::create_dir_all(cfg.probes_dir())?;
    write_val_probe_folder(&cfg.probes_dir(), "42");

    let update_probe_cmd = write_val_probe_cmd(&cfg.probes_dir(), "100");
    let mut fp_req = mdp_json("Update value.txt from 42 to 100", "User requested new value 100", "value.txt == 100", "value.txt contains 100");
    fp_req.as_object_mut().unwrap().insert("summary".into(), json!("Set value=100"));
    let mock = Arc::new(MockLlmClient::new([
        // 1. Companion dispatches fast path to change value from 42 -> 100
        mochi::llm::MockReply::from(ResponseItem::function_call("fp1", "dispatch_direct_executor", fp_req.to_string())),
        // 2. Fast-Path Executor mistakenly sets 99 first -> Probe `calc` fails (42 -> FAIL)
        mochi::llm::MockReply::from(ResponseItem::function_call("fe1", "bash", json!({"command": "printf '99' > value.txt", "timeout_sec": 10, "reason": "update value.txt to requested value"}).to_string())),
        mochi::llm::MockReply::from(ResponseItem::function_call("fe2", "done", json!({"summary": "Updated value.txt in fast path", "reason": "value.txt written and ready for probe run"}).to_string())),
        // 3. Companion accepts that old Probe (42) is outdated AND launches pure Specifier to update Probe to 100
        mochi::llm::MockReply::from(ResponseItem::function_call("rv1", "review_direct_executor_failures", json!({
            "accept_update_probes": [probe_item_json("calc", "calc-val", 8, "Verify value.txt equals 100")],
            "reject_feedback": "", "abort_to_full_spec": false,
            "reason": "old probe expected 42 while user changed target to 100"
        }).to_string())),
        // 4. Pure Specifier updates probes/calc.rs to check 100 (zero Exploiter calls!)
        vec![
            ResponseItem::function_call("sp0", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("sp1", "bash", json!({"command": update_probe_cmd, "timeout_sec": 10, "reason": "update calc probe to expect 100"}).to_string()),
        ].into(),
        vec![
            ResponseItem::function_call("sp1b", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("sp2", "publish_probe", json!({"summary": "Updated calc probe to expect 100", "baseline_already_passing": false, "smoke_observed": {"r1": {"val": "100"}}}).to_string()),
        ].into(),
        // 5. Re-run against Fast-Path worktree STILL fails (99 != 100) -> Companion rejects and prompts SAME warm Executor
        mochi::llm::MockReply::from(ResponseItem::function_call("rv2", "review_direct_executor_failures", json!({
            "accept_update_probes": [], "reject_feedback": "Probe calc now requires value 100; fix value.txt.", "abort_to_full_spec": false,
            "reason": "executor wrote 99 instead of 100; return feedback to fix value.txt"
        }).to_string())),
        // 6. SAME warm Fast-Path Executor fixes value.txt -> 100 -> suite passes cleanly and merges!
        mochi::llm::MockReply::from(ResponseItem::function_call("fe3", "bash", json!({"command": "printf '100' > value.txt", "timeout_sec": 10, "reason": "fix value.txt to match 100"}).to_string())),
        mochi::llm::MockReply::from(ResponseItem::function_call("fe4", "done", json!({"summary": "Fixed value.txt to 100", "reason": "value.txt updated to exact 100 required by calc probe"}).to_string())),
    ]));
    let counting = Arc::new(SystemLogLlmClient::new(mock as Arc<dyn LlmClient>));
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, None).with_headless(true);
    let (summary, _) = comp.run_headless_plan("Change value.txt from 42 to 100", |_| {}).await?;
    assert!(summary.contains("FAST PATH COMPLETE after review"));
    assert_eq!(fs::read_to_string(ws.join("value.txt"))?.trim(), "100");
    assert!(fs::read_to_string(cfg.probes_dir().join("calc/public/r1.json"))?.contains("100"));

    // Verify pure Specifier ran (NO Exploiter!) and Fast-Path Executor stayed on one warm session_id
    let traces = counting.traces();
    assert!(traces.iter().any(|t| t.session == "specifier" && t.session_id == "mochi:p_fp:c_rev:specifier:calc"));
    assert!(!traces.iter().any(|t| t.session == "exploiter"), "Accept path must launch a PURE Specifier, not Exploiter");
    let fast_execs: Vec<_> = traces.iter().filter(|t| t.session_id == "mochi:p_fp:c_rev:executor:fast_path").collect();
    assert_eq!(fast_execs.len(), 4);
    assert!(fast_execs[1..].iter().all(|t| t.prefix_stable == Some(true)));
    Ok(())
}

#[tokio::test]
async fn companion_plan_dispatch_and_qa_pair_keep_clean_history() -> Result<()> {
    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    let plan1 = json!({"upsert_probes": [probe_item_json("dash", "dash", 7, "Build a minimal dashboard")], "remove_probes": [], "prohibitions": [], "summary": "Dashboard"}).to_string();
    let plan2 = json!({"upsert_probes": [probe_item_json("dash", "dash", 7, "Build a minimal dashboard with CSV export")], "remove_probes": [], "prohibitions": [], "summary": "CSV export"}).to_string();
    let mock = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("p1", "commit_probe_plan", plan1),
        ResponseItem::assistant("Got it — builders are on it."),
        ResponseItem::function_call("q1", "ask_question", r#"{"question":"Dark or light theme?","options":["Dark","Light"],"multi_select":false,"note_prompt":"Why does this theme feel easier on your eyes?","reason":"clarify visual theme preference for dashboard"}"#),
        ResponseItem::function_call("p2", "commit_probe_plan", plan2),
        ResponseItem::assistant("Added CSV export to the build."),
    ]));
    let dispatched = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let cb: PlanDispatchCallback = {
        let d = Arc::clone(&dispatched);
        Arc::new(move |plan: DispatchedPlan| d.lock().unwrap().push(plan.summary))
    };
    let mut orch = Companion::new(cfg, mock as Arc<dyn LlmClient>, None);

    let out1 = orch.handle_user_message("Build a minimal dashboard", None, Some(Arc::clone(&cb))).await?;
    assert_eq!(out1.dispatched_plan_summary.as_deref(), Some("Dashboard"));
    assert!(out1.reply.as_deref().unwrap_or("").contains("Got it"));

    // Companion can freely ask proactive questions afterward
    let q1 = orch.draft_next_question().await?;
    assert_eq!(q1.question, "Dark or light theme?");

    // Follow-up message while question is pending persists `[pending]` once (KV-cache safe)
    let out2 = orch.handle_user_message("Also add CSV export", None, Some(Arc::clone(&cb))).await?;
    assert_eq!(out2.dispatched_plan_summary.as_deref(), Some("CSV export"));
    assert!(out2.reply.as_deref().unwrap_or("").contains("CSV export"));
    let prefix_before_answer = orch.history().to_vec();

    // Answering later ONLY appends at tail without mutating any earlier item!
    let ts = orch.ingest_user_answer(&q1, &UserAnswer::from_choice("Dark", Some("Easier on eyes".into())), None, None, "proj", "chat1").await?;
    assert_eq!(&orch.history()[..prefix_before_answer.len()], &prefix_before_answer[..], "answering pending question must NEVER mutate earlier history (KV-cache safety)");
    assert_eq!(ts.question, "Dark or light theme?");
    assert_eq!(ts.response, "Dark");
    assert_eq!(ts.note.as_deref(), Some("Easier on eyes"));
    assert_eq!(dispatched.lock().unwrap().len(), 2);
    Ok(())
}

#[tokio::test]
async fn companion_routes_simple_chat_questions_and_requirements_with_project_persistent_fact_agent() -> Result<()> {
    use mochi::research::ProjectFactAgent;
    use mochi::session::SessionStore;
    use std::sync::Mutex;

    let tmp = tempdir()?;
    let ws = tmp.path().join("repo");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("Cargo.toml"), "[dependencies]\nrusqlite = \"0.43\"\n")?;

    let store = SessionStore::new(tmp.path().join("data"));
    let proj = store.ensure_project(&ws)?;
    let conv1 = store.create_conversation(&proj.id, Some("Chat 1"))?;
    let conv2 = store.create_conversation(&proj.id, Some("Chat 2"))?;
    let cfg1 = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv1);
    let cfg2 = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv2);
    assert_eq!(
        cfg1.fact_agent_transcript_path(),
        cfg2.fact_agent_transcript_path(),
        "ProjectFactAgent transcript must be unique per project, shared across conversations"
    );

    // 1. Simple greeting -> handled directly by Companion, ZERO tool calls, ZERO Probe dispatches
    let dispatched = Arc::new(Mutex::new(Vec::<String>::new()));
    let plan_cb: PlanDispatchCallback = {
        let d = Arc::clone(&dispatched);
        Arc::new(move |plan: DispatchedPlan| d.lock().unwrap().push(plan.summary))
    };
    let mock1 = Arc::new(MockLlmClient::new([
        ResponseItem::assistant("Hi! What would you like to build or explore today?"),
    ]));
    let mut comp1 = Companion::new(cfg1.clone(), Arc::clone(&mock1) as Arc<dyn LlmClient>, None);
    let out_hi = comp1.handle_user_message("hi", None, Some(Arc::clone(&plan_cb))).await?;
    assert_eq!(out_hi.reply.as_deref(), Some("Hi! What would you like to build or explore today?"));
    assert!(out_hi.dispatched_plan_summary.is_none());
    assert!(out_hi.question.is_none());
    assert!(dispatched.lock().unwrap().is_empty(), "greeting must NOT dispatch Probes");

    // 2. Codebase question -> routes to persistent ProjectFactAgent (NOT Companion bash or Specifier)
    let mock2 = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("cf1", "ask_project_fact", mdp_json("What database are we using?", "Answer user question about DB", "DB name and crate", "DB confirmed from Cargo.toml").to_string()),
        ResponseItem::function_call("pf1", "bash", r#"{"command":"head -n 10 Cargo.toml","timeout_sec":10,"reason":"inspect database dependency in Cargo.toml"}"#),
        ResponseItem::function_call("pf_prune", "mark_prunable", r#"{"call_ids":["pf1"],"note":"Cargo.toml uses rusqlite","reason":"raw manifest slice already distilled"}"#),
        ResponseItem::assistant("The project uses a local SQLite database via rusqlite."),
        ResponseItem::assistant("This project stores data locally in SQLite."),
    ]));
    let mut comp2 = Companion::new(cfg1.clone(), Arc::clone(&mock2) as Arc<dyn LlmClient>, None);
    let out_q = comp2.handle_user_message("what database are we using?", None, Some(Arc::clone(&plan_cb))).await?;
    assert_eq!(out_q.reply.as_deref(), Some("This project stores data locally in SQLite."));
    assert!(out_q.dispatched_plan_summary.is_none());
    assert!(dispatched.lock().unwrap().is_empty(), "codebase question must NOT dispatch Probes");
    assert!(cfg1.fact_agent_transcript_path().exists(), "ProjectFactAgent must persist transcript to disk");

    // 3. Second conversation in SAME project reloads the EXACT same ProjectFactAgent transcript
    let mock_c2_fact = Arc::new(MockLlmClient::new([
        ResponseItem::assistant("Still SQLite, as checked earlier."),
    ]));
    let mut fact_c2 = ProjectFactAgent::new(&cfg2, Arc::clone(&mock_c2_fact) as Arc<dyn LlmClient>);
    assert!(fact_c2.transcript_len() >= 4, "conversation 2 must reload conversation 1's ProjectFactAgent history");
    let reused = fact_c2.ask("Remind me which DB we use?").await?;
    assert!(reused.contains("SQLite"));
    let c2_calls = mock_c2_fact.recorded_calls();
    assert!(
        c2_calls[0].input.iter().any(|it| format!("{it:?}").contains("rusqlite")),
        "reloaded ProjectFactAgent must carry prior project findings into conversation 2"
    );

    // 4. Concrete requirement -> Companion directly calls commit_probe_plan + attaches reference files!
    let att_dir = cfg1.conversation_dir.join("attachments");
    fs::create_dir_all(&att_dir)?;
    fs::write(att_dir.join("style_ref.png"), b"png-bytes")?;
    let plan_args = json!({
        "upsert_probes": [probe_item_json("habit_ui", "habit-ui", 8, "Build a clean habit tracker matching style_ref.png")],
        "remove_probes": [],
        "prohibitions": [],
        "summary": "Habit tracker UI"
    }).to_string();
    let mock3 = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("plan1", "commit_probe_plan", plan_args),
        ResponseItem::assistant("Got it — builders are starting on your habit tracker now."),
    ]));
    let mut comp3 = Companion::new(cfg1.clone(), Arc::clone(&mock3) as Arc<dyn LlmClient>, None);
    let out_req = comp3.handle_user_message("Build a clean habit tracker matching this style image", None, Some(Arc::clone(&plan_cb))).await?;
    assert_eq!(out_req.dispatched_plan_summary.as_deref(), Some("Habit tracker UI"));
    assert_eq!(dispatched.lock().unwrap().len(), 1);
    assert_eq!(out_req.reply.as_deref(), Some("Got it — builders are starting on your habit tracker now."));
    let comp3_calls = mock3.recorded_calls();
    assert!(
        comp3_calls[0].input.iter().any(|it| format!("{it:?}").contains("style_ref.png")),
        "attached files on disk must be surfaced directly to Companion"
    );

    // 5. Companion's offline bash reads mandatory user inputs in workspace/assets and CANNOT mutate workspace files!
    let mock4 = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("b1", "bash", r#"{"command":"head -n 2 Cargo.toml","timeout_sec":10,"reason":"inspect mandatory input file header requested by user"}"#),
        ResponseItem::function_call("b2", "bash", r#"{"command":"touch forbidden.txt","timeout_sec":10,"reason":"test read-only sandbox boundary"}"#),
        ResponseItem::assistant("Checked input safely."),
    ]));
    let mut comp4 = Companion::new(cfg1.clone(), Arc::clone(&mock4) as Arc<dyn LlmClient>, None);
    let out_bash = comp4.handle_user_message("Check input headers", None, None).await?;
    assert_eq!(out_bash.reply.as_deref(), Some("Checked input safely."));
    assert!(!ws.join("forbidden.txt").exists(), "Companion sandbox must block workspace writes");
    Ok(())
}

#[test]
fn companion_compaction_strips_clone_beats_halves_qa_turns_and_preserves_post_boundary_order() {
    use mochi::companion::{
        CLONE_TOOL_PREFIX, USER_ANSWER_PREFIX, compact_companion_items,
    };

    let mut hist: Vec<ResponseItem> = Vec::new();
    // Pre-boundary free-form chat (must be dropped after halving 10 Q&A turns -> last 5)
    hist.push(ResponseItem::user("Early chat message before Q&A #0"));
    hist.push(ResponseItem::assistant("Early companion reply before Q&A #0"));

    for i in 0..10usize {
        // Two-beat Clone draft + prediction (MUST be stripped on compaction)
        let clone_cid = format!("clone_{i}");
        hist.push(ResponseItem::Reasoning {
            id: Some(format!("rs_c_{i}")),
            summary: vec![serde_json::json!(format!("drafting clone question {i}"))],
            content: None,
            encrypted_content: None,
        });
        hist.push(ResponseItem::function_call(
            &clone_cid,
            "ask_question",
            format!(r#"{{"question":"Draft Q{i}","options":["A","B"],"multi_select":false,"note_prompt":"why"}}"#),
        ));
        hist.push(ResponseItem::function_call_output(
            &clone_cid,
            format!("{CLONE_TOOL_PREFIX}{} -> Clone prediction (probable guess, never ground truth)]: A", i * 2),
        ));
        // Second (User-facing) ask_question + User answer
        let user_cid = format!("user_{i}");
        hist.push(ResponseItem::function_call(
            &user_cid,
            "ask_question",
            format!(r#"{{"question":"Real User Q{i} {}","options":["A","B"],"multi_select":false,"note_prompt":"why"}}"#, "x".repeat(80)),
        ));
        hist.push(ResponseItem::function_call_output(
            &user_cid,
            format!("{USER_ANSWER_PREFIX}Answer {i} {}", "y".repeat(80)),
        ));
        if i == 2 {
            hist.push(ResponseItem::user("Mid-early steer after Q2 (before boundary Q5)"));
            hist.push(ResponseItem::assistant("Ack mid-early steer"));
        }
        if i == 7 {
            hist.push(ResponseItem::user("Late steer after Q7 (after boundary Q5)"));
            hist.push(ResponseItem::assistant("Ack late steer"));
        }
    }

    // Choose a budget that holds the last 5 stripped Q&A turns + post-boundary steer (forcing exactly 1 halving: 10 -> 5).
    let q5_pos = hist.iter().position(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id == "user_5")).unwrap();
    let stripped_last_5_tokens: usize = hist[q5_pos..]
        .iter()
        .filter(|it| match it {
            ResponseItem::FunctionCall { call_id, .. } if call_id.starts_with("clone_") => false,
            ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX) => false,
            ResponseItem::Reasoning { .. } => false,
            _ => true,
        })
        .map(ResponseItem::estimated_tokens)
        .sum();
    let kept = compact_companion_items(&hist, stripped_last_5_tokens + 20);
    // 1. ZERO Clone-beat items remain
    assert!(!kept.iter().any(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id.starts_with("clone_"))));
    assert!(!kept.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))));
    // 2. Last 5 Q&A turns (Q5..=Q9) kept, Q0..=Q4 dropped
    let kept_q_ids: Vec<&str> = kept.iter().filter_map(|it| match it {
        ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => Some(call_id.as_str()),
        _ => None,
    }).collect();
    assert_eq!(kept_q_ids, vec!["user_5", "user_6", "user_7", "user_8", "user_9"]);
    // 3. Pre-boundary messages dropped, post-boundary messages kept in exact chronological order!
    let texts: Vec<String> = kept.iter().map(|it| format!("{it:?}")).collect();
    assert!(!texts.iter().any(|s| s.contains("Early chat message")));
    assert!(!texts.iter().any(|s| s.contains("Mid-early steer")));
    let pos_q7 = kept.iter().position(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id == "user_7")).unwrap();
    let pos_steer = kept.iter().position(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains("Late steer after Q7"))).unwrap();
    let pos_q8 = kept.iter().position(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id == "user_8")).unwrap();
    assert!(pos_q7 < pos_steer && pos_steer < pos_q8, "chronological order must stay intact");
}

#[tokio::test]
async fn companion_keeps_pending_question_alive_when_user_chats_and_fact_agent_is_bash_only() -> Result<()> {
    use mochi::research::research_tools;

    // 1. ProjectFactAgent exposes ONLY bash + mark_prunable + schedule (no redundant list_files/search_text/read_file_slice)
    let rnames: Vec<String> = research_tools().into_iter().map(|t| t.name).collect();
    assert_eq!(rnames, vec!["bash", "mark_prunable", "schedule"]);

    // 2. Pending question stays open if user sends another message, and can be answered later cleanly!
    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    let llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("q1", "ask_question", r#"{"question":"Pick a theme?","options":["Light","Dark"],"multi_select":false,"note_prompt":"What feels easiest on your eyes?","reason":"clarify dashboard theme preference before building"}"#),
        ResponseItem::assistant("Sure, no rush — happy to chat whenever."),
    ]));
    let mut comp = Companion::new(cfg.clone(), Arc::clone(&llm) as Arc<dyn LlmClient>, None);
    let q = comp.handle_user_message("Build me a dashboard", None, None).await?.question.expect("question");
    let chat = comp.handle_user_message("Wait, just saying hi first", None, None).await?;
    assert_eq!(chat.reply.as_deref(), Some("Sure, no rush — happy to chat whenever."));
    // Wire call 2 saw lean `[pending]` stub persisted once (KV-cache safe)
    let comp_calls: Vec<_> = llm.recorded_calls().into_iter().filter(|c| !c.session_id.as_deref().unwrap_or("").contains("intent_tracker")).collect();
    let wire_str = format!("{:?}", comp_calls[1].input);
    assert!(wire_str.contains(PENDING_WIRE_NOTE));
    let prefix_before = comp.history().to_vec();
    // Real history still keeps the question pending on reload!
    let mut reloaded = Companion::new(cfg, Arc::clone(&llm) as Arc<dyn LlmClient>, None);
    let summary = reloaded
        .ingest_user_answer(&q, &UserAnswer::from_choice("Dark", Some("Less glare".into())), None, None, "p", "c")
        .await?;
    assert!(summary.response.contains("Dark"));
    assert_eq!(&reloaded.history()[..prefix_before.len()], &prefix_before[..], "must append chronologically without mid-history edits");
    assert!(reloaded.history().iter().any(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains("[On \"Pick a theme?\"]"))));
    Ok(())
}


#[tokio::test]
async fn companion_workspace_layout_map_and_turn1_only_injection() -> Result<()> {
    use mochi::companion::format_workspace_layout;

    // 1. Empty directory
    let empty_tmp = tempdir()?;
    assert_eq!(format_workspace_layout(empty_tmp.path()), "[Workspace layout: empty directory (0 files)]");

    // 2. Small 4-file repo skipping noisy dirs (.git, target, node_modules, __pycache__)
    let small_tmp = tempdir()?;
    let ws = small_tmp.path();
    fs::create_dir_all(ws.join("src/worker"))?;
    fs::create_dir_all(ws.join(".git/objects"))?;
    fs::create_dir_all(ws.join("target/debug"))?;
    fs::create_dir_all(ws.join("node_modules/pkg"))?;
    fs::create_dir_all(ws.join("src/worker/__pycache__"))?;
    fs::write(ws.join("src/worker/__init__.py"), "")?;
    fs::write(ws.join("src/worker/config.py"), "SECRET_SOURCE_CODE_NEVER_READ")?;
    fs::write(ws.join("src/worker/requirements.txt"), "kafka-python\n")?;
    fs::write(ws.join("src/worker/worker.py"), "def run(): pass\n")?;
    fs::write(ws.join(".git/objects/abc"), "git")?;
    fs::write(ws.join("target/debug/bin"), "bin")?;
    fs::write(ws.join("node_modules/pkg/index.js"), "js")?;
    fs::write(ws.join("src/worker/__pycache__/w.pyc"), "pyc")?;

    let small_map = format_workspace_layout(ws);
    assert_eq!(
        small_map,
        "[Workspace layout (4 files): src/worker/__init__.py, src/worker/config.py, src/worker/requirements.txt, src/worker/worker.py]"
    );
    assert!(!small_map.contains("SECRET_SOURCE_CODE_NEVER_READ"));

    // 3. Large 60-file repo rolls up cleanly and stays compact (< 600 bytes)
    let large_tmp = tempdir()?;
    let lws = large_tmp.path();
    fs::write(lws.join("Cargo.toml"), "[package]\n")?;
    for mod_name in ["api", "auth", "billing"] {
        fs::create_dir_all(lws.join("src").join(mod_name))?;
        for i in 0..20 {
            fs::write(lws.join("src").join(mod_name).join(format!("f{i}.rs")), "")?;
        }
    }
    let large_map = format_workspace_layout(lws);
    assert!(large_map.contains("61 files") && large_map.contains("Cargo.toml") && large_map.contains("src/api/ (20)") && large_map.contains("src/auth/ (20)") && large_map.contains("src/billing/ (20)"), "unexpected rollup: {large_map}");
    assert!(large_map.len() < 600, "large layout map must stay compact: {} bytes", large_map.len());

    // 3b. Deep depth-7 Scala/JVM tree shows deep source file while still skipping nested `target/`!
    let scala_tmp = tempdir()?;
    let sws = scala_tmp.path();
    fs::create_dir_all(sws.join("project/target/streams"))?;
    fs::create_dir_all(sws.join("submission/src/main/scala/tb/dedup/submission"))?;
    fs::write(sws.join("build.sbt"), "name := \"dedup\"\n")?;
    fs::write(sws.join("project/build.properties"), "sbt.version=1.9.9\n")?;
    fs::write(sws.join("project/target/streams/junk.class"), "bytecode")?;
    fs::write(sws.join("submission/src/main/scala/tb/dedup/submission/SubmissionDedup.scala"), "object SubmissionDedup {}\n")?;
    let scala_map = format_workspace_layout(sws);
    assert!(
        scala_map.contains("submission/src/main/scala/tb/dedup/submission/SubmissionDedup.scala"),
        "deep depth-7 source file must be visible in workspace layout: {scala_map}"
    );
    assert!(!scala_map.contains("junk.class"), "nested target/ must stay skipped: {scala_map}");

    // 4. Live Companion Turn-1 envelope injects `[Workspace layout` ONCE and does NOT repeat it on Turn 2!
    let cfg = MochiConfig::for_workspace(ws);
    let llm = Arc::new(MockLlmClient::new([
        ResponseItem::assistant("Got it — single worker file noted."),
        ResponseItem::assistant("Second turn reply."),
    ]));
    let mut comp = Companion::new(cfg, Arc::clone(&llm) as Arc<dyn LlmClient>, None);
    let _ = comp.handle_user_message("Fix the worker startup bug", None, None).await?;
    let _ = comp.handle_user_message("Also check edge cases", None, None).await?;
    let calls = llm.recorded_calls();
    assert_eq!(calls.len(), 2);
    let turn1_msg = calls[0].input.last().unwrap().text();
    let turn2_msg = calls[1].input.last().unwrap().text();
    assert!(turn1_msg.contains("[Workspace layout (4 files): src/worker/__init__.py"), "Turn 1 must include workspace layout: {turn1_msg}");
    assert!(!turn2_msg.contains("[Workspace layout"), "Turn 2 must NOT repeat workspace layout: {turn2_msg}");
    Ok(())
}
