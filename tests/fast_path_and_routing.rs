use anyhow::Result;
use mochi::bench_metrics::CountingLlmClient;
use mochi::config::MochiConfig;
use mochi::ledger::{LivingLedger, RequirementStatus, format_probe_inventory_with_ledger};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::orchestrator::{ACK_ONLY_INSTRUCTION, Orchestrator, UserAnswer};
use mochi::probe::{ProbeReport, RequestOutcome};
use mochi::specifier::SpecifierSession;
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

fn val_probe_src(expected: &str) -> String {
    format!(
        r##"//! @id: calc-val
//! @summary: Verify value.txt equals {expected}
//! @rationale: Keep configured numeric output exact
//! @context: Reads value.txt via calc adapter
//! @stake: 8
use std::io::Read;
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--describe") {{
        println!("{{}}", r#"{{"name":"calc","adapter_cmd":[],"resource_version":"v1","requests":[{{"id":"r1","action":"read","payload":{{}},"spec_code":"val=={expected}","check":{{"kind":"rust_check"}}}}]}}"#);
    }} else if args.iter().any(|a| a == "--check") {{
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains(r#""val":"{expected}""#) {{ println!("ok"); }} else {{ eprintln!("expected {expected}, got {{s}}"); std::process::exit(1); }}
    }}
}}
"##
    )
}

fn write_calc_adapter(cfg: &MochiConfig) {
    fs::create_dir_all(cfg.adapters_dir()).unwrap();
    let py = cfg.adapters_dir().join("calc.py");
    fs::write(
        &py,
        "import json,sys,pathlib\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n v=pathlib.Path('value.txt').read_text().strip()\n print(json.dumps({'id':r['id'],'ok':True,'output':{'val':v}}),flush=True)\n",
    ).unwrap();
}

#[test]
fn living_ledger_records_probe_reports_and_preserves_across_reconcile() -> Result<()> {
    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    fs::create_dir_all(cfg.probes_dir())?;
    fs::write(cfg.probes_dir().join("calc.rs"), val_probe_src("42"))?;

    let rep = ProbeReport {
        probe_name: "calc".into(),
        outcomes: vec![RequestOutcome {
            request_id: "r1".into(), passed: true, from_cache: false, escalated: false,
            confidence: None, summary: "ok".into(), raw_stdout: "{}".into(), cache_key: None, media_paths: vec![],
        }],
        cleanup_ok: true, cleanup_error: None, cache_hits: 0,
    };
    LivingLedger::record_reports_to_file(&cfg.ledger_path(), &cfg.probes_dir(), &[rep])?;
    let loaded = LivingLedger::load(cfg.ledger_path())?;
    assert_eq!(loaded.requirements[0].status, RequirementStatus::Pass);
    assert!(loaded.probe_results["calc"].passed);
    assert!(loaded.probe_results["calc"].requests["r1"].passed);

    let inv = format_probe_inventory_with_ledger(&cfg.probes_dir(), Some(&cfg.ledger_path()));
    assert!(inv.contains("[PASS] probes/calc.rs"));

    // Reconcile preserves probe_results for surviving probes and drops removed ones
    let (rec, errs) = LivingLedger::reconcile_from_probes_dir(&cfg.probes_dir(), &loaded)?;
    assert!(errs.is_empty());
    assert!(rec.probe_results["calc"].passed);
    fs::remove_file(cfg.probes_dir().join("calc.rs"))?;
    let (rec2, _) = LivingLedger::reconcile_from_probes_dir(&cfg.probes_dir(), &rec)?;
    assert!(rec2.probe_results.is_empty());
    Ok(())
}

#[tokio::test]
async fn fast_path_is_forbidden_when_no_probes_exist_yet() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws"); fs::create_dir_all(&ws)?;
    init_git_repo_with_val(&ws, "42");
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;

    let probe_path = cfg.probes_dir().join("calc.rs");
    let write_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), val_probe_src("42"));
    let mock = Arc::new(MockLlmClient::new([
        // SpecifierOrchestrator attempts fast path with 0 Probes -> MUST be rejected!
        ResponseItem::function_call("fp0", "dispatch_direct_executor", json!({"instructions": "edit value.txt", "summary": "quick tweak"}).to_string()),
        // Falls back cleanly to commit_probe_plan
        ResponseItem::function_call("cp1", "commit_probe_plan", json!({"upsert_probes": [{"probe_name": "calc", "probe_id": "calc-val", "stake": 8, "scope_and_requirements": "Verify value.txt == 42"}], "remove_probes": [], "summary": "plan calc"}).to_string()),
        // Phase-2 Specifier authors calc.rs
        ResponseItem::function_call("s1", "bash", json!({"command": write_cmd, "timeout_sec": 10}).to_string()),
        ResponseItem::function_call("s2", "publish_probe", json!({"summary": "v1 calc"}).to_string()),
    ]));
    let mut sess = SpecifierSession::new(cfg, mock as Arc<dyn LlmClient>)?;
    let (_, probes) = sess.ingest_orchestrator_turn("Check value.txt is 42", &mut |_| {}).await?;
    assert_eq!(probes.len(), 1);
    assert!(sess.take_fast_path_summary().is_none());
    Ok(())
}

#[tokio::test]
async fn fast_path_clean_pass_merges_isolated_branch_and_skips_specifier() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws"); fs::create_dir_all(&ws)?;
    init_git_repo_with_val(&ws, "42");
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fp".into()); cfg.conversation_id = Some("c_clean".into());
    fs::create_dir_all(cfg.probes_dir())?;
    fs::write(cfg.probes_dir().join("calc.rs"), val_probe_src("42"))?;
    write_calc_adapter(&cfg);

    let mock = Arc::new(MockLlmClient::new([
        // SpecifierOrchestrator chooses fast path
        ResponseItem::function_call("fp1", "dispatch_direct_executor", json!({"instructions": "Create note.txt with hello", "summary": "Add note.txt"}).to_string()),
        // Fast-Path Executor runs in isolated git branch
        ResponseItem::function_call("fe1", "bash", json!({"command": "echo hello > note.txt", "timeout_sec": 10}).to_string()),
        ResponseItem::function_call("fe2", "done", json!({"summary": "Created note.txt"}).to_string()),
    ]));
    let counting = Arc::new(CountingLlmClient::new(mock as Arc<dyn LlmClient>));
    let mut sess = SpecifierSession::new(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>)?;
    let (summary, probes) = sess.ingest_orchestrator_turn("Add note.txt with hello", &mut |_| {}).await?;
    assert!(summary.contains("FAST PATH COMPLETE"));
    assert!(sess.take_fast_path_summary().is_some());
    assert_eq!(probes.len(), 1);
    assert_eq!(fs::read_to_string(ws.join("note.txt"))?.trim(), "hello");

    // Zero Phase-2 Specifier or Exploiter calls were made; LivingLedger recorded latest PASS
    let traces = counting.traces();
    assert!(!traces.iter().any(|t| t.session == "specifier" || t.session == "exploiter"));
    assert!(LivingLedger::load(cfg.ledger_path())?.probe_results["calc"].passed);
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
    let probe_path = cfg.probes_dir().join("calc.rs");
    fs::write(&probe_path, val_probe_src("42"))?;
    write_calc_adapter(&cfg);

    let update_probe_cmd = format!("cat <<'EOF' > '{}'\n{}\nEOF", probe_path.display(), val_probe_src("100"));
    let mock = Arc::new(MockLlmClient::new([
        // 1. SpecifierOrchestrator dispatches fast path to change value from 42 -> 100
        ResponseItem::function_call("fp1", "dispatch_direct_executor", json!({"instructions": "Update value.txt from 42 to 100", "summary": "Set value=100"}).to_string()),
        // 2. Fast-Path Executor mistakenly sets 99 first -> Probe `calc` fails (42 -> FAIL)
        ResponseItem::function_call("fe1", "bash", json!({"command": "printf '99' > value.txt", "timeout_sec": 10}).to_string()),
        ResponseItem::function_call("fe2", "done", json!({"summary": "Updated value.txt"}).to_string()),
        // 3. SpecifierOrchestrator accepts that old Probe (42) is outdated AND launches pure Specifier to update Probe to 100
        ResponseItem::function_call("rv1", "review_direct_executor_failures", json!({
            "accept_update_probes": [{"probe_name": "calc", "probe_id": "calc-val", "stake": 8, "scope_and_requirements": "Verify value.txt equals 100"}],
            "reject_feedback": "", "abort_to_full_spec": false
        }).to_string()),
        // 4. Pure Phase-2 Specifier updates probes/calc.rs to check 100 (zero Exploiter calls!)
        ResponseItem::function_call("sp1", "bash", json!({"command": update_probe_cmd, "timeout_sec": 10}).to_string()),
        ResponseItem::function_call("sp2", "publish_probe", json!({"summary": "Updated calc probe to expect 100"}).to_string()),
        // 5. Re-run against Fast-Path worktree STILL fails (99 != 100) -> SpecifierOrchestrator rejects and prompts SAME warm Executor
        ResponseItem::function_call("rv2", "review_direct_executor_failures", json!({
            "accept_update_probes": [], "reject_feedback": "Probe calc now requires value 100; fix value.txt.", "abort_to_full_spec": false
        }).to_string()),
        // 6. SAME warm Fast-Path Executor fixes value.txt -> 100 -> suite passes cleanly and merges!
        ResponseItem::function_call("fe3", "bash", json!({"command": "printf '100' > value.txt", "timeout_sec": 10}).to_string()),
        ResponseItem::function_call("fe4", "done", json!({"summary": "Fixed value.txt to 100"}).to_string()),
    ]));
    let counting = Arc::new(CountingLlmClient::new(mock as Arc<dyn LlmClient>));
    let mut sess = SpecifierSession::new(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>)?;
    let (summary, _) = sess.ingest_orchestrator_turn("Change value.txt from 42 to 100", &mut |_| {}).await?;
    assert!(summary.contains("FAST PATH COMPLETE after review"));
    assert_eq!(fs::read_to_string(ws.join("value.txt"))?.trim(), "100");
    assert!(fs::read_to_string(&probe_path)?.contains("100"));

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
async fn orchestrator_form2_acknowledge_only_and_form1_full_qa_pair() -> Result<()> {
    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    let mock = Arc::new(MockLlmClient::new([
        ResponseItem::assistant("Got it — forwarded your request to SpecifierOrchestrator."),
        ResponseItem::function_call("q1", "ask_question", r#"{"question":"Dark or light theme?","options":["Dark","Light"],"multi_select":false,"note_prompt":"Why?"}"#),
        ResponseItem::assistant("Acknowledged — added CSV export request to SpecifierOrchestrator."),
    ]));
    let mut orch = Orchestrator::new(cfg, mock as Arc<dyn LlmClient>, None);

    // Form 2 (Turn #0): only acknowledges, appends ACK_ONLY_INSTRUCTION in history
    let ack1 = orch.acknowledge_user_request("Build a minimal dashboard").await?;
    assert!(ack1.contains("Got it"));
    assert!(orch.history().iter().any(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains(ACK_ONLY_INSTRUCTION))));

    // Orchestrator can freely ask proactive questions afterward
    let q1 = orch.draft_next_question().await?;
    assert_eq!(q1.question, "Dark or light theme?");

    // Form 2 while a question was pending: closes dangling call_id cleanly & acknowledges new addition
    let ack2 = orch.acknowledge_user_request("Also add CSV export").await?;
    assert!(ack2.contains("CSV export"));

    // Form 1: ingest_user_answer packs the full Q&A pair only upon receiving answer
    let ts = orch.ingest_user_answer(&q1, &UserAnswer::from_choice("Dark", Some("Easier on eyes".into())), None, None, "proj", "chat1").await?;
    assert!(ts.message_for_specifier.contains("Dark or light theme?"));
    assert!(ts.message_for_specifier.contains("Dark"));
    assert!(ts.message_for_specifier.contains("Easier on eyes"));
    Ok(())
}
