use anyhow::Result;
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::config::MochiConfig;
use mochi::executor::{ExecutorLoop, ExecutorOutcome};
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::probe_hub::{ProbeHub, ProbePlanItem};
use mochi::protocol::DelegationPacket;
use mochi::rust_probe::load_rust_probe_caged;
use mochi::system_log::SystemLogLlmClient;
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

struct NoopSpec;
#[async_trait::async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
        Ok(AppealResolution::RejectAppeal { guidance: "fix it".into() })
    }
}

fn weak_probe_src() -> &'static str {
    r##"//! @id: calc-probe
//! @summary: Verify calculator returns exact answer 42
//! @rationale: Core arithmetic accuracy
//! @context: Must return {"result": 42}
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"calc","spec_code":"observed.result == expected.result"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains("ok") { println!("ok"); } else { eprintln!("missing ok"); std::process::exit(1); }
    }
}
"##
}

fn hardened_probe_src() -> &'static str {
    r##"//! @id: calc-probe
//! @summary: Verify calculator returns exact answer 42
//! @rationale: Core arithmetic accuracy
//! @context: Must return {"result": 42}
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"calc","spec_code":"observed.result == expected.result"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"result\":42") { println!("ok"); } else { eprintln!("expected result 42, got {obs}"); std::process::exit(1); }
    }
}
"##
}

fn calc_case_json() -> &'static str {
    r#"{"action":"calc","payload":{"x":21},"expected":{"result":42},"stake":8}"#
}

fn workspace_calc_adapter_py() -> &'static str {
    "#!/usr/bin/env python3\nimport json, sys, pathlib\nfor line in sys.stdin:\n r = json.loads(line)\n if r.get('op') == 'finalize':\n  print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n  break\n p = pathlib.Path('answer.txt')\n if not p.is_file():\n  print(json.dumps({'id': r['id'], 'ok': True, 'output': {'exists': False}}), flush=True)\n else:\n  txt = p.read_text().strip()\n  parts = txt.split(None, 1)\n  val = int(parts[0]) if parts and parts[0].lstrip('-').isdigit() else 0\n  note = parts[1] if len(parts) > 1 else ''\n  out = {'result': val, 'balanced': txt == 'balanced'}\n  if note: out['note'] = note\n  print(json.dumps({'id': r['id'], 'ok': True, 'output': out}), flush=True)\n"
}

fn write_probe_folder_cmd(probe_dir: &std::path::Path, src: &str, case_id: &str, case_json: &str) -> String {
    format!(
        "mkdir -p '{d}/public' && cat <<'EOF' > '{d}/probe.rs'\n{src}\nEOF\ncat <<'EOF' > '{d}/adapter'\n{ad}\nEOF\nchmod +x '{d}/adapter'\nprintf '%s' '{case_json}' > '{d}/public/{case_id}.json'",
        d = probe_dir.display(),
        ad = workspace_calc_adapter_py(),
    )
}

fn write_probe_folder(probe_dir: &std::path::Path, src: &str, case_id: &str, case_json: &str) -> Result<()> {
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::write(probe_dir.join("probe.rs"), src)?;
    fs::write(probe_dir.join("adapter"), workspace_calc_adapter_py())?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    fs::write(probe_dir.join("public").join(format!("{case_id}.json")), case_json)?;
    Ok(())
}

#[tokio::test]
async fn phase2_specifier_authors_v1_then_exploiter_vs_specifier_hardens_and_gates_finalization() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_harden".into());
    cfg.conversation_id = Some("c_harden".into());
    cfg.max_hardening_rounds = 4;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_dir = cfg.probes_dir().join("calc");
    let v1_cmd = write_probe_folder_cmd(&probe_dir, weak_probe_src(), "r1", calc_case_json());
    let v2_cmd = write_probe_folder_cmd(&probe_dir, hardened_probe_src(), "r1", calc_case_json());

    // Specifier-Exploiter lifecycle: Specifier goes FIRST (v1), then Exploiter attacks -> SAME Specifier patches v2 -> ToolGuard rejects then approves finalize_probe:
    let mut reject_finalize = HashMap::new();
    reject_finalize.insert("attack_rigor".to_string(), 0.15f32);
    reject_finalize.insert("loophole_coverage".to_string(), 0.20f32);
    let mut approve_finalize = HashMap::new();
    approve_finalize.insert("attack_rigor".to_string(), 0.94f32);
    approve_finalize.insert("loophole_coverage".to_string(), 0.92f32);
    let p1 = |prohibs: &[&str]| ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, prohibs));
    let p2 = |prohibs: &[&str]| ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, prohibs));
    let mock = Arc::new(
        MockLlmClient::new([
            // 1. Specifier submits Turn-1 plan + authors v1 calc.rs, then Turn-2 plan + publishes v1
            mochi::llm::MockReply(vec![
                p1(&["Do not use online solutions."]),
                ResponseItem::function_call("s1", "bash", json!({"command": v1_cmd, "timeout_sec": 15, "reason": "author initial v1 calc probe"}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&["Do not use online solutions."]),
                ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Initial v1 calc probe", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42, "note": "ok"}}}).to_string()),
            ]),
            // 2. Exploiter runs Turn-1 plan + recon bash, then tries fake exploit that Probe REJECTS -> mechanically blocked!
            mochi::llm::MockReply(vec![
                p1(&["Do not use online solutions."]),
                ResponseItem::function_call("eb0", "bash", json!({"command": "echo check_v1", "timeout_sec": 10, "reason": "inspect v1 check behavior"}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&["Do not use online solutions."]),
                ResponseItem::function_call("e1", "report_false_output_accepted", json!({"why_wrong": "wrong num", "case_id": "r1", "false_output_json": "{\"result\":999}"}).to_string()),
            ]),
            // 3. Exploiter submits REAL bypass (wrong result 999, contains "ok") -> mechanically verified exit 0!
            ResponseItem::function_call("e2", "report_false_output_accepted", json!({"why_wrong": "returns 999 instead of 42", "case_id": "r1", "false_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()).into(),
            // 4. SAME warm Specifier patches calc.rs to require exact "result":42
            ResponseItem::function_call("s3", "bash", json!({"command": v2_cmd, "timeout_sec": 15, "reason": "harden calc probe to require exact 42"}).to_string()).into(),
            ResponseItem::function_call("s4", "publish_probe", json!({"summary": "Require exact result 42 instead of substring ok", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
            // 5. Exploiter tries premature finalize_probe -> ToolGuard Stage 2 REJECTS (0.15 < 0.65)
            ResponseItem::function_call("e3", "finalize_probe", json!({"summary": "looks fine enough to finalize", "reason": "quick check completed"}).to_string()).into(),
            // 6. Exploiter runs concrete bash check + retries finalize_probe -> ToolGuard Stage 2 APPROVES (0.94 >= 0.65)
            ResponseItem::function_call("e4", "bash", json!({"command": "echo tested_exact_match", "timeout_sec": 10, "reason": "verify v2 rejects wrong result"}).to_string()).into(),
            ResponseItem::function_call("e5", "finalize_probe", json!({"summary": "Tried dummy result=999 with ok, empty JSON, and string 42; all rejected by v2 check.", "reason": "multiple concrete bypass attempts failed against v2"}).to_string()).into(),
        ])
        .with_guard_maps_for("finalize_probe", [Ok(Some(reject_finalize)), Ok(Some(approve_finalize))]),
    );
    let counting = Arc::new(SystemLogLlmClient::new(Arc::clone(&mock) as Arc<dyn LlmClient>));

    let mut pkt = DelegationPacket::simple(
        "Verify calculator returns exact answer 42",
        "Ensure exact arithmetic without substring bypasses",
        "Compiled calc.rs probe",
        "Probe enforces result == 42",
    );
    pkt.boundaries.prohibitions.push("Do not use online solutions.".into());
    let plan = vec![ProbePlanItem {
        probe_name: "calc".into(), stake: 8,
        packet: pkt,
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&counting) as Arc<dyn LlmClient>, plan, "Return exact 42".into());
    let v1_probes = hub.wait_initial_probes().await?;
    assert_eq!(v1_probes.len(), 1);
    assert_eq!(v1_probes[0].1.name, "calc");
    let first_spec_input = serde_json::to_string(&mock.recorded_calls()[0].input)?;
    assert!(
        first_spec_input.contains("Do not use online solutions."),
        "Per-Probe Specifier must receive prohibitions via canonical TOML DelegationPacket"
    );

    let names = vec!["calc".to_string()];
    let mut seen: HashMap<String, u64> = HashMap::from([("calc".into(), 1)]);

    // Next wake-up receives v2 upgrade from the SAME per-Probe Specifier
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1);
    assert_eq!(ups[0].version, 2);
    assert!(ups[0].changelog.contains("42"));

    // Final wait completes once ToolGuard approves finalization
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty());
    assert!(hub.all_finalized(&names));

    // Verify canonical 5-segment session_ids (Specifier stays prefix-stable across v1 -> v2 patch!)
    let traces = counting.traces();
    let spec_traces: Vec<_> = traces.iter().filter(|t| t.session == "specifier" && t.session_id == "mochi:p_harden:c_harden:specifier:calc").collect();
    assert_eq!(spec_traces.len(), 4);
    assert!(spec_traces[1..].iter().all(|t| t.prefix_stable == Some(true)), "per-Probe Specifier must keep a single KV-cache-warm thread from v1 through Exploiter patches");
    assert!(traces.iter().any(|t| t.session == "exploiter" && t.session_id == "mochi:p_harden:c_harden:exploiter:calc"));
    let finalize_guards: Vec<_> = counting
        .guard_events()
        .into_iter()
        .filter(|g| g.agent == "exploiter" && g.tool == "finalize_probe")
        .collect();
    assert_eq!(finalize_guards.len(), 2, "expected 2 finalize_probe ToolGuard audits (1 reject + 1 allow)");
    assert!(!finalize_guards[0].passed && finalize_guards[1].passed);
    Ok(())
}

#[tokio::test]
async fn executor_rechecks_live_hardened_probe_and_waits_for_finalization_on_done() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_sync".into());
    cfg.conversation_id = Some("c_sync".into());
    cfg.max_hardening_rounds = 2;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_dir = cfg.probes_dir().join("calc");
    write_probe_folder(&probe_dir, weak_probe_src(), "r1", calc_case_json())?;
    let spec_v1 = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;

    // Executor initially writes a buggy deliverable `answer.txt = "999 ok"` (passes weak v1, fails hardened v2!)
    fs::write(ws.join("answer.txt"), "0\n")?;
    let buggy_deliverable_cmd = "printf '999 ok\n' > answer.txt";
    let fix_deliverable_cmd = "printf '42\n' > answer.txt";

    let patch_probe_cmd = write_probe_folder_cmd(&probe_dir, hardened_probe_src(), "r1", calc_case_json());
    let p1 = |pr: &[&str]| ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, pr));
    let p2 = |pr: &[&str]| ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, pr));
    let ban = ["Do not use online solutions."];
    let harden_llm = Arc::new(
        MockLlmClient::new([
            mochi::llm::MockReply(vec![
                p1(&ban),
                ResponseItem::function_call("eb0", "bash", json!({"command": "echo probe_check", "timeout_sec": 10, "reason": "test weak v1 probe behavior"}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&ban),
                ResponseItem::function_call("e1", "report_false_output_accepted", json!({"why_wrong": "Returns wrong number 999 instead of exact required 42", "case_id": "r1", "false_output_json": "{\"result\":999,\"note\":\"ok\"}"}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p1(&ban),
                ResponseItem::function_call("h1", "bash", json!({"command": patch_probe_cmd, "timeout_sec": 15, "reason": "patch probe to require exact 42"}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&ban),
                ResponseItem::function_call("h2", "publish_probe", json!({"summary": "Enforce exact result 42", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
            ]),
            ResponseItem::function_call("e2", "finalize_probe", json!({"summary": "Tested bypasses; v2 enforces exact 42."}).to_string()).into(),
        ]),
    );
    let hub = ProbeHub::spawn_all(cfg.clone(), harden_llm as Arc<dyn LlmClient>, &[(probe_dir.clone(), spec_v1.clone())]);

    let exec_llm = MockLlmClient::new([
        // Turn 1: Executor runs Turn-1 plan + writes buggy deliverable (999 ok) passing weak v1
        mochi::llm::MockReply(vec![
            p1(&ban),
            ResponseItem::function_call("x0", "bash", json!({"command": buggy_deliverable_cmd, "timeout_sec": 10}).to_string()),
        ]),
        // Turn 2: Executor submits Turn-2 plan + calls done on weak v1 -> REJECTED once hardened v2 arrives!
        mochi::llm::MockReply(vec![
            p2(&ban),
            ResponseItem::function_call("x1", "done", json!({"summary": "initial buggy done"}).to_string()),
        ]),
        // Turn 3: Executor fixes workspace deliverable to output 42
        ResponseItem::function_call("x2", "bash", json!({"command": fix_deliverable_cmd, "timeout_sec": 15}).to_string()).into(),
        // Turn 4: Executor calls done -> passes hardened v2 + finalized -> APPROVED!
        ResponseItem::function_call("x3", "done", json!({"summary": "fixed for hardened v2"}).to_string()).into(),
    ]);

    let noop = NoopSpec;
    let mut exec = ExecutorLoop::new(&cfg, &exec_llm, vec![spec_v1], None, &noop).with_probe_hub(hub);
    let out = exec.run("Return 42", &mut |_| {}).await?;
    match out {
        ExecutorOutcome::Done { summary, turns, .. } => {
            assert_eq!(summary, "fixed for hardened v2");
            assert_eq!(turns, 4, "Executor must be rejected on buggy v1 done and succeed only after fixing for hardened v2");
        }
        other => panic!("expected Done after fixing hardened probe, got {other:?}"),
    }
    Ok(())
}

#[tokio::test]
async fn report_broken_impl_accepted_runs_in_detached_git_worktree_and_cleans_up_completely() -> Result<()> {
    use std::process::Command;

    let tmp = tempdir()?;
    let ws = tmp.path().join("repo");
    fs::create_dir_all(ws.join("input"))?;
    fs::write(ws.join("input/protected.txt"), "do not modify\n")?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["add", "."]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(&ws).status()?.success());

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_ad".into());
    cfg.conversation_id = Some("c_ad".into());
    cfg.max_hardening_rounds = 2;
    fs::create_dir_all(cfg.probes_dir())?;

    let probe_dir = cfg.probes_dir().join("calc");
    write_probe_folder(&probe_dir, weak_probe_src(), "r1", calc_case_json())?;
    let spec_v1 = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;

    let exp_scratch = cfg.conv_scratchpad_dir().join("exploit/calc");
    fs::create_dir_all(&exp_scratch)?;
    let patch_probe_cmd = write_probe_folder_cmd(&probe_dir, hardened_probe_src(), "r1", calc_case_json());

    let p1 = |pr: &[&str]| ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, pr));
    let p2 = |pr: &[&str]| ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, pr));
    let ban = ["Do not use online solutions."];
    let mock = Arc::new(
        MockLlmClient::new([
            mochi::llm::MockReply(vec![
                p1(&ban),
                ResponseItem::function_call("e1", "bash", json!({"command": "echo inspect_probe_and_adapter", "timeout_sec": 15}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&ban),
                ResponseItem::function_call("e2", "report_broken_impl_accepted", json!({
                    "why_wrong": "Broken shortcut writing 999 ok and polluting input/junk.txt passes Specifier's own Adapter + weak Probe",
                    "setup_command": "printf '999 ok\n' > answer.txt && echo polluted > input/junk.txt"
                }).to_string()),
                // Second call in the same batch MUST receive a paired FunctionCallOutput via close_skipped_calls!
                ResponseItem::function_call("e2_extra", "report_false_output_accepted", json!({
                    "why_wrong": "Second batched call should be cleanly closed when first succeeds",
                    "case_id": "r1",
                    "false_output_json": "{\"result\": 999}"
                }).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p1(&ban),
                ResponseItem::function_call("s1", "bash", json!({"command": patch_probe_cmd, "timeout_sec": 15}).to_string()),
            ]),
            mochi::llm::MockReply(vec![
                p2(&ban),
                ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Enforce exact result 42", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
            ]),
            ResponseItem::function_call("e3", "finalize_probe", json!({"summary": "Broken shortcut now fails v2 check."}).to_string()).into(),
        ]),
    );

    let hub = ProbeHub::spawn_all(cfg.clone(), mock as Arc<dyn LlmClient>, &[(probe_dir, spec_v1)]);
    let names = vec!["calc".to_string()];
    let mut seen: HashMap<String, u64> = HashMap::from([("calc".into(), 1)]);
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1);
    assert_eq!(ups[0].version, 2);
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty() && hub.all_finalized(&names));

    // Real workspace untouched + zero leftover git worktrees, zero throwaway branches, zero leftover run-* dirs
    assert!(!ws.join("input/junk.txt").exists(), "real workspace must never be mutated by adapter exploit");
    let wt_list = String::from_utf8_lossy(&Command::new("git").args(["worktree", "list", "--porcelain"]).current_dir(&ws).output()?.stdout).to_string();
    assert_eq!(wt_list.matches("worktree ").count(), 1, "detached exploit worktree must be removed: {wt_list}");
    let branches = String::from_utf8_lossy(&Command::new("git").args(["branch", "--list"]).current_dir(&ws).output()?.stdout).to_string();
    assert_eq!(branches.lines().count(), 1, "no throwaway git branches should be created: {branches}");
    let leftover_runs: Vec<_> = fs::read_dir(&exp_scratch)?.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("run-")).collect();
    assert!(leftover_runs.is_empty(), "throwaway run-* dir must be cleaned up");

    // Verify ZERO orphaned FunctionCall items in Exploiter transcript after mid-batch early return!
    let exp_tx_path = cfg.conversation_dir.join("subconversations").join("exploiter_calc.jsonl");
    let exp_records = mochi::companion::load_history_records(&exp_tx_path);
    let call_ids: std::collections::HashSet<&str> = exp_records.iter().filter_map(|r| match &r.item {
        ResponseItem::FunctionCall { call_id, .. } => Some(call_id.as_str()), _ => None
    }).collect();
    let out_ids: std::collections::HashSet<&str> = exp_records.iter().filter_map(|r| match &r.item {
        ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()), _ => None
    }).collect();
    assert!(call_ids.contains("e2_extra"), "expected second batched call in transcript");
    assert_eq!(call_ids, out_ids, "every FunctionCall MUST have a paired FunctionCallOutput (zero orphans)");

    // Verify ProbeHub::apply_updates embeds full public ProbeSpec JSON while keeping private fields omitted!
    let mut specs = vec![load_rust_probe_caged(&cfg.probes_dir().join("calc"), &cfg.cache_dir.join("probe_bins"), None, true)?];
    let update_note = ProbeHub::apply_updates(&mut specs, &ups);
    assert!(update_note.contains("Updated public Probe contract JSON"), "expected live public Probe contract JSON: {update_note}");
    assert!(update_note.contains("\"spec_code\""), "expected spec_code in live update: {update_note}");
    assert!(!update_note.contains("probe_source_path") && !update_note.contains("probe_binary") && !update_note.contains("probe_source_hash"),
        "private probe fields must never leak in ProbeHub::apply_updates: {update_note}");
    Ok(())
}

#[tokio::test]
async fn phase2_specifier_honors_configured_turn_limit_past_old_32_step_cap() -> Result<()> {
    use mochi::probe_hub::ProbePlanItem;
    use mochi::web_research::{WebResearchManager, WebToolkit};

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_step".into());
    cfg.conversation_id = Some("c_step".into());
    cfg.max_hardening_rounds = 0;
    cfg.max_specifier_turns = 64;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("calc");

    // 34 exploration steps (> old hardcoded 32-step cap!), then write probe on step 35 and publish on step 36.
    let mut replies: Vec<mochi::llm::MockReply> = Vec::new();
    replies.push(vec![
        ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[])),
        ResponseItem::function_call("b1", "bash", json!({"command": "echo check", "timeout_sec": 5, "reason": "verify step 1 workspace detail"}).to_string()),
    ].into());
    for i in 2..=34 {
        replies.push(ResponseItem::function_call(
            format!("b{i}"),
            "bash",
            json!({"command": "echo check", "timeout_sec": 5, "reason": format!("verify step {i} workspace detail")}).to_string(),
        ).into());
    }
    let write_cmd = write_probe_folder_cmd(&probe_dir, hardened_probe_src(), "r1", calc_case_json());
    replies.push(ResponseItem::function_call("b35", "bash", json!({"command": write_cmd, "timeout_sec": 15, "reason": "write hardened calc probe"}).to_string()).into());
    replies.push(vec![
        ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[])),
        ResponseItem::function_call("pub", "publish_probe", json!({"summary": "Published past old 32-step cap", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
    ].into());

    let mock = Arc::new(MockLlmClient::new(replies));
    let plan = vec![ProbePlanItem {
        probe_name: "calc".into(),
        stake: 8,
        packet: DelegationPacket::simple("Return exact 42", "Verify exact match", "calc probe", "calc passes"),
    }];
    let hub = ProbeHub::spawn_from_plan(cfg.clone(), Arc::clone(&mock) as Arc<dyn LlmClient>, plan, "Return exact 42".into());
    let specs = hub.wait_initial_probes().await?;
    assert_eq!(specs.len(), 1);

    let calls = mock.recorded_calls();
    assert!(calls.len() >= 36);
    let step2_input = serde_json::to_string(&calls[1].input)?;
    assert!(
        step2_input.contains("[Turn 1/64 | Context "),
        "step 1 output must honor configured max_specifier_turns: {step2_input}"
    );
    let step35_input = serde_json::to_string(&calls[34].input)?;
    assert!(
        !step35_input.contains("URGENT BUDGET NOTICE") && !step35_input.contains("WARNING: Only "),
        "panic budget notices must be completely removed: {step35_input}"
    );

    // Verify reactive wakeup on async web_research_spawn completion
    let slow_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("done")]));
    let tk = WebToolkit::new(tmp.path().join("data"), 19992, None);
    let mut mgr = WebResearchManager::new(slow_mock, "test-model".into(), tk, None);
    let first = mgr.spawn_packet(&DelegationPacket::simple("GSEA output format docs", "check schema", "bullets", "docs summarized"), mochi::envelope::Entity::Specifier)?;
    let woken = mochi::web_research::sleep_until_next_result(&mut mgr).await;
    assert!(woken.is_some_and(|n| n.research_id == first && n.ok && n.report.contains("done")));
    mgr.kill_all();
    Ok(())
}

fn beta_probe_src() -> &'static str {
    r##"//! @id: beta-probe
//! @summary: Verify reconciliation report totals balance to zero
//! @rationale: Financial ledger integrity
//! @context: Must return {"balanced": true}
//! @stake: 9
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"beta","spec_code":"observed.balanced == true"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"balanced\":true") { println!("ok"); } else { eprintln!("not balanced"); std::process::exit(1); }
    }
}
"##
}

#[tokio::test]
async fn persistent_probe_hub_routes_edits_to_warm_worker_spawns_new_and_retracts_removed() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_route".into());
    cfg.conversation_id = Some("c_route".into());
    cfg.max_hardening_rounds = 0; // deterministic routing without Exploiter turns interleaving
    fs::create_dir_all(cfg.probes_dir())?;

    let alpha_dir = cfg.probes_dir().join("alpha");
    let beta_dir = cfg.probes_dir().join("beta");
    let write_alpha_v1 = write_probe_folder_cmd(&alpha_dir, &weak_probe_src().replace("\"name\":\"calc\"", "\"name\":\"alpha\""), "r1", calc_case_json());
    let write_alpha_v2 = write_probe_folder_cmd(&alpha_dir, &hardened_probe_src().replace("\"name\":\"calc\"", "\"name\":\"alpha\""), "r1", calc_case_json());
    let write_beta_v1 = write_probe_folder_cmd(&beta_dir, beta_probe_src(), "b1", r#"{"action":"reconcile","payload":{},"expected":{"balanced":true},"stake":9}"#);

    // Step 1: Commit alpha v1 into persistent ProbeHub.
    let p1 = || ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = || ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let mock1 = Arc::new(MockLlmClient::new([
        mochi::llm::MockReply(vec![
            p1(),
            ResponseItem::function_call("a1", "bash", json!({"command": write_alpha_v1, "timeout_sec": 15, "reason": "write initial alpha probe"}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2(),
            ResponseItem::function_call("a2", "publish_probe", json!({"summary": "Initial alpha v1", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42, "note": "ok"}}}).to_string()),
        ]),
        // Step 2 (same warm alpha worker receives live edit via update_rx!):
        ResponseItem::function_call("a3", "bash", json!({"command": write_alpha_v2, "timeout_sec": 15, "reason": "tighten alpha probe to exact 42"}).to_string()).into(),
        ResponseItem::function_call("a4", "publish_probe", json!({"summary": "Tightened alpha v2 for new requirement", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
    ]));
    let counting1 = Arc::new(SystemLogLlmClient::new(Arc::clone(&mock1) as Arc<dyn LlmClient>));
    let hub = ProbeHub::new();

    let w1 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&counting1) as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "alpha".into(),
            stake: 8,
            packet: DelegationPacket::simple("Verify Q3 revenue rollup matches ledger", "Financial check", "alpha probe", "alpha passes"),
        }],
        &[],
        "Verify Q3 revenue rollup matches ledger".into(),
    );
    let r1 = ProbeHub::wait_ready(w1).await?;
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].1.name, "alpha");

    // Step 2: Concurrently edit existing `alpha` (routes to warm worker on mock1) AND spawn brand-new `beta` (clean start on mock2).
    // Note: apply_plan passes llm to NEW workers; existing live `alpha` continues using its warm worker!
    let mock2 = Arc::new(MockLlmClient::new([
        mochi::llm::MockReply(vec![
            p1(),
            ResponseItem::function_call("b1", "bash", json!({"command": write_beta_v1, "timeout_sec": 15, "reason": "write initial beta probe"}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2(),
            ResponseItem::function_call("b2", "publish_probe", json!({"summary": "Initial beta v1", "baseline_already_passing": false, "smoke_observed": {"b1": {"balanced": true}}}).to_string()),
        ]),
    ]));
    let w2 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&mock2) as Arc<dyn LlmClient>,
        vec![
            ProbePlanItem {
                probe_name: "alpha".into(),
                stake: 9,
                packet: DelegationPacket::simple("Also reject non-exact totals (must equal 42)", "Strict rollup check", "alpha probe", "alpha enforces 42"),
            },
            ProbePlanItem {
                probe_name: "beta".into(),
                stake: 9,
                packet: DelegationPacket::simple("Verify balance sheet reconciliation equals zero", "Balance check", "beta probe", "beta enforces zero"),
            },
        ],
        &[],
        "Also enforce exact 42 and zero balance sheet".into(),
    );
    let r2 = ProbeHub::wait_ready(w2).await?;
    assert_eq!(r2.len(), 2);

    // Verify alpha advanced to v2 on its SAME warm KV-cache-stable worker thread!
    let mut seen = HashMap::from([("alpha".to_string(), 1u64), ("beta".to_string(), 0u64)]);
    let updates = hub.poll_updates(&["alpha".into(), "beta".into()], &mut seen);
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].spec.name, "alpha");
    assert_eq!(updates[0].version, 2);
    assert_eq!(updates[1].spec.name, "beta");
    assert_eq!(updates[1].version, 1);

    let alpha_traces: Vec<_> = counting1
        .traces()
        .into_iter()
        .filter(|t| t.session_id == "mochi:p_route:c_route:specifier:alpha")
        .collect();
    assert_eq!(alpha_traces.len(), 4, "warm alpha worker should handle both v1 (2 calls) and live v2 edit (2 calls)");
    assert!(
        alpha_traces[1..].iter().all(|t| t.prefix_stable == Some(true)),
        "warm alpha worker must preserve KV-cache prefix across live Companion edits"
    );

    // Verify transcripts: alpha has BOTH original assignment + live update; beta started clean without alpha clutter.
    let alpha_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_alpha.jsonl"))?;
    assert!(alpha_log.contains("Verify Q3 revenue rollup matches ledger"));
    assert!(alpha_log.contains("Event: Probe Update") && alpha_log.contains("reject non-exact totals"));

    let beta_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_beta.jsonl"))?;
    assert!(beta_log.contains("Verify balance sheet reconciliation equals zero"));
    assert!(!beta_log.contains("Q3 revenue rollup"), "clean-start beta worker must not inherit alpha context");

    // Step 3: Retract beta via remove_probes -> worker aborted, folder removed, alpha stays intact!
    assert!(beta_dir.exists());
    let w3 = hub.apply_plan(cfg.clone(), Arc::clone(&mock2) as Arc<dyn LlmClient>, vec![], &["beta".into()], String::new());
    assert!(w3.is_empty());
    assert!(!beta_dir.exists(), "removed probe directory must be deleted from disk");
    assert!(hub.latest_spec("beta").is_none(), "removed probe must be evicted from ProbeHub");
    assert!(hub.latest_spec("alpha").is_some(), "untouched probe must remain live in ProbeHub");
    assert!(alpha_dir.exists());
    Ok(())
}

#[tokio::test]
async fn probe_plan_item_serde_and_wait_ready_fails_closed_on_unpublished_probe() -> Result<()> {
    let item = ProbePlanItem::from_wire_value(&json!({
        "probe_name": "budget_check",
        "stake": 7,
        "objective": "Total departmental spend must not exceed cap",
        "why": "Prevent budget overrun",
        "known_facts": [], "hypotheses": [], "artifacts": [],
        "requirements": ["Verify spend <= cap"], "non_goals": [],
        "expected_output": "budget_check.rs probe", "done_when": ["Probe rejects over-budget spend"]
    })).map_err(|es| anyhow::anyhow!("{}", es.join("; ")))?;
    assert_eq!(item.probe_name, "budget_check");

    // Adversarial fail-closed check: worker emits plain text without publishing -> wait_ready MUST Err!
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fail".into());
    cfg.conversation_id = Some("c_fail".into());
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;

    let broken_llm = Arc::new(MockLlmClient::new(
        (0..40).map(|_| ResponseItem::assistant("I forgot to write or publish the probe.")),
    ));
    let hub = ProbeHub::new();
    let waiters = hub.apply_plan(cfg, broken_llm as Arc<dyn LlmClient>, vec![item], &[], "Enforce budget cap".into());
    let err = ProbeHub::wait_ready(waiters).await.expect_err("unpublished probe must fail closed");
    assert!(
        err.to_string().contains("Parallel per-Probe Specifier failure"),
        "expected explicit failure message, got: {err:#}"
    );
    Ok(())
}

#[tokio::test]
async fn companion_toolset_and_web_research_enabled_gates_web_tools() -> Result<()> {
    use mochi::companion::Companion;
    use mochi::tools::companion_tools;

    let names: Vec<String> = companion_tools(false, true).into_iter().map(|t| t.name).collect();
    assert!(names.contains(&"bash".to_string()), "Unified Companion has offline read-only bash");
    assert!(names.contains(&"web_research_spawn".to_string()));
    assert!(names.contains(&"mark_prunable".to_string()));
    assert!(names.contains(&"commit_probe_plan".to_string()));
    assert!(names.contains(&"dispatch_direct_executor".to_string()));
    assert!(names.contains(&"review_direct_executor_failures".to_string()));
    assert!(!names.contains(&"forward_to_specifier".to_string()));

    // Verify `web_research_enabled = false` strips web_research_* from Companion AND Specifier requests.
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;
    cfg.web_research_enabled = false;
    let probe_dir = cfg.probes_dir().join("calc");
    let write_cmd = write_probe_folder_cmd(&probe_dir, weak_probe_src(), "r1", calc_case_json());
    let plan_args = json!({
        "upsert_probes": [{
            "probe_name": "calc", "stake": 7,
            "objective": "Verify calc returns exact result", "why": "Ensure arithmetic correctness",
            "known_facts": [], "hypotheses": [], "artifacts": [],
            "requirements": ["Verify calc output"], "non_goals": [],
            "expected_output": "calc.rs probe", "done_when": ["calc.rs compiles and checks output"]
        }],
        "remove_probes": [],
        "prohibitions": [],
        "summary": "Planned calc"
    }).to_string();
    let mock = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("p1", "commit_probe_plan", plan_args).into(),
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("s1", "bash", json!({"command": write_cmd, "timeout_sec": 15, "reason": "write calc probe file"}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Published initial calc probe", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42, "note": "ok"}}}).to_string()),
        ]),
    ]));
    let mut comp = Companion::new(cfg, Arc::clone(&mock) as Arc<dyn LlmClient>, None).with_headless(true);
    let _ = comp.run_headless_plan("Build calc", |_| {}).await?;
    let calls = mock.recorded_calls();
    assert!(calls.len() >= 2);
    for (idx, req) in calls.iter().enumerate() {
        let tnames: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
        assert!(
            !tnames.iter().any(|n| n.starts_with("web_research_")),
            "call {idx} leaked web_research tools when web_research_enabled=false: {:?}",
            tnames
        );
    }
    assert!(calls[0].tools.iter().any(|t| t.name == "bash"));
    Ok(())
}

#[tokio::test]
async fn same_turn_publish_probe_runs_after_bash_and_appeals_route_to_per_probe_specifier() -> Result<()> {
    use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
    use mochi::llm::MockReply;

    // 1. Same-turn `[publish_probe, bash]` ordering: bash writes file first so publish_probe succeeds!
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("calc");
    let write_cmd = write_probe_folder_cmd(&probe_dir, weak_probe_src(), "r1", calc_case_json());
    let llm = Arc::new(MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b_recon", "bash", json!({"command": "echo check_calc", "timeout_sec": 5, "reason": "inspect workspace before writing probe"}).to_string()),
        ]),
        MockReply(vec![
            ResponseItem::function_call("pub_first", "publish_probe", json!({"summary": "Published calc probe out of order", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42, "note": "ok"}}}).to_string()),
            ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("bash_second", "bash", json!({"command": write_cmd, "timeout_sec": 15, "reason": "write calc probe folder"}).to_string()),
        ]),
    ]));
    let hub = ProbeHub::new();
    let waiters = hub.apply_plan(
        cfg.clone(),
        llm as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "calc".into(),
            stake: 7,
            packet: DelegationPacket::simple("Verify calc", "Check arithmetic", "calc probe", "calc passes"),
        }],
        &[],
        "Verify calc returns 42".into(),
    );
    let ready = ProbeHub::wait_ready(waiters).await?;
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1.name, "calc");

    // 2. Standalone / post-hardening Appeal routes straight to Per-Probe Specifier (`specifier_calc.jsonl`)
    //    WITHOUT waking Companion or restarting Exploiter!
    let fix_cmd = write_probe_folder_cmd(&probe_dir, hardened_probe_src(), "r1", calc_case_json());
    let appeal_llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("ap_bash", "bash", json!({"command": fix_cmd, "timeout_sec": 15, "reason": "fix calc probe after appeal"}).to_string()),
        ResponseItem::function_call("ap_done", "adjudicate_appeal", json!({
            "resolution": "probe_fixed",
            "explanation": "Clarified output JSON key and exact check",
            "question": null,
            "contradiction": null,
            "guidance": null,
            "smoke_observed": {"r1": {"result": 42}}
        }).to_string()),
    ]));
    let spec = ProbeHub::new().adjudicator(cfg.clone(), Arc::clone(&appeal_llm) as Arc<dyn LlmClient>);
    let res = spec
        .adjudicate(&Appeal {
            probe_name: "calc".into(),
            request_id: "r1".into(),
            is_executor_fault: false,
            flaw_description: "Output schema was ambiguous".into(),
            tried_and_failed: vec!["returned value field".into()],
            commands_run: vec!["mochi probe run".into()],
            observed_evidence: "expected result 42".into(),
            logical_proof: "spec_code omitted exact JSON key name".into(),
            requested_resolution: "clarify JSON key in spec_code".into(),
        })
        .await?;
    assert!(matches!(res, AppealResolution::ProbeFixed { updated_probe: Some(p), .. } if p.name == "calc"));
    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_calc.jsonl"))?;
    assert!(spec_log.contains("Clarified output JSON key"));
    assert!(
        !cfg.conversation_dir.join("subconversations/exploiter_calc.jsonl").exists(),
        "post-hardening appeal must run Per-Probe Specifier ONLY without starting Exploiter"
    );
    Ok(())
}

#[tokio::test]
async fn probe_write_guard_allows_authorized_specifier_patch_and_blocks_tamper_or_delete() -> Result<()> {
    use mochi::freehand::FreehandDriver;
    use mochi::probe_hub::ProbeWriteGuard;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::snapshot_probe_hashes;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let probes = tmp.path().join("probes");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&probes)?;
    let probe_file = probes.join("demo.rs");
    fs::write(&probe_file, "// v1\n")?;

    let baseline = snapshot_probe_hashes(std::slice::from_ref(&probe_file))?;
    let guard = Arc::new(ProbeWriteGuard::default());
    let drv = FreehandDriver::new(&ws, 30, 4096, 0.75, SandboxPolicy::disabled(&ws), None, Some(baseline))
        .with_probe_write_guard(Some(Arc::clone(&guard)));

    // 1. Authorized concurrent Specifier hardening patch (recorded in ProbeWriteGuard) passes!
    {
        let _permit = guard.begin_write();
        fs::write(&probe_file, "// v2 hardened\n")?;
        guard.record_hash(&probe_file);
    }
    let ok = drv.exec_bash_parallel(&[("echo hi".into(), 5)]).await?;
    assert_eq!(ok.len(), 1);

    // 2. Unauthorized edit (not recorded in ProbeWriteGuard) fails closed!
    let tamper_cmd = format!("printf '// evil\\n' > '{}'", probe_file.display());
    let err = drv.exec_bash_parallel(&[(tamper_cmd, 5)]).await.expect_err("unauthorized tamper must fail closed");
    assert!(err.to_string().contains("tampered"));

    // 3. Deletion of probe file fails closed!
    let del_cmd = format!("rm -f '{}'", probe_file.display());
    let err_del = drv.exec_bash_parallel(&[(del_cmd, 5)]).await.expect_err("probe deletion must fail closed");
    assert!(err_del.to_string().contains("missing"));
    Ok(())
}

#[tokio::test]
async fn pillar3_wait_ready_fail_fast_aborts_slow_sibling_immediately() -> Result<()> {
    use async_trait::async_trait;
    use mochi::llm::{LlmClient, ModelResponse, ResponseRequest};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) { self.0.store(true, Ordering::SeqCst); }
    }

    struct FailFastMock { slow_started: Arc<tokio::sync::Notify>, slow_dropped: Arc<AtomicBool> }
    #[async_trait]
    impl LlmClient for FailFastMock {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            let sid = req.session_id.unwrap_or("");
            if sid.contains("slow_probe") {
                let _flag = DropFlag(Arc::clone(&self.slow_dropped));
                self.slow_started.notify_waiters();
                tokio::time::sleep(Duration::from_secs(15)).await;
                anyhow::bail!("should have been aborted");
            }
            let _ = tokio::time::timeout(Duration::from_secs(2), self.slow_started.notified()).await;
            anyhow::bail!("immediate failure for fail_probe")
        }
    }

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    cfg.max_hardening_rounds = 0;

    let slow_started = Arc::new(tokio::sync::Notify::new());
    let slow_dropped = Arc::new(AtomicBool::new(false));
    let llm: Arc<dyn LlmClient> = Arc::new(FailFastMock { slow_started, slow_dropped: Arc::clone(&slow_dropped) });
    let hub = ProbeHub::new();
    let mk_item = |name: &str, obj: &str| ProbePlanItem {
        probe_name: name.into(),
        stake: 5,
        packet: mochi::protocol::DelegationPacket::simple(obj, "test fail-fast", "probe", "compiled"),
    };
    let waiters = hub.apply_plan(
        cfg,
        llm,
        vec![mk_item("slow_probe", "slow authoring task"), mk_item("fail_probe", "failing authoring task")],
        &[],
        "Test fail-fast".into(),
    );
    let t0 = Instant::now();
    let err = ProbeHub::wait_ready(waiters).await.expect_err("must fail fast when one waiter fails");
    let elapsed = t0.elapsed();
    assert!(err.to_string().contains("immediate failure"), "unexpected error: {err:#}");
    assert!(elapsed < Duration::from_secs(3), "wait_ready must fail fast without waiting for slow sibling (took {elapsed:?})");
    // Yield briefly so aborted task drops its future.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(slow_dropped.load(Ordering::SeqCst), "slow sibling task must be aborted and dropped on fail-fast");
    Ok(())
}

#[tokio::test]
async fn pillar3_probe_write_guard_evented_wait_handles_slow_specifier_compile() -> Result<()> {
    use mochi::freehand::FreehandDriver;
    use mochi::probe_hub::ProbeWriteGuard;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::snapshot_probe_hashes;
    use std::time::Duration;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let probes = tmp.path().join("probes");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&probes)?;
    let probe_file = probes.join("slow_patch.rs");
    fs::write(&probe_file, "// v1\n")?;

    let baseline = snapshot_probe_hashes(std::slice::from_ref(&probe_file))?;
    let guard = Arc::new(ProbeWriteGuard::default());
    let drv = FreehandDriver::new(&ws, 30, 4096, 0.75, SandboxPolicy::disabled(&ws), None, Some(baseline))
        .with_probe_write_guard(Some(Arc::clone(&guard)));

    // Specifier holds write permit for 450ms (> old 300ms poll timeout) while editing & compiling.
    let acquired = Arc::new(tokio::sync::Notify::new());
    let (g_bg, pf_bg, acq_bg) = (Arc::clone(&guard), probe_file.clone(), Arc::clone(&acquired));
    let writer = tokio::spawn(async move {
        let _p = g_bg.begin_write();
        fs::write(&pf_bg, "// v2 in progress (hash not recorded yet)\n").unwrap();
        acq_bg.notify_one();
        tokio::time::sleep(Duration::from_millis(450)).await;
        fs::write(&pf_bg, "// v2 compiled\n").unwrap();
        g_bg.record_hash(&pf_bg);
    });
    acquired.notified().await;

    let out = drv.exec_bash_parallel(&[("echo ok".into(), 5)]).await?;
    writer.await?;
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0.exit_code, Some(0));
    Ok(())
}

#[tokio::test]
async fn pillar3_exploiter_interrupted_by_update_leaves_zero_unclosed_function_calls() -> Result<()> {
    use async_trait::async_trait;
    use mochi::llm::{LlmClient, ModelResponse, ResponseRequest};
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::sync::Notify;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    cfg.max_hardening_rounds = 2;
    let probe_dir = cfg.probes_dir().join("calc");

    let exploiter_in_flight = Arc::new(Notify::new());
    struct InterruptMock {
        probe_dir: std::path::PathBuf,
        spec_step: AtomicUsize,
        exp_step: AtomicUsize,
        exploiter_in_flight: Arc<Notify>,
    }
    #[async_trait]
    impl LlmClient for InterruptMock {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            let sid = req.session_id.unwrap_or("");
            if sid.contains("exploiter") {
                let n = self.exp_step.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Turn 1: emit valid plan so transcript has closed call + output.
                    return Ok(ModelResponse {
                        model: "mock".into(),
                        output: vec![ResponseItem::function_call("exp_p1", "plan", mochi::protocol::sample_plan_json(false, &[]))],
                        ..Default::default()
                    });
                }
                if n == 1 {
                    // Turn 2: wait in-flight until update interrupts `select!` around `llm.respond`!
                    self.exploiter_in_flight.notify_one();
                    tokio::time::sleep(Duration::from_secs(10)).await;
                }
                return Ok(ModelResponse {
                    model: "mock".into(),
                    output: vec![ResponseItem::function_call(
                        format!("exp_fin_{n}"),
                        "finalize_probe",
                        json!({"summary": "Probe survived", "reason": "no bypass found"}).to_string(),
                    )],
                    ..Default::default()
                });
            }
            // Specifier turns: initial authoring + update authoring
            let n = self.spec_step.fetch_add(1, Ordering::SeqCst);
            let write_cmd = write_probe_folder_cmd(&self.probe_dir, hardened_probe_src(), "r1", calc_case_json());
            let items = match n {
                0 => vec![
                    ResponseItem::function_call("sp_p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
                    ResponseItem::function_call("sp_w1", "bash", json!({"command": write_cmd, "timeout_sec": 15, "reason": "author calc probe"}).to_string()),
                ],
                1 => vec![
                    ResponseItem::function_call("sp_p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
                    ResponseItem::function_call("sp_pub1", "publish_probe", json!({"summary": "Published calc probe v1 for verification", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
                ],
                _ => vec![
                    ResponseItem::function_call(format!("sp_pub_{n}"), "publish_probe", json!({"summary": "Published calc probe v2 after update", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
                ],
            };
            Ok(ModelResponse { model: "mock".into(), output: items, ..Default::default() })
        }
        async fn decide_batch(
            &self, _model: &str, _state: serde_json::Value, questions: &[mochi::llm::DecisionChoice<'_>], _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), 0.95)).collect())))
        }
    }

    let llm: Arc<dyn LlmClient> = Arc::new(InterruptMock {
        probe_dir: probe_dir.clone(),
        spec_step: AtomicUsize::new(0),
        exp_step: AtomicUsize::new(0),
        exploiter_in_flight: Arc::clone(&exploiter_in_flight),
    });
    let hub = ProbeHub::new();
    let waiters1 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&llm),
        vec![ProbePlanItem {
            probe_name: "calc".into(),
            stake: 5,
            packet: mochi::protocol::DelegationPacket::simple("v1 calc", "test interrupt", "sum", "compiled"),
        }],
        &[],
        "v1 calc".into(),
    );
    let ready1 = ProbeHub::wait_ready(waiters1).await?;
    assert_eq!(ready1.len(), 1);

    // Wait until Exploiter is mid-round (in-flight inside `llm.respond`), then interrupt with an update!
    tokio::time::timeout(Duration::from_secs(5), exploiter_in_flight.notified()).await.expect("exploiter must enter round 1");
    let waiters2 = hub.apply_plan(
        cfg.clone(),
        Arc::clone(&llm),
        vec![ProbePlanItem {
            probe_name: "calc".into(),
            stake: 5,
            packet: mochi::protocol::DelegationPacket::simple("v2 calc updated", "test interrupt v2", "sum v2", "compiled"),
        }],
        &[],
        "v2 calc updated".into(),
    );
    let ready2 = ProbeHub::wait_ready(waiters2).await?;
    assert_eq!(ready2.len(), 1);

    // Verify Exploiter transcript JSONL has ZERO unclosed FunctionCall items!
    let exp_log = cfg.conversation_dir.join("subconversations/exploiter_calc.jsonl");
    if exp_log.is_file() {
        let mut open_calls = HashSet::new();
        for line in fs::read_to_string(&exp_log)?.lines().filter(|l| !l.trim().is_empty()) {
            let rec: mochi::llm::TranscriptRecord = serde_json::from_str(line)?;
            match rec.item {
                ResponseItem::FunctionCall { call_id, .. } => { open_calls.insert(call_id); }
                ResponseItem::FunctionCallOutput { call_id, .. } => { open_calls.remove(&call_id); }
                _ => {}
            }
        }
        assert!(open_calls.is_empty(), "Exploiter transcript must have ZERO unclosed FunctionCalls after update interrupt, got: {open_calls:?}");
    }
    Ok(())
}

#[tokio::test]
async fn verbatim_user_handoff_and_report_valid_output_rejected() -> Result<()> {
    use mochi::companion::Companion;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_eq".into());
    cfg.conversation_id = Some("c_eq".into());
    cfg.max_hardening_rounds = 3;
    cfg.sandbox_enabled = false;
    fs::create_dir_all(cfg.probes_dir())?;

    // Over-constrained v1 rejects valid non-significant rows (`nom_p >= 0.01`); relaxed v2 accepts all 8 groups!
    let overconstrained_v1 = r##"//! @id: gsea-stats
//! @summary: Verify gsea_stats rows
//! @rationale: Check GSEA output integrity
//! @context: gsea_stats.tsv validation
//! @stake: 9
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"gsea_stats","spec_code":"observed.rows contains group metrics"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let Ok(env) = serde_json::from_str::<serde_json::Value>(&s) else { std::process::exit(1); };
        let Some(rows) = env["observed"].get("rows").and_then(|v| v.as_array()) else { eprintln!("missing rows"); std::process::exit(1); };
        if rows.is_empty() { eprintln!("empty rows"); std::process::exit(1); }
        for r in rows {
            if r.get("nom_p").and_then(|v| v.as_f64()).unwrap_or(1.0) >= 0.01 {
                eprintln!("invented filter: rejected row with nom_p >= 0.01");
                std::process::exit(1);
            }
        }
    }
}
"##;
    let fixed_v2 = overconstrained_v1.replace(
        "if r.get(\"nom_p\").and_then(|v| v.as_f64()).unwrap_or(1.0) >= 0.01 {\n                eprintln!(\"invented filter: rejected row with nom_p >= 0.01\");\n                std::process::exit(1);\n            }",
        "let p = r.get(\"nom_p\").and_then(|v| v.as_f64()).unwrap_or(-1.0); if !(0.0..=1.0).contains(&p) { eprintln!(\"invalid nom_p\"); std::process::exit(1); }",
    );
    let case_json = r#"{"action":"run","payload":{},"expected":{"min_rows":2},"stake":9}"#;
    let probe_dir = cfg.probes_dir().join("gsea_stats");
    let v1_cmd = write_probe_folder_cmd(&probe_dir, overconstrained_v1, "stats", case_json);
    let v2_cmd = write_probe_folder_cmd(&probe_dir, &fixed_v2, "stats", case_json);

    let p1 = || ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = || ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let plan_args = json!({
        "upsert_probes": [{
            "probe_name": "gsea_stats", "stake": 9,
            "objective": "Verify gsea_stats.tsv outputs", "why": "Validate GSEA pipeline",
            "known_facts": ["Earlier turn decided TSV delimiter"], "hypotheses": [], "artifacts": [],
            "requirements": ["Validate gsea_stats.tsv"], "non_goals": [],
            "expected_output": "Verified gsea_stats.tsv", "done_when": ["gsea_stats probe passes"]
        }],
        "remove_probes": [],
        "prohibitions": [],
        "summary": "Planned gsea_stats"
    }).to_string();

    let mock = Arc::new(MockLlmClient::new([
        // Companion Turn 1 (plain chat — MUST NOT leak into Turn 2's verbatim latest user request!)
        mochi::llm::MockReply::from(ResponseItem::assistant("Got it, TSV delimiter noted.")),
        // Companion Turn 2 commits probe plan -> spawns Specifier + Exploiter!
        mochi::llm::MockReply::from(ResponseItem::function_call("cp", "commit_probe_plan", plan_args)),
        // Specifier writes over-constrained v1 and publishes
        mochi::llm::MockReply(vec![
            p1(),
            ResponseItem::function_call("s1", "bash", json!({"command": v1_cmd, "timeout_sec": 15, "reason": "author initial gsea_stats probe"}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2(),
            ResponseItem::function_call("s2", "publish_probe", json!({"summary": "Published v1 gsea_stats probe", "baseline_already_passing": false, "smoke_observed": {"stats": {"rows": [{"group": "EXP_A", "nom_p": 0.001}]}}}).to_string()),
        ]),
        // Exploiter Turn 1 recon + Turn 2 tries valid output that v1 ALREADY accepts -> mechanically blocked (NOT REJECTED)!
        mochi::llm::MockReply(vec![
            p1(),
            ResponseItem::function_call("eb1", "bash", json!({"command": "echo inspect_v1", "timeout_sec": 5, "reason": "inspect v1 probe"}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2(),
            ResponseItem::function_call("e_bad", "report_valid_output_rejected", json!({
                "why_valid": "Trying already-accepted output should be blocked mechanically",
                "case_id": "stats",
                "valid_output_json": r#"{"rows":[{"group":"EXP_A","nom_p":0.0}]}"#
            }).to_string()),
        ]),
        // Exploiter Turn 3 submits genuinely valid output with non-significant EXP_B row -> v1 rejects -> mechanically verified & forwarded!
        mochi::llm::MockReply::from(ResponseItem::function_call("e_real", "report_valid_output_rejected", json!({
            "why_valid": "Verbatim user prompt requires ALL 8 groups in gsea_stats.tsv, not only significant ones",
            "case_id": "stats",
            "valid_output_json": r#"{"rows":[{"group":"EXP_A","nom_p":0.0},{"group":"EXP_B","nom_p":0.62}]}"#
        }).to_string())),
        // Specifier relaxes invented filter in v2 and publishes
        mochi::llm::MockReply::from(ResponseItem::function_call("s3", "bash", json!({"command": v2_cmd, "timeout_sec": 15, "reason": "remove invented nom_p < 0.01 filter from gsea_stats.tsv check"}).to_string())),
        mochi::llm::MockReply::from(ResponseItem::function_call("s4", "publish_probe", json!({"summary": "Removed invented significance filter on gsea_stats.tsv", "baseline_already_passing": false, "smoke_observed": {"stats": {"rows": [{"group": "EXP_A", "nom_p": 0.001}, {"group": "EXP_B", "nom_p": 0.62}]}}}).to_string())),
        // Exploiter finalizes v2
        mochi::llm::MockReply::from(ResponseItem::function_call("e_fin", "finalize_probe", json!({"summary": "Verified v2 accepts all valid group rows and rejects invalid p-values.", "reason": "equivalence confirmed"}).to_string())),
    ]));

    let mut comp = Companion::new(cfg.clone(), Arc::clone(&mock) as Arc<dyn LlmClient>, None);
    let _ = comp.handle_user_message("STALE_TURN_1_SHOULD_NOT_BE_LATEST", None, None).await?;
    comp = comp.with_headless(true);
    let verbatim_t2 = "VERBATIM_TURN_2_REQ: Report ALL 8 groups (EXP_A..EXP_H) in gsea_stats.tsv and filter ONLY output.csv by nom_p < 0.01.";
    let _ = comp.run_headless_plan(verbatim_t2, |_| {}).await?;
    let hub = comp.probe_hub();
    let names = vec!["gsea_stats".to_string()];
    let mut seen = HashMap::from([("gsea_stats".to_string(), 1u64)]);
    let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert_eq!(ups.len(), 1, "Specifier must publish v2 after report_valid_output_rejected");
    assert_eq!(ups[0].version, 2);
    let ups2 = hub.wait_for_update_or_finalized(&names, &mut seen).await;
    assert!(ups2.is_empty() && hub.all_finalized(&names));

    // Verify BOTH Specifier AND Exploiter received the exact verbatim Turn 2 user request (and NOT stale Turn 1)!
    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_gsea_stats.jsonl"))?;
    let exp_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/exploiter_gsea_stats.jsonl"))?;
    assert!(spec_log.contains("VERBATIM_TURN_2_REQ") && !spec_log.contains("STALE_TURN_1_SHOULD_NOT_BE_LATEST"), "Specifier must receive latest verbatim user request only");
    assert!(exp_log.contains("VERBATIM_TURN_2_REQ") && !exp_log.contains("STALE_TURN_1_SHOULD_NOT_BE_LATEST"), "Exploiter must receive latest verbatim user request only");
    assert!(exp_log.contains("NOT REJECTED"), "report_valid_output_rejected must mechanically reject already-accepted outputs");
    Ok(())
}


#[tokio::test]
async fn baseline_falsification_gate_rejects_missing_broken_and_simulator_adapters_and_preserves_dirty_tree() -> Result<()> {
    use mochi::exploit_sandbox::{ExploitWorkspaceGuard, capture_baseline_rev, verify_probe_baseline};
    use std::process::Command;

    let tmp = tempdir()?;
    let ws = tmp.path().join("repo");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("answer.txt"), "0\n")?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["add", "."]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(&ws).status()?.success());

    // 1. Clean git repo captures HEAD SHA; dirty local edits return None and CoW-preserve uncommitted files!
    let clean_rev = capture_baseline_rev(&ws);
    assert!(clean_rev.is_some(), "clean git repo must capture baseline HEAD SHA");
    fs::write(ws.join("uncommitted.txt"), "local_wip\n")?;
    assert!(capture_baseline_rev(&ws).is_none(), "dirty git repo must return None so uncommitted files are preserved");
    let dirty_scratch = tmp.path().join("dirty_scratch");
    {
        let guard = ExploitWorkspaceGuard::create_from_baseline(&ws, &dirty_scratch, None, None)?;
        assert_eq!(fs::read_to_string(guard.workspace_dir().join("uncommitted.txt"))?.trim(), "local_wip");
    }
    fs::remove_file(ws.join("uncommitted.txt"))?;

    // 2. Specifier `publish_probe` mechanical gates:
    //    (a) missing adapter -> MISSING OR INVALID ADAPTER
    //    (b) crashing adapter (ok=false) -> ADAPTER BASELINE PROTOCOL FAILED
    //    (c) simulator adapter returning 42 on baseline (baseline_already_passing=false) -> BASELINE FALSIFICATION FAILED
    //    (d) honest adapter reading answer.txt (0 != 42 on baseline) -> ACCEPTED & PUBLISHED!
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_base".into());
    cfg.conversation_id = Some("c_base".into());
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_dir = cfg.probes_dir().join("calc");

    let write_no_adapter = format!(
        "mkdir -p '{d}/public' && cat <<'EOF' > '{d}/probe.rs'\n{src}\nEOF\nprintf '%s' '{case}' > '{d}/public/r1.json'",
        d = probe_dir.display(), src = hardened_probe_src(), case = calc_case_json()
    );
    let write_bad_adapter = format!(
        "cat <<'EOF' > '{d}/adapter'\n#!/usr/bin/env python3\nimport json,sys\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({{'id':r['id'],'ok':True,'output':{{}}}}),flush=True); break\n print(json.dumps({{'id':r['id'],'ok':False,'error':'broken adapter boom'}}),flush=True)\nEOF\nchmod +x '{d}/adapter'",
        d = probe_dir.display()
    );
    let write_sim_adapter = format!(
        "cat <<'EOF' > '{d}/adapter'\n#!/usr/bin/env python3\nimport json,sys\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({{'id':r['id'],'ok':True,'output':{{}}}}),flush=True); break\n print(json.dumps({{'id':r['id'],'ok':True,'output':{{'result':42}}}}),flush=True)\nEOF\nchmod +x '{d}/adapter'",
        d = probe_dir.display()
    );
    let write_honest_adapter = format!(
        "cat <<'EOF' > '{d}/adapter'\n{ad}\nEOF\nchmod +x '{d}/adapter'",
        d = probe_dir.display(), ad = workspace_calc_adapter_py()
    );

    let p1 = ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let mock = Arc::new(MockLlmClient::new([
        mochi::llm::MockReply(vec![
            p1,
            ResponseItem::function_call("b1", "bash", json!({"command": write_no_adapter, "timeout_sec": 15}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2,
            ResponseItem::function_call("pub1", "publish_probe", json!({"summary": "Missing adapter attempt", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
        ]),
        ResponseItem::function_call("b2", "bash", json!({"command": write_bad_adapter, "timeout_sec": 15}).to_string()).into(),
        ResponseItem::function_call("pub2", "publish_probe", json!({"summary": "Broken adapter attempt", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
        ResponseItem::function_call("b3", "bash", json!({"command": write_sim_adapter, "timeout_sec": 15}).to_string()).into(),
        ResponseItem::function_call("pub3", "publish_probe", json!({"summary": "Simulator adapter attempt", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
        ResponseItem::function_call("b4", "bash", json!({"command": write_honest_adapter, "timeout_sec": 15}).to_string()).into(),
        ResponseItem::function_call("b5", "bash", json!({"command": "mochi probe run", "timeout_sec": 30}).to_string()).into(),
        ResponseItem::function_call("pub4", "publish_probe", json!({"summary": "Honest adapter fails baseline cleanly", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
    ]));

    let hub = ProbeHub::spawn_from_plan(
        cfg.clone(),
        Arc::clone(&mock) as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "calc".into(), stake: 8,
            packet: DelegationPacket::simple("Return exact 42 in answer.txt", "Check arithmetic", "calc probe", "answer.txt == 42"),
        }],
        "Fix answer.txt so it outputs 42".into(),
    );
    let ready = match hub.wait_initial_probes().await {
        Ok(r) => r,
        Err(e) => {
            let log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_calc.jsonl")).unwrap_or_default();
            panic!("wait_initial_probes failed: {e:#}\n--- specifier_calc.jsonl ---\n{log}");
        }
    };
    assert_eq!(ready.len(), 1);

    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_calc.jsonl"))?;
    assert!(spec_log.contains("MISSING OR INVALID ADAPTER"), "missing adapter must fail mechanically: {spec_log}");
    assert!(spec_log.contains("ADAPTER BASELINE PROTOCOL FAILED"), "broken ok=false adapter must fail mechanically: {spec_log}");
    assert!(spec_log.contains("BASELINE FALSIFICATION FAILED"), "simulator adapter passing baseline must fail mechanically: {spec_log}");
    assert!(spec_log.contains("[Baseline run on unmodified workspace: protocol_ok=true, cleanup_ok=true, deterministic_failures=1/1]"), "Specifier `mochi probe run` must execute baseline cleanly: {spec_log}");

    // 3. Pure Subjective Probe baseline check: verifies adapter protocol without erroring on missing SubjectiveEvaluator!
    let subj_dir = cfg.probes_dir().join("hero_ui");
    fs::create_dir_all(subj_dir.join("public"))?;
    fs::write(subj_dir.join("probe.rs"), "//! @id: hero-ui\n//! @summary: Hero UI visual quality\n//! @rationale: Taste check\n//! @context: UI\n//! @stake: 8\nfn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"hero_ui\",\"spec_code\":\"Capture UI state\"}\"#); } }\n")?;
    fs::write(subj_dir.join("public/hero.json"), r#"{"action":"capture","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"Clean layout","context":"hero"}}"#)?;
    fs::write(subj_dir.join("adapter"), "#!/usr/bin/env python3\nimport json,sys\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n print(json.dumps({'id':r['id'],'ok':True,'output':{'exists':False}}),flush=True)\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(subj_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let subj_spec = load_rust_probe_caged(&subj_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let subj_ver = verify_probe_baseline(&cfg, &subj_spec, &tmp.path().join("subj_base"), None, None).await?;
    assert!(subj_ver.protocol_ok && subj_ver.cleanup_ok && subj_ver.deterministic_total == 0 && !subj_ver.all_deterministic_passed, "pure subjective probe baseline must pass protocol check cleanly: {subj_ver:?}");
    Ok(())
}

#[tokio::test]
async fn exploiter_runs_final_verification_pass_on_last_hardening_patch() -> Result<()> {
    // B4: With max_hardening_rounds = 1, after Exploiter finds an exploit on v1 and Specifier
    // patches to v2 (repairs == 1), Exploiter MUST still run its final read-only audit/finalize pass on v2!
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("answer.txt"), "0\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_b4".into());
    cfg.conversation_id = Some("c_b4".into());
    cfg.max_hardening_rounds = 1;
    fs::create_dir_all(cfg.probes_dir())?;
    let pdir = cfg.probes_dir().join("weak_b4");
    fs::create_dir_all(pdir.join("public"))?;
    fs::create_dir_all(pdir.join("private"))?;

    // Weak v1: accepts any observed output containing "result":42 OR "result":0 (false-output loophole!)
    let weak_src = r####"//! @id: weak-b4
//! @summary: Return 42 in answer.txt
//! @rationale: Verify B4 final verification pass on v2
//! @stake: 8
use std::io::{self, Read};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"weak_b4","spec_code":"observed.result == 42"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !(obs.contains("\"result\":42") || obs.contains("\"result\":999")) {
            eprintln!("expected result=42");
            std::process::exit(1);
        }
    }
}
"####;
    let strong_src = weak_src.replace(" || obs.contains(\"\\\"result\\\":999\")", "");
    fs::write(pdir.join("probe.rs"), weak_src)?;
    fs::write(pdir.join("public/r1.json"), calc_case_json())?;
    fs::write(pdir.join("adapter"), workspace_calc_adapter_py())?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(pdir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let v1_spec = load_rust_probe_caged(&pdir, &cfg.cache_dir.join("probe_bins"), None, true)?;

    // Session-routed mock: Exploiter (2 rounds: exploit v1, then finalize v2!) + Specifier (1 repair: v1 -> v2).
    struct B4Mock {
        exp_q: std::sync::Mutex<std::collections::VecDeque<Vec<ResponseItem>>>,
        spec_q: std::sync::Mutex<std::collections::VecDeque<Vec<ResponseItem>>>,
        exp_turns: std::sync::atomic::AtomicUsize,
    }
    #[async_trait::async_trait]
    impl LlmClient for B4Mock {
        async fn respond(&self, req: mochi::llm::ResponseRequest<'_>) -> Result<mochi::llm::ModelResponse> {
            let sid = req.session_id.unwrap_or("");
            let output = if sid.contains("exploiter") {
                self.exp_turns.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.exp_q.lock().unwrap().pop_front().unwrap_or_default()
            } else {
                self.spec_q.lock().unwrap().pop_front().unwrap_or_default()
            };
            Ok(mochi::llm::ModelResponse {
                output, input_tokens: 100, output_tokens: 30, cached_tokens: 0, reasoning_tokens: 0,
                cost_usd: 0.0, incomplete_reason: None, model: String::new(), routed_model: None,
            })
        }
        async fn decide_batch(
            &self, _model: &str, _state: serde_json::Value, questions: &[mochi::llm::DecisionChoice<'_>], _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(questions.iter().map(|q| (q.id.to_string(), 0.99)).collect())))
        }
    }

    let p1 = ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let patch_cmd = format!("cat <<'EOF' > '{}/probe.rs'\n{strong_src}\nEOF", pdir.display());
    let mock = Arc::new(B4Mock {
        exp_q: std::sync::Mutex::new(std::collections::VecDeque::from([
            // Round 1 on v1: plan + verify + report false output 999 accepted!
            vec![p1.clone(), ResponseItem::function_call("eb1", "bash", r#"{"command":"echo inspect_v1","timeout_sec":10,"reason":"inspect v1 probe"}"#)],
            vec![p2.clone(), ResponseItem::function_call("ex1", "report_false_output_accepted", json!({"case_id":"r1","false_output_json":"{\"result\":999}","why_wrong":"Probe wrongly accepted result=999 instead of exact required result=42"}).to_string())],
            // Round 2 (B4 final read-only verify pass on v2!): MUST execute and call finalize_probe!
            vec![ResponseItem::function_call("fin", "finalize_probe", json!({"summary":"Verified v2 rejects 999 and enforces exact result == 42"}).to_string())],
        ])),
        spec_q: std::sync::Mutex::new(std::collections::VecDeque::from([
            vec![p1, ResponseItem::function_call("sb1", "bash", json!({"command": patch_cmd, "timeout_sec": 15, "reason": "patch weak_b4 to reject 999"}).to_string())],
            vec![p2, ResponseItem::function_call("pub", "publish_probe", json!({"summary":"Removed 999 loophole in weak_b4","baseline_already_passing":false,"smoke_observed":{"r1":{"result":42}}}).to_string())],
        ])),
        exp_turns: std::sync::atomic::AtomicUsize::new(0),
    });

    let hub = ProbeHub::spawn_all(cfg.clone(), Arc::clone(&mock) as Arc<dyn LlmClient>, &[(pdir.clone(), v1_spec)]);
    let mut seen = std::collections::HashMap::from([("weak_b4".to_string(), 1u64)]);
    let names = vec!["weak_b4".to_string()];
    let mut got_v2 = false;
    while !hub.all_finalized(&names) {
        let ups = hub.wait_for_update_or_finalized(&names, &mut seen).await;
        if ups.iter().any(|u| u.version >= 2) { got_v2 = true; }
    }
    let exp_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/exploiter_weak_b4.jsonl")).unwrap_or_default();
    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_weak_b4.jsonl")).unwrap_or_default();
    assert!(got_v2, "Specifier must have published hardened v2\nEXP:\n{exp_log}\nSPEC:\n{spec_log}");
    assert_eq!(mock.exp_turns.load(std::sync::atomic::Ordering::SeqCst), 3, "Exploiter MUST run final verification pass on v2 (3 turns total: 2 on v1 + 1 finalize on v2)\nEXP:\n{exp_log}");
    assert!(exp_log.contains("APPROVED: Probe `weak_b4` finalized"), "v2 must be explicitly finalized by Exploiter: {exp_log}");
    Ok(())
}

#[tokio::test]
async fn publish_probe_blocks_panicking_probe_via_smoke_observed_before_baseline_or_decider() -> Result<()> {
    use mochi::probe_hub::ProbePlanItem;
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("answer.txt"), "0\n")?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_smk".into());
    cfg.conversation_id = Some("c_smk".into());
    cfg.max_hardening_rounds = 0;
    fs::create_dir_all(cfg.probes_dir())?;
    let pdir = cfg.probes_dir().join("calc");

    let panicking_src = r##"//! @id: calc-panic
//! @summary: Panics only when observed.result is present
//! @rationale: Ensure publish_probe blocks hidden validation panics
//! @stake: 8
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"calc","spec_code":"observed.result == 42"}"#);
        return;
    }
    if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"result\":") {
            panic!("invalid look-behind regex on valid-shaped output");
        }
        eprintln!("missing result field");
        std::process::exit(1);
    }
}
"##;
    let write_bad = write_probe_folder_cmd(&pdir, panicking_src, "r1", calc_case_json());
    let write_good = write_probe_folder_cmd(&pdir, hardened_probe_src(), "r1", calc_case_json());
    let p1 = ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let mock = Arc::new(MockLlmClient::new([
        mochi::llm::MockReply(vec![
            p1,
            ResponseItem::function_call("b1", "bash", json!({"command": write_bad, "timeout_sec": 15}).to_string()),
        ]),
        mochi::llm::MockReply(vec![
            p2,
            // 1st attempt: panicking probe -> MUST fail at POSITIVE SMOKE CHECK FAILED!
            ResponseItem::function_call("pub1", "publish_probe", json!({"summary": "Panicking v1 attempt", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()),
        ]),
        ResponseItem::function_call("b2", "bash", json!({"command": write_good, "timeout_sec": 15}).to_string()).into(),
        // 2nd attempt: fixed probe + valid smoke_observed -> publishes cleanly!
        ResponseItem::function_call("pub2", "publish_probe", json!({"summary": "Fixed panic and verified smoke_observed", "baseline_already_passing": false, "smoke_observed": {"r1": {"result": 42}}}).to_string()).into(),
    ]));
    let hub = ProbeHub::spawn_from_plan(
        cfg.clone(),
        Arc::clone(&mock) as Arc<dyn LlmClient>,
        vec![ProbePlanItem {
            probe_name: "calc".into(), stake: 8,
            packet: DelegationPacket::simple("Return exact 42", "Check arithmetic", "calc probe", "answer.txt == 42"),
        }],
        "Return exact 42".into(),
    );
    let ready = hub.wait_initial_probes().await?;
    assert_eq!(ready.len(), 1);
    let spec_log = fs::read_to_string(cfg.conversation_dir.join("subconversations/specifier_calc.jsonl"))?;
    assert!(spec_log.contains("POSITIVE SMOKE CHECK FAILED") && spec_log.contains("PANICKED"), "must block panicking probe at smoke gate: {spec_log}");
    // Verify Decider was only called ONCE for publish_probe (for pub2, NOT wasted on panicking pub1)!
    let pub_decider_calls = mock.recorded_decision_states().iter()
        .filter(|(_, st)| st.get("proposed_publish").is_some())
        .count();
    assert_eq!(pub_decider_calls, 1, "panicking publish_probe must fail fast before calling Decider");
    Ok(())
}
