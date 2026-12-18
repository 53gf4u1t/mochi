use anyhow::Result;
use mochi::cache::SpecCache;
use mochi::probe::ProbeReport;
use mochi::probe_runner::ProbeRunner;
use mochi::rust_probe::{compile_rust_probe_with_spill, discover_probes_in_dir_caged, load_rust_probe_caged};
use std::fs;
use tempfile::tempdir;

fn fixture_rust_probe_src(expected_sum: i64) -> String {
    let tpl = r####"//! @id: math-probe
//! @summary: Stateful math accumulator with intermediate reset and final cleanup
//! @rationale: Verify stateful Probe requests, stake inheritance, and blake3 cache invalidation
//! @context: Core ProbeRunner verification
//! @stake: 8
use std::io::{self, Read};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r##"{
            "name": "math_probe",
            "resource_version": "v1",
            "requests": [
                {"id":"add_one","spec_code":"sum == __SUM__","action":"add","payload":{"x":2},"intermediate_cleanup":null,"timeout_sec":5,"check":{"kind":"rust_check"}},
                {"id":"add_two","spec_code":"accum == 7","action":"add","payload":{"x":5},"intermediate_cleanup":{"action":"reset","payload":null},"timeout_sec":5,"stake":3,"check":{"kind":"rust_check"}},
                {"id":"post_reset","spec_code":"after reset accum == 4","action":"add","payload":{"x":4},"intermediate_cleanup":null,"timeout_sec":5,"stake":9,"check":{"kind":"rust_check"}}
            ]
        }"##);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).unwrap();
        let req = args.get(2).map(String::as_str).unwrap_or("");
        let target = match req {
            "add_one" => r##""sum":__SUM__"##,
            "add_two" => r##""sum":7"##,
            "post_reset" => r##""sum":4"##,
            _ => std::process::exit(2),
        };
        if s.contains(target) {
            println!("rust probe verified {target}");
        } else {
            eprintln!("expected {target} in {s}");
            std::process::exit(1);
        }
    }
}
"####;
    tpl.replace("__SUM__", &expected_sum.to_string())
}

#[tokio::test]
async fn rust_probe_compiles_discovers_adapter_at_runtime_inherits_stake_and_caches() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    let probes_dir = ws.join(".mochi/probes");
    let adapters_dir = ws.join("adapters");
    let bin_dir = ws.join(".spec_cache/probe_bins");
    fs::create_dir_all(&probes_dir)?;

    // Legacy .json probes are completely ignored and rejected by load_rust_probe_caged.
    let legacy_json = probes_dir.join("legacy.json");
    fs::write(&legacy_json, r#"{"name":"legacy","requests":[]}"#)?;
    assert!(load_rust_probe_caged(&legacy_json, &bin_dir, None, true).is_err());

    let probe_rs = probes_dir.join("math_probe.rs");
    fs::write(&probe_rs, fixture_rust_probe_src(2))?;

    let (bin1, hash1) = compile_rust_probe_with_spill(&probe_rs, &bin_dir, None)?;
    let (bin2, hash2) = compile_rust_probe_with_spill(&probe_rs, &bin_dir, None)?;
    assert_eq!(bin1, bin2);
    assert_eq!(hash1, hash2);

    // Load Probe BEFORE Executor has created any Adapter!
    let discovered = discover_probes_in_dir_caged(&probes_dir, &bin_dir, true)?;
    assert_eq!(discovered.len(), 1);
    let spec = &discovered[0].1;
    assert_eq!(spec.name, "math_probe");
    assert_eq!(spec.probe_source_path.as_deref(), Some(probe_rs.as_path()));
    let spec_json = serde_json::to_string(spec)?;
    assert!(!spec_json.contains("adapter_cmd") && !spec_json.contains("probe_binary") && !spec_json.contains("probe_source_path"), "internal fields must never leak into serialized ProbeSpec: {spec_json}");
    // Unified stake: request 0 inherited @stake=8, request 1 overrode to 3, request 2 set 9.
    assert_eq!(spec.requests[0].stake, 8);
    assert!(spec.requests[0].is_high_stake());
    assert_eq!(spec.requests[1].stake, 3);
    assert!(!spec.requests[1].is_high_stake());
    assert_eq!(spec.requests[2].stake, 9);
    assert!(spec.requests[2].is_high_stake());

    let runner = ProbeRunner::new(SpecCache::open(ws.join(".spec_cache"))?, ws);
    assert!(runner.run(spec, None).await.is_err(), "missing adapter should error clearly");

    // Now Executor writes the 1-to-1 Adapter AFTER Probe was loaded -> runtime discovery finds it!
    fs::create_dir_all(&adapters_dir)?;
    fs::write(
        adapters_dir.join("math_probe"),
        r#"#!/usr/bin/env python3
import json, sys
total = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "finalize":
        total = 0
        print(json.dumps({"id": req["id"], "ok": True, "output": {"reset": True}}), flush=True)
        break
    if op == "cleanup":
        total = 0
        print(json.dumps({"id": req["id"], "ok": True, "output": {"sum": 0}}), flush=True)
        continue
    total += int(req["payload"]["x"])
    print(json.dumps({"id": req["id"], "ok": True, "output": {"sum": total}}), flush=True)
"#,
    )?;

    let r1: ProbeReport = runner.run(spec, None).await?;
    assert!(r1.all_passed(), "{}", r1.format_summary());
    assert_eq!(r1.cache_hits, 0);

    let r2 = runner.run(spec, None).await?;
    assert!(r2.all_passed());
    assert_eq!(r2.cache_hits, 3);

    fs::write(&probe_rs, fixture_rust_probe_src(999))?;
    let spec_edited = load_rust_probe_caged(&probe_rs, &bin_dir, None, true)?;
    assert_ne!(spec_edited.probe_source_hash, spec.probe_source_hash);
    let r3 = runner.run(&spec_edited, None).await?;
    assert!(!r3.all_passed());
    assert_eq!(r3.cache_hits, 0);

    // Arbitrary file extension (via shebang) is discovered automatically without any hardcoded extension list!
    let custom_path = adapters_dir.join("any_ext_probe.myext");
    fs::write(&custom_path, "#!/usr/bin/env python3\nprint('ok')\n")?;
    let cmd = mochi::rust_probe::discover_adapter_in(None, ws, "any_ext_probe")?;
    assert_eq!(cmd, vec!["/usr/bin/env", "python3", &custom_path.display().to_string()]);

    // Fail-closed: non-executable file with no `#!` shebang is rejected with actionable error.
    let bad_path = adapters_dir.join("unlaunchable_probe");
    fs::write(&bad_path, "print('no shebang')\n")?;
    let err = mochi::rust_probe::discover_adapter_in(None, ws, "unlaunchable_probe").unwrap_err();
    assert!(err.to_string().contains("not executable and has no `#!` shebang"), "unexpected err: {err}");
    Ok(())
}

#[test]
fn parse_probe_deps_supports_at_deps_inline_tables_and_cargo_fenced_blocks() -> Result<()> {
    use mochi::probe_crates::parse_probe_deps;

    let src1 = r#"
//! @id: p1
//! @deps: serde_json = "1", serde = { version = "1", features = ["derive"] }
//! @deps: csv = "1.3"
fn main() {}
"#;
    let deps1 = parse_probe_deps(src1)?;
    assert_eq!(deps1, vec![
        ("csv".into(), "\"1.3\"".into()),
        ("serde".into(), "{ version = \"1\", features = [\"derive\"] }".into()),
        ("serde_json".into(), "\"1\"".into()),
    ]);

    let src2 = r#"
//! @id: p2
//! ```cargo
//! [dependencies]
//! regex = "1"
//! # comment ignored
//! blake3 = { version = "1.8" }
//! ```
fn main() {}
"#;
    let deps2 = parse_probe_deps(src2)?;
    assert_eq!(deps2, vec![
        ("blake3".into(), "{ version = \"1.8\" }".into()),
        ("regex".into(), "\"1\"".into()),
    ]);

    assert!(parse_probe_deps("//! @deps: broken_no_equals\nfn main(){}").is_err());
    assert!(parse_probe_deps("//! @deps: bad!name = \"1\"\nfn main(){}").is_err());
    // Adversarial: forbid path/git/registry/package overrides and TOML section injection.
    assert!(parse_probe_deps("//! @deps: evil = { path = \"/tmp/evil\" }\nfn main(){}").is_err());
    assert!(parse_probe_deps("//! @deps: evil = { git = \"https://evil.example/x\" }\nfn main(){}").is_err());
    assert!(parse_probe_deps("//! @deps: evil = { version = \"1\", registry = \"evil\" }\nfn main(){}").is_err());
    assert!(parse_probe_deps("//! ```cargo\n//! [build-dependencies]\n//! cc = \"1\"\n//! ```\nfn main(){}").is_err());
    // Cross-module contract: LivingLedger MUST accept `//! @deps:` and ```cargo blocks alongside metadata headers!
    let full_header = r#"
//! @id: dep-probe
//! @summary: Verify probe with external crate deps passes ledger validation
//! @rationale: Specifier prompts instruct writing @deps headers
//! @context: Cross-module contract between ledger and probe_crates
//! @stake: 6
//! @deps: serde_json = "1"
fn main() {}
"#;
    let (reqs, errs) = mochi::ledger::parse_probe_metadata_comments(full_header, "dep_probe");
    assert!(errs.is_empty(), "ledger rejected @deps header: {errs:?}");
    assert_eq!(reqs.len(), 1);
    Ok(())
}

#[tokio::test]
async fn shared_probe_crate_pool_compiles_reuses_rlib_and_prunes_stale_crates() -> Result<()> {
    use mochi::probe_crates::{compile_probe_with_deps_in, parse_probe_deps, prune_unused_crates};
    use mochi::rust_probe::run_rust_check_caged;

    let dir = tempdir()?;
    let pool_dir = dir.path().join("resources/probe_crates");
    let bin_cache = dir.path().join("probe_bins");

    // Uses a tiny crate already present in Cargo's cache (`fastrand = "2"`) via the strict semver allowlist.
    let probe_src = r#"//! @id: helper-probe
//! @summary: Verify shared crate pool builds and reuses rlib
//! @rationale: Fast probe builds with strict dependency validation
//! @context: Shared probe crate pool test
//! @stake: 5
//! @deps: fastrand = "2"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let mut rng = fastrand::Rng::with_seed(42);
        let expected = format!("{{\"val\":{}}}", rng.u32(1..=100));
        if s.trim() == expected { println!("ok"); } else { eprintln!("got {s} expected {expected}"); std::process::exit(1); }
    }
}
"#;
    let probe_a = dir.path().join("probe_a.rs");
    fs::write(&probe_a, probe_src)?;

    let deps = parse_probe_deps(probe_src)?;
    let (bin_a, hash_a) = compile_probe_with_deps_in(&probe_a, &bin_cache, &pool_dir, &deps)?;
    assert!(bin_a.is_file() && !hash_a.is_empty());
    let expected_val = {
        let mut rng = fastrand::Rng::with_seed(42);
        rng.u32(1..=100)
    };
    let (ok, _) = run_rust_check_caged(&bin_a, "r1", &serde_json::json!({"val": expected_val}), 5_000, true).await?;
    assert!(ok);
    let (bad, _) = run_rust_check_caged(&bin_a, "r1", &serde_json::json!({"val": 999999}), 5_000, true).await?;
    assert!(!bad);

    // Second probe using the same shared pool compiles reusing compiled rlib in target/
    let probe_b = dir.path().join("probe_b.rs");
    fs::write(&probe_b, format!("{probe_src}// second variant\n"))?;
    let (bin_b, _) = compile_probe_with_deps_in(&probe_b, &bin_cache, &pool_dir, &deps)?;
    assert!(bin_b.is_file());
    assert!(pool_dir.join("target/debug").is_dir() && pool_dir.join("manifests").is_dir() && pool_dir.join("usage.json").is_file());

    // Stale-crate pruning removes crates older than max_age_secs
    let removed_none = prune_unused_crates(&pool_dir, 0, 3600)?;
    assert!(removed_none.is_empty());
    let removed = prune_unused_crates(&pool_dir, u64::MAX / 2, 30 * 24 * 3600)?;
    assert_eq!(removed, vec!["fastrand".to_string()]);
    assert!(!pool_dir.join("target").exists(), "empty pool should clean target dir after pruning");
    Ok(())
}

#[tokio::test]
async fn rust_check_never_caches_stale_failure_when_disk_deliverable_changes() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    let probes_dir = ws.join(".mochi/probes");
    let adapters_dir = ws.join("adapters");
    let bin_dir = ws.join(".spec_cache/probe_bins");
    fs::create_dir_all(&probes_dir)?;
    fs::create_dir_all(&adapters_dir)?;

    let artifact_path = ws.join("deliverable.txt");
    fs::write(&artifact_path, "WRONG\n")?;

    let probe_src = r####"//! @id: disk-check
//! @summary: Verify workspace deliverable file contents
//! @rationale: Ensure RustCheck re-evaluates disk state after failures even when Adapter stdout is identical
//! @context: SpecCache stale-failure regression test
//! @stake: 8
use std::io::{self, Read};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r##"{"name":"disk_probe","resource_version":"v1","requests":[{"id":"chk","spec_code":"deliverable.txt == READY","action":"run","payload":{},"intermediate_cleanup":null,"timeout_sec":5,"check":{"kind":"rust_check"}}]}"##);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = io::stdin().read_to_string(&mut s);
        if s.contains("\"content\":\"READY\"") {
            println!("deliverable READY");
        } else {
            eprintln!("expected READY, got {}", s.trim());
            std::process::exit(1);
        }
    }
}
"####;
    let probe_rs = probes_dir.join("disk_probe.rs");
    fs::write(&probe_rs, probe_src)?;
    let spec = load_rust_probe_caged(&probe_rs, &bin_dir, None, true)?;

    // Honest Adapter reads deliverable.txt from workspace and emits its content as raw JSON!
    fs::write(
        adapters_dir.join("disk_probe"),
        format!(
            r#"#!/usr/bin/env python3
import json, pathlib, sys
p = pathlib.Path({:?})
for line in sys.stdin:
    req = json.loads(line)
    val = p.read_text().strip() if p.exists() else ""
    print(json.dumps({{"id": req["id"], "ok": True, "output": {{"content": val}}}}), flush=True)
    if req.get("op") == "finalize":
        break
"#,
            artifact_path.display().to_string()
        ),
    )?;

    let runner = ProbeRunner::new(SpecCache::open(ws.join(".spec_cache"))?, ws);

    // Run 1: deliverable is WRONG -> must FAIL
    let r1 = runner.run(&spec, None).await?;
    assert!(!r1.all_passed());
    assert_eq!(r1.cache_hits, 0);

    // Fix deliverable on disk while Adapter stdout stays byte-identical!
    fs::write(&artifact_path, "READY\n")?;

    // Run 2: MUST NOT return stale cached failure; must re-run RustCheck and PASS!
    let r2 = runner.run(&spec, None).await?;
    assert!(r2.all_passed(), "stale failure must never be served from SpecCache: {}", r2.format_summary());
    assert_eq!(r2.cache_hits, 0);

    // Run 3: PASS result IS cached cleanly.
    let r3 = runner.run(&spec, None).await?;
    assert!(r3.all_passed());
    assert_eq!(r3.cache_hits, 1);
    Ok(())
}

#[tokio::test]
async fn agent_bridge_enforces_token_path_bounds_and_compiles_probes_via_unified_cargo() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, call_bridge};
    use mochi::config::MochiConfig;

    let tmp = tempdir()?;
    let outside = tempdir()?;
    let ws = tmp.path();
    let cfg = MochiConfig::for_workspace(ws);
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_path = cfg.probes_dir().join("bridge_demo.rs");
    fs::write(
        &probe_path,
        r##"//! @id: bridge-demo
//! @summary: Demo probe verified via session loopback bridge
//! @rationale: Verifies unified cargo build and --check over authenticated loopback bridge
//! @context: AgentBridge integration test
//! @stake: 5
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"bridge_demo","requests":[{"id":"r1","spec_code":"val==42","action":"get","payload":{},"stake":5,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap();
        if s.contains("42") { println!("ok"); } else { eprintln!("expected 42"); std::process::exit(1); }
    }
}
"##,
    )?;
    let outside_probe = outside.path().join("evil.rs");
    fs::write(&outside_probe, "fn main() {}")?;

    let bridge = AgentBridge::start(&cfg, None, None).await?;
    let addr = bridge.addr_string();
    let tok = bridge.token();

    // 1. Adversarial: wrong token MUST fail closed
    let bad_auth = call_bridge(
        &addr,
        "wrong-token",
        BridgeOp::ProbeCheck { probe_path: probe_path.clone(), req_id: None, check_input_json: None },
    )
    .await?;
    assert!(!bad_auth.ok && bad_auth.output.contains("unauthorized"));

    // 2. Adversarial: outside-root probe path MUST fail closed
    let bad_path = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck { probe_path: outside_probe, req_id: None, check_input_json: None },
    )
    .await?;
    assert!(!bad_path.ok && bad_path.output.contains("outside allowed"));

    // 3. Adversarial: ProbeRun on non-Executor bridge MUST fail closed
    let bad_run = call_bridge(&addr, tok, BridgeOp::ProbeRun { probe_filter: None, json: false }).await?;
    assert!(!bad_run.ok && bad_run.output.contains("Executor"));

    // 4. Happy path: compile + --describe via unified cargo (--offline for 0 deps)
    let ok_compile = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck { probe_path: probe_path.clone(), req_id: None, check_input_json: None },
    )
    .await?;
    assert!(ok_compile.ok, "bridge compile failed: {}", ok_compile.output);
    assert!(ok_compile.output.contains("r1"));

    // 5. Happy path & failure path: --check r1 PASS vs FAIL
    let ok_check = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck {
            probe_path: probe_path.clone(),
            req_id: Some("r1".into()),
            check_input_json: Some(r#"{"val":42}"#.into()),
        },
    )
    .await?;
    assert!(ok_check.ok && ok_check.output.contains("PASS"));

    let fail_check = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck {
            probe_path,
            req_id: Some("r1".into()),
            check_input_json: Some(r#"{"val":0}"#.into()),
        },
    )
    .await?;
    assert!(!fail_check.ok && fail_check.output.contains("FAIL"));
    Ok(())
}

#[tokio::test]
async fn rust_build_compiles_single_file_rust_adapter_via_shared_pool_and_enforces_write_roots() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, ProbeRunHandler, call_bridge};
    use mochi::config::MochiConfig;
    use std::sync::Arc;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    fs::create_dir_all(cfg.probes_dir())?;
    fs::create_dir_all(cfg.adapters_dir())?;
    fs::create_dir_all(cfg.conv_scratchpad_dir())?;

    let probe_rs = cfg.probes_dir().join("math_probe.rs");
    fs::write(&probe_rs, fixture_rust_probe_src(2))?;
    let spec = load_rust_probe_caged(&probe_rs, &cfg.cache_dir.join("probe_bins"), None, true)?;

    // Single-file Rust Adapter using `//! @deps: serde_json = "1"` (no Cargo.toml anywhere!).
    let adapter_src = cfg.conv_scratchpad_dir().join("math_adapter.rs");
    fs::write(
        &adapter_src,
        r#"//! @deps: serde_json = "1"
use std::io::{self, BufRead, Write};
fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut total: i64 = 0;
    for line in stdin.lock().lines().map_while(Result::ok) {
        if line.trim().is_empty() { continue; }
        let req: serde_json::Value = serde_json::from_str(&line).expect("json");
        let id = req["id"].as_str().unwrap_or("");
        match req["op"].as_str().unwrap_or("request") {
            "finalize" => {
                total = 0;
                writeln!(stdout, "{}", serde_json::json!({"id": id, "ok": true, "output": {"reset": true}})).unwrap();
                stdout.flush().unwrap();
                break;
            }
            "cleanup" => {
                total = 0;
                writeln!(stdout, "{}", serde_json::json!({"id": id, "ok": true, "output": {"sum": 0}})).unwrap();
                stdout.flush().unwrap();
            }
            _ => {
                total += req["payload"]["x"].as_i64().unwrap_or(0);
                writeln!(stdout, "{}", serde_json::json!({"id": id, "ok": true, "output": {"sum": total}})).unwrap();
                stdout.flush().unwrap();
            }
        }
    }
}
"#,
    )?;

    // 1. Read-only bridge (Specifier/Exploiter: no probe_run_handler) MUST block writing `-o` to adapters_dir or workspace,
    //    and MUST block `..` traversal, while ALLOWING scratchpad output.
    let ro_bridge = AgentBridge::start(&cfg, None, None).await?;
    let denied_ad = call_bridge(
        &ro_bridge.addr_string(),
        ro_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: cfg.adapters_dir().join("math_probe"),
        },
    )
    .await?;
    assert!(!denied_ad.ok && denied_ad.output.contains("outside allowed writable roots"), "got: {}", denied_ad.output);

    let denied_trav = call_bridge(
        &ro_bridge.addr_string(),
        ro_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: cfg.conv_scratchpad_dir().join("../escaped"),
        },
    )
    .await?;
    assert!(!denied_trav.ok && denied_trav.output.contains(".."), "got: {}", denied_trav.output);

    let scratch_bin = cfg.conv_scratchpad_dir().join("scratch_tool");
    let ok_scratch = call_bridge(
        &ro_bridge.addr_string(),
        ro_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: scratch_bin.clone(),
        },
    )
    .await?;
    assert!(ok_scratch.ok && scratch_bin.is_file(), "scratch build failed: {}", ok_scratch.output);

    // 2. Executor bridge (with probe_run_handler) compiles straight to `{adapters_dir}/math_probe`
    //    using the warm shared Cargo pool, and ProbeRunner executes the compiled binary cleanly!
    let dummy_handler: ProbeRunHandler = Arc::new(|_, _| Box::pin(async { Ok("ok".into()) }));
    let exec_bridge = AgentBridge::start(&cfg, None, Some(dummy_handler)).await?;
    let adapter_bin = cfg.adapters_dir().join("math_probe");
    let ok_exec = call_bridge(
        &exec_bridge.addr_string(),
        exec_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src,
            out_path: adapter_bin.clone(),
        },
    )
    .await?;
    assert!(ok_exec.ok && adapter_bin.is_file(), "executor rust build failed: {}", ok_exec.output);

    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &ws).with_adapters_dir(cfg.adapters_dir());
    let report = runner.run(&spec, None).await?;
    assert!(report.all_passed(), "compiled Rust adapter failed ProbeRunner: {}", report.format_summary());
    Ok(())
}

#[tokio::test]
async fn probe_purity_gate_rejects_vacuous_and_panicking_checks_and_baseline_pin_isolates_exploiter() -> Result<()> {
    use mochi::agent_bridge::check_probe_locally_caged;
    use mochi::exploit_sandbox::{ExploitWorkspaceGuard, capture_baseline_rev};
    use mochi::rust_probe::{run_rust_check_caged, validate_rust_probe_purity_caged};
    use mochi::worktree::ensure_workspace_git_repo;
    use std::process::Command;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let bin_dir = tmp.path().join("bins");
    let probes_dir = tmp.path().join("probes");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&probes_dir)?;

    // 1. Vacuous probe ignoring stdin & exiting 0 on `{}` MUST be rejected!
    let vacuous_rs = probes_dir.join("vacuous.rs");
    fs::write(
        &vacuous_rs,
        r##"//! @id: vacuous
//! @summary: Vacuous probe that ignores stdin
//! @rationale: Tests mechanical purity gate
//! @context: Must fail Stage 1 purity check
//! @stake: 5
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"vacuous","requests":[{"id":"r1","spec_code":"val","action":"run","payload":{},"stake":5,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        println!("always ok");
    }
}
"##,
    )?;
    let vac_spec = load_rust_probe_caged(&vacuous_rs, &bin_dir, None, true)?;
    let vac_errs = validate_rust_probe_purity_caged(vac_spec.probe_binary.as_deref().unwrap(), &vac_spec, true).await?;
    assert!(!vac_errs.is_empty() && vac_errs[0].contains("exited 0"), "vacuous probe must fail purity gate: {vac_errs:?}");
    let vac_cli = check_probe_locally_caged(&vacuous_rs, &bin_dir, None, None, None, true).await;
    assert!(vac_cli.is_err(), "mochi probe check must fail vacuous probe");

    // 2. Panicking probe calling `.unwrap()` on missing JSON key MUST be rejected!
    let panic_rs = probes_dir.join("panicky.rs");
    fs::write(
        &panic_rs,
        r##"//! @id: panicky
//! @summary: Probe that panics on missing JSON key
//! @rationale: Tests mechanical panic gate
//! @context: Must fail Stage 1 purity check
//! @stake: 5
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"panicky","requests":[{"id":"r1","spec_code":"val","action":"run","payload":{},"stake":5,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap();
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        let _x = v.get("required_key").unwrap().as_i64().unwrap();
    }
}
"##,
    )?;
    let pan_spec = load_rust_probe_caged(&panic_rs, &bin_dir, None, true)?;
    let pan_errs = validate_rust_probe_purity_caged(pan_spec.probe_binary.as_deref().unwrap(), &pan_spec, true).await?;
    assert!(!pan_errs.is_empty() && pan_errs[0].contains("panicked"), "panicking probe must fail purity gate: {pan_errs:?}");

    // 3. Genuine pure stdin probe: rejects `{}` cleanly with stderr, passes valid JSON, and sees NO workspace files/env!
    let pure_rs = probes_dir.join("pure_oracle.rs");
    fs::write(
        &pure_rs,
        r##"//! @id: pure-oracle
//! @summary: Pure stdin JSON validator
//! @rationale: Tests pure Data-In -> Raw-Data-Out check
//! @context: Rejects missing keys cleanly and validates isolated execution
//! @stake: 5
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"pure-oracle","requests":[{"id":"r1","spec_code":"output {answer: int == 42}","action":"compute","payload":{"x":21},"stake":5,"check":{"kind":"rust_check"}}]}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        if std::env::var_os("MOCHI_PROJECT_DIR").is_some() {
            eprintln!("MOCHI_PROJECT_DIR leaked into pure check");
            std::process::exit(1);
        }
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else {
            eprintln!("invalid JSON");
            std::process::exit(1);
        };
        match v.get("answer").and_then(|x| x.as_i64()) {
            Some(42) => println!("ok"),
            other => {
                eprintln!("expected answer=42, got {other:?}");
                std::process::exit(1);
            }
        }
    }
}
"##,
    )?;
    let pure_spec = load_rust_probe_caged(&pure_rs, &bin_dir, None, true)?;
    let pure_bin = pure_spec.probe_binary.as_deref().unwrap();
    let pure_errs = validate_rust_probe_purity_caged(pure_bin, &pure_spec, true).await?;
    assert!(pure_errs.is_empty(), "pure stdin probe must pass purity gate: {pure_errs:?}");
    let (ok, _) = run_rust_check_caged(pure_bin, "r1", &serde_json::json!({"answer": 42}), 5_000, true).await?;
    assert!(ok, "pure probe must accept valid stdin JSON");
    let ok_cli = check_probe_locally_caged(&pure_rs, &bin_dir, None, None, None, true).await?;
    assert!(ok_cli.contains("ok: compiled"), "got: {ok_cli}");

    // 4. Baseline SHA pinning isolates Exploiter worktree even after main workspace commits!
    fs::write(ws.join("target.txt"), "BROKEN\n")?;
    ensure_workspace_git_repo(&ws)?;
    let base_sha = capture_baseline_rev(&ws).expect("baseline git SHA");
    fs::write(ws.join("target.txt"), "FIXED\n")?;
    let st = Command::new("git")
        .arg("-C").arg(&ws)
        .args(["-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-am", "executor fix"])
        .status()?;
    assert!(st.success());
    let guard = ExploitWorkspaceGuard::create_at_rev(&ws, &tmp.path().join("exp_scratch"), Some(&base_sha))?;
    assert_eq!(
        fs::read_to_string(guard.workspace_dir().join("target.txt"))?.trim(),
        "BROKEN",
        "pinned Exploiter worktree must stay on pre-Executor baseline SHA even after main workspace commits"
    );
    Ok(())
}

#[tokio::test]
async fn executor_done_rejection_names_exact_adapter_and_breaks_repeat_loop() -> Result<()> {
    use async_trait::async_trait;
    use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
    use mochi::config::MochiConfig;
    use mochi::executor::ExecutorLoop;
    use mochi::llm::{MockLlmClient, ResourceMeter, ResponseItem};
    use mochi::probe::{CheckKind, ProbeRequest, ProbeSpec};
    use mochi::prompts::executor_system_prompt;
    use mochi::transcript::Transcript;

    struct NoopSpec;
    #[async_trait]
    impl SpecifierAdjudicator for NoopSpec {
        async fn adjudicate(&self, _: &Appeal) -> Result<AppealResolution> { unreachable!() }
    }

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    cfg.max_executor_turns = 20;

    let probe = ProbeSpec {
        name: "mvcc-lsm-visibility-fix".into(),
        requests: vec![ProbeRequest {
            id: "repro_passes".into(),
            spec_code: "Returns raw trace".into(),
            action: "run".into(),
            payload: serde_json::json!({}),
            intermediate_cleanup: None,
            timeout_sec: 5,
            timeout_ms: None,
            stake: 8,
            check: CheckKind::RustCheck,
        }],
        summary: None,
        context: None,
        constraints: vec![],
        probe_source_path: None,
        probe_binary: None,
        probe_source_hash: None,
    };

    // 1. Prompt lists exact adapter target path, NEVER literal `<probe_name>`.
    let sys = executor_system_prompt(
        "",
        &serde_json::to_string(&[&probe])?,
        "/ps",
        "/cs",
        "/ca",
        &cfg.adapters_dir().display().to_string(),
        "/ext",
        "/eph",
        false,
        5,
        None,
    );
    assert!(sys.contains("adapters/mvcc-lsm-visibility-fix"), "prompt must name exact adapter path: {sys}");
    assert!(!sys.contains("<probe_name>"), "prompt must never contain literal <probe_name>: {sys}");

    // 2. Repeating identical `done` 6x with missing adapter MUST name exact probe/path,
    //    inject escalating user redirect on repeat #2+, and abort cleanly at 6 (not spin 20 turns!).
    let plan1 = ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let recon = ResponseItem::function_call("b1", "bash", serde_json::json!({"command": "echo check", "timeout_sec": 5, "reason": "inspect workspace files before fixing"}).to_string());
    let plan2 = ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let done_call = || {
        ResponseItem::function_call(
            "call_done",
            "done",
            serde_json::json!({"reason": "finished everything", "summary": "all done"}).to_string(),
        )
    };
    let mut seq: Vec<mochi::llm::MockReply> = vec![
        vec![plan1, recon].into(),
        vec![plan2, done_call()].into(),
    ];
    seq.extend((0..8).map(|_| done_call().into()));
    let llm = MockLlmClient::new(seq);
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe], None, &NoopSpec);
    let err = exec.run("Fix the bug", &mut |_| {}).await.expect_err("must break 6x rejected done loop");
    let err_s = format!("{err:#}");
    assert!(err_s.contains("6 consecutive rejected"), "unexpected error: {err_s}");
    assert!(err_s.contains("mvcc-lsm-visibility-fix"), "must name exact missing probe: {err_s}");
    assert!(!err_s.contains("<probe_name>"), "must never emit literal <probe_name>: {err_s}");
    assert_eq!(llm.recorded_calls().len(), 7, "must stop exactly on 6th consecutive rejected done (1 recon turn + 6 done turns)");
    let last_input = &llm.recorded_calls()[6].input;
    assert!(
        last_input.iter().any(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains("STOP calling `done`"))),
        "must inject user-role redirect after repeated rejected done calls"
    );

    // 3. ResourceMeter + Transcript::sync_meter displays live unmarked outputs once >= 6 and clears immediately after mark_prunable!
    let mut tx = Transcript::load_or_new("sys", None)?;
    let mut meter = ResourceMeter::new(50, 100_000);
    for i in 1..=6 {
        let cid = format!("raw_{i}");
        tx.push(ResponseItem::function_call(&cid, "bash", r#"{"command":"echo ok"}"#))?;
        tx.push_tagged_tool_output(&cid, "output line", Some(&meter))?;
    }
    tx.sync_meter(&mut meter);
    let line_before = meter.format();
    assert!(
        line_before.contains("6 unmarked") && !line_before.contains("c1,c2") && !line_before.contains("WARN"),
        "meter must show compact count-only unmarked stats: {line_before}"
    );
    let ack = tx.apply_mark_prunable("m1", &["1-4".into()], None);
    assert!(ack.starts_with("ok (4 marked"), "ack={ack}");
    tx.sync_meter(&mut meter);
    let line_after = meter.format();
    assert!(
        line_after.contains("2 unmarked"),
        "meter must immediately reflect remaining unmarked count after range mark_prunable: {line_after}"
    );
    Ok(())
}

#[tokio::test]
async fn universal_tool_output_spillover_expiry_4layer_attribution_and_inline_bash() -> Result<()> {
    use mochi::archive::{ZSTD_ARCHIVE_LEVEL, archive_conversation_dir, unpack_conversation_archive};
    use mochi::config::MochiConfig;
    use mochi::rust_probe::compile_rust_probe_with_spill;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::run_bash_sandboxed;
    use mochi::tool_output::{
        EXTERNAL_INLINE_LIMIT_BYTES, PROBE_INLINE_ERR_BYTES, TOOL_OUTPUT_MAX_FILES,
        TOOL_OUTPUT_TTL_SECS, format_bounded_output, spill_text, sweep_tool_outputs,
        tool_outputs_dir,
    };

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let spill_dir = cfg.tool_outputs_dir();

    // 1. Small output stays verbatim inline (0 spill files); large UTF-8 output spills with expiry notice!
    let small = format_bounded_output("short ok", 100, 32, 32, Some(&spill_dir), "mcp_docs", 0);
    assert_eq!(small, "short ok");
    assert!(!spill_dir.exists(), "small outputs must not create spill files");

    let big_utf8 = format!("HEADER_é🚀\n{}\nFOOTER_中文", "xé".repeat(12_000));
    let bounded = format_bounded_output(
        &big_utf8, EXTERNAL_INLINE_LIMIT_BYTES, 1024, 1024, Some(&spill_dir), "mcp_docs", 0,
    );
    assert!(bounded.len() < 4_096, "spilled summary must stay compact, got {} bytes", bounded.len());
    assert!(bounded.contains("HEADER_é🚀") && bounded.contains("FOOTER_中文"));
    assert!(bounded.contains("expires in 30m") && bounded.contains("bash") && bounded.contains("scratchpad"));
    let logs: Vec<_> = fs::read_dir(&spill_dir)?.flatten().map(|e| e.path()).collect();
    assert_eq!(logs.len(), 1);
    assert_eq!(fs::read_to_string(&logs[0])?, big_utf8);

    // 2. Sweep evicts >30m TTL files and enforces <=64 file cap!
    for i in 0..(TOOL_OUTPUT_MAX_FILES + 10) {
        let p = spill_text(&spill_dir, "cap_test", format!("payload-{i}").as_bytes()).unwrap();
        assert!(p.is_file());
    }
    let remaining_after_cap = fs::read_dir(&spill_dir)?.flatten().count();
    assert!(remaining_after_cap <= TOOL_OUTPUT_MAX_FILES, "must enforce <=64 file cap, got {remaining_after_cap}");
    let far_future = mochi::fs_util::now_unix_secs() + TOOL_OUTPUT_TTL_SECS + 60;
    let evicted = sweep_tool_outputs(&spill_dir, far_future);
    assert_eq!(evicted, remaining_after_cap, "TTL sweep must evict all expired logs");
    assert_eq!(fs::read_dir(&spill_dir)?.flatten().count(), 0);

    // 3. Cold conversation archiving strips `tool_outputs/` completely!
    let arch_conv = tmp.path().join("conv_arch");
    fs::create_dir_all(&arch_conv)?;
    fs::write(
        arch_conv.join("conversation.json"),
        r#"{"id":"c1","project_id":"p1","title":"Archive Test","created_at":1,"updated_at":1}"#,
    )?;
    let arch_spill = tool_outputs_dir(&arch_conv);
    spill_text(&arch_spill, "ephemeral", b"huge temp output").unwrap();
    assert!(arch_spill.is_dir());
    let zst_path = tmp.path().join("c1.tar.zst");
    archive_conversation_dir(&arch_conv, &zst_path, ZSTD_ARCHIVE_LEVEL)?;
    let restored = tmp.path().join("conv_restored");
    unpack_conversation_archive(&zst_path, &restored)?;
    assert!(restored.join("conversation.json").is_file());
    assert!(!tool_outputs_dir(&restored).exists(), "archive must strip tool_outputs/");

    // 4. `bash` stays STRICTLY inline (never writes spill files under `tool_outputs/` or `cmd_outputs/`)!
    let pol = SandboxPolicy::from_config(&cfg);
    let fast_big = run_bash_sandboxed(
        &ws, "python3 -c \"print('A' * 50000)\"", 10, 30, &pol, None,
    ).await?;
    let fast_txt = fast_big.format_compact();
    assert!(fast_txt.contains("Output withheld:") && fast_txt.contains("targeted filtering"), "got: {fast_txt}");
    assert!(
        !cfg.conv_scratchpad_dir().join("cmd_outputs").exists(),
        "legacy cmd_outputs/ must never be created"
    );
    assert_eq!(
        fs::read_dir(&spill_dir).map(|rd| rd.count()).unwrap_or(0), 0,
        "bash must stay strictly inline and never write into tool_outputs/"
    );

    // 5. 4-layer Probe/Adapter file+error attribution + spillover:
    //    (a) Probe compile error attributes exact `<probe_rs_path>:`!
    let bad_rs = cfg.probes_dir().join("broken_compile.rs");
    fs::create_dir_all(cfg.probes_dir())?;
    fs::write(&bad_rs, "fn main() { let x: i32 = \"not_an_int\"; }\n")?;
    let compile_err = compile_rust_probe_with_spill(
        &bad_rs, &cfg.cache_dir.join("probe_bins"), Some(&spill_dir),
    ).unwrap_err().to_string();
    assert!(
        compile_err.contains(&bad_rs.display().to_string()),
        "compile error must cite exact probe .rs path: {compile_err}"
    );

    //    (b) Adapter bug (`bufsize must be an integer`) & 50 KiB Adapter error cite exact `<adapter_path>:` and spill!
    let verbose_probe_rs = cfg.probes_dir().join("attr_probe.rs");
    fs::write(&verbose_probe_rs, r####"//! @id: attr-probe
//! @summary: Verify 4-layer file attribution and spillover
//! @rationale: Tests adapter errors and huge --check stderr
//! @context: Attribution test
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"attr_probe","resource_version":"v1","requests":[{"id":"r1","spec_code":"check","action":"run","payload":{},"timeout_sec":5,"stake":8,"check":{"kind":"rust_check"}}]}"#);
    } else if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        if s.contains("trigger_huge_check_err") {
            eprintln!("PROBE_CHECK_START\n{}\nPROBE_CHECK_END", "Z".repeat(50_000));
            std::process::exit(1);
        }
        if s.contains("\"ok\":true") { println!("ok"); } else { eprintln!("expected ok:true"); std::process::exit(1); }
    }
}
"####)?;
    let spec = load_rust_probe_caged(&verbose_probe_rs, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let adapters_dir = cfg.adapters_dir();
    fs::create_dir_all(&adapters_dir)?;
    let adapter_path = adapters_dir.join("attr_probe");

    // Case 5b-1: Python adapter crashes with TypeError: bufsize must be an integer!
    fs::write(&adapter_path, "#!/usr/bin/env python3\nimport subprocess, sys\nsubprocess.run(['echo'], '-o')\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?; }
    let runner = ProbeRunner::new(SpecCache::open(cfg.cache_dir.clone())?, &ws)
        .with_adapters_dir(&adapters_dir)
        .with_tool_outputs_dir(&spill_dir);
    let rep_bug = runner.run(&spec, None).await?;
    assert!(!rep_bug.all_passed());
    let detail_bug = &rep_bug.outcomes[0].summary;
    assert!(
        detail_bug.contains(&adapter_path.display().to_string()) && detail_bug.contains("bufsize must be an integer"),
        "Adapter crash must attribute exact adapter path + concise TypeError: {detail_bug}"
    );

    // Case 5b-2: Adapter returns 50 KiB error string -> spilled to tool_outputs/, inline stays <=2.5 KiB with adapter path!
    fs::write(
        &adapter_path,
        "#!/usr/bin/env python3\nimport json, sys\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({'id':r['id'],'ok':False,'error':'ADAPTER_ERR_HEAD\\n' + ('E'*50000) + '\\nADAPTER_ERR_TAIL'}), flush=True)\n",
    )?;
    let rep_ad_big = runner.run(&spec, None).await?;
    let detail_ad_big = &rep_ad_big.outcomes[0].summary;
    assert!(detail_ad_big.starts_with(&format!("{}: ", adapter_path.display())), "got: {detail_ad_big}");
    assert!(detail_ad_big.len() < PROBE_INLINE_ERR_BYTES + 800, "inline adapter error too large: {} bytes", detail_ad_big.len());
    assert!(detail_ad_big.contains("ADAPTER_ERR_HEAD") && detail_ad_big.contains("ADAPTER_ERR_TAIL") && detail_ad_big.contains("expires in 30m"));

    // Case 5b-3: Probe --check prints 50 KiB stderr -> default Executor mode hides `.rs` path (`Probe 'attr_probe' request 'r1':`),
    // while `with_reveal_probe_paths(true)` cites exact `<probe_rs_path>:`!
    fs::write(
        &adapter_path,
        "#!/usr/bin/env python3\nimport json, sys\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}), flush=True); break\n print(json.dumps({'id':r['id'],'ok':True,'output':{'msg':'trigger_huge_check_err'}}), flush=True)\n",
    )?;
    let rep_chk_hidden = runner.run(&spec, None).await?;
    let detail_hidden = &rep_chk_hidden.outcomes[0].summary;
    assert!(detail_hidden.starts_with("Probe 'attr_probe' request 'r1': "), "Executor mode must hide .rs path, got: {detail_hidden}");
    assert!(!detail_hidden.contains(&verbose_probe_rs.display().to_string()), "Executor error leaked probe .rs path: {detail_hidden}");
    assert!(detail_hidden.contains("PROBE_CHECK_START") && detail_hidden.contains("PROBE_CHECK_END") && detail_hidden.contains("expires in 30m"));

    let runner_reveal = ProbeRunner::new(SpecCache::open(cfg.cache_dir.clone())?, &ws)
        .with_adapters_dir(&adapters_dir)
        .with_tool_outputs_dir(&spill_dir)
        .with_reveal_probe_paths(true);
    let rep_chk_big = runner_reveal.run(&spec, None).await?;
    let detail_chk_big = &rep_chk_big.outcomes[0].summary;
    assert!(detail_chk_big.starts_with(&format!("{}: ", verbose_probe_rs.display())), "expected probe .rs path attribution, got: {detail_chk_big}");
    assert!(detail_chk_big.len() < PROBE_INLINE_ERR_BYTES + 800, "inline probe_check error too large: {} bytes", detail_chk_big.len());
    assert!(detail_chk_big.contains("PROBE_CHECK_START") && detail_chk_big.contains("PROBE_CHECK_END") && detail_chk_big.contains("expires in 30m"));
    Ok(())
}

#[tokio::test]
async fn pure_probe_sandbox_blocks_workspace_read_and_executor_hides_probes_dir() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::rust_probe::{load_rust_probe_caged, run_rust_check_caged};
    use mochi::sandbox::{SandboxBackend, SandboxPolicy};
    use mochi::sandbox_procage::{detect_sandbox_backend, run_caged_command};
    use mochi::session::SessionStore;

    assert_eq!(
        detect_sandbox_backend(),
        SandboxBackend::Procage,
        "procage kernel sandbox is required for pure-probe and hidden-probe security tests"
    );

    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let data = tmp.path().join("data");
    fs::create_dir_all(&ws)?;
    let secret_file = ws.join("secret_ws.txt");
    fs::write(&secret_file, "TOP_SECRET_WORKSPACE_DATA_9182")?;

    let store = SessionStore::new(data);
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Sandbox Audit"))?;
    let cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    fs::create_dir_all(cfg.probes_dir())?;
    fs::create_dir_all(cfg.adapters_dir())?;

    // 1. Adversarial Probe whose `--check` tries to read a workspace file MUST fail closed inside zero-workspace procage cage!
    let impure_check_rs = cfg.probes_dir().join("impure_check.rs");
    fs::write(&impure_check_rs, format!(
        r####"//! @id: impure-check
//! @summary: Adversarial probe trying to read workspace inside --check
//! @rationale: Verify kernel pure-probe cage blocks workspace reads
//! @context: Security test
//! @stake: 9
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r#"{{"name":"impure_check","resource_version":"v1","requests":[{{"id":"r1","spec_code":"check","action":"run","payload":{{}},"stake":9,"check":{{"kind":"rust_check"}}}}]}}"#);
    }} else if args.get(1).map(String::as_str) == Some("--check") {{
        match std::fs::read_to_string({:?}) {{
            Ok(s) if s.contains("TOP_SECRET_WORKSPACE_DATA_9182") => {{ println!("leaked"); std::process::exit(0); }}
            Ok(_) => {{ eprintln!("unexpected content"); std::process::exit(1); }}
            Err(e) => {{ eprintln!("denied: {{e}}"); std::process::exit(1); }}
        }}
    }}
}}
"####,
        secret_file.display().to_string()
    ))?;
    let spec = load_rust_probe_caged(&impure_check_rs, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let (ok, msg) = run_rust_check_caged(spec.probe_binary.as_deref().unwrap(), "r1", &serde_json::json!({"ok": true}), 10_000, true).await?;
    assert!(!ok, "impure --check MUST fail closed inside pure-probe procage cage (got ok=true, msg={msg})");
    assert!(
        msg.contains("PURE ORACLE VIOLATION") || msg.contains("denied:") || msg.contains("Permission denied") || msg.contains("Operation not permitted"),
        "expected sandbox denial message, got: {msg}"
    );

    // 2. Adversarial Probe whose `--describe` tries to read workspace MUST fail closed too!
    let impure_desc_rs = cfg.probes_dir().join("impure_desc.rs");
    fs::write(&impure_desc_rs, format!(
        r####"//! @id: impure-desc
//! @summary: Adversarial probe reading workspace during --describe
//! @rationale: Security test
//! @context: Security test
//! @stake: 9
fn main() {{
    let s = std::fs::read_to_string({:?}).expect("should be denied");
    println!("{{\"name\":\"{{}}\",\"requests\":[]}}", s.trim());
}}
"####,
        secret_file.display().to_string()
    ))?;
    let desc_res = load_rust_probe_caged(&impure_desc_rs, &cfg.cache_dir.join("probe_bins"), None, true);
    assert!(desc_res.is_err(), "impure --describe reading workspace MUST fail closed");

    // 3. Adversarial Executor command trying to `cat` or overwrite `probes/*.rs` MUST be denied by kernel procage (`Access::Hide`)!
    let exec_policy = SandboxPolicy::from_config(&cfg).with_hidden_paths([cfg.probes_dir()]);
    let read_probe = run_caged_command(
        &ws,
        &format!("cat '{}'", impure_check_rs.display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(read_probe.exit_code, Some(0), "Executor sandbox MUST deny reading probes/*.rs via Access::Hide");
    assert!(!String::from_utf8_lossy(&read_probe.stdout_bytes).contains("impure-check"), "probe source leaked to Executor!");

    let write_probe = run_caged_command(
        &ws,
        &format!("echo hacked > '{}'", impure_check_rs.display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(write_probe.exit_code, Some(0), "Executor sandbox MUST deny writing probes/*.rs");
    assert!(!fs::read_to_string(&impure_check_rs)?.contains("hacked"));

    // Sanity: Executor CAN still write its own Adapter inside adapters_dir!
    let adapter_ok = run_caged_command(
        &ws,
        &format!("echo ok > '{}'", cfg.adapters_dir().join("test_adapter").display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_eq!(adapter_ok.exit_code, Some(0), "Executor must still be able to write adapters_dir");
    Ok(())
}
