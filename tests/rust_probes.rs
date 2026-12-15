use anyhow::Result;
use mochi::cache::SpecCache;
use mochi::probe::ProbeReport;
use mochi::probe_runner::ProbeRunner;
use mochi::rust_probe::{compile_rust_probe, discover_probes_in_dir, load_rust_probe};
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
            "adapter_cmd": [],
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

    // Legacy .json probes are completely ignored and rejected by load_rust_probe.
    let legacy_json = probes_dir.join("legacy.json");
    fs::write(&legacy_json, r#"{"name":"legacy","requests":[]}"#)?;
    assert!(load_rust_probe(&legacy_json, ws, &bin_dir).is_err());

    let probe_rs = probes_dir.join("math_probe.rs");
    fs::write(&probe_rs, fixture_rust_probe_src(2))?;

    let (bin1, hash1) = compile_rust_probe(&probe_rs, &bin_dir)?;
    let (bin2, hash2) = compile_rust_probe(&probe_rs, &bin_dir)?;
    assert_eq!(bin1, bin2);
    assert_eq!(hash1, hash2);

    // Load Probe BEFORE Executor has created any Adapter!
    let discovered = discover_probes_in_dir(&probes_dir, ws, &bin_dir)?;
    assert_eq!(discovered.len(), 1);
    let spec = &discovered[0].1;
    assert_eq!(spec.name, "math_probe");
    assert!(spec.adapter_cmd.is_empty(), "adapter_cmd must stay dynamic until runtime");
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
    let spec_edited = load_rust_probe(&probe_rs, ws, &bin_dir)?;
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
    use mochi::rust_probe::run_rust_check;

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
    let (ok, _) = run_rust_check(&bin_a, "r1", &serde_json::json!({"val": expected_val}), 5_000).await?;
    assert!(ok);
    let (bad, _) = run_rust_check(&bin_a, "r1", &serde_json::json!({"val": 999999}), 5_000).await?;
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

    let probe_src = format!(
        r####"//! @id: disk-check
//! @summary: Verify workspace deliverable file contents
//! @rationale: Ensure RustCheck re-evaluates disk state after failures even when Adapter stdout is identical
//! @context: SpecCache stale-failure regression test
//! @stake: 8
use std::io::{{self, Read}};
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r##"{{"name":"disk_probe","adapter_cmd":[],"resource_version":"v1","requests":[{{"id":"chk","spec_code":"deliverable.txt == READY","action":"run","payload":{{}},"intermediate_cleanup":null,"timeout_sec":5,"check":{{"kind":"rust_check"}}}}]}}"##);
        return;
    }}
    if args.get(1).map(String::as_str) == Some("--check") {{
        let mut _s = String::new();
        let _ = io::stdin().read_to_string(&mut _s);
        let content = std::fs::read_to_string("{}").unwrap_or_default();
        if content.trim() == "READY" {{
            println!("deliverable READY");
        }} else {{
            eprintln!("expected READY, got {{}}", content.trim());
            std::process::exit(1);
        }}
    }}
}}
"####,
        artifact_path.display()
    );
    let probe_rs = probes_dir.join("disk_probe.rs");
    fs::write(&probe_rs, probe_src)?;
    let spec = load_rust_probe(&probe_rs, ws, &bin_dir)?;

    // Adapter always returns identical JSON stdout regardless of deliverable.txt on disk!
    fs::write(
        adapters_dir.join("disk_probe"),
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"id": req["id"], "ok": True, "output": {"status": "checked"}}), flush=True)
    if req.get("op") == "finalize":
        break
"#,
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
    let spec = load_rust_probe(&probe_rs, &ws, &cfg.cache_dir.join("probe_bins"))?;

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
