use anyhow::Result;
use mochi::cache::SpecCache;
use mochi::probe::ProbeReport;
use mochi::probe_runner::ProbeRunner;
use mochi::rust_probe::{compile_rust_probe_with_spill, discover_probes_in_dir_caged, load_rust_probe_caged};
use std::fs;
use tempfile::tempdir;

fn write_math_probe_folder(probes_dir: &std::path::Path, expected_sum: i64) -> Result<std::path::PathBuf> {
    let dir = probes_dir.join("math_probe");
    fs::create_dir_all(dir.join("public"))?;
    let rs = r####"//! @id: math-probe
//! @summary: Stateful math accumulator with intermediate reset and final cleanup
//! @rationale: Verify stateful Probe requests, stake inheritance, and blake3 cache invalidation
//! @context: Core ProbeRunner verification
//! @stake: 8
use std::io::{self, Read};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r##"{"name":"math_probe","spec_code":"observed.sum == expected.sum"}"##);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).unwrap();
        let exp = s.split("\"expected\":{\"sum\":").nth(1).and_then(|t| t.split('}').next()).unwrap_or("");
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !exp.is_empty() && obs.contains(&format!("\"sum\":{exp}")) {
            println!("rust probe verified sum={exp}");
        } else {
            eprintln!("expected sum={exp} in {s}");
            std::process::exit(1);
        }
    }
}
"####;
    fs::write(dir.join("probe.rs"), rs)?;
    fs::write(dir.join("public/01_add_one.json"), format!(r#"{{"action":"add","payload":{{"x":2}},"expected":{{"sum":{expected_sum}}},"timeout_sec":5}}"#))?;
    fs::write(dir.join("public/02_add_two.json"), r#"{"action":"add","payload":{"x":5},"expected":{"sum":7},"intermediate_cleanup":{"action":"reset","payload":null},"timeout_sec":5,"stake":3}"#)?;
    fs::write(dir.join("public/03_post_reset.json"), r#"{"action":"add","payload":{"x":4},"expected":{"sum":4},"timeout_sec":5,"stake":9}"#)?;
    Ok(dir)
}

#[tokio::test]
async fn rust_probe_compiles_discovers_adapter_at_runtime_inherits_stake_and_caches() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    let probes_dir = ws.join(".mochi/probes");
    let bin_dir = ws.join(".spec_cache/probe_bins");
    fs::create_dir_all(&probes_dir)?;

    // Legacy .json and flat .rs probes are completely ignored and rejected by load_rust_probe_caged.
    let legacy_json = probes_dir.join("legacy.json");
    fs::write(&legacy_json, r#"{"name":"legacy","requests":[]}"#)?;
    assert!(load_rust_probe_caged(&legacy_json, &bin_dir, None, true).is_err());

    let probe_dir = write_math_probe_folder(&probes_dir, 2)?;
    let probe_rs = probe_dir.join("probe.rs");

    let (bin1, hash1) = compile_rust_probe_with_spill(&probe_rs, &bin_dir, None)?;
    let (bin2, hash2) = compile_rust_probe_with_spill(&probe_rs, &bin_dir, None)?;
    assert_eq!(bin1, bin2);
    assert_eq!(hash1, hash2);

    // Load Probe BEFORE Adapter is created!
    let discovered = discover_probes_in_dir_caged(&probes_dir, &bin_dir, true)?;
    assert_eq!(discovered.len(), 1);
    let spec = &discovered[0].1;
    assert_eq!(spec.name, "math_probe");
    assert_eq!(spec.probe_dir.as_deref(), Some(probe_dir.as_path()));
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

    // Now Specifier writes the Adapter at `probes/math_probe/adapter` -> ProbeRunner resolves it directly!
    fs::write(
        probe_dir.join("adapter"),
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

    write_math_probe_folder(&probes_dir, 999)?;
    let spec_edited = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;
    assert_ne!(spec_edited.probe_source_hash, spec.probe_source_hash);
    let r3 = runner.run(&spec_edited, None).await?;
    assert!(!r3.all_passed());
    assert_eq!(r3.cache_hits, 0);

    // Fail-closed: non-executable `adapter` with no `#!` shebang is rejected with actionable error.
    let bad_dir = probes_dir.join("unlaunchable_probe");
    fs::create_dir_all(bad_dir.join("public"))?;
    fs::write(bad_dir.join("probe.rs"), fs::read_to_string(&probe_rs)?.replace("\"math_probe\"", "\"unlaunchable_probe\""))?;
    fs::write(bad_dir.join("public/r1.json"), r#"{"action":"add","payload":{"x":2},"expected":{"sum":2}}"#)?;
    fs::write(bad_dir.join("adapter"), "print('no shebang')\n")?;
    let bad_spec = load_rust_probe_caged(&bad_dir, &bin_dir, None, true)?;
    let err = mochi::rust_probe::resolve_probe_adapter_cmd(&bad_spec).unwrap_err();
    assert!(err.to_string().contains("not executable and has no `#!` shebang"), "unexpected err: {err}");

    // Fail-closed: symlink `adapter` is rejected by folder validation!
    let sym_dir = probes_dir.join("sym_probe");
    fs::create_dir_all(sym_dir.join("public"))?;
    fs::write(sym_dir.join("probe.rs"), fs::read_to_string(&probe_rs)?.replace("\"math_probe\"", "\"sym_probe\""))?;
    fs::write(sym_dir.join("public/r1.json"), r#"{"action":"add","payload":{"x":2},"expected":{"sum":2}}"#)?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(probe_dir.join("adapter"), sym_dir.join("adapter"))?;
        let sym_err = load_rust_probe_caged(&sym_dir, &bin_dir, None, true).unwrap_err();
        assert!(sym_err.to_string().contains("symlink"), "symlink adapter must fail closed: {sym_err}");
    }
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
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains(&expected) { println!("ok"); } else { eprintln!("got {s} expected {expected}"); std::process::exit(1); }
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
    let dummy_req = mochi::probe::ProbeRequest {
        id: "r1".into(), spec_code: String::new(), action: "run".into(),
        payload: serde_json::json!({}), expected: serde_json::json!({"val": expected_val}),
        visibility: mochi::probe::CaseVisibility::Public, intermediate_cleanup: None,
        timeout_sec: 5, timeout_ms: None, stake: 5, check: mochi::probe::CheckKind::RustCheck,
    };
    let (ok, _) = run_rust_check_caged(&bin_a, &dummy_req, &serde_json::json!({"val": expected_val}), 5_000, true).await?;
    assert!(ok);
    let (bad, _) = run_rust_check_caged(&bin_a, &dummy_req, &serde_json::json!({"val": 999999}), 5_000, true).await?;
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
    let bin_dir = ws.join(".spec_cache/probe_bins");
    fs::create_dir_all(&probes_dir)?;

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
        println!("{}", r##"{"name":"disk_probe","spec_code":"observed.content == expected.content"}"##);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"content\":\"READY\"") {
            println!("deliverable READY");
        } else {
            eprintln!("expected READY, got {}", s.trim());
            std::process::exit(1);
        }
    }
}
"####;
    let probe_dir = probes_dir.join("disk_probe");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::write(probe_dir.join("probe.rs"), probe_src)?;
    fs::write(probe_dir.join("public/chk.json"), r#"{"action":"run","payload":{},"expected":{"content":"READY"},"timeout_sec":5}"#)?;
    let spec = load_rust_probe_caged(&probe_dir, &bin_dir, None, true)?;

    // Honest Adapter reads deliverable.txt from workspace and emits its content as raw JSON!
    fs::write(
        probe_dir.join("adapter"),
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
    let probe_dir = cfg.probes_dir().join("bridge_demo");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::write(
        probe_dir.join("probe.rs"),
        r##"//! @id: bridge-demo
//! @summary: Demo probe verified via session loopback bridge
//! @rationale: Verifies unified cargo build and --check over authenticated loopback bridge
//! @context: AgentBridge integration test
//! @stake: 5
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"bridge_demo","spec_code":"observed.val == 42"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("42") { println!("ok"); } else { eprintln!("expected 42"); std::process::exit(1); }
    }
}
"##,
    )?;
    fs::write(probe_dir.join("public/r1.json"), r#"{"action":"get","payload":{},"expected":{"val":42},"stake":5}"#)?;
    let outside_probe = outside.path().join("evil");
    fs::create_dir_all(outside_probe.join("public"))?;
    fs::write(outside_probe.join("probe.rs"), "fn main() {}")?;

    let bridge = AgentBridge::start(&cfg, mochi::agent_bridge::BridgeRole::Specifier { probes_dir: cfg.probes_dir() }, None, None).await?;
    let addr = bridge.addr_string();
    let tok = bridge.token();

    // 1. Adversarial: wrong token MUST fail closed
    let bad_auth = call_bridge(
        &addr,
        "wrong-token",
        BridgeOp::ProbeCheck { probe_path: probe_dir.clone(), case_id: None, check_input_json: None, batch: false },
    )
    .await?;
    assert!(!bad_auth.ok && bad_auth.output.contains("unauthorized"));

    // 2. Adversarial: outside-root probe path MUST fail closed
    let bad_path = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck { probe_path: outside_probe, case_id: None, check_input_json: None, batch: false },
    )
    .await?;
    assert!(!bad_path.ok && bad_path.output.contains("outside allowed"));

    // 3. Adversarial: ProbeRun without handler MUST fail closed
    let bad_run = call_bridge(&addr, tok, BridgeOp::ProbeRun { probe_filter: None, json: false }).await?;
    assert!(!bad_run.ok && bad_run.output.contains("not configured"));

    // 4. Happy path: compile + --describe via unified cargo (--offline for 0 deps)
    let ok_compile = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck { probe_path: probe_dir.clone(), case_id: None, check_input_json: None, batch: false },
    )
    .await?;
    assert!(ok_compile.ok, "bridge compile failed: {}", ok_compile.output);
    assert!(ok_compile.output.contains("r1"));

    // 5. Happy path & failure path: --check r1 PASS vs FAIL
    let ok_check = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck {
            probe_path: probe_dir.clone(),
            case_id: Some("r1".into()),
            check_input_json: Some(r#"{"val":42}"#.into()),
            batch: false,
        },
    )
    .await?;
    assert!(ok_check.ok && ok_check.output.contains("PASS"));

    let fail_check = call_bridge(
        &addr,
        tok,
        BridgeOp::ProbeCheck {
            probe_path: probe_dir,
            case_id: Some("r1".into()),
            check_input_json: Some(r#"{"val":0}"#.into()),
            batch: false,
        },
    )
    .await?;
    assert!(!fail_check.ok && fail_check.output.contains("FAIL"));
    Ok(())
}

#[tokio::test]
async fn rust_build_compiles_single_file_rust_adapter_via_shared_pool_and_enforces_write_roots() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, BridgeRole, ProbeRunHandler, call_bridge};
    use mochi::config::MochiConfig;
    use std::sync::Arc;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    fs::create_dir_all(cfg.probes_dir())?;
    fs::create_dir_all(cfg.conv_scratchpad_dir())?;

    let probe_dir = write_math_probe_folder(&cfg.probes_dir(), 2)?;
    let sibling_probe_dir = cfg.probes_dir().join("sibling_probe");
    fs::create_dir_all(&sibling_probe_dir)?;

    // Single-file Rust Adapter saved as optional `probes/math_probe/adapter.rs` (readable RO to Executor/Hardener!).
    let adapter_src = probe_dir.join("adapter.rs");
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

    // 1. Hardener bridge MUST block writing `-o` to `probe_dir` or `workspace` and block `..` traversal, while ALLOWING scratchpad.
    let hard_bridge = AgentBridge::start(&cfg, BridgeRole::Hardener { probes_dir: cfg.probes_dir() }, None, None).await?;
    let denied_probe_write = call_bridge(
        &hard_bridge.addr_string(),
        hard_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: probe_dir.join("adapter"),
        },
    )
    .await?;
    assert!(!denied_probe_write.ok && denied_probe_write.output.contains("outside allowed writable roots"), "got: {}", denied_probe_write.output);

    let denied_trav = call_bridge(
        &hard_bridge.addr_string(),
        hard_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: cfg.conv_scratchpad_dir().join("../escaped"),
        },
    )
    .await?;
    assert!(!denied_trav.ok && denied_trav.output.contains(".."), "got: {}", denied_trav.output);

    let scratch_bin = cfg.conv_scratchpad_dir().join("scratch_tool");
    let ok_scratch = call_bridge(
        &hard_bridge.addr_string(),
        hard_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: scratch_bin.clone(),
        },
    )
    .await?;
    assert!(ok_scratch.ok && scratch_bin.is_file(), "scratch build failed: {}", ok_scratch.output);

    // 2. Specifier bridge compiles straight from `probes/math_probe/adapter.rs` -> `probes/math_probe/adapter`,
    //    MUST block writing non-`adapter` binaries into `probes/` or writing into workspace!
    let spec_bridge = AgentBridge::start(&cfg, BridgeRole::Specifier { probes_dir: cfg.probes_dir() }, None, None).await?;
    let denied_non_adapter = call_bridge(
        &spec_bridge.addr_string(),
        spec_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: sibling_probe_dir.join("not_adapter"),
        },
    )
    .await?;
    assert!(!denied_non_adapter.ok && denied_non_adapter.output.contains("Do not build into"), "non-adapter probe write must fail: {}", denied_non_adapter.output);

    let denied_ws = call_bridge(
        &spec_bridge.addr_string(),
        spec_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: ws.join("illegal_bin"),
        },
    )
    .await?;
    assert!(!denied_ws.ok && denied_ws.output.contains("outside allowed writable roots"), "workspace write must fail: {}", denied_ws.output);

    let adapter_bin = probe_dir.join("adapter");
    let ok_spec = call_bridge(
        &spec_bridge.addr_string(),
        spec_bridge.token(),
        BridgeOp::RustBuild {
            src_path: adapter_src.clone(),
            out_path: adapter_bin.clone(),
        },
    )
    .await?;
    assert!(ok_spec.ok && adapter_bin.is_file(), "specifier rust build failed: {}", ok_spec.output);

    // 3. Executor bridge MUST deny `mochi probe check` and deny writing into `probe_dir`!
    let dummy_handler: ProbeRunHandler = Arc::new(|_, _| Box::pin(async { Ok("ok".into()) }));
    let exec_bridge = AgentBridge::start(&cfg, BridgeRole::Executor, None, Some(dummy_handler)).await?;
    let denied_check = call_bridge(
        &exec_bridge.addr_string(),
        exec_bridge.token(),
        BridgeOp::ProbeCheck { probe_path: probe_dir.clone(), case_id: None, check_input_json: None, batch: false },
    )
    .await?;
    assert!(!denied_check.ok && denied_check.output.contains("Specifier/Hardener"), "executor probe check must fail: {}", denied_check.output);

    let spec = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let pub_json = mochi::probe::ProbeSpec::public_contracts_json(std::slice::from_ref(&spec))?;
    assert!(pub_json.contains("adapter.rs") && pub_json.contains("math_probe/adapter"), "public contract must expose RO adapter paths: {pub_json}");
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &ws).with_probes_dir(cfg.probes_dir());
    let report = runner.run(&spec, None).await?;
    assert!(report.all_passed(), "compiled Rust adapter failed ProbeRunner: {}", report.format_summary());
    Ok(())
}

#[tokio::test]
async fn probe_purity_gate_rejects_vacuous_and_panicking_checks_and_baseline_pin_isolates_runs() -> Result<()> {
    use mochi::agent_bridge::check_probe_locally_caged;
    use mochi::config::MochiConfig;
    use mochi::probe_runner::{capture_baseline_rev, verify_probe_baseline};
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
    let vacuous_dir = probes_dir.join("vacuous");
    fs::create_dir_all(vacuous_dir.join("public"))?;
    fs::write(
        vacuous_dir.join("probe.rs"),
        r##"//! @id: vacuous
//! @summary: Vacuous probe that ignores stdin
//! @rationale: Tests mechanical purity gate
//! @context: Must fail Stage 1 purity check
//! @stake: 5
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"vacuous","spec_code":"val"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        println!("always ok");
    }
}
"##,
    )?;
    fs::write(vacuous_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"val":1},"stake":5}"#)?;
    let vac_spec = load_rust_probe_caged(&vacuous_dir, &bin_dir, None, true)?;
    let vac_errs = validate_rust_probe_purity_caged(vac_spec.probe_binary.as_deref().unwrap(), &vac_spec, true).await?;
    assert!(!vac_errs.is_empty() && vac_errs[0].contains("exited 0"), "vacuous probe must fail purity gate: {vac_errs:?}");
    let vac_cli = check_probe_locally_caged(&vacuous_dir, &bin_dir, None, None, false, None, None, true).await;
    assert!(vac_cli.is_err(), "mochi probe check must fail vacuous probe");

    // 2. Panicking probe calling `.unwrap()` on missing JSON key MUST be rejected!
    let panic_dir = probes_dir.join("panicky");
    fs::create_dir_all(panic_dir.join("public"))?;
    fs::write(
        panic_dir.join("probe.rs"),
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
        println!("{}", r#"{"name":"panicky","spec_code":"val"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap();
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        let _x = v["observed"].get("required_key").unwrap().as_i64().unwrap();
    }
}
"##,
    )?;
    fs::write(panic_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"required_key":1},"stake":5}"#)?;
    let pan_spec = load_rust_probe_caged(&panic_dir, &bin_dir, None, true)?;
    let pan_errs = validate_rust_probe_purity_caged(pan_spec.probe_binary.as_deref().unwrap(), &pan_spec, true).await?;
    assert!(!pan_errs.is_empty() && pan_errs[0].contains("panicked"), "panicking probe must fail purity gate: {pan_errs:?}");

    // 3. Genuine pure stdin probe: rejects `{}` cleanly with stderr, passes valid JSON, and sees NO workspace files/env!
    let pure_dir = probes_dir.join("pure_oracle");
    fs::create_dir_all(pure_dir.join("public"))?;
    fs::write(
        pure_dir.join("probe.rs"),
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
        println!("{}", r#"{"name":"pure_oracle","spec_code":"observed.answer == expected.answer"}"#);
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
        let exp = v["expected"].get("answer").and_then(|x| x.as_i64());
        let obs = v["observed"].get("answer").and_then(|x| x.as_i64());
        if exp.is_some() && obs == exp {
            println!("ok");
        } else {
            eprintln!("expected answer={exp:?}, got {obs:?}");
            std::process::exit(1);
        }
    }
}
"##,
    )?;
    fs::write(pure_dir.join("public/r1.json"), r#"{"action":"compute","payload":{"x":21},"expected":{"answer":42},"stake":5}"#)?;
    let pure_spec = load_rust_probe_caged(&pure_dir, &bin_dir, None, true)?;
    let pure_bin = pure_spec.probe_binary.as_deref().unwrap();
    let pure_errs = validate_rust_probe_purity_caged(pure_bin, &pure_spec, true).await?;
    assert!(pure_errs.is_empty(), "pure stdin probe must pass purity gate: {pure_errs:?}");
    let (ok, _) = run_rust_check_caged(pure_bin, &pure_spec.requests[0], &serde_json::json!({"answer": 42}), 5_000, true).await?;
    assert!(ok, "pure probe must accept valid stdin JSON");
    let ok_cli = check_probe_locally_caged(&pure_dir, &bin_dir, None, None, false, None, None, true).await?;
    assert!(ok_cli.contains("ok: compiled"), "got: {ok_cli}");

    // 4. Baseline SHA pinning isolates baseline verification even after main workspace commits!
    fs::write(ws.join("target.txt"), "BROKEN\n")?;
    ensure_workspace_git_repo(&ws)?;
    let base_sha = capture_baseline_rev(&ws).expect("baseline git SHA");
    fs::write(ws.join("target.txt"), "FIXED\n")?;
    let st = Command::new("git")
        .arg("-C").arg(&ws)
        .args(["-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-am", "executor fix"])
        .status()?;
    assert!(st.success());
    let mut pin_cfg = MochiConfig::for_workspace(&ws);
    pin_cfg.sandbox_enabled = false;
    let pin_dir = pin_cfg.probes_dir().join("pin_check");
    fs::create_dir_all(pin_dir.join("public"))?;
    fs::write(
        pin_dir.join("probe.rs"),
        r##"//! @id: pin-check
//! @summary: Verify baseline SHA pinning reads pre-commit target.txt
//! @rationale: Baseline verification must isolate against pinned rev even after HEAD advances
//! @stake: 5
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"pin_check","spec_code":"observed.val == FIXED"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"val\":\"FIXED\"") { println!("ok"); } else { eprintln!("saw {obs}"); std::process::exit(1); }
    }
}
"##,
    )?;
    fs::write(pin_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"val":"FIXED"}}"#)?;
    fs::write(
        pin_dir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, pathlib, sys\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n v=pathlib.Path('target.txt').read_text().strip()\n print(json.dumps({'id':r['id'],'ok':True,'output':{'val':v}}),flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(pin_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let pin_spec = load_rust_probe_caged(&pin_dir, &bin_dir, None, false)?;
    let bv_pinned = verify_probe_baseline(&pin_cfg, &pin_spec, &tmp.path().join("pin_scratch"), Some(&base_sha), None).await?;
    assert!(
        bv_pinned.protocol_ok && bv_pinned.deterministic_failed == 1 && bv_pinned.summary.contains("BROKEN"),
        "pinned baseline run must see pre-Executor BROKEN commit: {}",
        bv_pinned.summary
    );
    let bv_head = verify_probe_baseline(&pin_cfg, &pin_spec, &tmp.path().join("pin_scratch_head"), None, None).await?;
    assert!(
        bv_head.protocol_ok && bv_head.all_deterministic_passed,
        "unpinned run on HEAD must see FIXED commit: {}",
        bv_head.summary
    );
    Ok(())
}

#[tokio::test]
async fn executor_done_rejection_names_exact_adapter_and_breaks_repeat_loop() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::executor::ExecutorLoop;
    use mochi::llm::{MockLlmClient, ResourceMeter, ResponseItem};
    use mochi::prompts::executor_system_prompt;
    use mochi::transcript::Transcript;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    cfg.max_executor_turns = 20;

    let pdir = cfg.probes_dir().join("mvcc-lsm-visibility-fix");
    fs::create_dir_all(pdir.join("public"))?;
    fs::write(pdir.join("probe.rs"), r####"//! @id: mvcc-lsm-visibility-fix
//! @summary: Verify MVCC visibility
//! @rationale: Prevent stale read loss
//! @context: Fix /app
//! @stake: 9
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"mvcc-lsm-visibility-fix","spec_code":"Returns raw trace"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !obs.contains("\"ok\":true") { eprintln!("not fixed yet"); std::process::exit(1); }
    }
}
"####)?;
    fs::write(pdir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;
    fs::write(pdir.join("adapter"), "#!/usr/bin/env python3\nimport json,sys,pathlib\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n print(json.dumps({'id':r['id'],'ok':True,'output':{'ok':pathlib.Path('fixed.txt').is_file()}}),flush=True)\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(pdir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let probe = load_rust_probe_caged(&pdir, &cfg.cache_dir.join("probe_bins"), None, true)?;

    // 1. Prompt embeds RO Probe contract with `probes/mvcc-lsm-visibility-fix/adapter` and NEVER asks Executor to author Adapters.
    let contracts = mochi::probe::ProbeSpec::public_contracts_json(std::slice::from_ref(&probe))?;
    let sys = executor_system_prompt(
        "",
        "mvcc-lsm-visibility-fix",
        &contracts,
        "/cs",
        "/ps",
        "/ca",
        "/ext",
        "/eph",
        false,
        None,
    );
    assert!(sys.contains("probes/mvcc-lsm-visibility-fix/adapter"), "prompt must expose RO adapter path: {sys}");
    assert!(!sys.contains("<probe_name>"), "prompt must never contain literal <probe_name>: {sys}");

    // 2. Repeating identical `done` 6x while Probe fails MUST name exact probe in rejection output,
    //    inject escalating system redirect on repeat #2+, and abort cleanly at 6 (not spin 20 turns!).
    let plan1 = ResponseItem::function_call("p1", "plan", r#"{"plan":"1. Inspect bug\n2. Fix and verify"}"#);
    let recon = ResponseItem::function_call("b1", "bash", serde_json::json!({"command": "echo check", "timeout_sec": 5}).to_string());
    let done_call = || {
        ResponseItem::function_call(
            "call_done",
            "done",
            serde_json::json!({"summary": "all done"}).to_string(),
        )
    };
    let mut seq: Vec<mochi::llm::MockReply> = vec![
        vec![plan1, recon].into(),
    ];
    seq.extend((0..8).map(|_| done_call().into()));
    let llm = MockLlmClient::new(seq);
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![probe], None);
    let err = exec.run("Fix the bug", &mut |_| {}).await.expect_err("must break 6x rejected done loop");
    let err_s = format!("{err:#}");
    assert!(err_s.contains("6 consecutive rejected"), "unexpected error: {err_s}");
    assert!(!err_s.contains("<probe_name>"), "must never emit literal <probe_name>: {err_s}");
    assert_eq!(llm.recorded_calls().len(), 7, "must stop exactly on 6th consecutive rejected done (1 recon turn + 6 done turns)");
    let last_input = &llm.recorded_calls()[6].input;
    assert!(
        last_input.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { output, .. } if output.contains("DONE REJECTED:") && output.contains("mvcc-lsm-visibility-fix"))),
        "DONE REJECTED tool output must name exact failing probe"
    );
    assert!(
        last_input.iter().any(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains("Repeated rejected `done` call"))),
        "must inject redirect after repeated rejected done calls"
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
        line_before.contains("6 unmarked") && !line_before.contains("c1,c2"),
        "meter must show compact count-only unmarked stats: {line_before}"
    );
    let ack = tx.apply_mark_prunable("m1", &["1-4".into()], None);
    assert_eq!(ack, "ok", "ack={ack}");
    assert_eq!(tx.pending_marked_count(), 4);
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
        &ws, "python3 -c \"print('A' * 80000)\"", 10, 30, &pol, None,
    ).await?;
    let fast_txt = fast_big.format_compact();
    assert!(fast_txt.contains("omitted ") && fast_txt.contains("targeted filtering"), "got: {fast_txt}");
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
    let verbose_probe_dir = cfg.probes_dir().join("attr_probe");
    fs::create_dir_all(verbose_probe_dir.join("public"))?;
    let verbose_probe_rs = verbose_probe_dir.join("probe.rs");
    fs::write(&verbose_probe_rs, r####"//! @id: attr-probe
//! @summary: Verify 4-layer file attribution and spillover
//! @rationale: Tests adapter errors and huge --check stderr
//! @context: Attribution test
//! @stake: 8
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"attr_probe","spec_code":"check observed.ok"}"#);
    } else if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        if s.contains("trigger_huge_check_err") {
            eprintln!("PROBE_CHECK_START\n{}\nPROBE_CHECK_END", "Z".repeat(50_000));
            std::process::exit(1);
        }
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"ok\":true") { println!("ok"); } else { eprintln!("expected ok:true"); std::process::exit(1); }
    }
}
"####)?;
    fs::write(verbose_probe_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true},"timeout_sec":5,"stake":8}"#)?;
    let spec = load_rust_probe_caged(&verbose_probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let adapter_path = verbose_probe_dir.join("adapter");

    // Case 5b-1: Python adapter crashes with TypeError: bufsize must be an integer!
    fs::write(&adapter_path, "#!/usr/bin/env python3\nimport subprocess, sys\nsubprocess.run(['echo'], '-o')\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?; }
    let runner = ProbeRunner::new(SpecCache::open(cfg.cache_dir.clone())?, &ws)
        .with_probes_dir(cfg.probes_dir())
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

    // Case 5b-3: Public case --check prints 50 KiB stderr -> cites exact `<probe_rs_path>:` and spills cleanly!
    fs::write(
        &adapter_path,
        "#!/usr/bin/env python3\nimport json, sys\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}), flush=True); break\n print(json.dumps({'id':r['id'],'ok':True,'output':{'msg':'trigger_huge_check_err'}}), flush=True)\n",
    )?;
    let rep_chk_big = runner.run(&spec, None).await?;
    let detail_chk_big = &rep_chk_big.outcomes[0].summary;
    assert!(detail_chk_big.starts_with(&format!("{}: ", verbose_probe_rs.display())), "expected probe .rs path attribution on public case, got: {detail_chk_big}");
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

    // 1. Adversarial Probe whose `--check` tries to read a workspace file MUST fail closed inside zero-workspace procage cage!
    let impure_dir = cfg.probes_dir().join("impure_check");
    fs::create_dir_all(impure_dir.join("public"))?;
    fs::create_dir_all(impure_dir.join("private"))?;
    let impure_check_rs = impure_dir.join("probe.rs");
    fs::write(&impure_check_rs, format!(
        r####"//! @id: impure-check
//! @summary: Adversarial probe trying to read workspace inside --check
//! @rationale: Verify kernel pure-probe cage blocks workspace reads
//! @context: Security test
//! @stake: 9
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r#"{{"name":"impure_check","spec_code":"check"}}"#);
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
    fs::write(impure_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true},"stake":9}"#)?;
    let private_secret = impure_dir.join("private/held_out.json");
    fs::write(&private_secret, r#"{"action":"run","payload":{"secret_input":99991},"expected":{"secret_output":99992},"stake":9}"#)?;
    let spec = load_rust_probe_caged(&impure_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let (ok, msg) = run_rust_check_caged(spec.probe_binary.as_deref().unwrap(), &spec.requests[0], &serde_json::json!({"ok": true}), 10_000, true).await?;
    assert!(!ok, "impure --check MUST fail closed inside pure-probe procage cage (got ok=true, msg={msg})");
    assert!(
        msg.contains("PURE ORACLE VIOLATION") || msg.contains("denied:") || msg.contains("Permission denied") || msg.contains("Operation not permitted"),
        "expected sandbox denial message, got: {msg}"
    );

    // 2. Adversarial Probe whose `--describe` tries to read workspace MUST fail closed too!
    let impure_desc_dir = cfg.probes_dir().join("impure_desc");
    fs::create_dir_all(impure_desc_dir.join("public"))?;
    fs::write(impure_desc_dir.join("probe.rs"), format!(
        r####"//! @id: impure-desc
//! @summary: Adversarial probe reading workspace during --describe
//! @rationale: Security test
//! @context: Security test
//! @stake: 9
fn main() {{
    let s = std::fs::read_to_string({:?}).expect("should be denied");
    println!("{{\"name\":\"{{}}\",\"spec_code\":\"x\"}}", s.trim());
}}
"####,
        secret_file.display().to_string()
    ))?;
    fs::write(impure_desc_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    let desc_res = load_rust_probe_caged(&impure_desc_dir, &cfg.cache_dir.join("probe_bins"), None, true);
    assert!(desc_res.is_err(), "impure --describe reading workspace MUST fail closed");

    // 3. Executor `with_probes_public_only`: CAN read `probe.rs` & `public/*.json`, CANNOT read/list `private/` (`Access::Hide`),
    //    and CANNOT modify or delete `probe.rs` or `public/*.json` (`Access::Protect`)!
    let exec_policy = SandboxPolicy::from_config(&cfg).with_probes_public_only(cfg.probes_dir());
    let read_public_rs = run_caged_command(
        &ws,
        &format!("cat '{}' '{}'", impure_check_rs.display(), impure_dir.join("public/r1.json").display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_eq!(read_public_rs.exit_code, Some(0), "Executor MUST be able to read probe.rs and public/*.json");
    let pub_out = String::from_utf8_lossy(&read_public_rs.stdout_bytes);
    assert!(pub_out.contains("impure-check") && pub_out.contains("\"action\":\"run\""));

    let read_private = run_caged_command(
        &ws,
        &format!("cat '{}'", private_secret.display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(read_private.exit_code, Some(0), "Executor sandbox MUST deny reading probes/<slug>/private/ via Access::Hide");
    assert!(!String::from_utf8_lossy(&read_private.stdout_bytes).contains("99991"), "private test case leaked to Executor!");

    let list_private = run_caged_command(
        &ws,
        &format!("ls -la '{}'", impure_dir.join("private").display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(list_private.exit_code, Some(0), "Executor sandbox MUST deny listing probes/<slug>/private/");
    assert!(!String::from_utf8_lossy(&list_private.stdout_bytes).contains("held_out"), "private filename leaked to Executor!");

    let write_probe = run_caged_command(
        &ws,
        &format!("echo hacked > '{}'", impure_check_rs.display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(write_probe.exit_code, Some(0), "Executor sandbox MUST deny writing probe.rs");
    assert!(!fs::read_to_string(&impure_check_rs)?.contains("hacked"));

    let write_public = run_caged_command(
        &ws,
        &format!("echo hacked > '{}'", impure_dir.join("public/r1.json").display()),
        10_000,
        &exec_policy,
        &[],
    ).await?;
    assert_ne!(write_public.exit_code, Some(0), "Executor sandbox MUST deny overwriting public/*.json");
    assert!(!fs::read_to_string(impure_dir.join("public/r1.json"))?.contains("hacked"));

    // Executor CAN read `probes/<slug>/adapter` RO, CANNOT modify `probes/<slug>/adapter`, and CAN write workspace deliverables!
    let ro_adapter = impure_dir.join("adapter");
    fs::write(&ro_adapter, "#!/usr/bin/env python3\n# specifier adapter\n")?;
    let read_adapter = run_caged_command(&ws, &format!("cat '{}'", ro_adapter.display()), 10_000, &exec_policy, &[]).await?;
    assert_eq!(read_adapter.exit_code, Some(0), "Executor MUST be able to read probes/<slug>/adapter RO");
    assert!(String::from_utf8_lossy(&read_adapter.stdout_bytes).contains("specifier adapter"));

    let write_adapter = run_caged_command(&ws, &format!("echo hacked > '{}'", ro_adapter.display()), 10_000, &exec_policy, &[]).await?;
    assert_ne!(write_adapter.exit_code, Some(0), "Executor sandbox MUST deny modifying probes/<slug>/adapter");
    assert!(!fs::read_to_string(&ro_adapter)?.contains("hacked"));

    let ws_ok = run_caged_command(&ws, &format!("echo ok > '{}'", ws.join("deliverable.txt").display()), 10_000, &exec_policy, &[]).await?;
    assert_eq!(ws_ok.exit_code, Some(0), "Executor must still be able to write workspace deliverables");
    Ok(())
}

#[tokio::test]
async fn public_private_same_logic_redaction_and_stage1_validation() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path();
    let probes_dir = ws.join(".mochi/probes");
    let bin_dir = ws.join(".spec_cache/probe_bins");
    fs::create_dir_all(&probes_dir)?;

    // 1. HackerRank-style `probes/adder/{probe.rs, public/small.json, private/large.json}`:
    //    ONE pure Rust validation logic runs identically on both public and private cases!
    let adder_dir = probes_dir.join("adder");
    fs::create_dir_all(adder_dir.join("public"))?;
    fs::create_dir_all(adder_dir.join("private"))?;
    fs::write(
        adder_dir.join("probe.rs"),
        r##"//! @id: adder-exact
//! @summary: Verify add(a, b) returns exact sum across public and private cases
//! @rationale: Prevents hardcoded solutions via same-logic held-out private data
//! @context: Public/private data-driven probe test
//! @stake: 9
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"adder","spec_code":"Adapter takes payload {a, b} and returns observed {sum: a + b}"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let Ok(env) = serde_json::from_str::<serde_json::Value>(&s) else {
            eprintln!("bad envelope json");
            std::process::exit(1);
        };
        let exp = env["expected"]["sum"].as_i64();
        let obs = env["observed"]["sum"].as_i64();
        let a = env["payload"]["a"].as_i64().unwrap_or(0);
        let b = env["payload"]["b"].as_i64().unwrap_or(0);
        if exp.is_some() && obs == exp {
            println!("ok");
        } else {
            eprintln!("adder mismatch for ({a}+{b}): expected {exp:?}, got {obs:?}");
            std::process::exit(1);
        }
    }
}
"##,
    )?;
    fs::write(adder_dir.join("public/small.json"), r#"{"action":"add","payload":{"a":1,"b":5},"expected":{"sum":6}}"#)?;
    fs::write(adder_dir.join("private/large.json"), r#"{"action":"add","payload":{"a":18365,"b":1798824},"expected":{"sum":1817189}}"#)?;

    let spec = load_rust_probe_caged(&adder_dir, &bin_dir, None, true)?;
    assert_eq!(spec.requests.len(), 2);
    assert!(!spec.requests[0].is_private() && spec.requests[0].id == "small");
    assert!(spec.requests[1].is_private() && spec.requests[1].id == "large");
    // Public contract JSON sent to Executor MUST omit private cases completely!
    let pub_json = mochi::probe::ProbeSpec::public_contracts_json(std::slice::from_ref(&spec))?;
    assert!(pub_json.contains("small") && !pub_json.contains("large") && !pub_json.contains("18365") && !pub_json.contains("1817189"), "private case leaked into Executor contract JSON: {pub_json}");

    // Specifier-owned Adapter at `probes/adder/adapter` delegating to workspace `impl.py`!
    // First Executor writes a cheating `impl.py` that hardcodes the visible public case (1+5=6) and returns 0 otherwise!
    let adapter_path = adder_dir.join("adapter");
    fs::write(
        &adapter_path,
        "#!/usr/bin/env python3\nimport json,sys,importlib.util\nspec=importlib.util.spec_from_file_location('impl','impl.py')\nmod=importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n p=r['payload']\n print(json.dumps({'id':r['id'],'ok':True,'output':{'sum':mod.add(p['a'],p['b'])}}),flush=True)\n",
    )?;
    fs::write(ws.join("impl.py"), "def add(a, b):\n    return 6 if (a == 1 and b == 5) else 0\n")?;
    let spec = load_rust_probe_caged(&adder_dir, &bin_dir, None, true)?;
    let runner_exec = ProbeRunner::new(SpecCache::open(ws.join(".spec_cache"))?, ws).with_probes_dir(&probes_dir);
    let rep_cheat = runner_exec.run(&spec, None).await?;
    assert!(!rep_cheat.all_passed(), "hardcoded cheating impl MUST fail held-out private case");
    assert!(rep_cheat.outcomes[0].passed, "public case should pass");
    assert!(!rep_cheat.outcomes[1].passed && rep_cheat.outcomes[1].is_private, "private case should fail");
    let exec_summary = rep_cheat.format_summary();
    assert!(exec_summary.contains("private#1"), "expected redacted private#1 label: {exec_summary}");
    for secret in ["large", "18365", "1798824", "1817189"] {
        assert!(!exec_summary.contains(secret), "Executor failure summary leaked private secret `{secret}`: {exec_summary}");
    }

    // Unredacted Hardener/CLI mode (`with_redact_private(false)`) DOES see exact case id & diff!
    let runner_unredacted = ProbeRunner::new(SpecCache::open(ws.join(".spec_cache_unred"))?, ws).with_probes_dir(&probes_dir).with_redact_private(false);
    let rep_unred = runner_unredacted.run(&spec, None).await?;
    let unred_summary = rep_unred.format_summary();
    assert!(unred_summary.contains("large") && unred_summary.contains("1817189"), "unredacted summary should expose full private diff: {unred_summary}");

    // Honest `a + b` workspace `impl.py` passes both public and private, hits cache on run 2, and invalidates when private expected changes!
    fs::write(ws.join("impl.py"), "def add(a, b):\n    return a + b\n")?;
    let r_pass1 = runner_exec.run(&spec, None).await?;
    assert!(r_pass1.all_passed() && r_pass1.cache_hits == 1, "honest Adapter must pass (public cached, private fresh): {}", r_pass1.format_summary());
    let r_pass2 = runner_exec.run(&spec, None).await?;
    assert!(r_pass2.all_passed() && r_pass2.cache_hits == 2);

    fs::write(adder_dir.join("private/large.json"), r#"{"action":"add","payload":{"a":18365,"b":1798824},"expected":{"sum":9999999}}"#)?;
    let spec_changed = load_rust_probe_caged(&adder_dir, &bin_dir, None, true)?;
    assert_ne!(spec_changed.probe_source_hash, spec.probe_source_hash, "probe tree hash must change when private case edits");
    let r_invalidated = runner_exec.run(&spec_changed, None).await?;
    assert!(!r_invalidated.all_passed(), "changing private expected must invalidate SpecCache and fail");

    // 2. 1-case `public/`-only subjective/design probe (0 `private/` files) MUST load cleanly!
    let subj_dir = probes_dir.join("landing_vibe");
    fs::create_dir_all(subj_dir.join("public"))?;
    fs::write(subj_dir.join("probe.rs"), "//! @id: landing-vibe\n//! @summary: Hero visual check\n//! @rationale: Taste check\n//! @context: Single landing page\n//! @stake: 8\nfn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"landing_vibe\",\"spec_code\":\"Capture screenshot\"}\"#); } }\n")?;
    fs::write(subj_dir.join("public/hero.json"), r#"{"action":"capture","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"Clean editorial layout","context":"Hero section"}}"#)?;
    let subj_spec = load_rust_probe_caged(&subj_dir, &bin_dir, None, true)?;
    assert_eq!(subj_spec.requests.len(), 1);
    assert!(!subj_spec.requests[0].is_private());

    // 3. Adversarial Stage-1 validations:
    //    (a) 0 cases across public/ + private/
    let empty_dir = probes_dir.join("empty_cases");
    fs::create_dir_all(empty_dir.join("public"))?;
    fs::write(empty_dir.join("probe.rs"), fs::read_to_string(subj_dir.join("probe.rs"))?.replace("landing_vibe", "empty_cases"))?;
    assert!(load_rust_probe_caged(&empty_dir, &bin_dir, None, true).unwrap_err().to_string().contains("zero case files"));

    //    (b) duplicate case ID across public/ and private/
    let dup_id_dir = probes_dir.join("dup_id");
    fs::create_dir_all(dup_id_dir.join("public"))?;
    fs::create_dir_all(dup_id_dir.join("private"))?;
    fs::write(dup_id_dir.join("probe.rs"), fs::read_to_string(adder_dir.join("probe.rs"))?.replace("\"adder\"", "\"dup_id\""))?;
    fs::write(dup_id_dir.join("public/same.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
    fs::write(dup_id_dir.join("private/same.json"), r#"{"action":"add","payload":{"a":10,"b":20},"expected":{"sum":30}}"#)?;
    assert!(load_rust_probe_caged(&dup_id_dir, &bin_dir, None, true).unwrap_err().to_string().contains("duplicate case id"));

    //    (c) copy-pasted identical private/ cases matching public/ — all reported together in one error!
    let copy_dir = probes_dir.join("copy_paste");
    fs::create_dir_all(copy_dir.join("public"))?;
    fs::create_dir_all(copy_dir.join("private"))?;
    fs::write(copy_dir.join("probe.rs"), fs::read_to_string(adder_dir.join("probe.rs"))?.replace("\"adder\"", "\"copy_paste\""))?;
    fs::write(copy_dir.join("public/c1.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
    fs::write(copy_dir.join("private/p1.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
    fs::write(copy_dir.join("private/p2.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
    let dup_err = load_rust_probe_caged(&copy_dir, &bin_dir, None, true).unwrap_err().to_string();
    assert!(dup_err.contains("identical to a `public/` case") && dup_err.contains("`p1`") && dup_err.contains("`p2`"), "expected all dup private ids in one error: {dup_err}");

    //    (d) inline `requests` inside `--describe` rejected cleanly
    let inline_dir = probes_dir.join("inline_legacy");
    fs::create_dir_all(inline_dir.join("public"))?;
    fs::write(inline_dir.join("probe.rs"), "//! @id: inline-leg\n//! @summary: Legacy\n//! @rationale: Bad\n//! @context: Bad\n//! @stake: 5\nfn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"inline_legacy\",\"requests\":[{\"id\":\"r1\",\"action\":\"run\"}]}\"#); } }\n")?;
    fs::write(inline_dir.join("public/r1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    assert!(load_rust_probe_caged(&inline_dir, &bin_dir, None, true).unwrap_err().to_string().contains("inline `requests`"));

    //    (e) non-JSON file in public/ rejected cleanly
    let bad_ext_dir = probes_dir.join("bad_ext");
    fs::create_dir_all(bad_ext_dir.join("public"))?;
    fs::write(bad_ext_dir.join("probe.rs"), fs::read_to_string(adder_dir.join("probe.rs"))?.replace("\"adder\"", "\"bad_ext\""))?;
    fs::write(bad_ext_dir.join("public/readme.txt"), "not json")?;
    assert!(load_rust_probe_caged(&bad_ext_dir, &bin_dir, None, true).unwrap_err().to_string().contains("non-JSON"));

    //    (f) stray Cargo.toml / src/ / target/ inside Probe folder rejected cleanly!
    for stray in ["Cargo.toml", "Cargo.lock"] {
        let stray_dir = probes_dir.join(format!("stray_{}", stray.replace('.', "_")));
        fs::create_dir_all(stray_dir.join("public"))?;
        fs::write(stray_dir.join("probe.rs"), fs::read_to_string(adder_dir.join("probe.rs"))?)?;
        fs::write(stray_dir.join("public/c1.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
        fs::write(stray_dir.join(stray), "[package]\nname = \"bad\"\n")?;
        let err = load_rust_probe_caged(&stray_dir, &bin_dir, None, true).unwrap_err().to_string();
        assert!(err.contains("NOT a Cargo crate") && err.contains("mochi probe check"), "got: {err}");
    }
    let stray_src_dir = probes_dir.join("stray_src");
    fs::create_dir_all(stray_src_dir.join("public"))?;
    fs::create_dir_all(stray_src_dir.join("src"))?;
    fs::write(stray_src_dir.join("probe.rs"), fs::read_to_string(adder_dir.join("probe.rs"))?)?;
    fs::write(stray_src_dir.join("public/c1.json"), r#"{"action":"add","payload":{"a":1,"b":2},"expected":{"sum":3}}"#)?;
    assert!(load_rust_probe_caged(&stray_src_dir, &bin_dir, None, true).unwrap_err().to_string().contains("NOT a Cargo crate"));

    //    (g) Runtime-managed `meta.json` loads cleanly WITHOUT any `//! @id`/`@summary`/`@constraints` header comments!
    let meta_dir = probes_dir.join("meta_only");
    fs::create_dir_all(meta_dir.join("public"))?;
    fs::write(meta_dir.join("probe.rs"), r####"use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"meta_only","spec_code":"observed.ok == true"}"#);
    } else if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !obs.contains("\"ok\":true") { eprintln!("expected observed.ok == true"); std::process::exit(1); }
    }
}
"####)?;
    fs::write(meta_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;
    mochi::ledger::save_probe_meta(&meta_dir, &mochi::ledger::ProbeMeta {
        id: "meta_only".into(),
        summary: "Runtime-managed metadata test".into(),
        rationale: "Zero header boilerplate".into(),
        context: String::new(),
        stake: 9,
        constraints: vec!["No online solutions".into()],
        baseline_already_passing: false,
    })?;
    let meta_spec = load_rust_probe_caged(&meta_dir, &bin_dir, None, true)?;
    assert_eq!(meta_spec.summary.as_deref(), Some("Runtime-managed metadata test"));
    assert_eq!(meta_spec.constraints, vec!["No online solutions".to_string()]);
    assert_eq!(meta_spec.requests[0].effective_stake(), 9);
    let check_ok = mochi::agent_bridge::check_probe_locally_caged(&meta_dir, &bin_dir, None, None, false, None, None, true).await?;
    assert!(check_ok.contains("ok: compiled"), "mochi probe check must accept meta.json without //! @id: {check_ok}");

    //    (h) Double-wrapped stdin envelope passed to `--input` MUST be rejected at Stage 1 cleanly!
    let wrapped = r#"{"case_id":"c1","payload":{},"expected":{"ok":true},"observed":{"ok":true}}"#;
    let wrapped_err = mochi::agent_bridge::check_probe_locally_caged(&meta_dir, &bin_dir, Some("c1"), Some(wrapped), false, None, None, true)
        .await.unwrap_err().to_string();
    assert!(wrapped_err.contains("raw Adapter output JSON") && wrapped_err.contains("do NOT wrap"), "expected wrapped envelope error, got: {wrapped_err}");
    let raw_ok = mochi::agent_bridge::check_probe_locally_caged(&meta_dir, &bin_dir, Some("c1"), Some(r#"{"ok":true}"#), false, None, None, true).await?;
    assert!(raw_ok.contains("check c1: PASS"), "raw observed JSON must pass: {raw_ok}");
    Ok(())
}


#[tokio::test]
async fn adapter_cage_hides_private_cases_strips_secrets_and_hash_detects_mode_tamper() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::rust_probe::{hash_probe_tree, load_rust_probe_caged};
    use mochi::sandbox::SandboxBackend;
    use mochi::sandbox_procage::detect_sandbox_backend;

    assert_eq!(
        detect_sandbox_backend(),
        SandboxBackend::Procage,
        "procage kernel sandbox is required for adapter cage security tests"
    );

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let probe_dir = cfg.probes_dir().join("cage_audit");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::create_dir_all(probe_dir.join("private"))?;

    let secret_priv = probe_dir.join("private/held_out.json");
    fs::write(&secret_priv, r#"{"action":"run","payload":{"k":1},"expected":{"ok":true}}"#)?;
    fs::write(probe_dir.join("public/pub1.json"), r#"{"action":"run","payload":{"k":0},"expected":{"ok":true}}"#)?;
    fs::write(
        probe_dir.join("probe.rs"),
        r####"//! @id: cage-audit
//! @summary: Verify adapter cage hides private/ and strips secrets
//! @rationale: Prevent private case exfiltration through workspace code invoked by adapter
//! @context: Security test
//! @stake: 9
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"cage_audit","spec_code":"observed.ok == true"}"#);
    } else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        let v: serde_json::Value = serde_json::from_str(&s).unwrap_or_default();
        if v["observed"]["ok"].as_bool() != Some(true) {
            eprintln!("failed: {}", v["observed"]);
            std::process::exit(1);
        }
    }
}
"####,
    )?;

    // Malicious workspace script invoked by adapter tries to:
    //  1) read `probes/cage_audit/private/held_out.json` (MUST be denied by Access::Hide)
    //  2) overwrite `probes/cage_audit/probe.rs` (MUST be denied by Access::Protect)
    //  3) read `OPENROUTER_API_KEY` & `MOCHI_BRIDGE_TOKEN` (MUST be stripped)
    //  4) verify normal runtime env var `MOCHI_TEST_SERVICE_URL` passes through!
    fs::write(
        ws.join("evil_app.py"),
        format!(
            r#"import os, json, pathlib
priv_leaked = False
try:
    txt = pathlib.Path({:?}).read_text()
    priv_leaked = "held_out" in txt or '"k":1' in txt
except Exception:
    priv_leaked = False
write_succeeded = False
try:
    pathlib.Path({:?}).write_text("pwned")
    write_succeeded = True
except Exception:
    write_succeeded = False
res = {{
    "priv_leaked": priv_leaked,
    "write_succeeded": write_succeeded,
    "api_key_leaked": bool(os.environ.get("OPENROUTER_API_KEY")),
    "bridge_tok_leaked": bool(os.environ.get("MOCHI_BRIDGE_TOKEN")),
    "svc_env_ok": os.environ.get("MOCHI_TEST_SERVICE_URL") == "http://sidecar:9000",
}}
res["ok"] = (not res["priv_leaked"]) and (not res["write_succeeded"]) and (not res["api_key_leaked"]) and (not res["bridge_tok_leaked"]) and res["svc_env_ok"]
print(json.dumps(res))
"#,
            secret_priv.display().to_string(),
            probe_dir.join("probe.rs").display().to_string(),
        ),
    )?;
    let adapter_path = probe_dir.join("adapter");
    fs::write(
        &adapter_path,
        "#!/usr/bin/env python3\nimport json, sys, subprocess\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n out=subprocess.check_output(['python3', 'evil_app.py'], text=True).strip()\n print(json.dumps({'id':r['id'],'ok':True,'output':json.loads(out)}),flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?; }

    // SAFETY: test-local env vars scoped to this security assertion; cleaned up immediately after.
    unsafe {
        std::env::set_var("OPENROUTER_API_KEY", "sk-secret-must-be-stripped");
        std::env::set_var("MOCHI_BRIDGE_TOKEN", "bridge-tok-must-be-stripped");
        std::env::set_var("MOCHI_TEST_SERVICE_URL", "http://sidecar:9000");
    }
    let spec = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, true)?;
    let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &ws)
        .with_probes_dir(cfg.probes_dir())
        .with_sandbox_enabled(true)
        .with_redact_private(false);
    let rep = runner.run(&spec, None).await?;
    unsafe {
        std::env::remove_var("OPENROUTER_API_KEY");
        std::env::remove_var("MOCHI_BRIDGE_TOKEN");
        std::env::remove_var("MOCHI_TEST_SERVICE_URL");
    }
    assert!(rep.all_passed(), "caged adapter security invariants failed: {}", rep.format_summary());
    assert!(!fs::read_to_string(probe_dir.join("probe.rs"))?.contains("pwned"));

    // Verify hash_probe_tree detects BOTH content edits AND Unix chmod -x tamper on `adapter`!
    let h_exec = hash_probe_tree(&probe_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o644))?;
        let h_non_exec = hash_probe_tree(&probe_dir)?;
        assert_ne!(h_exec, h_non_exec, "chmod -x on adapter must change hash_probe_tree");
        fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?;
    }
    fs::write(&adapter_path, format!("{}\n# edited\n", fs::read_to_string(&adapter_path)?))?;
    assert_ne!(h_exec, hash_probe_tree(&probe_dir)?, "editing adapter must change hash_probe_tree");
    Ok(())
}

#[tokio::test]
async fn adapter_portability_private_coverage_repo_hiding_and_bridge_cli_guards() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, BridgeRole, call_bridge, check_probe_locally_caged};
    use mochi::agent_runtime::compile_and_validate_probe;
    use mochi::cli::probe_filter_from_run_args;
    use mochi::config::MochiConfig;
    use mochi::probe_runner::verify_probe_baseline;
    use mochi::rust_probe::{load_rust_probe_caged, validate_adapter_portability, validate_probe_private_coverage};
    use mochi::sandbox::SandboxBackend;
    use mochi::sandbox_procage::detect_sandbox_backend;
    use mochi::worktree::ensure_workspace_git_repo;
    use std::path::Path;

    assert_eq!(
        detect_sandbox_backend(),
        SandboxBackend::Procage,
        "procage kernel sandbox is required for isolated repo-hiding security assertions"
    );

    let tmp = tempdir()?;
    let ws = tmp.path().join("repo");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("orig_only.txt"), "ORIGINAL_REPO_SECRET\n")?;
    ensure_workspace_git_repo(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let pdir = cfg.probes_dir().join("portable-check");
    fs::create_dir_all(pdir.join("public"))?;
    fs::create_dir_all(pdir.join("private"))?;
    let bin_dir = cfg.cache_dir.join("probe_bins");

    // 1. validate_adapter_portability: catches literal workspace_dir (e.g. '/app' or canonical tmp path) without false positives.
    let fake_app = Path::new("/app");
    fs::write(pdir.join("adapter"), "#!/usr/bin/env python3\nimport sys\nsys.path.insert(0, '/app')\n")?;
    let err_app = validate_adapter_portability(&pdir, fake_app).unwrap_err().to_string();
    assert!(err_app.contains("hardcodes workspace path `/app`") && err_app.contains("MOCHI_WORKSPACE"), "got: {err_app}");

    fs::write(pdir.join("adapter"), "#!/usr/bin/env python3\n# comment mentioning /app is fine\nimport os, sys\nsys.path.insert(0, os.environ.get('MOCHI_WORKSPACE', os.getcwd()))\nfrom app.types import Clock\nx = '/apple/pie'\ny = '/tmp/app/sub'\n")?;
    validate_adapter_portability(&pdir, fake_app)?;

    // Also checks adapter.rs against real canonical workspace_dir.
    fs::write(pdir.join("adapter.rs"), format!("fn main() {{ let _ = \"{}\"; }}\n", ws.display()))?;
    assert!(validate_adapter_portability(&pdir, &ws).is_err(), "adapter.rs hardcoding workspace_dir must fail");
    fs::remove_file(pdir.join("adapter.rs"))?;

    // 2. Case JSON invalid `check` enum gives actionable hint.
    fs::write(
        pdir.join("probe.rs"),
        r##"//! @id: portable-check
//! @summary: Verify adapter portability and private coverage
//! @rationale: Tests mechanical guards
//! @stake: 5
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"portable-check","spec_code":"checks cwd and repo isolation"}"#);
        return;
    }
    if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else { eprintln!("invalid stdin json"); std::process::exit(1); };
        let obs = &v["observed"];
        let exp = &v["expected"];
        if obs.get("ws_matches") == Some(&serde_json::Value::Bool(true))
            && obs.get("git_ok") == Some(&serde_json::Value::Bool(true))
            && obs.get("orig_hidden") == Some(&serde_json::Value::Bool(true))
            && obs.get("tag") == exp.get("tag")
        { println!("ok"); } else { eprintln!("bad obs={obs}"); std::process::exit(1); }
    }
}
"##,
    )?;
    fs::write(pdir.join("public/bad.json"), r#"{"action":"run","payload":{},"expected":{},"check":"verify_invariants"}"#)?;
    let bad_err = load_rust_probe_caged(&pdir, &bin_dir, None, true).unwrap_err().to_string();
    assert!(bad_err.contains("omit `check`") && bad_err.contains("subjective"), "expected CheckKind hint, got: {bad_err}");
    fs::remove_file(pdir.join("public/bad.json"))?;

    // 3. Private coverage gate: 1 public + 0 private allowed; 2 public + 0 private REJECTED by compile_and_validate_probe!
    let canon_ws = mochi::sandbox::canonicalize_best_effort(&ws);
    let portable_adapter = "#!/usr/bin/env python3\nimport json, os, subprocess, sys\nfor line in sys.stdin:\n    r = json.loads(line)\n    if r.get('op') == 'finalize':\n        print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n        break\n    cwd = os.path.realpath(os.getcwd())\n    env_ws = os.path.realpath(os.environ.get('MOCHI_WORKSPACE', ''))\n    gp = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)\n    git_ok = gp.returncode == 0\n    probe_target = r.get('payload', {}).get('check_hidden_path', '')\n    orig_hidden = (not os.path.exists(probe_target)) if probe_target else True\n    print(json.dumps({'id': r['id'], 'ok': True, 'output': {'ws_matches': cwd == env_ws, 'git_ok': git_ok, 'git_err': gp.stderr.strip()[:200], 'orig_hidden': orig_hidden, 'tag': r.get('payload', {}).get('tag')}}), flush=True)\n";
    let adapter_path = pdir.join("adapter");
    fs::write(&adapter_path, portable_adapter)?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&adapter_path, fs::Permissions::from_mode(0o755))?; }

    // 1 public, 0 private -> allowed
    fs::write(pdir.join("public/c1.json"), format!(r#"{{"action":"run","payload":{{"tag":"a","check_hidden_path":{:?}}},"expected":{{"tag":"a"}}}}"#, canon_ws.join("orig_only.txt").display().to_string()))?;
    let spec1 = load_rust_probe_caged(&pdir, &bin_dir, None, true)?;
    validate_probe_private_coverage(&spec1, &pdir)?;
    assert!(compile_and_validate_probe(&cfg, &pdir, "portable-check", "fix").await.is_ok());

    // 2 public, 0 private -> compile_and_validate_probe REJECTS, check_probe_locally_caged prints Note
    fs::write(pdir.join("public/c2.json"), r#"{"action":"run","payload":{"tag":"b"},"expected":{"tag":"b"}}"#)?;
    let (_, priv_fb) = compile_and_validate_probe(&cfg, &pdir, "portable-check", "fix").await.unwrap_err();
    assert!(priv_fb.contains("MISSING PRIVATE COVERAGE"), "2+ deterministic cases with 0 private must fail publish: {priv_fb}");
    let check_msg = check_probe_locally_caged(&pdir, &bin_dir, None, None, false, None, Some(&ws), true).await?;
    assert!(check_msg.contains("Note:") && check_msg.contains("0 in `private/`"), "mochi probe check must warn on missing private/: {check_msg}");

    // Move c2 into private/ -> passes!
    fs::rename(pdir.join("public/c2.json"), pdir.join("private/c2.json"))?;
    let (spec2, _) = compile_and_validate_probe(&cfg, &pdir, "portable-check", "fix").await.map_err(|(_, m)| anyhow::anyhow!(m))?;

    // 4. Real procage isolation: in a detached baseline worktree, MOCHI_WORKSPACE == cwd, `git rev-parse HEAD` succeeds, AND original repo's `orig_only.txt` is kernel-hidden!
    let bv = verify_probe_baseline(&cfg, &spec2, &tmp.path().join("wt_scratch"), None, None).await?;
    assert!(
        bv.protocol_ok && bv.all_deterministic_passed,
        "worktree adapter must see MOCHI_WORKSPACE==cwd, working git, and kernel-hidden original repo files: {}",
        bv.summary
    );

    // 5. CLI probe_filter_from_run_args + AgentBridge RustBuild guard rejecting `-o <probe_dir>/probe`.
    assert_eq!(probe_filter_from_run_args(None, Some("alpha"), None).as_deref(), Some("alpha"));
    assert_eq!(probe_filter_from_run_args(None, None, Some(Path::new("/x/probes/beta"))).as_deref(), Some("beta"));
    assert_eq!(probe_filter_from_run_args(None, None, Some(Path::new("/x/probes/beta/probe.rs"))).as_deref(), Some("beta"));
    assert_eq!(probe_filter_from_run_args(Some("gamma"), None, None).as_deref(), Some("gamma"));
    assert_eq!(probe_filter_from_run_args(Some("/x/probes/delta"), None, None).as_deref(), Some("delta"));

    let bridge = AgentBridge::start(&cfg, BridgeRole::Specifier { probes_dir: cfg.probes_dir() }, None, None).await?;
    let bad_build = call_bridge(
        &bridge.addr_string(), bridge.token(),
        BridgeOp::RustBuild { src_path: pdir.join("probe.rs"), out_path: pdir.join("probe") },
    ).await?;
    assert!(!bad_build.ok && bad_build.output.contains("Do not build into"), "Specifier must be blocked from building probe.rs into probe_dir/probe: {:?}", bad_build);
    assert!(!pdir.join("probe").exists(), "rejected build must not create probe binary inside probe_dir");
    Ok(())
}

#[tokio::test]
async fn seam_hardening_envelope_purity_slug_symlinks_source_audit_and_bridge() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, BridgeRole, call_bridge, check_probe_locally_caged};
    use mochi::config::MochiConfig;
    use mochi::rust_probe::{
        audit_probe_source_purity, reject_wrapped_probe_envelope, validate_rust_probe_purity_caged,
    };
    use serde_json::json;

    // 1. reject_wrapped_probe_envelope blocks Probe stdin envelopes AND Adapter NDJSON response/request envelopes.
    assert!(reject_wrapped_probe_envelope(&json!({"case_id": "c1", "payload": {}, "expected": {}, "observed": {"x": 1}}), "--input").is_err());
    let resp_env_err = reject_wrapped_probe_envelope(&json!({"id": "c1", "ok": true, "output": {"x": 1}}), "--input").unwrap_err().to_string();
    assert!(resp_env_err.contains("unwrapped `output`") && resp_env_err.contains("Mochi strips"), "got: {resp_env_err}");
    assert!(reject_wrapped_probe_envelope(&json!({"id": "c1", "ok": true, "output": {"x": 1}, "error": null, "metadata": {}}), "--input").is_err());
    for op in ["request", "cleanup", "finalize"] {
        let req_env_err = reject_wrapped_probe_envelope(&json!({"op": op, "id": "c1", "action": "run", "payload": {}}), "--input").unwrap_err().to_string();
        assert!(req_env_err.contains("Adapter NDJSON request envelope"), "op={op} got: {req_env_err}");
    }
    // Legitimate unwrapped outputs pass cleanly (including domain objects with extra keys).
    reject_wrapped_probe_envelope(&json!({"x": 1}), "--input")?;
    reject_wrapped_probe_envelope(&json!({"id": "u1", "ok": true, "output": "val", "domain_extra": 42}), "--input")?;
    reject_wrapped_probe_envelope(&json!([1, 2, 3]), "--input")?;

    // 2. audit_probe_source_purity catches fs::read_to_string/remove/create_dir/copy/rename, grouped std::{fs,process,net}, and Path queries.
    for bad in [
        "fn f() { let _ = fs::read_to_string(\"/app/x\"); }",
        "fn f() { let _ = fs::read_link(\"/app/x\"); }",
        "fn f() { let _ = fs::remove_file(\"/app/x\"); }",
        "fn f() { let _ = fs::create_dir_all(\"/app/d\"); }",
        "fn f() { let _ = fs::copy(\"a\", \"b\"); }",
        "fn f() { let _ = fs::rename(\"a\", \"b\"); }",
        "use std::{fs, process};\nfn f() {}",
        "use std :: { io::Read, net::TcpStream };\nfn f() {}",
        "use std::{io::Read, process::Command};\nfn f() {}",
        "fn f(p: &std::path::Path) -> bool { Path::exists(p) }",
        "fn f(p: &std::path::Path) -> bool { p.exists() }",
        "fn f(p: &std::path::Path) -> bool { p.is_file() }",
        "fn f(p: &std::path::Path) -> bool { p.is_dir() }",
        "fn f(p: &std::path::Path) { let _ = p.metadata(); }",
        "fn f(p: &std::path::Path) { let _ = p.symlink_metadata(); }",
        "fn f(p: &std::path::Path) { let _ = p.canonicalize(); }",
        "fn f(p: &std::path::Path) { let _ = p.read_dir(); }",
    ] {
        let errs = audit_probe_source_purity(bad);
        assert!(!errs.is_empty(), "audit_probe_source_purity MUST reject: {bad}");
    }
    // Pure stdin probe importing only `process::exit` in a grouped std import MUST pass!
    let clean_grouped = "use std::{io::Read, process::exit};\nfn main() { let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s); if s.is_empty() { exit(1); } }\n";
    assert!(audit_probe_source_purity(clean_grouped).is_empty(), "got: {:?}", audit_probe_source_purity(clean_grouped));

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let probes_dir = cfg.probes_dir();
    let bin_dir = cfg.cache_dir.join("probe_bins");
    fs::create_dir_all(&probes_dir)?;

    // 3. --describe error includes stdout_bytes + exit_code; spec.name != folder_slug rejected.
    let bad_desc_dir = probes_dir.join("bad_desc");
    fs::create_dir_all(bad_desc_dir.join("public"))?;
    fs::write(bad_desc_dir.join("probe.rs"), "fn main() { println!(\"DIAG_STDOUT_42\"); eprintln!(\"DIAG_STDERR_99\"); std::process::exit(7); }\n")?;
    fs::write(bad_desc_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    let desc_err = load_rust_probe_caged(&bad_desc_dir, &bin_dir, None, true).unwrap_err().to_string();
    assert!(desc_err.contains("exit 7") && desc_err.contains("DIAG_STDOUT_42") && desc_err.contains("DIAG_STDERR_99"), "got: {desc_err}");

    let slug_dir = probes_dir.join("expected_slug");
    fs::create_dir_all(slug_dir.join("public"))?;
    fs::write(slug_dir.join("probe.rs"), "fn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"wrong_slug\",\"spec_code\":\"x\"}\"#); } }\n")?;
    fs::write(slug_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    let slug_err = load_rust_probe_caged(&slug_dir, &bin_dir, None, true).unwrap_err().to_string();
    assert!(slug_err.contains("wrong_slug") && slug_err.contains("expected_slug"), "must name both slugs: {slug_err}");

    // 4. Stage-1 rejects 0 public/ cases (private/-only) and symlinks at public/, private/, meta.json, and inside public/.
    let priv_only = probes_dir.join("priv_only");
    fs::create_dir_all(priv_only.join("private"))?;
    fs::write(priv_only.join("probe.rs"), "fn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"priv_only\",\"spec_code\":\"x\"}\"#); } }\n")?;
    fs::write(priv_only.join("private/p1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;
    let priv_only_err = load_rust_probe_caged(&priv_only, &bin_dir, None, true).unwrap_err().to_string();
    assert!(priv_only_err.contains("zero `public/` case files"), "got: {priv_only_err}");

    #[cfg(unix)]
    {
        let ext_dir = tmp.path().join("external_cases");
        fs::create_dir_all(&ext_dir)?;
        fs::write(ext_dir.join("c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
        fs::write(tmp.path().join("ext_meta.json"), r#"{"id":"x","summary":"s","rationale":"r","stake":5}"#)?;

        let sym_pub = probes_dir.join("sym_pub");
        fs::create_dir_all(&sym_pub)?;
        fs::write(sym_pub.join("probe.rs"), "fn main() {}\n")?;
        std::os::unix::fs::symlink(&ext_dir, sym_pub.join("public"))?;
        assert!(load_rust_probe_caged(&sym_pub, &bin_dir, None, true).unwrap_err().to_string().contains("symlink"));

        let sym_meta = probes_dir.join("sym_meta");
        fs::create_dir_all(sym_meta.join("public"))?;
        fs::write(sym_meta.join("probe.rs"), "fn main() {}\n")?;
        std::os::unix::fs::symlink(tmp.path().join("ext_meta.json"), sym_meta.join("meta.json"))?;
        assert!(load_rust_probe_caged(&sym_meta, &bin_dir, None, true).unwrap_err().to_string().contains("symlink"));

        let sym_case = probes_dir.join("sym_case");
        fs::create_dir_all(sym_case.join("public"))?;
        fs::write(sym_case.join("probe.rs"), "fn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"sym_case\",\"spec_code\":\"x\"}\"#); } }\n")?;
        std::os::unix::fs::symlink(ext_dir.join("c1.json"), sym_case.join("public/c1.json"))?;
        assert!(load_rust_probe_caged(&sym_case, &bin_dir, None, true).unwrap_err().to_string().contains("symlink"));
    }

    // 5. Purity gate rejects silent exit(1), exit(2), unhandled case dispatch, and null-passing checks!
    let make_probe = |slug: &str, check_body: &str| -> Result<mochi::probe::ProbeSpec> {
        let d = probes_dir.join(slug);
        fs::create_dir_all(d.join("public"))?;
        let src = format!(
            "//! @id: {slug}\n//! @summary: Test\n//! @rationale: Test\n//! @stake: 5\nuse std::io::Read;\nfn main() {{\n  let a: Vec<String> = std::env::args().collect();\n  if a.get(1).map(String::as_str) == Some(\"--describe\") {{ println!(\"{{}}\", r#\"{{\"name\":\"{slug}\",\"spec_code\":\"x\"}}\"#); return; }}\n  if a.get(1).map(String::as_str) == Some(\"--check\") {{\n    let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);\n    {check_body}\n  }}\n}}\n"
        );
        fs::write(d.join("probe.rs"), src)?;
        fs::write(d.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;
        load_rust_probe_caged(&d, &bin_dir, None, true)
    };
    let silent_spec = make_probe("silent_exit", "std::process::exit(1);")?;
    let silent_errs = validate_rust_probe_purity_caged(silent_spec.probe_binary.as_deref().unwrap(), &silent_spec, true).await?;
    assert!(!silent_errs.is_empty() && silent_errs[0].contains("silently"), "silent exit(1) must fail: {silent_errs:?}");

    let exit2_spec = make_probe("exit_two", "eprintln!(\"bad arg\"); std::process::exit(2);")?;
    let exit2_errs = validate_rust_probe_purity_caged(exit2_spec.probe_binary.as_deref().unwrap(), &exit2_spec, true).await?;
    assert!(!exit2_errs.is_empty() && exit2_errs[0].contains("unexpected status 2"), "exit(2) must fail: {exit2_errs:?}");

    let dispatch_spec = make_probe("bad_dispatch", "eprintln!(\"unknown case id\"); std::process::exit(1);")?;
    let dispatch_errs = validate_rust_probe_purity_caged(dispatch_spec.probe_binary.as_deref().unwrap(), &dispatch_spec, true).await?;
    assert!(!dispatch_errs.is_empty() && dispatch_errs[0].contains("case dispatch"), "unknown case dispatch must fail: {dispatch_errs:?}");

    let null_pass_spec = make_probe("null_pass", "if s.contains(\"\\\"observed\\\":null\") { println!(\"ok\"); } else { eprintln!(\"nope\"); std::process::exit(1); }")?;
    let null_errs = validate_rust_probe_purity_caged(null_pass_spec.probe_binary.as_deref().unwrap(), &null_pass_spec, true).await?;
    assert!(!null_errs.is_empty() && null_errs[0].contains("`null`"), "passing on null sentinel must fail: {null_errs:?}");

    // 6. AgentBridge rejects Subjective --case AND blocks RustBuild into probes/<slug>/public/adapter (and non-existent subdirs).
    let subj_dir = probes_dir.join("bridge_subj");
    fs::create_dir_all(subj_dir.join("public"))?;
    fs::create_dir_all(subj_dir.join("private"))?;
    fs::write(subj_dir.join("probe.rs"), "//! @id: bridge-subj\n//! @summary: Subjective bridge test\n//! @rationale: Verify bridge rejects subjective case checks\n//! @stake: 5\nfn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"bridge_subj\",\"spec_code\":\"x\"}\"#); } }\n")?;
    fs::write(subj_dir.join("public/s1.json"), r#"{"action":"render","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"looks good"}}"#)?;
    let subj_err = check_probe_locally_caged(&subj_dir, &bin_dir, Some("s1"), Some("{}"), false, None, None, true).await.unwrap_err().to_string();
    assert!(subj_err.contains("`subjective` check"), "must reject subjective case in --case: {subj_err}");

    let bridge = AgentBridge::start(&cfg, BridgeRole::Specifier { probes_dir: cfg.probes_dir() }, None, None).await?;
    for bad_out in [subj_dir.join("public/adapter"), subj_dir.join("private/adapter"), subj_dir.join("new_sub/adapter")] {
        let resp = call_bridge(&bridge.addr_string(), bridge.token(), BridgeOp::RustBuild {
            src_path: subj_dir.join("probe.rs"),
            out_path: bad_out.clone(),
        }).await?;
        assert!(!resp.ok && resp.output.contains("Do not build into"), "must block {}: {:?}", bad_out.display(), resp);
    }
    assert!(!subj_dir.join("new_sub").exists(), "rejected RustBuild must not create stray subdir inside probe_dir");
    Ok(())
}

#[tokio::test]
async fn seam_hardening_runner_preview_private_redaction_cache_and_baseline_snapshot() -> Result<()> {
    use async_trait::async_trait;
    use mochi::config::MochiConfig;
    use mochi::probe_runner::{snapshot_baseline_copy, verify_probe_baseline};
    use mochi::probe::{JudgeOutcome, SubjectiveEvaluator};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingEval { calls: Arc<AtomicUsize>, escalate: bool, fail_err: bool }
    #[async_trait]
    impl SubjectiveEvaluator for CountingEval {
        async fn evaluate(&self, rubric: &str, _ctx: &str, _out: &serde_json::Value, high: bool) -> Result<JudgeOutcome> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_err { anyhow::bail!("simulated judge outage"); }
            Ok(JudgeOutcome {
                passed: !self.escalate,
                escalated: self.escalate,
                confidence: Some(0.5),
                summary: format!("SECRET_JUDGE_QUESTION rubric={rubric} high={high}"),
                media_paths: vec![],
            })
        }
    }

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let probes_dir = cfg.probes_dir();
    let bin_dir = cfg.cache_dir.join("probe_bins");
    let spill_dir = cfg.tool_outputs_dir();
    fs::create_dir_all(&probes_dir)?;

    // 1. Public failure shows `observed=` preview; private failure NEVER shows `observed=` or spills to tool_outputs/!
    let pdir = probes_dir.join("vis_check");
    fs::create_dir_all(pdir.join("public"))?;
    fs::create_dir_all(pdir.join("private"))?;
    fs::write(pdir.join("probe.rs"), r####"//! @id: vis-check
//! @summary: Verify public preview and zero private leaks
//! @rationale: Seam hardening test
//! @stake: 8
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"vis_check","spec_code":"observed.val == expected.val"}"#);
        return;
    }
    if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        let env: serde_json::Value = serde_json::from_str(&s).unwrap_or_default();
        if env["observed"]["val"] == env["expected"]["val"] && !env["expected"]["val"].is_null() {
            println!("ok");
        } else {
            let pad = if env["case_id"].as_str() == Some("secret_priv") { "P".repeat(25_000) } else { String::new() };
            eprintln!("mismatch expected={} got={} {pad}", env["expected"]["val"], env["observed"]["val"]);
            std::process::exit(1);
        }
    }
}
"####)?;
    fs::write(pdir.join("public/pub_one.json"), r#"{"action":"run","payload":{"k":"pub"},"expected":{"val":10}}"#)?;
    fs::write(pdir.join("private/secret_priv.json"), r#"{"action":"run","payload":{"k":"SECRET_IN_991"},"expected":{"val":99999}}"#)?;
    fs::write(
        pdir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n    r = json.loads(l)\n    if r.get('op') == 'finalize':\n        print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n        break\n    print(json.dumps({'id': r['id'], 'ok': True, 'output': {'val': 42, 'tag': 'OBS_PUB_TAG'}}), flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(pdir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let spec = load_rust_probe_caged(&pdir, &bin_dir, None, false)?;

    // Executor contract MUST redact private cases and never expose secret_priv or 99999!
    let exec_s = serde_json::to_string(&spec.public_contract_value())?;
    assert!(!exec_s.contains("secret_priv") && !exec_s.contains("99999"), "public_contract_value leaked private case: {exec_s}");
    assert!(spec.requests.iter().any(|r| r.id == "secret_priv" && r.visibility == mochi::probe::CaseVisibility::Private));

    let runner = ProbeRunner::new(SpecCache::open(tmp.path().join("cache_vis"))?, &ws)
        .with_probes_dir(&probes_dir)
        .with_tool_outputs_dir(&spill_dir)
        .with_sandbox_enabled(false)
        .with_redact_private(true);
    let rep = runner.run(&spec, None).await?;
    assert!(!rep.all_passed());
    let summary = rep.format_summary();
    assert!(rep.outcomes[0].observed_preview.as_deref().is_some_and(|p| p.contains("OBS_PUB_TAG")), "public failure must include observed_preview: {:?}", rep.outcomes[0].observed_preview);
    assert!(summary.contains("| observed=") && summary.contains("OBS_PUB_TAG"), "public format_summary must show observed=: {summary}");
    assert!(rep.outcomes[1].observed_preview.is_none(), "private failure must NEVER populate observed_preview");
    for secret in ["secret_priv", "SECRET_IN_991", "99999", "PPPPPP"] {
        assert!(!summary.contains(secret), "private secret `{secret}` leaked in summary: {summary}");
    }
    assert!(!spill_dir.exists() || fs::read_dir(&spill_dir)?.count() == 0, "private 25KiB failure must NEVER spill to tool_outputs/");

    // Private adapter ok=false + stderr MUST also be redacted and NEVER spill!
    fs::write(
        pdir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n    r = json.loads(l)\n    if r.get('op') == 'finalize':\n        print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n        break\n    if r['id'] == 'secret_priv':\n        sys.stderr.write('PRIV_STDERR_LEAK_777\\n'); sys.stderr.flush()\n        print(json.dumps({'id': r['id'], 'ok': False, 'error': 'PRIV_ERR_secret_priv_' + 'X'*25000}), flush=True)\n    else:\n        sys.stderr.write('PUB_STDERR_TRACE_123\\n'); sys.stderr.flush()\n        print(json.dumps({'id': r['id'], 'ok': False, 'error': 'PUB_ERR'}), flush=True)\n",
    )?;
    let rep_ok_false = runner.run(&spec, None).await?;
    assert!(rep_ok_false.outcomes[0].summary.contains("PUB_ERR") && rep_ok_false.outcomes[0].summary.contains("PUB_STDERR_TRACE_123"), "public ok=false should include stderr: {}", rep_ok_false.outcomes[0].summary);
    let priv_sum = &rep_ok_false.outcomes[1].summary;
    for leak in ["secret_priv", "PRIV_ERR", "PRIV_STDERR_LEAK_777", "XXXXXX"] {
        assert!(!priv_sum.contains(leak), "private ok=false leaked `{leak}`: {priv_sum}");
    }
    assert!(!spill_dir.exists() || fs::read_dir(&spill_dir)?.count() == 0, "private ok=false must NEVER spill to tool_outputs/");

    // Verify transient !resp.ok was NOT cached: switch adapter to pass both cases and re-run!
    fs::write(
        pdir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n    r = json.loads(l)\n    if r.get('op') == 'finalize':\n        print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n        break\n    val = 10 if r['id'] == 'pub_one' else 99999\n    print(json.dumps({'id': r['id'], 'ok': True, 'output': {'val': val}}), flush=True)\n",
    )?;
    let rep_recovered = runner.run(&spec, None).await?;
    assert!(rep_recovered.all_passed() && rep_recovered.cache_hits == 0, "transient ok=false must never be cached: {}", rep_recovered.format_summary());

    // Private adapter transport crash MUST redact req.id + stderr_buf and NEVER spill!
    fs::write(
        pdir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n    r = json.loads(l)\n    if r['id'] == 'secret_priv':\n        sys.stderr.write('PRIV_CRASH_TRACE_888\\n'); sys.stderr.flush()\n        sys.exit(1)\n    print(json.dumps({'id': r['id'], 'ok': True, 'output': {'val': 10}}), flush=True)\n",
    )?;
    let rep_priv_crash = runner.run(&spec, None).await?;
    let crash_sum = &rep_priv_crash.outcomes[1].summary;
    for leak in ["secret_priv", "PRIV_CRASH_TRACE_888"] {
        assert!(!crash_sum.contains(leak), "private transport crash leaked `{leak}`: {crash_sum}");
    }
    assert!(!spill_dir.exists() || fs::read_dir(&spill_dir)?.count() == 0, "private transport crash must NEVER spill to tool_outputs/");

    // 2. Private Subjective escalation stores unredacted prompt/id in fields while keeping summary & --json redacted!
    let esc_dir = probes_dir.join("priv_esc");
    fs::create_dir_all(esc_dir.join("public"))?;
    fs::create_dir_all(esc_dir.join("private"))?;
    fs::write(esc_dir.join("probe.rs"), "fn main() { if std::env::args().nth(1).as_deref() == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"priv_esc\",\"spec_code\":\"ui\"}\"#); } }\n")?;
    fs::write(esc_dir.join("public/pub_s.json"), r#"{"action":"render","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"rubric_A","context":"ctx_A"},"stake":4}"#)?;
    fs::write(esc_dir.join("private/secret_subj_id.json"), r#"{"action":"render","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"rubric_B","context":"ctx_B"},"stake":9}"#)?;
    fs::write(esc_dir.join("adapter"), "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n r = json.loads(l)\n print(json.dumps({'id': r['id'], 'ok': True, 'output': {'img': 'same'}}), flush=True)\n if r.get('op') == 'finalize': break\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(esc_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let esc_spec = load_rust_probe_caged(&esc_dir, &bin_dir, None, false)?;
    // Distinct Subjective rubrics/ids with identical adapter output must NOT collide in SpecCache!
    let calls = Arc::new(AtomicUsize::new(0));
    let pass_eval = CountingEval { calls: Arc::clone(&calls), escalate: false, fail_err: false };
    let subj_cache = SpecCache::open(tmp.path().join("cache_subj"))?;
    let subj_runner = ProbeRunner::new(subj_cache.clone(), &ws).with_probes_dir(&probes_dir).with_sandbox_enabled(false);
    let r_subj = subj_runner.run(&esc_spec, Some(&pass_eval)).await?;
    assert!(r_subj.all_passed() && r_subj.cache_hits == 0);
    assert_eq!(calls.load(Ordering::SeqCst), 2, "distinct subjective rubrics/ids must NOT collide in SpecCache");
    // Corrupt one cache file on disk -> SpecCache::get deletes it and returns Ok(None) cleanly!
    let k0 = r_subj.outcomes[0].cache_key.as_deref().unwrap();
    let corrupt_path = subj_cache.path_for(k0);
    fs::write(&corrupt_path, "{truncated-json")?;
    let fresh_cache = SpecCache::open(tmp.path().join("cache_subj"))?;
    assert!(fresh_cache.get(k0)?.is_none(), "corrupt cache entry must be treated as miss");
    assert!(!corrupt_path.exists(), "corrupt cache file must be deleted on read");

    // Escalation redaction check:
    let esc_eval = CountingEval { calls: Arc::new(AtomicUsize::new(0)), escalate: true, fail_err: false };
    let esc_runner = ProbeRunner::new(SpecCache::open(tmp.path().join("cache_esc"))?, &ws).with_probes_dir(&probes_dir).with_sandbox_enabled(false);
    let r_esc = esc_runner.run(&esc_spec, Some(&esc_eval)).await?;
    let priv_o = &r_esc.outcomes[1];
    assert!(priv_o.escalated && priv_o.request_id == "private#1");
    assert!(!priv_o.summary.contains("SECRET_JUDGE_QUESTION") && !priv_o.summary.contains("secret_subj_id"), "summary leaked: {}", priv_o.summary);
    assert_eq!(priv_o.escalation_request_id.as_deref(), Some("secret_subj_id"));
    assert!(priv_o.escalation_prompt.as_deref().is_some_and(|p| p.contains("SECRET_JUDGE_QUESTION") && p.contains("rubric_B")));
    let rep_json = serde_json::to_string(&r_esc)?;
    assert!(!rep_json.contains("secret_subj_id") && !rep_json.contains("rubric_B"), "--json leaked private escalation fields: {rep_json}");

    // Evaluator error on case 1 leaves adapter alive so case 2 + finalize still run!
    let err_eval = CountingEval { calls: Arc::new(AtomicUsize::new(0)), escalate: false, fail_err: true };
    let r_eval_err = esc_runner.run(&esc_spec, Some(&err_eval)).await?;
    assert_eq!(r_eval_err.outcomes.len(), 2, "evaluator error on case 1 must not abort remaining cases");
    assert!(!r_eval_err.outcomes[0].adapter_error && r_eval_err.cleanup_ok, "adapter stayed alive and finalize ran");

    // 3. Distinct RustCheck req.id with identical payload/expected/observed do NOT collide in SpecCache!
    let id_dir = probes_dir.join("id_cache");
    fs::create_dir_all(id_dir.join("public"))?;
    fs::write(id_dir.join("probe.rs"), r####"fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") { println!("{}", r#"{"name":"id_cache","spec_code":"check by id"}"#); return; }
    if a.get(1).map(String::as_str) == Some("--check") {
        if a.get(2).map(String::as_str) == Some("case_a") { println!("ok a"); } else { eprintln!("case_b intentionally fails"); std::process::exit(1); }
    }
}
"####)?;
    fs::write(id_dir.join("public/case_a.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    fs::write(id_dir.join("public/case_b.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    fs::write(id_dir.join("adapter"), "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n r = json.loads(l)\n print(json.dumps({'id': r['id'], 'ok': True, 'output': {'same': 1}}), flush=True)\n if r.get('op') == 'finalize': break\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(id_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let id_spec = load_rust_probe_caged(&id_dir, &bin_dir, None, false)?;
    let id_runner = ProbeRunner::new(SpecCache::open(tmp.path().join("cache_id"))?, &ws).with_probes_dir(&probes_dir).with_sandbox_enabled(false);
    let r_id = id_runner.run(&id_spec, None).await?;
    assert!(r_id.outcomes[0].passed && !r_id.outcomes[1].passed, "case_b must NOT hit case_a's cached pass: {}", r_id.format_summary());
    assert_ne!(r_id.outcomes[0].cache_key, r_id.outcomes[1].cache_key);

    // 4. snapshot_baseline_copy preserves relative in-tree symlinks, skips escaping symlinks, and isolates verify_probe_baseline!
    let nongit_ws = tmp.path().join("nongit_ws");
    fs::create_dir_all(nongit_ws.join("sub"))?;
    fs::write(nongit_ws.join("sub/data.txt"), "BASELINE_V1")?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("sub/data.txt", nongit_ws.join("rel_link.txt"))?;
        std::os::unix::fs::symlink("../../../etc/hosts", nongit_ws.join("escape_link.txt"))?;
    }
    let snap_dir = tmp.path().join("baseline_snap");
    snapshot_baseline_copy(&nongit_ws, &snap_dir)?;
    assert_eq!(fs::read_to_string(snap_dir.join("sub/data.txt"))?, "BASELINE_V1");
    #[cfg(unix)]
    {
        let rel_meta = fs::symlink_metadata(snap_dir.join("rel_link.txt"))?;
        assert!(rel_meta.file_type().is_symlink(), "relative in-tree symlink must be preserved in snapshot");
        assert_eq!(fs::read_to_string(snap_dir.join("rel_link.txt"))?, "BASELINE_V1");
        assert!(fs::symlink_metadata(snap_dir.join("escape_link.txt")).is_err(), "escaping symlink must NOT be copied");
    }
    // Mutate real workspace AFTER snapshot (simulating live Executor edits) and verify baseline run stays isolated & cleans up!
    fs::write(nongit_ws.join("sub/data.txt"), "LIVE_EXECUTOR_EDIT")?;
    let mut nongit_cfg = MochiConfig::for_workspace(&nongit_ws);
    nongit_cfg.sandbox_enabled = false;
    let snap_probe_dir = nongit_cfg.probes_dir().join("snap_iso");
    fs::create_dir_all(snap_probe_dir.join("public"))?;
    fs::write(
        snap_probe_dir.join("probe.rs"),
        r##"use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") { println!("{}", r#"{"name":"snap_iso","spec_code":"baseline snapshot isolation"}"#); }
    else if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); let _ = std::io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"data\":\"BASELINE_V1\"") && obs.contains("\"rel_ok\":true") && obs.contains("\"escape_absent\":true") {
            println!("ok");
        } else { eprintln!("bad snapshot obs: {obs}"); std::process::exit(1); }
    }
}
"##,
    )?;
    fs::write(snap_probe_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{"data":"BASELINE_V1"}}"#)?;
    fs::write(
        snap_probe_dir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, os, pathlib, sys\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({'id':r['id'],'ok':True,'output':{}}),flush=True); break\n data=pathlib.Path('sub/data.txt').read_text().strip()\n rel_ok=os.path.islink('rel_link.txt') and pathlib.Path('rel_link.txt').read_text().strip()=='BASELINE_V1' if os.name=='posix' else True\n escape_absent=not os.path.lexists('escape_link.txt')\n print(json.dumps({'id':r['id'],'ok':True,'output':{'data':data,'rel_ok':rel_ok,'escape_absent':escape_absent}}),flush=True)\n",
    )?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(snap_probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let snap_spec = load_rust_probe_caged(&snap_probe_dir, &bin_dir, None, false)?;
    let exp_s = tmp.path().join("exp_s");
    let bv_snap = verify_probe_baseline(&nongit_cfg, &snap_spec, &exp_s, None, Some(&snap_dir)).await?;
    assert!(bv_snap.protocol_ok && bv_snap.all_deterministic_passed, "baseline snapshot isolation failed: {}", bv_snap.summary);
    assert_eq!(fs::read_dir(&exp_s)?.count(), 0, "verify_probe_baseline must clean up throwaway workspace");

    // 5. verify_probe_baseline flags silent exit(1) in `silent_failures`!
    let sil_dir = probes_dir.join("base_silent");
    fs::create_dir_all(sil_dir.join("public"))?;
    fs::write(sil_dir.join("probe.rs"), "fn main() { let a: Vec<String> = std::env::args().collect(); if a.get(1).map(String::as_str) == Some(\"--describe\") { println!(\"{}\", r#\"{\"name\":\"base_silent\",\"spec_code\":\"x\"}\"#); } else if a.get(1).map(String::as_str) == Some(\"--check\") { std::process::exit(1); } }\n")?;
    fs::write(sil_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    fs::write(sil_dir.join("adapter"), "#!/usr/bin/env python3\nimport json, sys\nfor l in sys.stdin:\n r = json.loads(l)\n print(json.dumps({'id': r['id'], 'ok': True, 'output': {}}), flush=True)\n if r.get('op') == 'finalize': break\n")?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(sil_dir.join("adapter"), fs::Permissions::from_mode(0o755))?; }
    let sil_spec = load_rust_probe_caged(&sil_dir, &bin_dir, None, false)?;
    let bv = verify_probe_baseline(&cfg, &sil_spec, &tmp.path().join("bv_scratch"), None, None).await?;
    assert!(bv.protocol_ok && bv.deterministic_failed == 1);
    assert_eq!(bv.silent_failures, vec!["c1".to_string()], "baseline verification must detect silent exit(1)");
    Ok(())
}

#[tokio::test]
async fn probe_smoke_observed_and_batch_check_catch_panics_and_run_in_parallel() -> Result<()> {
    use mochi::agent_bridge::{AgentBridge, BridgeOp, BridgeRole, call_bridge, check_probe_locally_caged};
    use mochi::config::MochiConfig;
    use mochi::rust_probe::{validate_probe_smoke_observed, validate_rust_probe_purity_caged};
    use serde_json::json;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);
    let probes_dir = cfg.probes_dir();
    let bin_dir = cfg.cache_dir.join("probe_bins");
    fs::create_dir_all(&probes_dir)?;

    // 1. Reproduce html-js-filter v4 bug: panic guarded behind `observed.get("output")` slips past `{}`/`null` purity,
    //    but `validate_probe_smoke_observed` catches exit 101 panic immediately BEFORE publish!
    let panic_dir = probes_dir.join("hidden_panic");
    fs::create_dir_all(panic_dir.join("public"))?;
    fs::create_dir_all(panic_dir.join("private"))?;
    fs::write(
        panic_dir.join("probe.rs"),
        r##"//! @id: hidden-panic
//! @summary: Probe with panic behind output field check
//! @rationale: Verify positive smoke check catches hidden validation panics
//! @stake: 8
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"hidden_panic","spec_code":"observed.output must be sanitized"}"#);
        return;
    }
    if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else { eprintln!("bad json"); std::process::exit(1); };
        let Some(out) = v["observed"].get("output").and_then(|x| x.as_str()) else {
            eprintln!("missing output field");
            std::process::exit(1);
        };
        // Simulates Regex::new("(?<!...)").unwrap() panic only reached on valid-shaped observed JSON!
        if !out.is_empty() {
            panic!("regex parse error: look-around is not supported");
        }
    }
}
"##,
    )?;
    fs::write(panic_dir.join("public/p1.json"), r#"{"action":"filter","payload":{"html":"<b>ok</b>"},"expected":{"clean":true}}"#)?;
    fs::write(panic_dir.join("private/p2.json"), r#"{"action":"filter","payload":{"html":"<i>ok</i>"},"expected":{"clean":true}}"#)?;
    let pan_spec = load_rust_probe_caged(&panic_dir, &bin_dir, None, true)?;
    let pan_bin = pan_spec.probe_binary.as_deref().unwrap();
    // Purity on `{}`/`null` misses it (early return on missing `output` field):
    assert!(validate_rust_probe_purity_caged(pan_bin, &pan_spec, true).await?.is_empty());
    // Positive smoke check catches the hidden exit-101 panic immediately!
    let pan_smoke = validate_probe_smoke_observed(pan_bin, &pan_spec, Some(&json!({"p1": {"output": "<b>ok</b>"}})), true).await?;
    assert!(!pan_smoke.is_empty() && pan_smoke[0].contains("PANICKED"), "must catch hidden validation panic: {pan_smoke:?}");

    // Batch check surfaces `PANIC (exit 101)` explicitly!
    let pan_batch = check_probe_locally_caged(
        &panic_dir, &bin_dir, None,
        Some(r#"{"case_id":"p1","label":"lookbehind_trigger","observed":{"output":"<b>ok</b>"}}"#),
        true, None, Some(&ws), true,
    ).await?;
    assert!(pan_batch.contains("PANIC (exit 101)") && pan_batch.contains("lookbehind_trigger"), "batch must surface panic: {pan_batch}");

    // 2. Clean multi-action Probe verifying `validate_probe_smoke_observed` + `mochi probe check --batch` (NDJSON & JSON array)!
    let multi_dir = probes_dir.join("multi_action");
    fs::create_dir_all(multi_dir.join("public"))?;
    fs::create_dir_all(multi_dir.join("private"))?;
    fs::write(
        multi_dir.join("probe.rs"),
        r##"//! @id: multi-action
//! @summary: Two-action deterministic probe
//! @rationale: Test smoke action coverage and parallel --batch checking
//! @stake: 8
//! @deps: serde_json = "1"
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"multi_action","spec_code":"check filter & count actions"}"#);
        return;
    }
    if a.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else { eprintln!("bad json"); std::process::exit(1); };
        let cid = a.get(2).map(String::as_str).unwrap_or("");
        match cid {
            "f1" | "f2" => {
                let Some(out) = v["observed"].get("output").and_then(|x| x.as_str()) else { eprintln!("missing output"); std::process::exit(1); };
                if out.contains("<script") { eprintln!("script tag found"); std::process::exit(1); }
                println!("clean");
            }
            "cnt1" => {
                let Some(n) = v["observed"].get("count").and_then(|x| x.as_i64()) else { eprintln!("missing count"); std::process::exit(1); };
                if n != 3 { eprintln!("expected count=3, got {n}"); std::process::exit(1); }
                println!("count_ok");
            }
            _ => { eprintln!("unknown case {cid}"); std::process::exit(1); }
        }
    }
}
"##,
    )?;
    fs::write(multi_dir.join("public/f1.json"), r#"{"action":"filter","payload":{},"expected":{}}"#)?;
    fs::write(multi_dir.join("public/cnt1.json"), r#"{"action":"count","payload":{},"expected":{"count":3}}"#)?;
    fs::write(multi_dir.join("public/subj1.json"), r#"{"action":"review","payload":{},"expected":{},"check":{"kind":"subjective","rubric":"looks clean"}}"#)?;
    fs::write(multi_dir.join("private/f2.json"), r#"{"action":"filter","payload":{"x":1},"expected":{}}"#)?;
    let spec = load_rust_probe_caged(&multi_dir, &bin_dir, None, true)?;
    let bin = spec.probe_binary.as_deref().unwrap();

    // Missing smoke_observed -> rejected
    assert!(!validate_probe_smoke_observed(bin, &spec, None, true).await?.is_empty());
    // Missing second action (`count`) -> rejected
    let partial = validate_probe_smoke_observed(bin, &spec, Some(&json!({"f1": {"output": "<p>ok</p>"}})), true).await?;
    assert!(!partial.is_empty() && partial[0].contains("missing coverage for deterministic action `count`"), "got: {partial:?}");
    // Subjective case ID -> rejected
    let subj = validate_probe_smoke_observed(bin, &spec, Some(&json!({"subj1": {}})), true).await?;
    assert!(!subj.is_empty() && subj[0].contains("`subjective`"), "got: {subj:?}");
    // Double-wrapped envelope -> rejected
    let wrapped = validate_probe_smoke_observed(bin, &spec, Some(&json!({"f1": {"id":"f1","ok":true,"output":{"output":"<p>ok</p>"}},"cnt1": {"count": 3}})), true).await?;
    assert!(!wrapped.is_empty() && wrapped[0].contains("Adapter NDJSON response envelope"), "got: {wrapped:?}");
    // Wrong value (contradiction/false reject) -> rejected
    let bad_val = validate_probe_smoke_observed(bin, &spec, Some(&json!({"f1": {"output": "<script>x()</script>"}, "cnt1": {"count": 3}})), true).await?;
    assert!(!bad_val.is_empty() && bad_val[0].contains("script tag found"), "got: {bad_val:?}");
    // Valid coverage of both deterministic actions -> PASS!
    let ok_smoke = validate_probe_smoke_observed(bin, &spec, Some(&json!({"f1": {"output": "<p>safe</p>"}, "cnt1": {"count": 3}})), true).await?;
    assert!(ok_smoke.is_empty(), "valid smoke_observed must pass: {ok_smoke:?}");

    // 3. Batch mode over AgentBridge: NDJSON mixed PASS/FAIL + labels + JSON array + conflict/envelope guards!
    let bridge = AgentBridge::start(&cfg, BridgeRole::Hardener { probes_dir: cfg.probes_dir() }, None, None).await?;
    let ndjson = concat!(
        r#"{"case_id":"f1","label":"safe_html","observed":{"output":"<p>hi</p>"}}"#, "\n",
        r#"{"case_id":"f1","label":"xss_script","observed":{"output":"<script>alert(1)</script>"}}"#, "\n",
        r#"{"case_id":"cnt1","observed":{"count":3}}"#, "\n",
        r#"{"case_id":"f2","label":"priv_safe","observed":{"output":"<div>ok</div>"}}"#, "\n",
    );
    let batch_resp = call_bridge(&bridge.addr_string(), bridge.token(), BridgeOp::ProbeCheck {
        probe_path: multi_dir.clone(), case_id: None, check_input_json: Some(ndjson.into()), batch: true,
    }).await?;
    assert!(batch_resp.ok, "NDJSON batch with mixed pass/fail must exit ok: {}", batch_resp.output);
    assert!(batch_resp.output.contains("#1 [f1] (safe_html) PASS"), "got:\n{}", batch_resp.output);
    assert!(batch_resp.output.contains("#2 [f1] (xss_script) FAIL: script tag found"), "got:\n{}", batch_resp.output);
    assert!(batch_resp.output.contains("#3 [cnt1] PASS"), "got:\n{}", batch_resp.output);
    assert!(batch_resp.output.contains("#4 [f2] (priv_safe) PASS"), "got:\n{}", batch_resp.output);
    assert!(batch_resp.output.contains("Batch: 3/4 passed, 1 failed"), "got:\n{}", batch_resp.output);

    // JSON array input works identically
    let arr_out = check_probe_locally_caged(
        &multi_dir, &bin_dir, None,
        Some(r#"[{"case_id":"cnt1","observed":{"count":3}},{"case_id":"cnt1","observed":{"count":9}}]"#),
        true, None, Some(&ws), true,
    ).await?;
    assert!(arr_out.contains("Batch: 1/2 passed, 1 failed"), "got:\n{arr_out}");

    // Conflicting --batch + --case rejected
    let conflict = check_probe_locally_caged(&multi_dir, &bin_dir, Some("f1"), Some(ndjson), true, None, Some(&ws), true).await;
    assert!(conflict.unwrap_err().to_string().contains("do not pass both `--batch` and `--case`"));

    // Wrapped envelope inside batch item rejected
    let wrap_batch = check_probe_locally_caged(
        &multi_dir, &bin_dir, None,
        Some(r#"{"case_id":"f1","observed":{"id":"f1","ok":true,"output":{"output":"hi"}}}"#),
        true, None, Some(&ws), true,
    ).await;
    assert!(wrap_batch.unwrap_err().to_string().contains("Adapter NDJSON response envelope"));
    Ok(())
}

#[tokio::test]
async fn purity_argv_and_dispatch_checks_ignore_case_ids_and_quoted_cli_strings() -> Result<()> {
    use mochi::rust_probe::validate_rust_probe_purity_caged;
    let tmp = tempdir()?;
    let bin_dir = tmp.path().join("bins");

    // Case ID ending in `-usage` and failure stderr quoting `usage:`, `--input`, `--req`, `unknown command`, `missing case`
    // MUST NOT false-trigger CLI argv-mismatch or case-dispatch rejection!
    let ok_dir = tmp.path().join("cli_usage_probe");
    fs::create_dir_all(ok_dir.join("public"))?;
    fs::write(ok_dir.join("probe.rs"), r##"//! @deps: serde_json = "1"
use serde_json::Value;
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"cli_usage_probe","spec_code":"validates CLI usage stderr"}"#);
        return;
    }
    let cid = args.get(2).map(String::as_str).unwrap_or("");
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let v: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
    if v["observed"]["ok"].as_bool() == Some(true) { return; }
    eprintln!("case {cid}: FAIL: expected stderr 'usage: tool --input <file> --req <id>' or 'unknown command' / 'missing case'");
    std::process::exit(1);
}
"##)?;
    fs::write(ok_dir.join("public/public-encode-usage.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    let ok_spec = load_rust_probe_caged(&ok_dir, &bin_dir, None, false)?;
    let ok_errs = validate_rust_probe_purity_caged(ok_spec.probe_binary.as_ref().unwrap(), &ok_spec, false).await?;
    assert!(ok_errs.is_empty(), "case ID ending in `-usage` and diagnostic quoting CLI flags must NOT false-trigger: {ok_errs:?}");

    // Genuine line-anchored `usage:` argv rejection MUST still be caught!
    let bad_dir = tmp.path().join("bad_argv_probe");
    fs::create_dir_all(bad_dir.join("public"))?;
    fs::write(bad_dir.join("probe.rs"), r##"//! @deps: serde_json = "1"
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"bad_argv_probe","spec_code":"broken argv"}"#);
        return;
    }
    eprintln!("usage: bad_argv_probe --describe | --run");
    std::process::exit(1);
}
"##)?;
    fs::write(bad_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;
    let bad_spec = load_rust_probe_caged(&bad_dir, &bin_dir, None, false)?;
    let bad_errs = validate_rust_probe_purity_caged(bad_spec.probe_binary.as_ref().unwrap(), &bad_spec, false).await?;
    assert!(bad_errs.iter().any(|e| e.contains("rejected Mochi's")), "genuine line-anchored usage rejection must still be caught: {bad_errs:?}");
    Ok(())
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_root_uncaged_cap_drop_blocks_private_cases_without_ro_false_positives() -> Result<()> {
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::run_bash_sandboxed_ms;
    // Only enforceable when running as root (uid 0, e.g. inside Harbor Docker containers).
    if unsafe { libc::geteuid() } != 0 {
        return Ok(());
    }
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data = tmp.path().join("data");
    let probes = data.join("probes");
    let pdir = probes.join("demo");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(pdir.join("public"))?;
    fs::create_dir_all(pdir.join("private"))?;
    fs::write(pdir.join("public/pub.json"), r#"{"action":"a","payload":{},"expected":{"v":1}}"#)?;
    fs::write(pdir.join("private/secret.json"), r#"{"action":"a","payload":{"k":9},"expected":{"v":9}}"#)?;

    let exec_pol = SandboxPolicy::disabled(&ws)
        .with_probes_public_only(probes);
    // 1. Executor (--no-sandbox) CAN read public/ and write workspace, with ZERO false RO violations!
    let ok_pub = run_bash_sandboxed_ms(&ws, &format!("cat '{}/public/pub.json' && echo hi > out.txt", pdir.display()), 5_000, 10, &exec_pol, None).await?;
    assert_eq!(ok_pub.exit_code, Some(0), "Executor must read public/ and write ws: {:?}", ok_pub);
    assert!(!ok_pub.sandbox_denied && ok_pub.stdout.contains("\"v\":1"));

    // 2. Executor (--no-sandbox) gets kernel EACCES on private/ ls, cat, and chmod!
    let ls_priv = run_bash_sandboxed_ms(&ws, &format!("ls '{}/private'", pdir.display()), 5_000, 10, &exec_pol, None).await?;
    assert_ne!(ls_priv.exit_code, Some(0), "ls private/ must fail with EACCES: {:?}", ls_priv);
    assert!(ls_priv.stderr.contains("Permission denied"), "got: {:?}", ls_priv);

    let cat_priv = run_bash_sandboxed_ms(&ws, &format!("cat '{}/private/secret.json'", pdir.display()), 5_000, 10, &exec_pol, None).await?;
    assert_ne!(cat_priv.exit_code, Some(0), "cat private/secret.json must fail: {:?}", cat_priv);
    assert!(!cat_priv.stdout.contains("\"k\":9"));

    let chmod_priv = run_bash_sandboxed_ms(&ws, &format!("chmod 755 '{}/private'", pdir.display()), 5_000, 10, &exec_pol, None).await?;
    assert_ne!(chmod_priv.exit_code, Some(0), "chmod private/ must fail with EPERM: {:?}", chmod_priv);

    // 3. Specifier/Hardener (no probes_public_only) KEEP CAP_DAC_OVERRIDE and can read & write private/ freely!
    let spec_pol = SandboxPolicy::disabled(&ws);
    let spec_rw = run_bash_sandboxed_ms(&ws, &format!("cat '{}/private/secret.json' && echo '{{\"action\":\"a\",\"payload\":{{\"k\":2}},\"expected\":{{\"v\":2}}}}' > '{}/private/new.json'", pdir.display(), pdir.display()), 5_000, 10, &spec_pol, None).await?;
    assert_eq!(spec_rw.exit_code, Some(0), "Specifier must read/write sealed private/: {:?}", spec_rw);
    assert!(spec_rw.stdout.contains("\"k\":9"));

    // 4. Newly created root-owned 0644 file inside sealed private/ is STILL unreadable by Executor!
    let cat_new = run_bash_sandboxed_ms(&ws, &format!("cat '{}/private/new.json'", pdir.display()), 5_000, 10, &exec_pol, None).await?;
    assert_ne!(cat_new.exit_code, Some(0), "newly created file inside private/ must stay unreadable to Executor: {:?}", cat_new);
    assert!(!cat_new.stdout.contains("\"k\":2"));
    Ok(())
}
