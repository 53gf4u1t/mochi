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
        adapters_dir.join("math_probe.py"),
        r#"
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
    let cmd = mochi::rust_probe::discover_adapter(ws, "any_ext_probe");
    assert_eq!(cmd, vec!["/usr/bin/env", "python3", &custom_path.display().to_string()]);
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
    use mochi::cache::SpecCache;
    use mochi::probe_runner::ProbeRunner;
    use mochi::rust_probe::load_rust_probe;

    let dir = tempdir()?;
    let ws = dir.path().join("ws");
    let adapters = dir.path().join("adapters");
    let target_file = ws.join("report.txt");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&adapters)?;
    fs::write(&target_file, "WRONG_INITIAL_CONTENT\n")?;

    let probe_src = format!(
        r##"//! @id: disk-check
//! @summary: Verify report.txt on disk contains EXACT_OK
//! @rationale: Disk-inspecting probes must never deadlock on stale FAIL cache hits
//! @context: Adapter returns {{"path": "<file>"}}
//! @stake: 8
use std::io::Read;
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r#"{{"name":"disk_check","requests":[{{"id":"r1","spec_code":"Return {{\"path\": \"report.txt\"}}","action":"check","payload":{{}},"stake":8,"check":{{"kind":"rust_check"}}}}]}}"#);
        return;
    }}
    if args.get(1).map(String::as_str) == Some("--check") {{
        let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
        let txt = std::fs::read_to_string("{}").unwrap_or_default();
        if txt.trim() == "EXACT_OK" {{ println!("ok"); }} else {{ eprintln!("wrong disk content: {{txt}}"); std::process::exit(1); }}
    }}
}}
"##,
        target_file.display()
    );
    let probe_path = dir.path().join("disk_check.rs");
    fs::write(&probe_path, probe_src)?;
    let spec = load_rust_probe(&probe_path, &ws, &dir.path().join("probe_bins"))?;

    // Adapter always returns the EXACT same JSON payload (only the file on disk changes!)
    let adapter = adapters.join("disk_check.py");
    fs::write(
        &adapter,
        "import json, sys\nfor line in sys.stdin:\n r = json.loads(line)\n print(json.dumps({'id': r['id'], 'ok': True, 'output': {'path': 'report.txt'}}), flush=True)\n if r.get('op') == 'finalize': break\n",
    )?;

    let cache = SpecCache::open(dir.path().join("spec_cache"))?;
    let runner = ProbeRunner::new(cache, &ws).with_adapters_dir(&adapters);

    // Run 1: disk file is wrong -> MUST FAIL and MUST NOT cache the failure!
    let rep1 = runner.run(&spec, None).await?;
    assert!(!rep1.all_passed());
    assert_eq!(rep1.cache_hits, 0);

    // Fix the deliverable on disk (Adapter JSON output stays 100% identical!)
    fs::write(&target_file, "EXACT_OK\n")?;

    // Run 2: MUST NOT hit a stale `[FAIL] [CACHED]` entry — MUST re-execute rust_check and PASS!
    let rep2 = runner.run(&spec, None).await?;
    assert!(rep2.all_passed(), "fixed disk deliverable must pass immediately instead of hitting stale FAIL cache: {rep2:?}");
    assert_eq!(rep2.cache_hits, 0);

    // Run 3: now that it PASSED, deterministic PASS caches cleanly!
    let rep3 = runner.run(&spec, None).await?;
    assert!(rep3.all_passed());
    assert_eq!(rep3.cache_hits, 1);
    Ok(())
}
