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
