#!/usr/bin/env python3
"""Unified benchmark runner for Mochi (`--mode dev` vs `--mode release`).

Modes:
  - dev:     Fast, cheap ($1-$2) sweep via OpenBench (`groq/openbench`) + local dev_fast suite
             focusing on harness loop turns, KV prompt cache hit %, mark_prunable GC, and $/task.
             Optionally adds a 10-task Terminal-Bench 2.1 smoke slice via Harbor (`--include-tb-smoke`).
  - release: Public README release benchmark suite:
             1) Terminal-Bench 2.1 via Harbor (`-k 5`, Docker/Daytona/Modal)
             2) Qihoo360 Harness-Bench (300 tasks across 6 workflow families via official Docker controller)
             Produces a reproducible Markdown report in `benchmarks/results/release_summary.md`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
sys.path.insert(0, str(ROOT))


def load_yaml_or_json(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
        return yaml.safe_load(raw)
    except ImportError:
        return json.loads(raw)


def ensure_mochi_binary(custom_bin: str | None) -> str:
    if custom_bin:
        return custom_bin
    rel = ROOT / "target" / "release" / "mochi"
    if rel.is_file():
        return str(rel)
    found = shutil.which("mochi")
    if found:
        return found
    raise FileNotFoundError("Mochi binary not found. Run `cargo build --release` or pass --binary.")


def build_harbor_cmd(model: str, sandbox: str, k: int, concurrency: int, limit: int | None) -> list[str]:
    harbor_model = model if model.startswith("openrouter/") else f"openrouter/{model}"
    cmd = [
        "harbor", "run",
        "-d", "terminal-bench/terminal-bench-2-1",
        "--agent-import-path", "benchmarks.adapters.harbor_mochi:MochiHarborAgent",
        "-m", harbor_model,
        "-e", sandbox,
        "-k", str(k),
        "-n", str(concurrency),
    ]
    if limit is not None:
        cmd.extend(["--n-tasks", str(limit)])
    return cmd


def build_openbench_cmd(model: str, eval_name: str, limit: int) -> list[str]:
    ob_model = model if "/" in model else f"openrouter/{model}"
    return ["bench", "eval", eval_name, "--model", ob_model, "--limit", str(limit)]


def build_harnessbench_commands(hb_repo: Path, model: str, suite: str) -> list[list[str]]:
    target = hb_repo / "docker" / "harnesses" / "mochi"
    return [
        ["mkdir", "-p", str(target)],
        ["cp", str(BENCH_DIR / "adapters" / "harness_bench" / "Dockerfile"), str(target / "Dockerfile")],
        ["cp", str(BENCH_DIR / "adapters" / "harness_bench" / "entrypoint.sh"), str(target / "entrypoint.sh")],
        [
            "python3", str(hb_repo / "tools" / "run_benchmark.py"),
            "--harness", "mochi",
            "--model", model,
            "--suite", suite,
        ],
    ]


async def run_dev_local_suite(args: argparse.Namespace) -> dict[str, Any]:
    from benchmarks.adapters.openbench_mochi import MochiOpenBenchAgent

    suite = load_yaml_or_json(BENCH_DIR / "suites" / "dev_fast.json")
    model = args.model or suite.get("default_model", "nvidia/nemotron-3-ultra-550b-a55b:free")
    max_budget = args.max_budget if args.max_budget is not None else float(suite.get("max_budget_usd", 2.0))
    binary = ensure_mochi_binary(args.binary)
    max_turns = args.max_turns if args.max_turns is not None else int(suite.get("max_turns", 512))
    agent = MochiOpenBenchAgent(binary=binary, max_turns=max_turns, timeout_sec=args.task_timeout)

    tasks = suite.get("tasks", [])
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
    if args.limit:
        tasks = tasks[: args.limit]

    if args.dry_run:
        print(f"[DRY-RUN][dev] Suite={suite.get('suite')} | Tasks={len(tasks)} | Model={model} | Budget<=${max_budget:.2f}")
        print(f"  Binary: {binary}")
        for t in tasks:
            print(f"  - {t['id']} ({t['category']})")
        if shutil.which("bench"):
            print("  OpenBench CLI command:", " ".join(build_openbench_cmd(model, args.openbench_eval, args.limit or 15)))
        else:
            print("  OpenBench CLI (`bench`): install via `uv sync --project benchmarks --extra dev` for upstream OpenBench evals")
        if args.include_tb_smoke:
            print("  Harbor TB-2.1 smoke:", " ".join(build_harbor_cmd(model, args.sandbox, 1, args.concurrency, 10)))
        return {"mode": "dev", "dry_run": True, "tasks": len(tasks)}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    spent = 0.0
    budget_lock = asyncio.Lock()

    async def run_one(task: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal spent
        async with sem:
            async with budget_lock:
                if spent >= max_budget:
                    return None
            with tempfile.TemporaryDirectory(prefix=f"mochi-bench-{task['id']}-") as td:
                started = time.monotonic()
                raw = await agent.execute(td, task["prompt"], model)
                metrics = json.loads(raw)
                verify = subprocess.run(task["verify_cmd"], shell=True, cwd=td, capture_output=True, text=True)
                passed = verify.returncode == 0
                verify_err = (verify.stderr or verify.stdout or "").strip()
                if not passed and not verify_err:
                    verify_err = f"verify_cmd failed (exit {verify.returncode})"
                cost = float(metrics.get("cost_usd", 0.0))
                async with budget_lock:
                    spent += cost
                timings = metrics.get("timings") or {}
                res = metrics.get("resources") or {}
                calls = metrics.get("calls") or []
                row = {
                    "id": task["id"],
                    "passed": passed,
                    "outcome": metrics.get("outcome", "unknown"),
                    "turns": metrics.get("turns", 0),
                    "llm_calls": metrics.get("llm_calls", 0),
                    "cache_hit_pct": metrics.get("cache_hit_pct", 0.0),
                    "warm_cache_hit_pct": metrics.get("warm_cache_hit_pct", 0.0),
                    "prefix_breaks": metrics.get("prefix_breaks", 0),
                    "input_tokens": metrics.get("input_tokens", 0),
                    "output_tokens": metrics.get("output_tokens", 0),
                    "self_prunes": metrics.get("self_prunes", 0),
                    "probes": f"{metrics.get('probes_passed', 0)}/{metrics.get('probes_total', 0)}",
                    "cost_usd": cost,
                    "wall_sec": round(time.monotonic() - started, 2),
                    "timings": timings,
                    "resources": res,
                    "calls": calls,
                    "verify_err": "" if passed else verify_err[-400:],
                    "error": metrics.get("error") or metrics.get("stderr_tail") or "",
                }
                status = "PASS" if passed else "FAIL"
                llm_s = timings.get("llm_wait_ms", 0) / 1000.0
                loc_s = timings.get("local_overhead_ms", 0) / 1000.0
                rss = res.get("self_peak_rss_mb", 0.0)
                crss = res.get("children_peak_rss_mb", 0.0)
                print(
                    f"  [{status}] {row['id']:<16} turns={row['turns']:<3} calls={row['llm_calls']:<2} probes={row['probes']} "
                    f"cache={row['cache_hit_pct']:>5.1f}% (warm={row['warm_cache_hit_pct']:>5.1f}% breaks={row['prefix_breaks']}) "
                    f"tok={row['input_tokens']}/{row['output_tokens']} wall={row['wall_sec']}s (llm={llm_s:.1f}s local={loc_s:.1f}s) "
                    f"rss={rss:.1f}/{crss:.1f}MB cost=${cost:.4f}",
                    flush=True,
                )
                if calls:
                    curve = " ".join(f"{c['session'][:4]}:{c['cache_hit_pct']:.0f}%{'!' if c.get('prefix_stable') is False else ''}" for c in calls[:24])
                    print(f"         cache curve: {curve}", flush=True)
                if not passed:
                    why = row["error"] or row["verify_err"] or row["outcome"]
                    print(f"         failure: {why.splitlines()[-1][:140]}", flush=True)
                return row

    print(f"Running {len(tasks)} task(s) in parallel (concurrency={min(args.concurrency, len(tasks))}) on {model}...", flush=True)
    completed = await asyncio.gather(*(run_one(t) for t in tasks))
    rows = [r for r in completed if r is not None]

    summary = summarize_dev(rows, model, spent)
    out_file = RESULTS_DIR / f"dev_{int(time.time())}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Auto-prune old dev result snapshots (keep dev_baseline.json + 5 newest runs).
    old_runs = sorted(RESULTS_DIR.glob("dev_[0-9]*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in old_runs[5:]:
        stale.unlink(missing_ok=True)
    print_dev_diff(summary, RESULTS_DIR / "dev_baseline.json")
    if args.save_baseline:
        (RESULTS_DIR / "dev_baseline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved new dev baseline -> {RESULTS_DIR / 'dev_baseline.json'}")

    if args.include_tb_smoke:
        run_checked(build_harbor_cmd(model, args.sandbox, 1, args.concurrency, 10))
    return summary


def summarize_dev(rows: list[dict[str, Any]], model: str, spent: float) -> dict[str, Any]:
    n = max(len(rows), 1)
    passed = sum(1 for r in rows if r["passed"])
    avg_cache = round(sum(r["cache_hit_pct"] for r in rows) / n, 2)
    avg_turns = round(sum(r["turns"] for r in rows) / n, 2)
    return {
        "mode": "dev",
        "model": model,
        "tasks_run": len(rows),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 1),
        "avg_cache_hit_pct": avg_cache,
        "avg_turns": avg_turns,
        "total_cost_usd": round(spent, 4),
        "rows": rows,
    }


def print_dev_diff(cur: dict[str, Any], baseline_path: Path) -> None:
    print(
        f"\nDEV SUMMARY ({cur['model']}): {cur['passed']}/{cur['tasks_run']} ({cur['pass_rate_pct']}%) | "
        f"avg_cache={cur['avg_cache_hit_pct']}% | avg_turns={cur['avg_turns']} | cost=${cur['total_cost_usd']:.4f}"
    )
    if baseline_path.is_file():
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        dp = cur["pass_rate_pct"] - base.get("pass_rate_pct", 0.0)
        dc = cur["avg_cache_hit_pct"] - base.get("avg_cache_hit_pct", 0.0)
        dt = cur["avg_turns"] - base.get("avg_turns", 0.0)
        print(f"  vs baseline: pass {dp:+.1f}% | cache {dc:+.1f}% | turns {dt:+.2f}")


def run_release(args: argparse.Namespace) -> None:
    model = args.model or "anthropic/claude-sonnet-4"
    harbor_cmd = build_harbor_cmd(model, args.sandbox, args.k, args.concurrency, args.limit)
    hb_repo = Path(args.harness_bench_dir).expanduser().resolve() if args.harness_bench_dir else None
    hb_cmds = build_harnessbench_commands(hb_repo, model, args.hb_suite) if hb_repo else []

    if args.dry_run:
        print(f"[DRY-RUN][release] Model={model} | Sandbox={args.sandbox} | k={args.k}")
        print("  1) Terminal-Bench 2.1 (Harbor):")
        print("    ", " ".join(harbor_cmd))
        print("  2) Qihoo360 Harness-Bench (Docker controller):")
        if hb_cmds:
            for c in hb_cmds:
                print("    ", " ".join(c))
        else:
            print("     Pass --harness-bench-dir <path-to-Qihoo360/harness-bench> to run Harness-Bench")
        return

    if not shutil.which("harbor"):
        raise RuntimeError("`harbor` not found. Install via `uv tool install harbor` or `uv sync --project benchmarks --extra harbor`.")
    run_checked(harbor_cmd)
    if hb_cmds:
        for c in hb_cmds:
            run_checked(c)
    else:
        print("Skipped Harness-Bench (pass --harness-bench-dir <path> to execute alongside Terminal-Bench 2.1).")


def run_checked(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mochi dev/release benchmark runner")
    p.add_argument("--mode", choices=["dev", "release"], required=True)
    p.add_argument("--model", default=None, help="OpenRouter model slug (e.g. anthropic/claude-sonnet-4)")
    p.add_argument("--binary", default=None, help="Path to mochi binary (defaults to target/release/mochi)")
    p.add_argument("--task", default=None, help="Run a single task ID from the dev suite")
    p.add_argument("--max-turns", type=int, default=None, help="Override max turns per agent (0 = unlimited, default 512)")
    p.add_argument("--task-timeout", type=int, default=None, help="Optional per-task timeout in seconds (0 = unlimited)")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks")
    p.add_argument("--max-budget", type=float, default=None, help="Hard USD budget cap for dev sweeps (default $2.00)")
    p.add_argument("--openbench-eval", default="exercism", help="OpenBench eval suite name for dev mode")
    p.add_argument("--include-tb-smoke", action="store_true", help="Also run 10-task Harbor TB-2.1 smoke slice in dev mode")
    p.add_argument("--sandbox", default="docker", choices=["docker", "daytona", "modal"], help="Harbor sandbox backend")
    p.add_argument("-k", type=int, default=5, help="Harbor trials per task in release mode (default 5)")
    p.add_argument("-n", "--concurrency", type=int, default=4, help="Parallel task concurrency")
    p.add_argument("--harness-bench-dir", default=None, help="Local checkout of Qihoo360/harness-bench")
    p.add_argument("--hb-suite", default="general", help="Harness-Bench suite (general | multimodal26 | all)")
    p.add_argument("--save-baseline", action="store_true", help="Save dev run metrics as benchmarks/results/dev_baseline.json")
    p.add_argument("--dry-run", action="store_true", help="Print resolved benchmark commands without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "dev":
        asyncio.run(run_dev_local_suite(args))
    else:
        run_release(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
