#!/usr/bin/env python3
"""Unified benchmark runner for Mochi (`--mode dev` vs `--mode release`).

- dev:     Real OpenBench (`groq/openbench`) Exercism subset via `uvx` (zero self-invented tasks).
           Optionally appends a small Terminal-Bench sample slice via Harbor (`--include-tb-smoke`).
- release: Public README release suite:
           1) Terminal-Bench via Harbor (`uvx --from harbor harbor run ...`)
           2) Qihoo360 Harness-Bench via its official Docker controller (`--harness-bench-dir`).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"


def build_openbench_cmd(model: str, limit: int, languages: str, concurrency: int, max_turns: int) -> list[str]:
    return [
        "uvx", "--python", "3.12", "--from", "openbench", "--with", "mcp<2",
        "python", "-m", "benchmarks.adapters.openbench_mochi",
        "--model", model,
        "--limit", str(limit),
        "--languages", languages,
        "--concurrency", str(concurrency),
        "--max-turns", str(max_turns),
        "--log-dir", str(RESULTS_DIR / "openbench"),
    ]


def build_harbor_cmd(dataset: str, model: str, sandbox: str, k: int, concurrency: int, limit: int | None) -> list[str]:
    harbor_model = model if model.startswith("openrouter/") else f"openrouter/{model}"
    cmd = [
        "uvx", "--from", "harbor", "harbor", "run",
        "-d", dataset,
        "-a", "benchmarks.adapters.harbor_mochi:MochiHarborAdapter",
        "-m", harbor_model,
        "-k", str(k),
        "-n", str(concurrency),
        "--env", sandbox,
        "-o", str(RESULTS_DIR / "harbor"),
    ]
    if limit is not None:
        cmd.extend(["-l", str(limit)])
    return cmd


def build_harnessbench_commands(hb_repo: Path, model: str, suite: str) -> list[list[str]]:
    target = hb_repo / "docker" / "harnesses" / "mochi"
    return [
        ["mkdir", "-p", str(target)],
        ["cp", str(BENCH_DIR / "adapters" / "harness_bench" / "Dockerfile"), str(target / "Dockerfile")],
        ["cp", str(BENCH_DIR / "adapters" / "harness_bench" / "entrypoint.sh"), str(target / "entrypoint.sh")],
        ["python3", str(hb_repo / "tools" / "run_benchmark.py"), "--harness", "mochi", "--model", model, "--suite", suite],
    ]


def run_checked(cmd: list[str], extra_env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    if extra_env:
        env.update(extra_env)
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")


def require_docker_if_local(sandbox: str) -> None:
    if sandbox != "docker":
        return
    r = subprocess.run(["docker", "info"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("Docker daemon is not running. Start Docker Desktop/OrbStack or use `--sandbox daytona|modal`.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mochi dev (OpenBench) / release (Terminal-Bench + Harness-Bench) runner")
    p.add_argument("--mode", choices=["dev", "release"], required=True)
    p.add_argument("--model", default="nvidia/nemotron-3.5-super-vl:free", help="OpenRouter model slug")
    p.add_argument("--limit", type=int, default=None, help="Task limit (dev default: 5; release default: full suite)")
    p.add_argument("--languages", default="python,rust", help="OpenBench Exercism languages (dev mode)")
    p.add_argument("--max-turns", type=int, default=512, help="Mochi per-agent turn budget (0 = unlimited)")
    p.add_argument("-n", "--concurrency", type=int, default=3, help="Concurrent tasks")
    p.add_argument("--include-tb-smoke", action="store_true", help="Also run 5-task Harbor terminal-bench-sample@2.0 in dev mode")
    p.add_argument("--tb-dataset", default="terminal-bench@2.0", help="Harbor Terminal-Bench dataset slug (release mode)")
    p.add_argument("--sandbox", default="docker", choices=["docker", "daytona", "modal"], help="Harbor sandbox backend")
    p.add_argument("-k", type=int, default=5, help="Harbor trials per task in release mode (default 5)")
    p.add_argument("--harness-bench-dir", default=None, help="Local checkout of Qihoo360/harness-bench (release mode)")
    p.add_argument("--hb-suite", default="general", help="Qihoo360 Harness-Bench suite (general | multimodal26 | all)")
    p.add_argument("--dry-run", action="store_true", help="Print resolved benchmark commands without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not shutil.which("uvx"):
        raise RuntimeError("`uvx` (from uv) is required to run OpenBench and Harbor in isolated cached environments.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    extra_env = {"MOCHI_MAX_TURNS": str(args.max_turns)}

    if args.mode == "dev":
        cmds = [build_openbench_cmd(args.model, args.limit or 5, args.languages, args.concurrency, args.max_turns)]
        if args.include_tb_smoke:
            cmds.append(build_harbor_cmd("terminal-bench-sample@2.0", args.model, args.sandbox, 1, args.concurrency, 5))
        if args.dry_run:
            for c in cmds:
                print(" ", " ".join(c))
            return 0
        require_docker_if_local("docker")
        for c in cmds:
            run_checked(c, extra_env)
        return 0

    harbor_cmd = build_harbor_cmd(args.tb_dataset, args.model, args.sandbox, args.k, args.concurrency, args.limit)
    hb_repo = Path(args.harness_bench_dir).expanduser().resolve() if args.harness_bench_dir else None
    hb_cmds = build_harnessbench_commands(hb_repo, args.model, args.hb_suite) if hb_repo else []
    if args.dry_run:
        print("  1) Terminal-Bench (Harbor):", " ".join(harbor_cmd))
        for c in hb_cmds:
            print("  2) Harness-Bench:", " ".join(c))
        return 0
    require_docker_if_local(args.sandbox)
    run_checked(harbor_cmd, extra_env)
    for c in hb_cmds:
        run_checked(c, extra_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
