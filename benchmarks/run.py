#!/usr/bin/env python3
"""Unified Harbor benchmark runner for Mochi.

All benchmarks run the exact same compiled `mochi` Rust binary on one unified engine
(Harbor `>=0.28`) with cached Linux binary upload, code-hash-keyed cross-day resume,
and full telemetry + paid-counterpart theoretical cost reporting.

Benchmarks:
  - tbench            Terminal-Bench 4.1 (`terminal-bench/terminal-bench@4.1.0`, 66 tasks)
  - tbench-cpu        Terminal-Bench CPU-only (`terminal-bench/terminal-bench-cpu-only`, 63 tasks)
  - featurebench-lite FeatureBench Lite (`featurebench/featurebench-lite`, 30 tasks)
  - skillsbench       SkillsBench (`benchflow/skillsbench`, 87 tasks)
  - gaia              GAIA (`gaia/gaia`, 165 tasks)
  - cve-bench-hard    CVE-Bench Hard (reach goal, 20 web-exploitation tasks via `--path` / `MOCHI_CVE_BENCH_HARD_PATH` or `--dataset`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
CACHE_DIR = BENCH_DIR / "cache"
BIN_CACHE_DIR = CACHE_DIR / "bin"
DATASETS_DIR = BENCH_DIR / "datasets"
RESULTS_DIR = BENCH_DIR / "results"
ADAPTER_SPEC = "benchmarks.adapters.harbor_mochi:MochiHarborAdapter"

BENCHMARKS: dict[str, tuple[str | None, str]] = {
    "tbench": ("terminal-bench/terminal-bench@4.1.0", "Terminal-Bench 4.1 (66 tasks, RewardKit-hardened)"),
    "tbench-cpu": ("terminal-bench/terminal-bench-cpu-only", "Terminal-Bench CPU-only subset (63 tasks)"),
    "featurebench-lite": ("featurebench/featurebench-lite", "FeatureBench Lite (30 end-to-end feature tasks)"),
    "skillsbench": ("benchflow/skillsbench", "SkillsBench (87 multi-domain workflow + skill tasks)"),
    "gaia": ("gaia/gaia", "GAIA (165 web-research, file & multimodal tasks)"),
    "cve-bench-hard": (
        None,
        "CVE-Bench Hard — reach goal (20 vulnerability-isolated web-exploitation tasks; local `--path` / `MOCHI_CVE_BENCH_HARD_PATH` or `--dataset`)",
    ),
}


def compute_binary_hash() -> str:
    """Deterministic SHA-256 over compiled `mochi` Rust binary inputs (excludes Python Harbor adapter)."""
    h = hashlib.sha256()
    paths: list[Path] = [
        ROOT / "Cargo.toml",
        ROOT / "Cargo.lock",
        ROOT / "scripts" / "setup-opentui.sh",
    ]
    for sub, pattern in [("src", "*.rs"), ("clone", "*")]:
        sub_dir = ROOT / sub
        if sub_dir.is_dir():
            paths.extend(sorted(p for p in sub_dir.rglob(pattern) if p.is_file() and ".venv" not in p.parts))
    for p in paths:
        if p.is_file():
            h.update(str(p.relative_to(ROOT)).encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def compute_code_hash() -> str:
    """Deterministic SHA-256 over Mochi Rust source, Cargo lock, embedded Clone scripts, OpenTUI setup, and Harbor adapter."""
    h = hashlib.sha256()
    h.update(compute_binary_hash().encode("utf-8"))
    adapter = BENCH_DIR / "adapters" / "harbor_mochi.py"
    if adapter.is_file():
        h.update(b"\0harbor_mochi.py\0")
        h.update(adapter.read_bytes())
    return h.hexdigest()


def ensure_linux_binary(code_hash: str, target_arch: str = "amd64") -> Path:
    """Build & cache ONE Linux release `mochi` binary via Docker for fast Harbor upload.

    Defaults to `linux/amd64` because Harbor benchmark container images (Terminal-Bench,
    FeatureBench, SkillsBench) are published as `linux/amd64` (run via Rosetta on Apple Silicon).
    """
    arch = target_arch.lower()
    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = BIN_CACHE_DIR / f"mochi-linux-{arch}-{code_hash[:12]}"
    if cached.is_file():
        return cached

    # Prune older cached binaries for this arch so only one lives on disk.
    for old in BIN_CACHE_DIR.glob(f"mochi-linux-{arch}-*"):
        if old != cached:
            old.unlink(missing_ok=True)

    print(f"Building cached Linux/{arch} release binary `{cached.name}` via rust:1-slim-bookworm...", flush=True)
    cargo_vol = "mochi-bench-cargo-cache"
    target_vol = f"mochi-bench-target-cache-{arch}"
    build_cmd = [
        "docker", "run", "--rm",
        "--platform", f"linux/{arch}",
        "-v", f"{ROOT}:/src:ro",
        "-v", f"{BIN_CACHE_DIR}:/out",
        "-v", f"{cargo_vol}:/usr/local/cargo/registry",
        "-v", f"{target_vol}:/build/target",
        "-e", "CARGO_TARGET_DIR=/build/target",
        "rust:1-slim-bookworm",
        "bash", "-c",
        (
            "set -euo pipefail; "
            "export PATH=\"/usr/local/cargo/bin:$PATH\"; "
            "apt-get update -qq && apt-get install -y -qq --no-install-recommends pkg-config libssl-dev g++ curl unzip >/dev/null; "
            "rm -rf /build/src && mkdir -p /build/src && cp -a /src/Cargo.toml /src/Cargo.lock /src/src /src/clone /src/scripts /build/src/; "
            "bash /build/src/scripts/setup-opentui.sh --prebuilt; "
            "export OPENTUI_LIB_DIR=/build/src/.opentui-lib; "
            "cd /build/src && cargo build --release --locked --bin mochi; "
            f"cp /build/target/release/mochi /out/{cached.name}.tmp && chmod +x /out/{cached.name}.tmp "
            f"&& mv /out/{cached.name}.tmp /out/{cached.name}"
        ),
    ]
    res = subprocess.run(build_cmd, cwd=str(ROOT))
    if res.returncode != 0 or not cached.is_file():
        raise RuntimeError("Failed to build cached Linux `mochi` binary via Docker.")
    return cached


def ensure_linux_rust_bundle(target_arch: str = "amd64") -> Path:
    """Package & cache ONE minimal glibc-2.17 `rustc`+`cargo` tarball from `rust:1-slim-bookworm`."""
    arch = target_arch.lower()
    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = BIN_CACHE_DIR / f"rust-minimal-linux-{arch}.tar.gz"
    if cached.is_file():
        return cached
    print(f"Caching minimal Linux/{arch} Rust toolchain `{cached.name}` from rust:1-slim-bookworm...", flush=True)
    res = subprocess.run(
        [
            "docker", "run", "--rm", "--platform", f"linux/{arch}",
            "-v", f"{BIN_CACHE_DIR}:/out", "rust:1-slim-bookworm", "bash", "-c",
            (
                "set -euo pipefail; "
                "TC=$(echo /usr/local/rustup/toolchains/* | awk '{print $1}'); "
                f"tar -C \"$TC\" -czf /out/{cached.name}.tmp bin/rustc bin/cargo lib libexec; "
                f"mv /out/{cached.name}.tmp /out/{cached.name}"
            ),
        ],
        cwd=str(ROOT),
    )
    if res.returncode != 0 or not cached.is_file():
        raise RuntimeError("Failed to package cached Linux Rust toolchain bundle via Docker.")
    return cached


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-")[:48] or "run"


def find_completed_tasks(job_dir: Path, required_trials: int = 1) -> set[str]:
    """Return task names in `job_dir` that already have at least `required_trials` valid, non-error verifier results."""
    counts: dict[str, int] = {}
    if not job_dir.is_dir():
        return set()
    for res_file in job_dir.rglob("result.json"):
        if res_file.parent == job_dir:
            continue
        try:
            d = json.loads(res_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        task_name = d.get("task_name")
        exc = d.get("exception_info")
        vr = d.get("verifier_result")
        if task_name and not exc and vr is not None:
            key = str(task_name)
            counts[key] = counts.get(key, 0) + 1
    return {t for t, c in counts.items() if c >= max(1, required_trials)}


def _strip_provider_prefix(model: str) -> str:
    for pfx in ("openrouter:", "opencode:", "freellmapi:"):
        if model.startswith(pfx):
            return model[len(pfx):]
    return model


def fetch_paid_pricing(models: set[str]) -> dict[str, dict[str, float]]:
    """Fetch live OpenRouter pricing for models (stripping provider prefixes and `:free`)."""
    out: dict[str, dict[str, float]] = {}
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": "mochi-bench"})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw_bytes = r.read(16 * 1024 * 1024)
            catalog = {m["id"]: m.get("pricing") or {} for m in json.loads(raw_bytes.decode("utf-8")).get("data", []) if "id" in m}
    except Exception:
        return out
    for m in models:
        bare = _strip_provider_prefix(m)
        paid = bare[:-5] if bare.endswith(":free") else bare
        p = catalog.get(paid) or catalog.get(bare) or catalog.get(m)
        if not p:
            continue
        inp = float(p.get("prompt") or 0.0)
        out_p = float(p.get("completion") or 0.0)
        cache_p = float(p.get("input_cache_read") or (inp * 0.25))
        out[m] = {"paid_model": paid, "input": inp, "cache_read": cache_p, "output": out_p}
    return out


def summarize_job(bench: str, dataset: str, job_dir: Path, code_hash: str) -> dict[str, Any]:
    """Aggregate Harbor trial `result.json` + `agent/system.jsonl` into summary JSON/MD (streaming, O(1) call memory)."""
    trials: list[dict[str, Any]] = []
    models_seen: set[str] = set()
    by_role: dict[str, dict[str, Any]] = {}
    by_model_tokens: dict[str, list[int]] = {}  # model -> [input, cached, output]

    for res_file in sorted(job_dir.rglob("result.json")):
        if res_file.parent == job_dir:
            continue
        try:
            d = json.loads(res_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        vr = d.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        reward = float(rewards.get("reward", 0.0)) if isinstance(rewards, dict) and "reward" in rewards else (
            float(next(iter(rewards.values()), 0.0)) if isinstance(rewards, dict) and rewards else 0.0
        )
        log_path = res_file.parent / "agent" / "system.jsonl"
        m: dict[str, Any] = {}
        if log_path.is_file():
            try:
                with log_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        kind = ev.get("event")
                        if kind == "run_summary":
                            m = ev
                        elif kind == "llm_call":
                            model_id = str(ev.get("model") or "")
                            if model_id:
                                models_seen.add(model_id)
                            role = str(ev.get("session") or "unknown")
                            e = by_role.setdefault(role, {"calls": 0, "failed": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "latency_ms": 0})
                            e["calls"] += 1
                            if ev.get("error"):
                                e["failed"] += 1
                            inp = int(ev.get("input_tokens") or 0)
                            cac = int(ev.get("cached_tokens") or 0)
                            out_t = int(ev.get("output_tokens") or 0)
                            e["input_tokens"] += inp
                            e["cached_tokens"] += cac
                            e["output_tokens"] += out_t
                            e["reasoning_tokens"] += int(ev.get("reasoning_tokens") or 0)
                            e["latency_ms"] += int(ev.get("latency_ms") or 0)
                            if model_id:
                                acc = by_model_tokens.setdefault(model_id, [0, 0, 0])
                                acc[0] += inp
                                acc[1] += cac
                                acc[2] += out_t
            except OSError:
                pass
        timings = m.get("timings") or {}
        if m.get("model"):
            models_seen.add(str(m["model"]))
        wall_ms = int(timings.get("wall_ms") or round(float(m.get("wall_sec") or 0.0) * 1000))
        llm_wait_ms = int(timings.get("llm_wait_ms") or 0)
        local_overhead_ms = int(timings.get("local_overhead_ms") or 0)
        trials.append({
            "task": d.get("task_name", res_file.parent.name),
            "passed": reward >= 1.0 and not d.get("exception_info"),
            "reward": reward,
            "exception": (d.get("exception_info") or {}).get("exception_type") if isinstance(d.get("exception_info"), dict) else None,
            "outcome": m.get("outcome"),
            "input_tokens": int(m.get("input_tokens") or 0),
            "cached_tokens": int(m.get("cached_tokens") or 0),
            "output_tokens": int(m.get("output_tokens") or 0),
            "reasoning_tokens": int(m.get("reasoning_tokens") or 0),
            "prefix_breaks": int(m.get("prefix_breaks") or 0),
            "wall_ms": wall_ms,
            "llm_wait_ms": llm_wait_ms,
            "local_overhead_ms": local_overhead_ms,
            "peak_rss_mb": float((m.get("resources") or {}).get("self_peak_rss_mb") or 0.0),
        })

    pricing = fetch_paid_pricing(models_seen)
    theo_cost = 0.0
    nocache_cost = 0.0
    for model_id, (inp, cac, out_t) in by_model_tokens.items():
        p = pricing.get(model_id)
        if not p:
            continue
        theo_cost += max(0, inp - cac) * p["input"] + cac * p["cache_read"] + out_t * p["output"]
        nocache_cost += inp * p["input"] + out_t * p["output"]

    n = len(trials)
    passed = sum(1 for t in trials if t["passed"])
    tot_in = sum(t["input_tokens"] for t in trials)
    tot_cac = sum(t["cached_tokens"] for t in trials)
    tot_out = sum(t["output_tokens"] for t in trials)
    tot_reas = sum(t["reasoning_tokens"] for t in trials)
    avg_wall_s = (sum(t["wall_ms"] for t in trials) / n / 1000.0) if n else 0.0
    avg_local_s = (sum(t["local_overhead_ms"] for t in trials) / n / 1000.0) if n else 0.0
    peak_rss = max((t["peak_rss_mb"] for t in trials), default=0.0)
    summary = {
        "benchmark": bench, "dataset": dataset, "code_hash": code_hash[:12],
        "tasks_total": n, "passed": passed, "pass_rate_pct": round(100.0 * passed / n, 1) if n else 0.0,
        "mean_reward": round(sum(t["reward"] for t in trials) / n, 4) if n else 0.0,
        "input_tokens": tot_in, "cached_tokens": tot_cac, "output_tokens": tot_out, "reasoning_tokens": tot_reas,
        "cache_hit_pct": round(100.0 * tot_cac / tot_in, 2) if tot_in else 0.0,
        "prefix_breaks": sum(t["prefix_breaks"] for t in trials),
        "theoretical_paid_cost_usd": round(theo_cost, 4),
        "no_cache_paid_cost_usd": round(nocache_cost, 4),
        "avg_wall_s": round(avg_wall_s, 2), "avg_local_overhead_s": round(avg_local_s, 2),
        "peak_mochi_rss_mb": round(peak_rss, 1),
        "by_role": by_role,
        "trials": trials,
    }
    (job_dir / "mochi_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = [
        f"# Mochi Benchmark Summary: `{bench}` ({dataset})",
        f"- **Score:** `{passed}/{n}` passed (`{summary['pass_rate_pct']}%`, mean reward `{summary['mean_reward']}`)",
        f"- **Tokens / Cache:** in=`{tot_in:,}` cached=`{tot_cac:,}` (`{summary['cache_hit_pct']}%`) out=`{tot_out:,}` reasoning=`{tot_reas:,}` prefix_breaks=`{summary['prefix_breaks']}`",
        f"- **Theoretical Paid Cost:** `${summary['theoretical_paid_cost_usd']:.4f}` (vs `${summary['no_cache_paid_cost_usd']:.4f}` without cache)",
        f"- **Speed & RAM:** avg wall `{avg_wall_s:.1f}s` | avg Mochi local overhead `{avg_local_s:.2f}s` | peak Mochi RSS `{peak_rss:.1f} MB`",
    ]
    if by_role:
        md.append("")
        md.append("| Role | Calls | Failed | Input | Cached | Cache % | Output | Latency |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for role, stats in sorted(by_role.items()):
            r_in = stats["input_tokens"]
            r_cac = stats["cached_tokens"]
            r_pct = (100.0 * r_cac / r_in) if r_in else 0.0
            md.append(
                f"| `{role}` | {stats['calls']} | {stats['failed']} | {r_in:,} | {r_cac:,} | {r_pct:.1f}% | {stats['output_tokens']:,} | {stats['latency_ms']/1000.0:.1f}s |"
            )
    (job_dir / "mochi_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)
    return summary


def _task_filter_patterns(name: str) -> list[str]:
    """Match both bare task names (local/legacy datasets) and `org/task` package names."""
    if "/" in name or "*" in name:
        return [name]
    return [name, f"*/{name}"]


def resolve_dataset_source(bench: str | None, dataset_arg: str | None, path_arg: str | None) -> tuple[str | None, Path | None, str]:
    """Resolve `(harbor_dataset, local_path, display_label)` with fail-closed checks for local-only benchmarks."""
    if path_arg and dataset_arg:
        raise SystemExit("Pass either `--dataset` or `--path`, not both.")
    if path_arg:
        p = Path(path_arg).expanduser().resolve()
        return None, p, f"local:{p}"
    if dataset_arg:
        return dataset_arg, None, dataset_arg
    assert bench is not None
    default_ds = BENCHMARKS[bench][0]
    if default_ds is not None:
        return default_ds, None, default_ds

    # Local-only / not-yet-published Harbor benchmark (e.g., `cve-bench-hard`).
    env_var = f"MOCHI_{bench.upper().replace('-', '_')}_PATH"
    env_path = os.environ.get(env_var, "").strip()
    candidate = Path(env_path).expanduser().resolve() if env_path else (DATASETS_DIR / bench)
    return None, candidate, f"local:{candidate}"


def build_harbor_cmd(
    dataset: str | None, local_path: Path | None, model: str, sandbox: str, k: int, concurrency: int,
    limit: int | None, jobs_dir: Path, job_name: str, task: str | None, exclude: set[str],
) -> list[str]:
    if model.startswith(("openrouter/", "opencode/", "freellmapi/", "openrouter:", "opencode:", "freellmapi:")):
        harbor_model = model.replace(":", "/", 1) if model.startswith(("openrouter:", "opencode:", "freellmapi:")) else model
    else:
        harbor_model = f"openrouter/{model}"
    cmd = ["uvx", "--from", "harbor", "harbor", "run"]
    if local_path is not None:
        cmd.extend(["-p", str(local_path)])
    elif dataset is not None:
        cmd.extend(["-d", dataset])
    else:
        raise ValueError("Either `dataset` or `local_path` must be set.")
    cmd.extend([
        "-a", ADAPTER_SPEC,
        "-m", harbor_model,
        "-k", str(k),
        "-n", str(concurrency),
        "--env", sandbox,
        "-o", str(jobs_dir),
        "--job-name", job_name,
    ])
    if limit is not None:
        cmd.extend(["-l", str(limit)])
    if task:
        for pat in _task_filter_patterns(task):
            cmd.extend(["-i", pat])
    for ex in sorted(exclude):
        for pat in _task_filter_patterns(ex):
            cmd.extend(["-x", pat])
    return cmd


def require_docker_if_local(sandbox: str) -> None:
    if sandbox != "docker":
        return
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise RuntimeError("Docker daemon is not running. Start Docker or pass `--sandbox modal|daytona`.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Harbor benchmark runner for Mochi")
    p.add_argument("--bench", choices=sorted(BENCHMARKS), default=None, help="Named benchmark to run")
    p.add_argument("--dataset", default=None, help="Custom Harbor dataset@version override")
    p.add_argument("--path", default=None, help="Local Harbor task or dataset directory (`harbor run -p`)")
    p.add_argument("--list", action="store_true", help="List available benchmarks and exit")
    p.add_argument("--model", default="nvidia/nemotron-3.5-super-vl:free", help="Model spec (e.g. openrouter:<slug>, opencode:<slug>, freellmapi:auto)")
    p.add_argument("--limit", type=int, default=None, help="Maximum number of tasks to run")
    p.add_argument("--task", default=None, help="Run one specific task name")
    p.add_argument("--max-turns", type=int, default=512, help="Mochi per-agent turn budget (0 = unlimited)")
    p.add_argument("-n", "--concurrency", type=int, default=4, help="Concurrent Harbor trials")
    p.add_argument("-k", type=int, default=1, help="Harbor samples/trials per task (default 1; use 5 for leaderboard)")
    p.add_argument("--sandbox", default="docker", choices=["docker", "daytona", "modal"], help="Harbor sandbox backend")
    p.add_argument("--job-name", default=None, help="Explicit Harbor job name (defaults to code-hash-keyed name for safe resume)")
    p.add_argument("--no-resume", action="store_true", help="Do not skip tasks already completed in this code-hash job dir")
    p.add_argument("--no-prebuilt", action="store_true", help="Skip local Docker binary build (build from git inside Harbor sandbox)")
    p.add_argument("--no-web", action="store_true", help="Disable web research inside Mochi (only for officially offline benchmarks)")
    p.add_argument("--skills-mode", choices=["default", "with", "without"], default="default", help="For SkillsBench paired eval: `with` mirrors task skills into Mochi, `without` keeps isolated baseline")
    p.add_argument("--report", action="store_true", help="Only regenerate summary report for the matching job dir")
    p.add_argument("--dry-run", action="store_true", help="Print resolved Harbor command without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        print("Available Mochi benchmarks (all powered by Harbor):")
        for k, (ds, desc) in BENCHMARKS.items():
            src = ds if ds is not None else f"<local: --path / MOCHI_{k.upper().replace('-', '_')}_PATH>"
            print(f"  {k:18s} -> {src:44s} | {desc}")
        return 0
    if not args.bench and not args.dataset and not args.path:
        raise SystemExit("Specify `--bench <name>` (see `--list`), `--dataset <harbor-slug>`, or `--path <dir>`.")
    if not shutil.which("uvx"):
        raise RuntimeError("`uvx` (from uv) is required to run Harbor.")

    bench_name = args.bench or _slug(args.dataset or Path(args.path).name)
    dataset, local_path, source_label = resolve_dataset_source(args.bench, args.dataset, args.path)
    code_hash = compute_code_hash()
    jobs_dir = RESULTS_DIR / bench_name
    job_name = args.job_name or f"{bench_name}__{_slug(args.model)}__{code_hash[:10]}"
    job_dir = jobs_dir / job_name

    if args.report:
        if not job_dir.is_dir():
            raise SystemExit(f"Job directory not found: {job_dir}")
        summarize_job(bench_name, source_label, job_dir, code_hash)
        return 0

    completed = set() if args.no_resume else find_completed_tasks(job_dir, args.k)
    cmd = build_harbor_cmd(dataset, local_path, args.model, args.sandbox, args.k, args.concurrency, args.limit, jobs_dir, job_name, args.task, completed)
    if args.dry_run:
        print(f"Benchmark: {bench_name} ({source_label})")
        if local_path is not None and not local_path.exists():
            env_var = f"MOCHI_{bench_name.upper().replace('-', '_')}_PATH"
            print(f"Note:      local dataset path `{local_path}` does not exist yet — provide `--path <dir>`, set `{env_var}`, or pass `--dataset <harbor-slug>`.")
        print(f"Code hash: {code_hash[:12]} | Job dir: {job_dir} | Resuming past: {len(completed)} completed task(s)")
        print("Command:  ", " ".join(cmd))
        return 0

    if local_path is not None and not local_path.exists():
        env_var = f"MOCHI_{bench_name.upper().replace('-', '_')}_PATH"
        raise SystemExit(
            f"Local benchmark dataset not found at `{local_path}`.\n"
            f"Place Harbor-formatted `{bench_name}` tasks there, pass `--path <dir>`, "
            f"set `{env_var}=<dir>`, or pass `--dataset <harbor-slug>` once published on Harbor Hub."
        )

    jobs_dir.mkdir(parents=True, exist_ok=True)
    require_docker_if_local(args.sandbox)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    env["MOCHI_MAX_TURNS"] = str(args.max_turns)
    if args.no_web:
        env["MOCHI_BENCH_NO_WEB"] = "1"
    if args.skills_mode != "default":
        env["MOCHI_BENCH_SKILLS_MODE"] = args.skills_mode
    if not args.no_prebuilt and args.sandbox == "docker":
        if not env.get("MOCHI_BIN_PATH"):
            env["MOCHI_BIN_PATH"] = str(ensure_linux_binary(compute_binary_hash()))
        if not env.get("MOCHI_RUST_BUNDLE_PATH"):
            env["MOCHI_RUST_BUNDLE_PATH"] = str(ensure_linux_rust_bundle())

    print(f"+ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if job_dir.is_dir():
        summarize_job(bench_name, source_label, job_dir, code_hash)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
