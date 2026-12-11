"""OpenBench (`groq/openbench`) adapter + single-container shared-resource runner for `mochi`.

Runs real upstream OpenBench Exercism tasks (`lvogel123/exercism` + official test commands)
concurrently inside ONE shared Docker container so all parallel `mochi` processes share a
single `MOCHI_DATA_DIR` (`ragd.sock`, `clone_trainer.lock`, `RustXNG:18991`) and
`MOCHI_CACHE_DIR` (`openrouter_models.json`) while Mochi's own sandbox & SessionStore
isolate each task workspace. Always cleans up its container in `finally:`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, List

from openbench.agents import AgentManager
from openbench.agents.base import BaseCodeAgent
from openbench.utils.cli_commands import (
    format_execution_output,
    generate_env_setup_script,
    read_log_file,
    write_and_execute_script,
    write_prompt_to_file,
)


def current_git_rev() -> str:
    env_rev = os.environ.get("MOCHI_REPO_REV", "").strip()
    if env_rev:
        return env_rev
    r = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


class MochiOpenBenchAdapter(BaseCodeAgent):
    """Plugs the compiled `mochi` Rust binary into OpenBench's `BaseCodeAgent` interface."""

    def __init__(self) -> None:
        super().__init__("mochi")

    async def execute(self, workdir: str, prompt_text: str, model: str) -> str:
        try:
            if not await write_prompt_to_file(prompt_text, "mochi_prompt.txt"):
                return "ERROR: failed to write prompt file"
            env_setup = generate_env_setup_script()
            clean_model = self.resolve_model(model)
            max_turns = os.environ.get("MOCHI_MAX_TURNS", "512")
            script = "\n".join([
                "#!/bin/bash", "set -euo pipefail", env_setup, f"cd {shlex.quote(workdir)}",
                "mkdir -p /mochi-shared/cfg /mochi-shared/data /mochi-shared/cache /tmp/mochi-tmp",
                "export MOCHI_CONFIG_DIR=/mochi-shared/cfg MOCHI_DATA_DIR=/mochi-shared/data MOCHI_CACHE_DIR=/mochi-shared/cache TMPDIR=/tmp/mochi-tmp",
                "PROMPT=\"$(cat /tmp/mochi_prompt.txt)\"",
                f"mochi --workspace {shlex.quote(workdir)} --new run --auto-spec --model {shlex.quote(clean_model)} --max-turns {shlex.quote(max_turns)} --metrics-out /tmp/mochi-metrics.json --task \"$PROMPT\" 2>&1 | tee /tmp/mochi-output.log",
            ])
            result = await write_and_execute_script(script, "mochi_script.sh", timeout=1800)
            logs: List[str] = []
            for path, tag, tail in [("/tmp/mochi-output.log", "MOCHI", 200), ("/tmp/mochi-metrics.json", "MOCHI_METRICS", 4000)]:
                log = await read_log_file(path, tag, tail_lines=tail)
                if log:
                    logs.append(log)
            return format_execution_output(result, logs)
        except Exception as exc:
            return f"ERROR: Failed to run mochi: {exc}"

    def resolve_model(self, state_model: str) -> str:
        return (os.environ.get("MOCHI_DEV_MODEL") or state_model or self.get_default_model()).removeprefix("openrouter/").strip()

    def get_default_model(self) -> str:
        return os.environ.get("MOCHI_DEV_MODEL", "nvidia/nemotron-3.5-super-vl:free")

    def get_description(self) -> str:
        return "Mochi Rust spec-driven harness (Specifier + compiled Rust Probes + Executor)"

    def get_base_packages(self) -> List[str]:
        return ["curl", "git", "ca-certificates", "build-essential", "pkg-config", "libssl-dev"]

    def get_dockerfile_commands(self) -> List[str]:
        repo = os.environ.get("MOCHI_REPO_URL", "https://github.com/53gf4u1t/mochi.git")
        rev = current_git_rev()
        rev_flag = f" --rev {rev}" if rev else ""
        return [f"RUN cargo install --git {repo}{rev_flag} --locked mochi"]

    def get_env_requirements(self) -> List[str]:
        return ["OPENROUTER_API_KEY"]


def register_with_openbench() -> None:
    AgentManager._agents["mochi"] = MochiOpenBenchAdapter


def ensure_docker_image_built() -> str:
    """Build & cache ONE `openbench-mochi:<hash>` image for current HEAD and prune older mochi tags."""
    from openbench.agents.docker_manager import DockerManager
    from openbench.evals.exercism.exercism import TASK_DIR

    DockerManager.generate_eval_files("mochi", TASK_DIR)
    tag = DockerManager.get_container_tag("mochi")
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode != 0:
        print(f"Building & caching single OpenBench image `{tag}`...", flush=True)
        res = subprocess.run(["docker", "build", "-t", tag, str(TASK_DIR)])
        if res.returncode != 0:
            raise RuntimeError(f"docker build failed for {tag} (exit {res.returncode})")
        # Remove older openbench-mochi:* tags so only ONE cached image stays on disk.
        imgs = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", "openbench-mochi"], capture_output=True, text=True).stdout.splitlines()
        for old in imgs:
            if old and old != tag:
                subprocess.run(["docker", "rmi", "-f", old], capture_output=True)
    return tag


def fix_test_cmd(test_cmd: str, language: str) -> str:
    if language.lower() != "python":
        return test_cmd
    fixed = re.sub(r"([a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*)-test\.py", lambda m: m.group(0).replace("-", "_"), test_cmd)
    return re.sub(r"([a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+)(_test\.py)", lambda m: m.group(1).replace("-", "_") + m.group(2), fixed)


def select_balanced_samples(samples: list[Any], languages: list[str], limit: int) -> list[Any]:
    if len(languages) <= 1:
        return samples[:limit]
    by_lang: dict[str, list[Any]] = {l: [] for l in languages}
    for s in samples:
        lang = (s.metadata or {}).get("language", "")
        by_lang.setdefault(lang, []).append(s)
    out: list[Any] = []
    idx = 0
    while len(out) < limit:
        added = False
        for l in languages:
            bucket = by_lang.get(l, [])
            if idx < len(bucket) and len(out) < limit:
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


async def docker_exec(container: str, bash_cmd: str, env: dict[str, str] | None = None, timeout: int = 900) -> tuple[int, str, str]:
    cmd = ["docker", "exec"]
    for k, v in (env or {}).items():
        cmd.extend(["-e", f"{k}={v}"])
    cmd.extend([container, "bash", "-lc", bash_cmd])
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"timeout after {timeout}s"
    return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


async def run_single_container_eval(args: argparse.Namespace) -> dict[str, Any]:
    from openbench.datasets.exercism import get_exercism_dataset

    register_with_openbench()
    tag = ensure_docker_image_built()
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    dataset = list(get_exercism_dataset(languages=langs or None))
    samples = select_balanced_samples(dataset, langs, args.limit)
    model = args.model.removeprefix("openrouter/").strip()
    container = f"mochi-openbench-{os.getpid()}"
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY must be set")

    print(f"Starting ONE shared container `{container}` ({tag}) for {len(samples)} real OpenBench tasks (concurrency={args.concurrency})...", flush=True)
    run_res = subprocess.run(
        ["docker", "run", "-d", "--name", container, "-e", f"OPENROUTER_API_KEY={api_key}", tag, "tail", "-f", "/dev/null"],
        capture_output=True, text=True,
    )
    if run_res.returncode != 0:
        raise RuntimeError(f"docker run failed: {run_res.stderr}")

    peak_container_mem_mb = 0.0
    stop_sampler = asyncio.Event()

    async def sample_container_mem() -> None:
        nonlocal peak_container_mem_mb
        while not stop_sampler.is_set():
            p = await asyncio.create_subprocess_exec(
                "docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await p.communicate()
            txt = out.decode("utf-8", "replace").split("/")[0].strip()
            m = re.match(r"([0-9.]+)\s*([KMG]i?B)", txt)
            if m:
                val, unit = float(m.group(1)), m.group(2)
                mb = val * 1024.0 if unit.startswith("G") else (val / 1024.0 if unit.startswith("K") else val)
                peak_container_mem_mb = max(peak_container_mem_mb, mb)
            try:
                await asyncio.wait_for(stop_sampler.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    try:
        rc, _, err = await docker_exec(
            container,
            "mkdir -p /mochi-shared/cfg /mochi-shared/data /mochi-shared/cache /runs && "
            "[ -d /workspace/.git ] || git clone --depth 1 https://github.com/RooCodeInc/Roo-Code-Evals.git /workspace",
            timeout=180,
        )
        if rc != 0:
            raise RuntimeError(f"failed cloning Roo-Code-Evals inside container: {err}")

        sampler_task = asyncio.create_task(sample_container_mem())
        sem = asyncio.Semaphore(max(1, args.concurrency))
        sweep_t0 = time.monotonic()

        async def run_sample(sample: Any) -> dict[str, Any]:
            async with sem:
                meta = sample.metadata or {}
                lang = meta["language"]
                tname = meta["task_name"]
                sid = sample.id
                slug = sid.replace("/", "__")
                task_dir = f"/runs/{lang}/{tname}"
                prompt_file = f"/tmp/prompt-{slug}.txt"
                metrics_file = f"/tmp/metrics-{slug}.json"
                # Copy exercise into its own git repo inside the SAME shared container (prevents .git/index.lock races)
                prep = (
                    f"rm -rf {shlex.quote(task_dir)} && mkdir -p {shlex.quote(os.path.dirname(task_dir))} && "
                    f"cp -a /workspace/{shlex.quote(lang)}/{shlex.quote(tname)} {shlex.quote(task_dir)} && "
                    f"if [ -f /workspace/{shlex.quote(lang)}/pyproject.toml ]; then cp /workspace/{shlex.quote(lang)}/pyproject.toml {shlex.quote(os.path.dirname(task_dir))}/pyproject.toml 2>/dev/null || true; fi && "
                    f"cd {shlex.quote(task_dir)} && git init -q && git add -A && "
                    "git -c user.name=OpenBench -c user.email=bench@local commit -q -m init"
                )
                rc_p, _, err_p = await docker_exec(container, prep, timeout=60)
                if rc_p != 0:
                    return {"id": sid, "language": lang, "passed": False, "error": f"prep failed: {err_p[:200]}"}

                # Write prompt safely via stdin
                wp = await asyncio.create_subprocess_exec(
                    "docker", "exec", "-i", container, "bash", "-lc", f"cat > {shlex.quote(prompt_file)}",
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                )
                await wp.communicate(input=str(sample.input).encode("utf-8"))

                shared_env = {
                    "MOCHI_CONFIG_DIR": "/mochi-shared/cfg",
                    "MOCHI_DATA_DIR": "/mochi-shared/data",
                    "MOCHI_CACHE_DIR": "/mochi-shared/cache",
                    "TMPDIR": f"/tmp/mochi-tmp-{slug}",
                }
                run_cmd = (
                    f"mkdir -p /tmp/mochi-tmp-{shlex.quote(slug)} && "
                    f"PROMPT=\"$(cat {shlex.quote(prompt_file)})\" && "
                    f"mochi --workspace {shlex.quote(task_dir)} --new run --auto-spec "
                    f"--model {shlex.quote(model)} --max-turns {args.max_turns} "
                    f"--metrics-out {shlex.quote(metrics_file)} --task \"$PROMPT\""
                )
                t0 = time.monotonic()
                rc_m, out_m, err_m = await docker_exec(container, run_cmd, env=shared_env, timeout=600)
                wall_s = round(time.monotonic() - t0, 2)

                # Read Mochi metrics JSON
                _, m_raw, _ = await docker_exec(container, f"cat {shlex.quote(metrics_file)} 2>/dev/null || true", timeout=15)
                metrics: dict[str, Any] = {}
                if m_raw.strip():
                    try:
                        metrics = json.loads(m_raw)
                    except json.JSONDecodeError:
                        pass

                # Run official OpenBench test command
                test_cmd = fix_test_cmd(meta["test_command"], lang)
                rc_t, out_t, err_t = await docker_exec(container, f"cd {shlex.quote(task_dir)} && {test_cmd}", timeout=180)
                passed = rc_t == 0
                timings = metrics.get("timings") or {}
                res = metrics.get("resources") or {}
                row = {
                    "id": sid,
                    "language": lang,
                    "passed": passed,
                    "outcome": metrics.get("outcome", "done" if rc_m == 0 else f"exit_{rc_m}"),
                    "turns": metrics.get("turns", 0),
                    "llm_calls": metrics.get("llm_calls", 0),
                    "probes": f"{metrics.get('probes_passed', 0)}/{metrics.get('probes_total', 0)}",
                    "cache_hit_pct": metrics.get("cache_hit_pct", 0.0),
                    "warm_cache_hit_pct": metrics.get("warm_cache_hit_pct", 0.0),
                    "prefix_breaks": metrics.get("prefix_breaks", 0),
                    "input_tokens": metrics.get("input_tokens", 0),
                    "output_tokens": metrics.get("output_tokens", 0),
                    "cost_usd": metrics.get("cost_usd", 0.0),
                    "wall_sec": wall_s,
                    "llm_wait_sec": round(timings.get("llm_wait_ms", 0) / 1000.0, 1),
                    "local_overhead_sec": round(timings.get("local_overhead_ms", 0) / 1000.0, 1),
                    "mochi_peak_rss_mb": res.get("self_peak_rss_mb", 0.0),
                    "child_peak_rss_mb": res.get("children_peak_rss_mb", 0.0),
                    "test_exit": rc_t,
                    "error": "" if passed else (err_m[-200:] or (out_t + "\n" + err_t).strip()[-240:]),
                }
                status = "PASS" if passed else "FAIL"
                print(
                    f"  [{status}] {sid:<26} turns={row['turns']:<3} calls={row['llm_calls']:<2} probes={row['probes']} "
                    f"cache={row['cache_hit_pct']:>5.1f}% (warm={row['warm_cache_hit_pct']:>5.1f}% brk={row['prefix_breaks']}) "
                    f"wall={wall_s:>6.1f}s (llm={row['llm_wait_sec']:>5.1f}s loc={row['local_overhead_sec']:>4.1f}s) "
                    f"rss={row['mochi_peak_rss_mb']:.1f}/{row['child_peak_rss_mb']:.1f}MB",
                    flush=True,
                )
                if not passed:
                    tail = row["error"].splitlines()[-1][:140] if row["error"] else row["outcome"]
                    print(f"         failure: {tail}", flush=True)
                return row

        rows = await asyncio.gather(*(run_sample(s) for s in samples))
        total_wall = round(time.monotonic() - sweep_t0, 2)
        stop_sampler.set()
        await sampler_task

        # Audit shared resources inside the single container before tearing it down
        _, shared_audit, _ = await docker_exec(
            container,
            "ls -lh /mochi-shared/cache/openrouter_models.json 2>/dev/null || echo 'no catalog cache'; "
            "ls -d /mochi-shared/data/projects/* 2>/dev/null | wc -l | awk '{print \"projects_isolated=\"$1}'; "
            "pgrep -a 'ragd|rustxng|train_clone' 2>/dev/null | wc -l | awk '{print \"shared_daemons=\"$1}'",
            timeout=15,
        )
        n = max(len(rows), 1)
        passed_n = sum(1 for r in rows if r["passed"])
        summary = {
            "mode": "dev-openbench-single-container",
            "model": model,
            "tasks_run": len(rows),
            "passed": passed_n,
            "pass_rate_pct": round(100.0 * passed_n / n, 1),
            "avg_cache_hit_pct": round(sum(r.get("cache_hit_pct", 0.0) for r in rows) / n, 1),
            "avg_warm_cache_hit_pct": round(sum(r.get("warm_cache_hit_pct", 0.0) for r in rows) / n, 1),
            "total_prefix_breaks": sum(r.get("prefix_breaks", 0) for r in rows),
            "avg_mochi_rss_mb": round(sum(r.get("mochi_peak_rss_mb", 0.0) for r in rows) / n, 2),
            "peak_container_mem_mb": round(peak_container_mem_mb, 1),
            "total_wall_sec": total_wall,
            "shared_audit": shared_audit.strip(),
            "rows": rows,
        }
        out_dir = Path(args.log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"openbench_{int(time.time())}.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\nOPENBENCH SUMMARY ({model}): {passed_n}/{len(rows)} ({summary['pass_rate_pct']}%) | "
            f"avg_cache={summary['avg_cache_hit_pct']}% (warm={summary['avg_warm_cache_hit_pct']}% breaks={summary['total_prefix_breaks']}) | "
            f"avg_mochi_rss={summary['avg_mochi_rss_mb']}MB | peak_container_mem={summary['peak_container_mem_mb']}MB | wall={total_wall}s",
            flush=True,
        )
        print(f"Shared-resource audit:\n{summary['shared_audit']}", flush=True)
        print(f"Saved -> {out_path}", flush=True)
        return summary
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Run real OpenBench Exercism eval with Mochi in ONE shared container")
    p.add_argument("--model", required=True, help="OpenRouter model slug")
    p.add_argument("--limit", type=int, default=5, help="Number of OpenBench tasks to evaluate")
    p.add_argument("--languages", default="python,rust", help="Comma-separated Exercism languages (python,rust,go,javascript,java)")
    p.add_argument("--concurrency", type=int, default=3, help="Max concurrent tasks inside the shared container")
    p.add_argument("--max-turns", type=int, default=512, help="Mochi per-agent turn budget (0 = unlimited)")
    p.add_argument("--log-dir", default=str(Path("benchmarks/results/openbench").resolve()))
    args = p.parse_args()
    asyncio.run(run_single_container_eval(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
