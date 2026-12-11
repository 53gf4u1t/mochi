"""Thin OpenBench (`groq/openbench`) adapter for the compiled `mochi` binary.

Not a separate AI agent — this simply registers our real `mochi` Rust binary with
OpenBench's `AgentManager` (`BaseCodeAgent`) so `--mode dev` runs real upstream
OpenBench coding benchmarks (e.g. Exercism across Python/Rust/Go/JS/Java).
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import List

from openbench.agents import AgentManager
from openbench.agents.base import BaseCodeAgent
from openbench.utils.cli_commands import (
    format_execution_output,
    generate_env_setup_script,
    read_log_file,
    write_and_execute_script,
    write_prompt_to_file,
)


class MochiOpenBenchAdapter(BaseCodeAgent):
    """Plugs the compiled `mochi` Rust binary into OpenBench's Docker sandbox."""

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
                "#!/bin/bash",
                "set -euo pipefail",
                env_setup,
                f"cd {shlex.quote(workdir)}",
                "STATE=/tmp/mochi-ob-state",
                "rm -rf \"$STATE\" && mkdir -p \"$STATE/cfg\" \"$STATE/data\" \"$STATE/tmp\"",
                "export MOCHI_CONFIG_DIR=\"$STATE/cfg\" MOCHI_DATA_DIR=\"$STATE/data\" TMPDIR=\"$STATE/tmp\"",
                "PROMPT=\"$(cat /tmp/mochi_prompt.txt)\"",
                (
                    f"mochi --workspace {shlex.quote(workdir)} --new run --auto-spec "
                    f"--model {shlex.quote(clean_model)} --max-turns {shlex.quote(max_turns)} "
                    "--metrics-out /tmp/mochi-metrics.json --task \"$PROMPT\" "
                    "2>&1 | tee /tmp/mochi-output.log"
                ),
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
        override = os.environ.get("MOCHI_DEV_MODEL")
        raw = override or state_model or self.get_default_model()
        return raw.removeprefix("openrouter/").strip()

    def get_default_model(self) -> str:
        return os.environ.get("MOCHI_DEV_MODEL", "nvidia/nemotron-3.5-super-vl:free")

    def get_description(self) -> str:
        return "Mochi Rust spec-driven harness (Specifier + compiled Rust Probes + Executor)"

    def get_base_packages(self) -> List[str]:
        return ["curl", "git", "ca-certificates", "build-essential", "pkg-config", "libssl-dev"]

    def get_dockerfile_commands(self) -> List[str]:
        repo = os.environ.get("MOCHI_REPO_URL", "https://github.com/53gf4u1t/mochi.git")
        rev = os.environ.get("MOCHI_REPO_REV", "").strip()
        rev_flag = f" --rev {rev}" if rev else ""
        return [f"RUN cargo install --git {repo}{rev_flag} --locked mochi"]

    def get_env_requirements(self) -> List[str]:
        return ["OPENROUTER_API_KEY"]


def register_with_openbench() -> None:
    AgentManager._agents["mochi"] = MochiOpenBenchAdapter


def ensure_docker_image_built() -> None:
    """Pre-build & cache OpenBench's `openbench-mochi:<hash>` image without inspect_ai's 240s build timeout."""
    import subprocess
    from openbench.agents.docker_manager import DockerManager
    from openbench.evals.exercism.exercism import TASK_DIR

    DockerManager.generate_eval_files("mochi", TASK_DIR)
    tag = DockerManager.get_container_tag("mochi")
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
        return
    print(f"Building & caching OpenBench container image `{tag}` (one-time)...", flush=True)
    res = subprocess.run(["docker", "build", "-t", tag, str(TASK_DIR)])
    if res.returncode != 0:
        raise RuntimeError(f"docker build failed for {tag} (exit {res.returncode})")


def cleanup_inspect_docker_artifacts() -> None:
    """Remove temporary `inspect-*` containers and duplicate alias image tags left by inspect_ai."""
    import subprocess
    subprocess.run(
        ["bash", "-lc", "docker ps -aq --filter 'name=inspect-' | xargs -r docker rm -f >/dev/null 2>&1 || true"],
        capture_output=True,
    )
    subprocess.run(
        ["bash", "-lc", "docker images --format '{{.Repository}}:{{.Tag}}' | grep '^inspect-' | xargs -r docker rmi -f >/dev/null 2>&1 || true"],
        capture_output=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Run real OpenBench Exercism eval with Mochi")
    p.add_argument("--model", required=True, help="OpenRouter model slug (e.g. nvidia/nemotron-3.5-super-vl:free)")
    p.add_argument("--limit", type=int, default=5, help="Number of OpenBench tasks to evaluate")
    p.add_argument("--languages", default="python,rust", help="Comma-separated Exercism languages (python,rust,go,javascript,java)")
    p.add_argument("--concurrency", type=int, default=3, help="Max concurrent OpenBench tasks")
    p.add_argument("--max-turns", type=int, default=512, help="Mochi per-agent turn budget (0 = unlimited)")
    p.add_argument("--log-dir", default=str(Path("benchmarks/results/openbench").resolve()))
    args = p.parse_args()

    register_with_openbench()
    ensure_docker_image_built()
    os.environ["MOCHI_DEV_MODEL"] = args.model.removeprefix("openrouter/").strip()
    os.environ["MOCHI_MAX_TURNS"] = str(args.max_turns)

    from inspect_ai import eval as inspect_eval
    from openbench.evals.exercism.exercism import exercism

    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    inspect_model = args.model if args.model.startswith("openrouter/") else f"openrouter/{args.model}"
    task = exercism(languages=langs or None, code_agent="mochi")
    try:
        inspect_eval(
            task,
            model=inspect_model,
            limit=args.limit,
            max_connections=max(1, args.concurrency),
            log_dir=args.log_dir,
        )
    finally:
        cleanup_inspect_docker_artifacts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
