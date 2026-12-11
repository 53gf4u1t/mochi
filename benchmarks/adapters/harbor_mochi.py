"""Harbor `BaseInstalledAgent` adapter for evaluating Mochi on Terminal-Bench 2.1.

Usage:
    harbor run \
      -d terminal-bench/terminal-bench-2-1 \
      --agent-import-path benchmarks.adapters.harbor_mochi:MochiHarborAgent \
      -m openrouter/anthropic/claude-sonnet-4 \
      -e docker -k 5 -n 4
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

try:
    from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError:  # Allows importing/validating adapter outside harbor venv
    class BaseInstalledAgent:  # type: ignore[no-redef]
        def __init__(self, logs_dir: Path | None = None, model_name: str | None = None, **kwargs: Any) -> None:
            self.logs_dir = logs_dir or Path("/tmp/mochi-harbor-logs")
            self.model_name = model_name

    BaseEnvironment = Any  # type: ignore[misc,assignment]
    AgentContext = Any  # type: ignore[misc,assignment]

    def with_prompt_template(fn: Any) -> Any:  # type: ignore[misc]
        return fn


def normalize_openrouter_model(raw: str | None) -> str:
    """Strips Harbor's leading `openrouter/` prefix so Mochi passes the native OpenRouter slug."""
    if not raw:
        return "nvidia/nemotron-3-ultra-550b-a55b:free"
    return raw.removeprefix("openrouter/").strip()


class MochiHarborAgent(BaseInstalledAgent):
    """Installs and drives `mochi run --auto-spec` inside Harbor task containers."""

    @staticmethod
    def name() -> str:
        return "mochi"

    def version(self) -> str | None:
        return os.environ.get("MOCHI_BENCH_VERSION", "0.1.0")

    def get_version_command(self) -> str | None:
        return "mochi --version"

    async def install(self, environment: BaseEnvironment) -> None:
        """Installs `mochi` inside the task container (prefers prebuilt binary URL or cargo install)."""
        prebuilt_url = os.environ.get("MOCHI_LINUX_BIN_URL", "").strip()
        repo_url = os.environ.get("MOCHI_GIT_URL", "https://github.com/53gf4u1t/mochi").strip()
        if prebuilt_url:
            install_cmd = (
                "set -euo pipefail; "
                f"curl -fsSL {shlex.quote(prebuilt_url)} -o /usr/local/bin/mochi && "
                "chmod +x /usr/local/bin/mochi && mochi --version"
            )
        else:
            install_cmd = (
                "set -euo pipefail; "
                "if ! command -v mochi >/dev/null 2>&1; then "
                "  if ! command -v cargo >/dev/null 2>&1; then "
                "    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal; "
                "    export PATH=\"$HOME/.cargo/bin:$PATH\"; "
                "  fi; "
                f"  cargo install --git {shlex.quote(repo_url)} --locked --root /usr/local; "
                "fi; mochi --version"
            )
        await self.exec_as_root(environment, command=install_cmd)

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = normalize_openrouter_model(getattr(self, "model_name", None))
        max_turns = int(os.environ.get("MOCHI_BENCH_MAX_TURNS", "512"))
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY must be set in the environment for MochiHarborAgent")

        env_vars = {
            "OPENROUTER_API_KEY": api_key,
            "MOCHI_CONFIG_DIR": "/tmp/mochi-bench-cfg",
            "MOCHI_DATA_DIR": "/tmp/mochi-bench-data",
        }
        exa_key = os.environ.get("EXA_API_KEY", "").strip()
        if exa_key:
            env_vars["EXA_API_KEY"] = exa_key

        metrics_remote = "/logs/agent/mochi_metrics.json"
        cmd = (
            "set -euo pipefail; mkdir -p /logs/agent /tmp/mochi-bench-cfg /tmp/mochi-bench-data; "
            f"mochi --workspace \"$(pwd)\" --new run --auto-spec --no-sandbox "
            f"--model {shlex.quote(model)} --max-turns {max_turns} "
            f"--metrics-out {shlex.quote(metrics_remote)} "
            f"--task {shlex.quote(instruction)} "
            "2>&1 | tee /logs/agent/mochi_stdout.log"
        )
        await self.exec_as_agent(environment, command=cmd, env=env_vars)
        self.populate_context_post_run(context)

    def populate_context_post_run(self, context: AgentContext) -> None:
        metrics_path = Path(self.logs_dir) / "mochi_metrics.json"
        if not metrics_path.is_file():
            return
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return
        context.n_input_tokens = int(data.get("input_tokens", 0))
        context.n_cache_tokens = int(data.get("cached_tokens", 0))
        context.n_output_tokens = int(data.get("output_tokens", 0))
        context.cost_usd = float(data.get("cost_usd", 0.0))
        context.metadata = {
            **(getattr(context, "metadata", None) or {}),
            "mochi_outcome": data.get("outcome"),
            "mochi_turns": data.get("turns"),
            "mochi_self_prunes": data.get("self_prunes"),
            "mochi_cache_hit_pct": data.get("cache_hit_pct"),
            "mochi_probes": f"{data.get('probes_passed', 0)}/{data.get('probes_total', 0)}",
        }
