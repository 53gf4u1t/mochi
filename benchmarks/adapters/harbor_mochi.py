"""Thin Harbor (`harbor>=0.28`) adapter for running the compiled `mochi` binary on Terminal-Bench.

Not a separate AI agent — this installs and invokes our real `mochi` Rust binary inside
Harbor's container sandbox and exports Mochi's token/cache/cost metrics to `AgentContext`.

Usage via Harbor CLI:
    uvx --from harbor harbor run -d terminal-bench@2.0 \\
        -a benchmarks.adapters.harbor_mochi:MochiHarborAdapter \\
        -m openrouter/anthropic/claude-sonnet-4 -k 5 -n 4
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class MochiHarborAdapter(BaseInstalledAgent):
    """Harbor 0.28+ `BaseInstalledAgent` wrapper around the `mochi` Rust binary."""

    @staticmethod
    def name() -> str:
        return "mochi"

    def version(self) -> str | None:
        return self._version or "0.1.0"

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ca-certificates", "build-essential", "clang", "pkg-config", "libssl-dev")
        )
        repo = os.environ.get("MOCHI_REPO_URL", "https://github.com/53gf4u1t/mochi.git")
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "if ! command -v mochi >/dev/null 2>&1; then "
                "  if ! command -v cargo >/dev/null 2>&1; then "
                "    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; "
                "  fi; "
                "  export PATH=\"$HOME/.cargo/bin:$PATH\"; "
                f"  CC=clang CXX=clang++ cargo install --git {shlex.quote(repo)} --locked mochi; "
                "fi; "
                "mochi --version"
            ),
        )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if not self.model_name:
            raise ValueError("Model name is required (pass -m openrouter/<slug>)")
        clean_model = self.model_name.removeprefix("openrouter/").strip()
        max_turns = os.environ.get("MOCHI_MAX_TURNS", "512")
        metrics_remote = "/logs/agent/mochi_metrics.json"
        env: dict[str, str] = {
            "MOCHI_CONFIG_DIR": "/tmp/mochi-bench-cfg",
            "MOCHI_DATA_DIR": "/tmp/mochi-bench-data",
            "TMPDIR": "/tmp/mochi-bench-tmp",
        }
        for key in ("OPENROUTER_API_KEY", "EXA_API_KEY"):
            val = os.environ.get(key)
            if val:
                env[key] = val

        cmd = (
            "set -euo pipefail; "
            "export PATH=\"$HOME/.cargo/bin:$PATH\"; "
            "rm -rf /tmp/mochi-bench-cfg /tmp/mochi-bench-data /tmp/mochi-bench-tmp; "
            "mkdir -p /logs/agent /tmp/mochi-bench-cfg /tmp/mochi-bench-data /tmp/mochi-bench-tmp; "
            f"mochi --workspace . --new run --auto-spec --no-sandbox "
            f"--model {shlex.quote(clean_model)} "
            f"--max-turns {shlex.quote(max_turns)} "
            f"--metrics-out {shlex.quote(metrics_remote)} "
            f"--task {shlex.quote(instruction)} "
            "2>&1 | tee /logs/agent/mochi_stdout.log"
        )
        await self.exec_as_agent(environment, command=cmd, env=env)
        self.populate_context_post_run(context)

    def populate_context_post_run(self, context: AgentContext) -> None:
        metrics_path = Path(self.logs_dir) / "mochi_metrics.json"
        if not metrics_path.is_file():
            return
        try:
            data: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        context.n_input_tokens = int(data.get("input_tokens", 0))
        context.n_cache_tokens = int(data.get("cached_tokens", 0))
        context.n_output_tokens = int(data.get("output_tokens", 0))
        context.cost_usd = float(data.get("cost_usd", 0.0))
        context.metadata = {
            **(context.metadata or {}),
            "mochi_outcome": data.get("outcome"),
            "mochi_turns": data.get("turns"),
            "mochi_cache_hit_pct": data.get("cache_hit_pct"),
            "mochi_prefix_breaks": data.get("prefix_breaks"),
            "mochi_self_prunes": data.get("self_prunes"),
            "mochi_probes_passed": data.get("probes_passed"),
            "mochi_probes_total": data.get("probes_total"),
            "mochi_peak_rss_mb": (data.get("resources") or {}).get("self_peak_rss_mb"),
        }
