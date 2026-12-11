"""OpenBench (`groq/openbench`) `BaseCodeAgent` adapter for cheap $1-$2 dev sweeps."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
from pathlib import Path
from typing import Dict, List

try:
    from openbench.agents.base import BaseCodeAgent
except ImportError:
    class BaseCodeAgent:  # type: ignore[no-redef]
        def __init__(self, name: str) -> None:
            self.name = name


class MochiOpenBenchAgent(BaseCodeAgent):
    """Drives local `mochi run --auto-spec` inside OpenBench task workspaces."""

    def __init__(self, binary: str | None = None, max_turns: int = 512, timeout_sec: int | None = None) -> None:
        super().__init__("mochi")
        self.binary = binary or shutil.which("mochi") or str(Path("target/release/mochi").resolve())
        self.max_turns = max_turns
        self.timeout_sec = timeout_sec

    def get_default_model(self) -> str:
        return os.environ.get("MOCHI_DEV_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

    def get_description(self) -> str:
        return "Mochi Rust spec-driven harness (Specifier + Rust Probes + Executor + KV-cache GC)"

    def get_timeout_seconds(self) -> int:
        if self.timeout_sec is not None:
            return self.timeout_sec
        return int(os.environ.get("MOCHI_BENCH_TIMEOUT_SEC", "0"))

    def get_env_requirements(self) -> List[str]:
        return ["OPENROUTER_API_KEY"]

    def get_setup_commands(self) -> List[str]:
        return [f"{self.binary} --version"]

    def get_volumes(self) -> Dict[str, str]:
        return {}

    async def execute(self, workdir: str, prompt_text: str, model: str) -> str:
        ws = Path(workdir).resolve()
        state_root = ws / ".mochi_openbench_state"
        metrics_path = state_root / "metrics.json"
        env = dict(os.environ)
        real_home = Path.home()
        env.setdefault("RUSTUP_HOME", str(real_home / ".rustup"))
        env.setdefault("CARGO_HOME", str(real_home / ".cargo"))
        home_dir = state_root / "home"
        tmp_dir = state_root / "tmp"
        cache_dir = Path(__file__).resolve().parent.parent / ".cache"
        for d in (home_dir, tmp_dir, cache_dir):
            d.mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(home_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["MOCHI_CONFIG_DIR"] = str(state_root / "cfg")
        env["MOCHI_DATA_DIR"] = str(state_root / "data")
        env["MOCHI_CACHE_DIR"] = str(cache_dir)

        clean_model = model.removeprefix("openrouter/").strip() or self.get_default_model()
        proc = await asyncio.create_subprocess_exec(
            self.binary,
            "--workspace", str(ws),
            "--new",
            "run",
            "--auto-spec",
            "--no-sandbox",
            "--model", clean_model,
            "--max-turns", str(self.max_turns),
            "--metrics-out", str(metrics_path),
            "--task", prompt_text,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        timeout = self.get_timeout_seconds()
        try:
            coro = proc.communicate()
            stdout, stderr = await (asyncio.wait_for(coro, timeout=timeout) if timeout > 0 else coro)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
            return json.dumps({"outcome": "timeout", "error": f"exceeded {timeout}s"})

        out_text = stdout.decode("utf-8", "replace")
        err_text = stderr.decode("utf-8", "replace")
        if metrics_path.is_file():
            return metrics_path.read_text(encoding="utf-8")
        return json.dumps({
            "outcome": "done" if proc.returncode == 0 else "error",
            "exit_code": proc.returncode,
            "stdout_tail": out_text[-1200:],
            "stderr_tail": err_text[-600:],
        })
