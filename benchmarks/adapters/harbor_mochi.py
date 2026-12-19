"""Harbor (`harbor>=0.28`) adapter for running the compiled `mochi` Rust binary.

Not a separate AI agent — installs and invokes our real `mochi` binary inside Harbor's
container sandbox (uploading a prebuilt Linux binary when `MOCHI_BIN_PATH` is set for
sub-second install, or falling back to `cargo install`), runs the full Mochi system
unmodified (`--auto-spec`), and exports tokens/cache/cost/RSS metrics to `AgentContext`.

Supported benchmarks (via `benchmarks/run.py` or `harbor run` directly):
  - Terminal-Bench 4.1 (`terminal-bench/terminal-bench@4.1.0`)
  - FeatureBench Lite  (`featurebench/featurebench-lite`)
  - SkillsBench        (`benchflow/skillsbench`)
  - GAIA               (`gaia/gaia`)
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


def _candidate_config_dirs() -> list[Path]:
    dirs: list[Path] = []
    if env_dir := os.environ.get("MOCHI_CONFIG_DIR"):
        dirs.append(Path(env_dir))
    dirs.append(Path.home() / "Library" / "Application Support" / "mochi")
    dirs.append(Path.home() / ".config" / "mochi")
    return dirs


def _load_mochi_config_keys() -> dict[str, str]:
    """Read saved API keys from `auth.json` and `config.json` across macOS and XDG paths."""
    out: dict[str, str] = {}
    for cfg_dir in _candidate_config_dirs():
        auth_path = cfg_dir / "auth.json"
        if auth_path.is_file():
            try:
                auth = json.loads(auth_path.read_text(encoding="utf-8"))
                provs = auth.get("providers") if isinstance(auth, dict) else {}
                if isinstance(provs, dict):
                    for pname, env_key in (
                        ("openrouter", "OPENROUTER_API_KEY"),
                        ("opencode", "OPENCODE_API_KEY"),
                        ("freellmapi", "FREELLMAPI_API_KEY"),
                    ):
                        entry = provs.get(pname)
                        if isinstance(entry, dict) and entry.get("key") and env_key not in out:
                            out[env_key] = str(entry["key"])
            except (OSError, json.JSONDecodeError):
                pass
        cfg_path = cfg_dir / "config.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for field, env_key in (
                        ("freellmapi_url", "FREELLMAPI_URL"),
                        ("exa_api_key", "EXA_API_KEY"),
                        ("tinyfish_api_key", "TINYFISH_API_KEY"),
                        ("firecrawl_api_key", "FIRECRAWL_API_KEY"),
                    ):
                        if data.get(field) and env_key not in out:
                            out[env_key] = str(data[field])
            except (OSError, json.JSONDecodeError):
                pass
    return out


def _load_active_profile_config() -> dict[str, Any]:
    """Load non-secret role/profile model selections from the host's active `config.json`."""
    keep = ("provider", "active_profile", "companion_model", "specifier_model", "executor_model", "decider_model", "decider_kind", "research_model", "enhancer_model", "profiles")
    for cfg_dir in _candidate_config_dirs():
        cfg_path = cfg_dir / "config.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {k: data[k] for k in keep if k in data}
            except (OSError, json.JSONDecodeError):
                pass
    return {}


_BENCH_SUBDIRS = (
    "/var/lib/mochi-bench/cfg",
    "/var/lib/mochi-bench/data",
    "/var/lib/mochi-bench/tmp",
    "/var/lib/mochi-bench/cargo",
    "/var/lib/mochi-bench/rustup",
    "/var/lib/mochi-bench/home",
    "/logs/agent",
)
_BENCH_DIRS_STR = " ".join(_BENCH_SUBDIRS)
_BENCH_PREP_DIRS_CMD = (
    f"mkdir -p {_BENCH_DIRS_STR}; "
    f"chmod 1777 /var/lib/mochi-bench {_BENCH_DIRS_STR}; "
)
_AGENT_ENV_INIT_CMD = (
    "if [ -z \"${HOME:-}\" ] || [ ! -d \"${HOME:-}\" ] || [ ! -w \"${HOME:-}\" ]; then "
    "  export HOME=/var/lib/mochi-bench/home; "
    "fi; "
    "export CARGO_HOME=/var/lib/mochi-bench/cargo; "
    "export RUSTUP_HOME=/var/lib/mochi-bench/rustup; "
    "export PATH=\"${CARGO_HOME}/bin:/usr/local/bin:${HOME:-/var/lib/mochi-bench/home}/.cargo/bin:${PATH:-/usr/bin:/bin}\"; "
)


class MochiHarborAdapter(BaseInstalledAgent):
    """Harbor 0.28+ `BaseInstalledAgent` wrapper around the compiled `mochi` binary."""

    @staticmethod
    def name() -> str:
        return "mochi"

    def version(self) -> str | None:
        return self._version or "0.1.0"

    async def install(self, environment: BaseEnvironment) -> None:
        local_bin = os.environ.get("MOCHI_BIN_PATH")
        if local_bin and Path(local_bin).is_file():
            # Fast path: upload cached Linux binary + optional cached Rust bundle; single minimal OS package pass.
            rust_bundle = os.environ.get("MOCHI_RUST_BUNDLE_PATH")
            has_bundle = bool(rust_bundle and Path(rust_bundle).is_file())
            await environment.upload_file(Path(local_bin), "/usr/local/bin/mochi")
            need_curl = "0" if has_bundle else "1"
            await self.exec_as_root(
                environment,
                command=(
                    "set -euo pipefail; "
                    "chmod 0755 /usr/local/bin/mochi; "
                    f"{_BENCH_PREP_DIRS_CMD}"
                    "if ! command -v cc >/dev/null 2>&1; then "
                    "  if command -v gcc >/dev/null 2>&1; then ln -sf \"$(command -v gcc)\" /usr/local/bin/cc; "
                    "  elif command -v clang >/dev/null 2>&1; then ln -sf \"$(command -v clang)\" /usr/local/bin/cc; fi; "
                    "fi; "
                    "MISSING=\"\"; "
                    "command -v git >/dev/null 2>&1 || MISSING=\"$MISSING git\"; "
                    "command -v cc >/dev/null 2>&1 || MISSING=\"$MISSING gcc libc6-dev\"; "
                    "[ -f /etc/ssl/certs/ca-certificates.crt ] || [ -f /etc/pki/tls/certs/ca-bundle.crt ] || MISSING=\"$MISSING ca-certificates\"; "
                    f"[ \"{need_curl}\" = \"1\" ] && ! command -v curl >/dev/null 2>&1 && MISSING=\"$MISSING curl\" || true; "
                    "if [ -n \"$MISSING\" ]; then "
                    "  if command -v apt-get >/dev/null 2>&1; then "
                    "    DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
                    "    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $MISSING; "
                    "  elif command -v dnf >/dev/null 2>&1; then "
                    "    dnf install -y -q $MISSING; "
                    "  elif command -v apk >/dev/null 2>&1; then "
                    "    APK_MISSING=$(echo \"$MISSING\" | sed 's/libc6-dev/musl-dev/g'); "
                    "    apk add --no-cache $APK_MISSING; "
                    "  fi; "
                    "  command -v update-ca-certificates >/dev/null 2>&1 && update-ca-certificates >/dev/null 2>&1 || true; "
                    "  if ! command -v cc >/dev/null 2>&1 && command -v gcc >/dev/null 2>&1; then "
                    "    ln -sf \"$(command -v gcc)\" /usr/local/bin/cc; "
                    "  fi; "
                    "fi"
                ),
            )
            if has_bundle:
                assert rust_bundle is not None
                # Probe `rustc`/`cargo` as the agent user (not root!) before deciding to skip bundle extraction,
                # so root-only toolchains (e.g. `/root/.cargo/bin`) never trick install into skipping `/usr/local`.
                await self.exec_as_agent(
                    environment,
                    command=(
                        "set -euo pipefail; "
                        f"{_AGENT_ENV_INIT_CMD}"
                        "rm -f /var/lib/mochi-bench/tmp/.agent_has_rust; "
                        "if command -v rustc >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1 "
                        "   && rustc --version >/dev/null 2>&1 && cargo --version >/dev/null 2>&1; then "
                        "  touch /var/lib/mochi-bench/tmp/.agent_has_rust; "
                        "fi"
                    ),
                )
                await environment.upload_file(Path(rust_bundle), "/tmp/mochi-rust-bundle.tar.gz")
                await self.exec_as_root(
                    environment,
                    command=(
                        "set -euo pipefail; "
                        "if [ ! -f /var/lib/mochi-bench/tmp/.agent_has_rust ]; then "
                        "  tar -xzf /tmp/mochi-rust-bundle.tar.gz -C /usr/local; "
                        "fi; "
                        "rm -f /tmp/mochi-rust-bundle.tar.gz /var/lib/mochi-bench/tmp/.agent_has_rust"
                    ),
                )
                await self.exec_as_agent(
                    environment,
                    command=(
                        "set -euo pipefail; "
                        f"{_AGENT_ENV_INIT_CMD}"
                        "mochi --version && rustc --version && cargo --version && cc --version && git --version"
                    ),
                )
            else:
                await self.exec_as_agent(
                    environment,
                    command=(
                        "set -euo pipefail; "
                        f"{_AGENT_ENV_INIT_CMD}"
                        "if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1 "
                        "   || ! rustc --version >/dev/null 2>&1 || ! cargo --version >/dev/null 2>&1; then "
                        "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable; "
                        "fi; "
                        "mochi --version && rustc --version && cargo --version && cc --version && git --version"
                    ),
                )
            return

        # Cloud/standalone fallback: build from git inside the sandbox.
        await self.ensure_system_dependencies(environment, ("curl", "git"))
        await self.exec_as_root(
            environment,
            command=f"set -euo pipefail; {_BENCH_PREP_DIRS_CMD.rstrip('; ')}",
        )
        repo = os.environ.get("MOCHI_REPO_URL", "https://github.com/53gf4u1t/mochi.git")
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                f"{_AGENT_ENV_INIT_CMD}"
                "if ! command -v mochi >/dev/null 2>&1; then "
                "  if ! command -v cargo >/dev/null 2>&1 || ! cargo --version >/dev/null 2>&1; then "
                "    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal; "
                "  fi; "
                "  TMP_MOCHI=\"$(mktemp -d)\"; trap 'rm -rf \"$TMP_MOCHI\"' EXIT; "
                f"  git clone --depth 1 {shlex.quote(repo)} \"$TMP_MOCHI/mochi\"; "
                "  bash \"$TMP_MOCHI/mochi/scripts/setup-opentui.sh\" --prebuilt; "
                "  OPENTUI_LIB_DIR=\"$TMP_MOCHI/mochi/.opentui-lib\" cargo install --path \"$TMP_MOCHI/mochi\" --locked; "
                "fi; "
                "mochi --version"
            ),
        )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if not self.model_name:
            raise ValueError("Model name is required (pass -m openrouter/<slug> or -m opencode/<slug>)")
        raw_model = self.model_name.strip()
        if raw_model.startswith("opencode/"):
            clean_model = f"opencode:{raw_model.removeprefix('opencode/')}"
        elif raw_model.startswith("openrouter/"):
            clean_model = f"openrouter:{raw_model.removeprefix('openrouter/')}"
        elif raw_model.startswith("freellmapi/"):
            clean_model = f"freellmapi:{raw_model.removeprefix('freellmapi/')}"
        else:
            clean_model = raw_model
        max_turns = os.environ.get("MOCHI_MAX_TURNS", "512")
        log_remote = "/logs/agent/system.jsonl"

        saved_keys = _load_mochi_config_keys()
        # Keep Mochi config, data, and compiler scratch outside `/tmp` so benchmark cleanup/verifier checks
        # on `/app`, `/tmp`, `/var/tmp`, and `/dev/shm` never collide with Mochi's state or Probe binaries.
        env: dict[str, str] = {
            "MOCHI_CONFIG_DIR": "/var/lib/mochi-bench/cfg",
            "MOCHI_DATA_DIR": "/var/lib/mochi-bench/data",
            "TMPDIR": "/var/lib/mochi-bench/tmp",
            "CARGO_HOME": "/var/lib/mochi-bench/cargo",
            "RUSTUP_HOME": "/var/lib/mochi-bench/rustup",
        }
        for key in (
            "OPENROUTER_API_KEY",
            "OPENCODE_API_KEY",
            "FREELLMAPI_API_KEY",
            "FREELLMAPI_URL",
            "EXA_API_KEY",
            "TINYFISH_API_KEY",
            "FIRECRAWL_API_KEY",
        ):
            val = os.environ.get(key) or saved_keys.get(key)
            if val:
                env[key] = val
        # Inside Docker containers, rewrite host loopback URLs (`127.0.0.1` / `localhost`) to `host.docker.internal`.
        if clean_model.startswith("freellmapi:") or "FREELLMAPI_API_KEY" in env:
            fl_url = env.get("FREELLMAPI_URL", "http://127.0.0.1:31415")
            fl_url = fl_url.replace("://127.0.0.1", "://host.docker.internal").replace("://localhost", "://host.docker.internal")
            env["FREELLMAPI_URL"] = fl_url

        # Only pass `--no-web` when explicitly opted in for an official offline benchmark.
        no_web_flag = "--no-web " if os.environ.get("MOCHI_BENCH_NO_WEB", "").strip().lower() in ("1", "true", "yes") else ""
        # Optional SkillsBench paired-eval setup (`with` mirrors task skills into Mochi's repo).
        skills_mode = os.environ.get("MOCHI_BENCH_SKILLS_MODE", "default").strip().lower()
        skills_setup = (
            "mochi ext sources enable project-skills >/dev/null 2>&1 || true; "
            "if [ -d /skills ]; then mochi ext sources add-dir /skills >/dev/null 2>&1 || true; fi; "
            if skills_mode == "with"
            else ""
        )

        # When `--model <provider>:profile` is requested, seed non-secret role models from the host's
        # active profile into `/var/lib/mochi-bench/cfg/config.json` instead of clobbering all roles.
        use_profile = clean_model.endswith(":profile") or clean_model == "profile"
        profile_setup = ""
        if use_profile:
            prof_cfg = _load_active_profile_config()
            if not prof_cfg:
                raise ValueError(
                    f"Requested `{clean_model}`, but no active Mochi profile configuration was found in host config.json."
                )
            prof_json = json.dumps(prof_cfg)
            profile_setup = f"printf '%s' {shlex.quote(prof_json)} > /var/lib/mochi-bench/cfg/config.json; "
        model_flag = "" if use_profile else f"--model {shlex.quote(clean_model)} "

        cmd = (
            "set -euo pipefail; "
            f"{_AGENT_ENV_INIT_CMD}"
            "for d in /var/lib/mochi-bench/cfg /var/lib/mochi-bench/data /var/lib/mochi-bench/tmp; do "
            "  [ -d \"$d\" ] && find \"$d\" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} + 2>/dev/null || true; "
            "done; "
            f"mkdir -p {_BENCH_DIRS_STR}; "
            f"{profile_setup}"
            f"{skills_setup}"
            f"mochi --workspace . --new run --auto-spec --no-sandbox {no_web_flag}"
            f"{model_flag}"
            f"--max-turns {shlex.quote(max_turns)} "
            f"--log-out {shlex.quote(log_remote)} "
            f"--task {shlex.quote(instruction)} "
            "2>&1 | tee /logs/agent/mochi_stdout.log"
        )
        try:
            await self.exec_as_agent(environment, command=cmd, env=env)
        finally:
            await self.archive_artifacts(environment)
            self.populate_context_post_run(context)

    async def archive_artifacts(self, environment: BaseEnvironment) -> None:
        """Snapshot Mochi probes (with Specifier-owned adapters), ledger & subconversations into `/logs/agent/mochi_artifacts/`."""
        archive_cmd = (
            "mkdir -p /logs/agent/mochi_artifacts; "
            "CONV_DIR=$(find /var/lib/mochi-bench/data -maxdepth 6 -name 'ledger.json' -exec dirname {} \\; 2>/dev/null | sort -u | head -n 1 || true); "
            "if [ -z \"$CONV_DIR\" ]; then "
            "  CONV_DIR=$(find /var/lib/mochi-bench/data -maxdepth 6 -type d -name 'subconversations' -exec dirname {} \\; 2>/dev/null | sort -u | head -n 1 || true); "
            "fi; "
            "if [ -n \"$CONV_DIR\" ] && [ -d \"$CONV_DIR\" ]; then "
            "  cp -a \"$CONV_DIR/ledger.json\" /logs/agent/mochi_artifacts/ 2>/dev/null || true; "
            "  cp -a \"$CONV_DIR/probes\" /logs/agent/mochi_artifacts/ 2>/dev/null || true; "
            "  chmod -R u+rwX /logs/agent/mochi_artifacts/probes 2>/dev/null || true; "
            "  cp -a \"$CONV_DIR/subconversations\" /logs/agent/mochi_artifacts/ 2>/dev/null || true; "
            "  cp -a \"$CONV_DIR/scratchpad/plans\" /logs/agent/mochi_artifacts/plans 2>/dev/null || true; "
            "  cp -a \"$CONV_DIR/scratchpad/extensions\" /logs/agent/mochi_artifacts/ephemeral_extensions 2>/dev/null || true; "
            "fi; "
            "cp -a /var/lib/mochi-bench/data/extensions /logs/agent/mochi_artifacts/mochi_extensions 2>/dev/null || true"
        )
        try:
            await self.exec_as_agent(environment, command=archive_cmd)
        except Exception as e:
            print(f"[mochi] archive_artifacts warning: {e}", file=sys.stderr)

    def populate_context_post_run(self, context: AgentContext) -> None:
        log_path = Path(self.logs_dir) / "system.jsonl"
        if not log_path.is_file():
            return
        data: dict[str, Any] = {}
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
                    if isinstance(ev, dict) and ev.get("event") == "run_summary":
                        data = ev
        except OSError:
            return
        if not data:
            return
        context.n_input_tokens = int(data.get("input_tokens", 0))
        context.n_cache_tokens = int(data.get("cached_tokens", 0))
        context.n_output_tokens = int(data.get("output_tokens", 0))
        context.cost_usd = float(data.get("cost_usd", 0.0))
        timings = data.get("timings") or {}
        gs = data.get("guard_summary") or {}
        context.metadata = {
            **(context.metadata or {}),
            "mochi_outcome": data.get("outcome"),
            "mochi_turns": data.get("turns"),
            "mochi_llm_calls": data.get("llm_calls"),
            "mochi_failed_calls": data.get("failed_calls"),
            "mochi_decider_calls": data.get("decider_calls"),
            "mochi_reasoning_tokens": data.get("reasoning_tokens"),
            "mochi_cache_hit_pct": data.get("cache_hit_pct"),
            "mochi_prefix_breaks": data.get("prefix_breaks"),
            "mochi_self_prunes": data.get("self_prunes"),
            "mochi_probes_passed": data.get("probes_passed"),
            "mochi_probes_total": data.get("probes_total"),
            "mochi_guard_checks": gs.get("total_checks"),
            "mochi_guard_stage1_blocked": gs.get("stage1_blocked"),
            "mochi_guard_stage2_blocked": gs.get("stage2_blocked"),
            "mochi_wall_ms": timings.get("wall_ms"),
            "mochi_specifier_ms": timings.get("specifier_ms"),
            "mochi_executor_ms": timings.get("executor_ms"),
            "mochi_llm_wait_ms": timings.get("llm_wait_ms"),
            "mochi_local_overhead_ms": timings.get("local_overhead_ms"),
            "mochi_peak_rss_mb": (data.get("resources") or {}).get("self_peak_rss_mb"),
        }
