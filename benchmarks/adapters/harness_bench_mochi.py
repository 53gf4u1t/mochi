#!/usr/bin/env python3
"""Cached, quota-safe Qihoo360 Harness-Bench runner for Mochi.

- Runs all tasks concurrently (-n 4) inside ONE shared Docker container (`harnessbench-mochi:<hash>`)
  with Python 3.12 + Harness-Bench's official `requirements.lock` + Mochi release binary, sharing
  `/mochi-shared/{data,cache}` (real sandbox & full Mochi features enabled).
- Honors each task's exact `timeout_sec` and `mutation_contract` from upstream `task.yaml`.
- Grades every workspace with Qihoo360/harness-bench's official offline `docker/grader` container.
- Computes exact theoretical USD cost using live OpenRouter paid-counterpart pricing for each model.
- Caches completed graded tasks under `benchmarks/cache/harness_bench/` keyed by airtight
  SHA-256(mochi_code || adapter || task_package || run_config), auto-invalidating on any change.
- Retains full logs, transcripts, probes, adapters, final workspaces, diffs, and grader JSONs on disk.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HB_REPO = Path.home() / ".cache" / "mochi-benchmarks" / "harness-bench"
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifests" / "harness_bench_50.json"
CACHE_ROOT = ROOT / "benchmarks" / "cache" / "harness_bench"
RESULTS_DIR = ROOT / "benchmarks" / "results" / "harness_bench"

# Default paid-counterpart fallback rates ($ per 1M tokens) if OpenRouter catalog fetch fails
FALLBACK_PAID_RATES_PER_M: dict[str, tuple[float, float, float]] = {
    "nvidia/nemotron-3-ultra-550b-a55b": (0.30, 0.06, 1.20),
    "meta/muse-ember": (0.10, 0.004, 0.50),
    "nvidia/nemotron-3.5-lightning": (0.05, 0.01, 0.16),
    "nvidia/nemotron-3.5-super-vl": (0.15, 0.02, 0.47),
}
PAID_ALIAS_FALLBACK: dict[str, str] = {
    "meta/muse-ember-1.1": "meta/muse-ember",
}
MIN_DAILY_FREE_REMAINING = 40


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_file_tree(paths: list[tuple[str, Path]]) -> tuple[str, dict[str, str]]:
    h = hashlib.sha256()
    per_file: dict[str, str] = {}
    for rel, p in sorted(paths, key=lambda x: x[0]):
        if not p.is_file():
            continue
        fh = sha256_file(p)
        per_file[rel] = fh
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fh.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest(), per_file


def compute_mochi_code_fingerprint() -> tuple[str, dict[str, str]]:
    files: list[tuple[str, Path]] = []
    for rel in ("Cargo.toml", "Cargo.lock"):
        p = ROOT / rel
        if p.is_file():
            files.append((rel, p))
    for p in sorted((ROOT / "src").rglob("*.rs")):
        files.append((str(p.relative_to(ROOT)), p))
    for p in sorted((ROOT / "clone").glob("*.py")):
        files.append((str(p.relative_to(ROOT)), p))
    return hash_file_tree(files)


def compute_task_hash(task_dir: Path) -> str:
    files = [(str(p.relative_to(task_dir)), p) for p in sorted(task_dir.rglob("*")) if p.is_file()]
    digest, _ = hash_file_tree(files)
    return digest


def resolve_openrouter_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    cfg_p = Path.home() / "Library" / "Application Support" / "mochi" / "config.json"
    if not cfg_p.is_file():
        cfg_p = Path.home() / ".config" / "mochi" / "config.json"
    if cfg_p.is_file():
        return str(json.loads(cfg_p.read_text()).get("openrouter_api_key") or "").strip()
    return ""


def check_openrouter_daily_remaining(api_key: str) -> int | None:
    if not api_key:
        return None
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read()).get("data") or {}
        fdr = data.get("free_model_daily_requests") or {}
        if "remaining" in fdr and fdr["remaining"] is not None:
            return int(fdr["remaining"])
    except Exception:
        pass
    return None


def fetch_paid_pricing_catalog() -> dict[str, dict[str, float]]:
    """Returns `{paid_model_id: {prompt, cache_read, completion}}` in USD per token."""
    out: dict[str, dict[str, float]] = {
        k: {"prompt": v[0] / 1e6, "cache_read": v[1] / 1e6, "completion": v[2] / 1e6}
        for k, v in FALLBACK_PAID_RATES_PER_M.items()
    }
    try:
        with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=15) as r:
            models = json.loads(r.read()).get("data") or []
        for m in models:
            mid = m.get("id", "")
            if not mid or mid.endswith(":free"):
                continue
            p = m.get("pricing") or {}
            pr = float(p.get("prompt") or 0.0)
            co = float(p.get("completion") or 0.0)
            cr_raw = p.get("input_cache_read")
            cr = float(cr_raw) if cr_raw not in (None, "") else pr * 0.20
            if pr > 0.0 or co > 0.0:
                out[mid] = {"prompt": pr, "cache_read": cr, "completion": co}
    except Exception as e:
        print(f"[warn] Could not fetch live OpenRouter pricing ({e}); using fallback table", flush=True)
    return out


def resolve_paid_rate(model_slug: str, catalog: dict[str, dict[str, float]]) -> tuple[str, dict[str, float]]:
    base = model_slug.removesuffix(":free")
    if base in catalog:
        return base, catalog[base]
    alias = PAID_ALIAS_FALLBACK.get(base)
    if alias and alias in catalog:
        return alias, catalog[alias]
    # Try stripping minor version suffix (e.g. foo-1.1 -> foo)
    stripped = re.sub(r"-\d+(\.\d+)*$", "", base)
    if stripped in catalog:
        return stripped, catalog[stripped]
    return base, {"prompt": 0.0, "cache_read": 0.0, "completion": 0.0}


def compute_theoretical_costs(calls: list[dict[str, Any]], catalog: dict[str, dict[str, float]]) -> dict[str, Any]:
    with_cache = 0.0
    no_cache = 0.0
    by_role: dict[str, dict[str, Any]] = {}
    rates_used: dict[str, dict[str, Any]] = {}

    for c in calls:
        if c.get("error"):
            continue
        slug = str(c.get("model") or "")
        role = str(c.get("session") or "unknown")
        in_t = int(c.get("input_tokens") or 0)
        cached_t = min(in_t, int(c.get("cached_tokens") or 0))
        uncached_t = max(0, in_t - cached_t)
        out_t = int(c.get("output_tokens") or 0)
        reas_t = int(c.get("reasoning_tokens") or 0)

        paid_id, rate = resolve_paid_rate(slug, catalog)
        rates_used[slug] = {
            "paid_counterpart": paid_id,
            "prompt_per_1m": round(rate["prompt"] * 1e6, 4),
            "cache_read_per_1m": round(rate["cache_read"] * 1e6, 4),
            "completion_per_1m": round(rate["completion"] * 1e6, 4),
        }
        c_with = uncached_t * rate["prompt"] + cached_t * rate["cache_read"] + out_t * rate["completion"]
        c_no = in_t * rate["prompt"] + out_t * rate["completion"]
        with_cache += c_with
        no_cache += c_no

        r_entry = by_role.setdefault(role, {
            "calls": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
            "reasoning_tokens": 0, "theoretical_cost_usd": 0.0, "theoretical_cost_no_cache_usd": 0.0,
        })
        r_entry["calls"] += 1
        r_entry["input_tokens"] += in_t
        r_entry["cached_tokens"] += cached_t
        r_entry["output_tokens"] += out_t
        r_entry["reasoning_tokens"] += reas_t
        r_entry["theoretical_cost_usd"] += c_with
        r_entry["theoretical_cost_no_cache_usd"] += c_no

    for r_entry in by_role.values():
        r_entry["theoretical_cost_usd"] = round(r_entry["theoretical_cost_usd"], 6)
        r_entry["theoretical_cost_no_cache_usd"] = round(r_entry["theoretical_cost_no_cache_usd"], 6)

    savings = max(0.0, no_cache - with_cache)
    savings_pct = (savings / no_cache * 100.0) if no_cache > 0 else 0.0
    return {
        "theoretical_cost_usd": round(with_cache, 6),
        "theoretical_cost_no_cache_usd": round(no_cache, 6),
        "cache_savings_usd": round(savings, 6),
        "cache_savings_pct": round(savings_pct, 2),
        "by_role": by_role,
        "rates_used": rates_used,
    }


def extract_transcript_diagnostics(conv_dir: Path) -> dict[str, Any]:
    tool_counts: collections.Counter[str] = collections.Counter()
    appeals_total = 0
    circuit_trips = 0
    compactions = 0
    probe_compile_errors = 0
    sandbox_denials = 0
    for jf in sorted(conv_dir.rglob("*.jsonl")):
        try:
            for line in jf.read_text(errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if item.get("type") == "function_call":
                    name = str(item.get("name") or "")
                    tool_counts[name] += 1
                    if name == "submit_appeal":
                        appeals_total += 1
                elif item.get("type") == "function_call_output":
                    out = str(item.get("output") or "")
                    if "CIRCUIT_BREAKER_TRIPPED" in out:
                        circuit_trips += 1
                    if "PROBE COMPILE ERROR" in out or "rustc failed" in out or "error[E" in out:
                        probe_compile_errors += 1
                    if "Sandbox denied" in out or "outside allowed workspace" in out:
                        sandbox_denials += 1
                elif item.get("type") == "message" and "COMPACTED" in str(item.get("content") or ""):
                    compactions += 1
        except Exception:
            pass
    probes = sorted(p.name for p in (conv_dir / "probes").glob("*.rs")) if (conv_dir / "probes").is_dir() else []
    adapters = sorted(p.name for p in (conv_dir / "adapters").glob("*")) if (conv_dir / "adapters").is_dir() else []
    return {
        "tool_counts": dict(tool_counts),
        "appeals_total": appeals_total,
        "circuit_trips": circuit_trips,
        "compactions": compactions,
        "probe_compile_errors": probe_compile_errors,
        "sandbox_denials": sandbox_denials,
        "probes_written": probes,
        "adapters_written": adapters,
    }


def classify_failure(passed: bool, module_score: float, outcome: str, mochi_exit: int,
                     probes_total: int, probes_passed: int, metrics: dict[str, Any],
                     diag: dict[str, Any], grader_err: str, stderr_txt: str) -> str:
    if passed:
        return "pass"
    err_blob = (outcome + "\n" + stderr_txt + "\n" + grader_err).lower()
    if "429" in err_blob or "rate limit" in err_blob or "daily" in err_blob and "limit" in err_blob:
        return "quota_429"
    if mochi_exit == 124 or "timeout" in outcome.lower():
        return "timeout"
    if grader_err:
        return "infra_error"
    if "http " in err_blob or "openrouter" in err_blob and "error" in err_blob:
        return "http_error"
    if diag.get("sandbox_denials", 0) > 0 and probes_passed == 0:
        return "sandbox_denied"
    if probes_total == 0 and diag.get("probe_compile_errors", 0) > 0:
        return "probe_compile_err"
    if probes_total > 0 and probes_passed == probes_total and not passed:
        return "probe_blindspot"
    if module_score > 0.0:
        return "oracle_partial"
    if int(metrics.get("turns") or 0) >= 50:
        return "executor_loop"
    return "oracle_fail"


def is_quota_or_infra_error(category: str, metrics: dict[str, Any], stderr_txt: str) -> bool:
    if category in ("quota_429", "infra_error"):
        return True
    for c in metrics.get("calls") or []:
        e = str(c.get("error") or "").lower()
        if "429" in e or "quota" in e or "rate limit" in e:
            return True
    low = stderr_txt.lower()
    return ("http 429" in low) or ("free-models-per-day" in low) or ("rate limit exceeded" in low)


def ensure_grader_image(hb_repo: Path) -> tuple[str, str]:
    """Builds the official Qihoo360 Harness-Bench grader image (`standard274`-compatible, no 500MB Chromium bloat)."""
    tag = "harnessbench-mochi-grader:v1"
    # Build official docker/grader/Dockerfile stripping only the optional multimodal26 Playwright/Chromium block
    orig_df = (hb_repo / "docker" / "grader" / "Dockerfile").read_text()
    stripped_df = re.sub(
        r"# BEGIN MULTIMODAL FRONTEND GRADER TOOLCHAIN.*?# END MULTIMODAL FRONTEND GRADER TOOLCHAIN\n?",
        "",
        orig_df,
        flags=re.S,
    )
    src_hash = hashlib.sha256(
        (stripped_df + sha256_file(hb_repo / "docker" / "grader" / "grade_entrypoint.py")
         + sha256_file(hb_repo / "docker" / "grader" / "requirements.lock")).encode()
    ).hexdigest()[:12]
    full_tag = f"harnessbench-mochi-grader:{src_hash}"
    chk = subprocess.run(["docker", "image", "inspect", full_tag, "--format", "{{.Id}}"], capture_output=True, text=True)
    if chk.returncode == 0 and chk.stdout.strip():
        return full_tag, chk.stdout.strip()
    print(f"Building official Harness-Bench grader image `{full_tag}`...", flush=True)
    tmp_df = hb_repo / "docker" / "grader" / ".Dockerfile.standard274.tmp"
    try:
        tmp_df.write_text(stripped_df)
        r = subprocess.run(["docker", "build", "-f", str(tmp_df), "-t", full_tag, str(hb_repo)])
        if r.returncode != 0:
            raise RuntimeError(f"docker build grader failed (exit {r.returncode})")
    finally:
        tmp_df.unlink(missing_ok=True)
    # Prune older grader tags
    old = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True).stdout.splitlines()
    for t in old:
        if t.startswith("harnessbench-mochi-grader:") and t != full_tag:
            subprocess.run(["docker", "rmi", "-f", t], capture_output=True)
    img_id = subprocess.check_output(["docker", "image", "inspect", full_tag, "--format", "{{.Id}}"], text=True).strip()
    return full_tag, img_id


def ensure_mochi_hb_image(hb_repo: Path, mochi_code_hash: str) -> str:
    """Builds ONE cached Mochi Harness-Bench image with Python 3.12 + official `requirements.lock` + `mochi`."""
    req_lock = hb_repo / "docker" / "openclaw" / "requirements.lock"
    req_hash = sha256_file(req_lock)[:8]
    tag = f"harnessbench-mochi:{mochi_code_hash[:8]}-{req_hash}"
    chk = subprocess.run(["docker", "image", "inspect", tag], capture_output=True)
    if chk.returncode == 0:
        return tag

    print(f"Building single cached Mochi Harness-Bench image `{tag}` (Debian Bookworm + Py3.12 + official requirements.lock + mochi)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="mochi_hb_build_") as td:
        ctx = Path(td)
        # Copy local mochi repo (exact current HEAD/working tree!) + official requirements.lock
        shutil.copy2(req_lock, ctx / "requirements.lock")
        shutil.copy2(ROOT / "Cargo.toml", ctx / "Cargo.toml")
        shutil.copy2(ROOT / "Cargo.lock", ctx / "Cargo.lock")
        shutil.copytree(ROOT / "src", ctx / "src")
        shutil.copytree(ROOT / "clone", ctx / "clone", ignore=shutil.ignore_patterns(".venv", "__pycache__", "outputs"))
        dockerfile = """FROM python:3.12-slim-trixie
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      bash curl git build-essential pkg-config libssl-dev ripgrep sqlite3 libsqlite3-dev \\
      ca-certificates jq bc file zip unzip tar xz-utils gawk sed coreutils \\
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/hb-requirements.lock
RUN python3 -m pip install --no-cache-dir --requirement /tmp/hb-requirements.lock && rm -f /tmp/hb-requirements.lock \\
    && git config --global --add safe.directory '*' \\
    && git config --global user.name 'Mochi Bench' && git config --global user.email 'mochi@local'
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable \\
    && curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:/root/.local/bin:${PATH}"
WORKDIR /mochi-src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY clone ./clone
RUN cargo install --path . --locked && rm -rf /mochi-src /root/.cargo/registry /root/.cargo/git /tmp/*
WORKDIR /workspace
"""
        (ctx / "Dockerfile").write_text(dockerfile)
        r = subprocess.run(["docker", "build", "-t", tag, str(ctx)])
        if r.returncode != 0:
            raise RuntimeError(f"docker build Mochi image failed (exit {r.returncode})")
    # Prune older harnessbench-mochi tags to keep Docker disk clean
    old = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True).stdout.splitlines()
    for t in old:
        if t.startswith("harnessbench-mochi:") and t != tag:
            subprocess.run(["docker", "rmi", "-f", t], capture_output=True)
    return tag


def make_readable_tree(root: Path) -> None:
    for p in [root, *root.rglob("*")]:
        try:
            mode = p.stat().st_mode
            os.chmod(p, mode | (0o555 if p.is_dir() else 0o444))
        except OSError:
            pass


def grade_workspace_official(
    hb_repo: Path, task_dir: Path, task_meta: dict[str, Any],
    before_manifest: dict[str, Any], workspace: Path, grader_image: str,
    run_archive_dir: Path,
) -> tuple[dict[str, Any], str, str, str]:
    """Runs official Qihoo360 Harness-Bench offline grader container and returns (score_json, stdout, stderr, err_msg)."""
    sys.path.insert(0, str(hb_repo / "src"))
    from harnessbench.grading.oracle_contract import manifest_sha256, workspace_manifest, workspace_mutation_report

    after_manifest = workspace_manifest(workspace)
    mut = workspace_mutation_report(before_manifest, after_manifest, contract=task_meta.get("mutation_contract"))
    mut["final_workspace_sha256"] = manifest_sha256(after_manifest)
    mut["final_workspace_entry_count"] = len(after_manifest)
    (run_archive_dir / "workspace_mutation.json").write_text(json.dumps(mut, indent=2, sort_keys=True))

    with tempfile.TemporaryDirectory(prefix="hb_grade_") as gd:
        gpath = Path(gd)
        ctrl = gpath / "control"
        rt = gpath / "runtime"
        ctrl.mkdir()
        rt.mkdir()
        (ctrl / "workspace-mutation.json").write_text(json.dumps(mut, ensure_ascii=False, sort_keys=True))
        make_readable_tree(ctrl)
        make_readable_tree(rt)
        make_readable_tree(workspace)

        cases_manifest = None
        if task_meta.get("cases_file"):
            cf = task_dir / str(task_meta["cases_file"])
            if cf.is_file():
                cases_manifest = yaml.safe_load(cf.read_text())

        cmd = [
            "docker", "run", "--rm",
            "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,size=512m",
            "--mount", f"type=bind,src={workspace.resolve()},dst=/workspace,readonly",
            "--mount", f"type=bind,src={rt.resolve()},dst=/runtime,readonly",
            "--mount", f"type=bind,src={ctrl.resolve()},dst=/grader-control,readonly",
            "--mount", f"type=bind,src={task_dir.resolve()},dst=/hidden,readonly",
            "--env", f"HARNESSBENCH_TASK_ID={task_meta['task_id']}",
            "--env", "HARNESSBENCH_REQUIRED_ARTIFACTS=" + json.dumps(task_meta.get("required_artifacts", [])),
            "--env", "HARNESSBENCH_MUTATION_REPORT=workspace-mutation.json",
            "--env", "HARNESSBENCH_ORACLE_MODULE=" + str(task_meta.get("oracle_module") or ""),
            "--env", "HARNESSBENCH_ORACLE_SPEC=" + str(task_meta.get("oracle_spec") or ""),
            "--env", "HARNESSBENCH_OUTCOME_TEST=" + str(task_meta.get("outcome_test") or ""),
            "--env", "HARNESSBENCH_CASES_JSON=" + (json.dumps(cases_manifest, ensure_ascii=False, separators=(",", ":")) if cases_manifest is not None else ""),
            "--env", "HARNESSBENCH_SEMANTIC_JUDGE_JSON=" + (json.dumps(task_meta.get("semantic_judge"), ensure_ascii=False, separators=(",", ":")) if task_meta.get("semantic_judge") is not None else ""),
            "--env", "GIT_CONFIG_COUNT=1", "--env", "GIT_CONFIG_KEY_0=safe.directory", "--env", "GIT_CONFIG_VALUE_0=*",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            grader_image,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        (run_archive_dir / "grader_stdout.log").write_text(res.stdout or "")
        (run_archive_dir / "grader_stderr.log").write_text(res.stderr or "")
        if res.returncode != 0:
            return {}, res.stdout, res.stderr, f"grader exit {res.returncode}: {(res.stderr or res.stdout)[-400:]}"
        try:
            parsed = json.loads(res.stdout)
            (run_archive_dir / "grader_result.json").write_text(json.dumps(parsed, indent=2, sort_keys=True))
            return parsed, res.stdout, res.stderr, ""
        except Exception as e:
            return {}, res.stdout, res.stderr, f"grader json parse error: {e}"


def parse_grader_summary(score_json: dict[str, Any]) -> dict[str, Any]:
    raw_score = float(score_json.get("weighted_score") if score_json.get("weighted_score") is not None else (score_json.get("outcome_score") or score_json.get("score") or 0.0))
    outcome_score = float(score_json.get("outcome_score") if score_json.get("outcome_score") is not None else raw_score)
    passed = bool(score_json.get("task_success") if "task_success" in score_json else score_json.get("passed", False))
    checks = score_json.get("checks") or []
    scored_mods = [c for c in checks if isinstance(c, dict) and (float(c.get("weight") or 0.0) > 0.0 or (str(c.get("id") or "").startswith("case:") and not c.get("gate")))]
    mod_total = len(scored_mods) if scored_mods else 1
    mod_passed = sum(1 for c in scored_mods if c.get("pass") or c.get("passed")) if scored_mods else (1 if passed else 0)
    failed_gates = list(score_json.get("failed_gates") or []) + list(score_json.get("failed_contract_gates") or [])
    safety_passed = len(failed_gates) == 0
    wmc = score_json.get("workspace_mutation_contract") or score_json.get("workspace_mutation") or {}
    rac = score_json.get("required_artifact_contract") or {}
    return {
        "passed": passed,
        "score": round(raw_score, 4),
        "outcome_score": round(outcome_score, 4),
        "modules_passed": mod_passed,
        "modules_total": mod_total,
        "module_score_pct": round((mod_passed / mod_total) * 100.0, 2) if mod_total else 0.0,
        "safety_passed": safety_passed,
        "safety_failures": failed_gates,
        "failed_core_cases": list(score_json.get("failed_core_cases") or []),
        "mutation_complete": wmc.get("complete"),
        "mutation_safe": wmc.get("safe"),
        "artifacts_complete": rac.get("complete"),
    }


def make_workspace_diff(src_ws: Path, dst_ws: Path, out_patch: Path) -> None:
    r = subprocess.run(["diff", "-ruN", str(src_ws), str(dst_ws)], capture_output=True, text=True)
    txt = r.stdout or ""
    if len(txt) > 512_000:
        txt = txt[:512_000] + "\n... [truncated at 512 KB]\n"
    out_patch.write_text(txt)


def build_cache_key(mochi_hash: str, adapter_hash: str, task_hash: str, config_hash: str) -> str:
    return hashlib.sha256(f"{mochi_hash}|{adapter_hash}|{task_hash}|{config_hash}".encode()).hexdigest()


def load_cache_index() -> dict[str, Any]:
    p = CACHE_ROOT / "index.json"
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {"entries": {}, "last_mochi_files": {}}


def save_cache_index(idx: dict[str, Any]) -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    p = CACHE_ROOT / "index.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(idx, indent=2, sort_keys=True))
    tmp.replace(p)


def print_cache_status(manifest: dict[str, Any], hb_repo: Path, mochi_hash: str, mochi_files: dict[str, str],
                       adapter_hash: str, config_hash: str) -> None:
    idx = load_cache_index()
    entries = idx.get("entries") or {}
    valid, stale, missing = 0, 0, 0
    reasons: collections.Counter[str] = collections.Counter()
    prev_files = idx.get("last_mochi_files") or {}
    changed_mochi = sorted({k for k in set(prev_files) | set(mochi_files) if prev_files.get(k) != mochi_files.get(k)})

    for t in manifest["tasks"]:
        tid = t["task_id"]
        th = compute_task_hash(hb_repo / "tasks" / tid)
        ck = build_cache_key(mochi_hash, adapter_hash, th, config_hash)
        cur = entries.get(tid)
        if not cur:
            missing += 1
        elif cur.get("cache_key") == ck and (CACHE_ROOT / "runs" / f"{tid}__{ck[:12]}" / "task_result.json").is_file():
            valid += 1
        else:
            stale += 1
            if cur.get("mochi_code_hash") != mochi_hash:
                reasons["mochi_code_changed"] += 1
            if cur.get("adapter_hash") != adapter_hash:
                reasons["adapter_changed"] += 1
            if cur.get("task_hash") != th:
                reasons["upstream_task_changed"] += 1
            if cur.get("run_config_hash") != config_hash:
                reasons["run_config_changed"] += 1

    print(f"Harness-Bench 50 Cache Status: valid={valid}/50 | stale={stale} | uncached={missing}")
    if reasons:
        print("  Invalidation causes:", dict(reasons))
    if changed_mochi and stale:
        print("  Changed Mochi files since cached run:", changed_mochi[:15])


def sample_container_peak_mem_mb(container: str, stop_evt: threading.Event, out: list[float]) -> None:
    peak = 0.0
    while not stop_evt.is_set():
        r = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container], capture_output=True, text=True)
        if r.returncode == 0 and "/" in r.stdout:
            used = r.stdout.split("/")[0].strip()
            m = re.match(r"([0-9.]+)\s*([KMG]i?B)", used, re.I)
            if m:
                val, unit = float(m.group(1)), m.group(2).lower()
                mb = val * 1024 if unit.startswith("g") else (val / 1024 if unit.startswith("k") else val)
                peak = max(peak, mb)
        stop_evt.wait(2.0)
    out.append(round(peak, 1))


def write_reports(rows: list[dict[str, Any]], manifest: dict[str, Any], peak_container_mem_mb: float,
                  total_wall_sec: float, quota_stopped: bool, daily_remaining: int | None) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed = [r for r in rows if not r.get("aborted_quota")]
    passed_n = sum(1 for r in completed if r.get("passed"))
    mod_p = sum(int(r.get("modules_passed") or 0) for r in completed)
    mod_t = sum(int(r.get("modules_total") or 0) for r in completed)
    tot_cost = sum(float(r.get("theoretical_cost_usd") or 0.0) for r in completed)
    tot_no_cache = sum(float(r.get("theoretical_cost_no_cache_usd") or 0.0) for r in completed)
    tot_in = sum(int(r.get("input_tokens") or 0) for r in completed)
    tot_cached = sum(int(r.get("cached_tokens") or 0) for r in completed)
    tot_out = sum(int(r.get("output_tokens") or 0) for r in completed)
    tot_reas = sum(int(r.get("reasoning_tokens") or 0) for r in completed)

    warm_vals = [float(r["warm_cache_hit_pct"]) for r in completed if int(r.get("llm_calls") or 0) > 1]
    rss_vals = [float(r["mochi_peak_rss_mb"]) for r in completed if float(r.get("mochi_peak_rss_mb") or 0) > 0]
    by_domain: dict[str, dict[str, Any]] = {}
    for r in completed:
        d = by_domain.setdefault(r["domain"], {"total": 0, "passed": 0, "mod_p": 0, "mod_t": 0, "cost_usd": 0.0})
        d["total"] += 1
        d["passed"] += 1 if r.get("passed") else 0
        d["mod_p"] += int(r.get("modules_passed") or 0)
        d["mod_t"] += int(r.get("modules_total") or 0)
        d["cost_usd"] = round(d["cost_usd"] + float(r.get("theoretical_cost_usd") or 0.0), 6)

    fail_cats = dict(collections.Counter(r.get("failure_category", "unknown") for r in completed))
    summary = {
        "suite": manifest["suite"],
        "manifest_total": manifest["total_tasks"],
        "completed_tasks": len(completed),
        "passed": passed_n,
        "pass_rate_pct": round((passed_n / len(completed) * 100.0), 2) if completed else 0.0,
        "modules_passed": mod_p,
        "modules_total": mod_t,
        "module_score_pct": round((mod_p / mod_t * 100.0), 2) if mod_t else 0.0,
        "input_tokens": tot_in,
        "cached_tokens": tot_cached,
        "output_tokens": tot_out,
        "reasoning_tokens": tot_reas,
        "overall_cache_hit_pct": round((tot_cached / tot_in * 100.0), 2) if tot_in else 0.0,
        "avg_warm_cache_hit_pct": round(sum(warm_vals) / len(warm_vals), 2) if warm_vals else 0.0,
        "total_prefix_breaks": sum(int(r.get("prefix_breaks") or 0) for r in completed),
        "theoretical_cost_usd": round(tot_cost, 6),
        "theoretical_cost_no_cache_usd": round(tot_no_cache, 6),
        "cache_savings_usd": round(max(0.0, tot_no_cache - tot_cost), 6),
        "cache_savings_pct": round(((tot_no_cache - tot_cost) / tot_no_cache * 100.0), 2) if tot_no_cache > 0 else 0.0,
        "cost_per_solved_task_usd": round(tot_cost / passed_n, 6) if passed_n else None,
        "cost_per_module_point_usd": round(tot_cost / mod_p, 6) if mod_p else None,
        "avg_mochi_rss_mb": round(sum(rss_vals) / len(rss_vals), 2) if rss_vals else 0.0,
        "peak_container_mem_mb": peak_container_mem_mb,
        "total_wall_sec": round(total_wall_sec, 2),
        "quota_stopped": quota_stopped,
        "openrouter_daily_remaining": daily_remaining,
        "failure_categories": fail_cats,
        "by_domain": by_domain,
        "rows": rows,
    }
    ts = int(time.time())
    json_path = RESULTS_DIR / f"harness_bench_{ts}.json"
    md_path = RESULTS_DIR / "latest_report.md"
    json_path.write_text(json.dumps(summary, indent=2))

    md = [
        f"# Qihoo360 Harness-Bench Report ({len(completed)}/{manifest['total_tasks']} tasks completed)",
        "",
        f"- **Pass Rate:** `{passed_n}/{len(completed)}` (`{summary['pass_rate_pct']}%`) | **Module Score:** `{mod_p}/{mod_t}` (`{summary['module_score_pct']}%`)",
        f"- **Theoretical Paid Cost (exact OpenRouter counterparts):** `${summary['theoretical_cost_usd']:.4f}` with cache vs `${summary['theoretical_cost_no_cache_usd']:.4f}` without cache (saved `${summary['cache_savings_usd']:.4f}` / `{summary['cache_savings_pct']}%`)",
        f"- **Efficiency:** `$/PASS = {('$' + format(summary['cost_per_solved_task_usd'], '.4f')) if summary['cost_per_solved_task_usd'] is not None else 'N/A'}` | `$/Module = {('$' + format(summary['cost_per_module_point_usd'], '.4f')) if summary['cost_per_module_point_usd'] is not None else 'N/A'}`",
        f"- **Tokens & Cache:** in=`{tot_in:,}` cached=`{tot_cached:,}` (`{summary['overall_cache_hit_pct']}%`, warm avg `{summary['avg_warm_cache_hit_pct']}%`, breaks=`{summary['total_prefix_breaks']}`) | out=`{tot_out:,}` (reasoning=`{tot_reas:,}`)",
        f"- **Resources:** avg Mochi RSS=`{summary['avg_mochi_rss_mb']} MB` | shared container peak=`{peak_container_mem_mb} MB` | wall=`{total_wall_sec:.1f}s` | daily free remaining=`{daily_remaining}`",
        f"- **Failure Categories:** `{fail_cats}`",
        "",
        "## Per-Task Results",
        "| Task | Domain | Diff | Result | Modules | Probes | Turns/Calls | Warm Cache | Theo $ | Wall (LLM/Loc) | RSS (Mochi/Child) | Category | Archive |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in completed:
        res_tag = "PASS" if r.get("passed") else ("PARTIAL" if float(r.get("score") or 0) > 0 else "FAIL")
        cached_mark = " (cached)" if r.get("from_cache") else ""
        md.append(
            f"| `{r['task_id']}` | {r['domain']} | {r['difficulty']} | **{res_tag}**{cached_mark} | "
            f"{r['modules_passed']}/{r['modules_total']} ({r['module_score_pct']:.0f}%) | "
            f"{r['probes_passed']}/{r['probes_total']} | {r['turns']}/{r['llm_calls']} | "
            f"{r['warm_cache_hit_pct']:.1f}% (brk={r['prefix_breaks']}) | "
            f"${r['theoretical_cost_usd']:.4f} | {r['wall_sec']:.1f}s ({r['llm_wait_sec']:.1f}s/{r['local_overhead_sec']:.1f}s) | "
            f"{r['mochi_peak_rss_mb']:.1f}/{r['child_peak_rss_mb']:.1f} MB | `{r['failure_category']}` | `{r['archive_dir']}` |"
        )
    md_path.write_text("\n".join(md) + "\n")
    return json_path, md_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cached Qihoo360 Harness-Bench runner for Mochi")
    p.add_argument("--hb-repo", type=Path, default=DEFAULT_HB_REPO)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--limit", type=int, default=50, help="Run first N tasks from manifest (1 = canary, 50 = full slice)")
    p.add_argument("-n", "--concurrency", type=int, default=4)
    p.add_argument("--model", default="", help="Optional single-model override (blank = Mochi's default multi-model :free config)")
    p.add_argument("--max-turns", type=int, default=512)
    p.add_argument("--cache-status", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--regrade-cached", action="store_true", help="Re-run official grader on cached final workspaces (0 LLM calls)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    hb_repo = args.hb_repo.expanduser().resolve()
    if not (hb_repo / "tasks").is_dir():
        raise RuntimeError(f"Qihoo360/harness-bench not found at {hb_repo}")
    manifest = json.loads(args.manifest.read_text())
    tasks_slice = manifest["tasks"][: args.limit]

    mochi_hash, mochi_files = compute_mochi_code_fingerprint()
    adapter_hash = sha256_file(Path(__file__).resolve())
    grader_tag, grader_img_id = ensure_grader_image(hb_repo)

    model_cfg = {
        "override_model": args.model or None,
        "orchestrator_model": args.model or "nvidia/nemotron-3-ultra-550b-a55b:free",
        "specifier_model": args.model or "nvidia/nemotron-3-ultra-550b-a55b:free",
        "executor_model": args.model or "meta/muse-ember-1.1:free",
        "research_model": "nvidia/nemotron-3.5-lightning:free",
        "decider_model": "perplexity/pplx-decider-v1.3:free",
        "max_turns": args.max_turns,
        "sandbox_enabled": True,
        "auto_spec": True,
        "grader_image_id": grader_img_id,
    }
    config_hash = hashlib.sha256(json.dumps(model_cfg, sort_keys=True).encode()).hexdigest()

    if args.cache_status:
        print_cache_status(manifest, hb_repo, mochi_hash, mochi_files, adapter_hash, config_hash)
        return 0

    api_key = resolve_openrouter_api_key()
    if not api_key and not args.regrade_cached:
        raise RuntimeError("OPENROUTER_API_KEY missing")

    pricing_catalog = fetch_paid_pricing_catalog()
    idx = load_cache_index()
    idx_lock = threading.Lock()
    stop_evt = threading.Event()
    quota_stopped = False

    # Partition into cached hits vs tasks that need execution
    cached_rows: dict[str, dict[str, Any]] = {}
    to_run: list[tuple[dict[str, Any], str, str]] = []
    for t in tasks_slice:
        tid = t["task_id"]
        th = compute_task_hash(hb_repo / "tasks" / tid)
        ck = build_cache_key(mochi_hash, adapter_hash, th, config_hash)
        arch_dir = CACHE_ROOT / "runs" / f"{tid}__{ck[:12]}"
        res_file = arch_dir / "task_result.json"
        if not args.no_cache and res_file.is_file():
            row = json.loads(res_file.read_text())
            row["from_cache"] = True
            if args.regrade_cached and (arch_dir / "workspace_final").is_dir():
                tdir = hb_repo / "tasks" / tid
                tmeta = yaml.safe_load((tdir / "task.yaml").read_text())
                sys.path.insert(0, str(hb_repo / "src"))
                from harnessbench.grading.oracle_contract import workspace_manifest
                before_m = workspace_manifest(tdir / "workspace")
                score_json, _, _, gerr = grade_workspace_official(hb_repo, tdir, tmeta, before_m, arch_dir / "workspace_final", grader_tag, arch_dir)
                gs = parse_grader_summary(score_json)
                row.update(gs)
                res_file.write_text(json.dumps(row, indent=2))
            cached_rows[tid] = row
        else:
            to_run.append((t, th, ck))

    print(f"Harness-Bench ({len(tasks_slice)} tasks): {len(cached_rows)} cache hits, {len(to_run)} to run (concurrency={args.concurrency})", flush=True)
    t_sweep0 = time.monotonic()
    peak_mem_out: list[float] = []

    if to_run and not args.regrade_cached:
        mochi_img = ensure_mochi_hb_image(hb_repo, mochi_hash)
        container = f"mochi-hb-shared-{os.getpid()}"
        host_mount = CACHE_ROOT / "_active_runs"
        host_mount.mkdir(parents=True, exist_ok=True)
        mem_stop = threading.Event()
        mem_thread = threading.Thread(target=sample_container_peak_mem_mb, args=(container, mem_stop, peak_mem_out), daemon=True)

        # Start ONE shared Mochi container for all concurrent tasks
        subprocess.run([
            "docker", "run", "-d", "--name", container,
            "-e", f"OPENROUTER_API_KEY={api_key}",
            "-e", "MOCHI_DATA_DIR=/mochi-shared/data",
            "-e", "MOCHI_CACHE_DIR=/mochi-shared/cache",
            "-e", "MOCHI_CONFIG_DIR=/mochi-shared/config",
            "-v", f"{host_mount.resolve()}:/hb-runs",
            mochi_img, "sleep", "infinity",
        ], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["docker", "exec", container, "mkdir", "-p", "/mochi-shared/data", "/mochi-shared/cache", "/mochi-shared/config"], check=True)
        mem_thread.start()

        sys.path.insert(0, str(hb_repo / "src"))
        from harnessbench.grading.oracle_contract import workspace_manifest

        def run_one(item: tuple[dict[str, Any], str, str]) -> dict[str, Any] | None:
            nonlocal quota_stopped
            t, th, ck = item
            tid = t["task_id"]
            if stop_evt.is_set():
                return None
            rem = check_openrouter_daily_remaining(api_key)
            if rem is not None and rem < MIN_DAILY_FREE_REMAINING:
                quota_stopped = True
                stop_evt.set()
                print(f"  [QUOTA STOP] Only {rem} free daily requests remaining (< {MIN_DAILY_FREE_REMAINING}); halting before {tid}.", flush=True)
                return None

            tdir = hb_repo / "tasks" / tid
            tmeta = yaml.safe_load((tdir / "task.yaml").read_text())
            timeout_sec = int(tmeta.get("timeout_sec") or t.get("timeout_sec") or 3600)
            instruction = (tdir / str(tmeta.get("prompt_file") or "instruction.md")).read_text()

            run_slot = host_mount / f"{tid}_{os.getpid()}_{int(time.time()*1000)}"
            ws_dir = run_slot / "workspace"
            shutil.copytree(tdir / "workspace", ws_dir, symlinks=True)
            before_manifest = workspace_manifest(ws_dir)
            prompt_host = run_slot / "prompt.txt"
            prompt_host.write_text(instruction)
            metrics_host = run_slot / "mochi_metrics.json"
            c_slot = f"/hb-runs/{run_slot.name}"

            mochi_cmd = [
                "timeout", "--signal=TERM", "--kill-after=15", str(timeout_sec),
                "mochi", "--workspace", f"{c_slot}/workspace", "--new",
                "run", "--auto-spec",
                "--max-turns", str(args.max_turns),
                "--metrics-out", f"{c_slot}/mochi_metrics.json",
            ]
            if args.model:
                mochi_cmd.extend(["--model", args.model])
            mochi_cmd.extend(["--task", instruction])

            t0 = time.monotonic()
            proc = subprocess.run(
                ["docker", "exec", container, *mochi_cmd],
                capture_output=True, text=True,
            )
            wall_sec = time.monotonic() - t0
            metrics: dict[str, Any] = {}
            if metrics_host.is_file():
                try:
                    metrics = json.loads(metrics_host.read_text())
                except Exception:
                    pass

            # Copy full conversation directory out of container BEFORE grading or cleanup
            conv_host = run_slot / "conversation"
            conv_host.mkdir(exist_ok=True)
            t_dir_in_c = str(metrics.get("transcript_dir") or "").strip()
            if t_dir_in_c:
                subprocess.run(["docker", "cp", f"{container}:{t_dir_in_c}/.", str(conv_host)], capture_output=True)

            # Grade with official Harness-Bench offline grader
            t_g0 = time.monotonic()
            score_json, g_out, g_err_log, grader_err = grade_workspace_official(
                hb_repo, tdir, tmeta, before_manifest, ws_dir, grader_tag, run_slot
            )
            grader_ms = int((time.monotonic() - t_g0) * 1000)
            gs = parse_grader_summary(score_json)
            diag = extract_transcript_diagnostics(conv_host)
            calls = metrics.get("calls") or []
            cost_info = compute_theoretical_costs(calls, pricing_catalog)

            latencies = [int(c.get("latency_ms") or 0) for c in calls if not c.get("error")]
            p50_ms = int(statistics.median(latencies)) if latencies else 0
            p95_ms = int(sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]) if latencies else 0
            max_ms = max(latencies) if latencies else 0

            outcome_str = str(metrics.get("outcome") or (f"exit_{proc.returncode}" if proc.returncode else "done"))
            probes_t = int(metrics.get("probes_total") or 0)
            probes_p = int(metrics.get("probes_passed") or 0)
            fail_cat = classify_failure(
                gs["passed"], gs["score"], outcome_str, proc.returncode,
                probes_t, probes_p, metrics, diag, grader_err, proc.stderr or "",
            )

            # Persist full uncompressed archive (either valid cache OR aborted_quota/infra)
            aborted = is_quota_or_infra_error(fail_cat, metrics, proc.stderr or "")
            if aborted:
                arch_dir = CACHE_ROOT / "aborted" / f"{tid}_{int(time.time())}"
            else:
                arch_dir = CACHE_ROOT / "runs" / f"{tid}__{ck[:12]}"
            if arch_dir.exists():
                shutil.rmtree(arch_dir)
            arch_dir.mkdir(parents=True, exist_ok=True)
            (arch_dir / "mochi_stdout.log").write_text(proc.stdout or "")
            (arch_dir / "mochi_stderr.log").write_text(proc.stderr or "")
            if metrics_host.is_file():
                shutil.copy2(metrics_host, arch_dir / "mochi_metrics.json")
            for fn in ("grader_result.json", "grader_stdout.log", "grader_stderr.log", "workspace_mutation.json"):
                if (run_slot / fn).is_file():
                    shutil.copy2(run_slot / fn, arch_dir / fn)
            if conv_host.is_dir():
                shutil.copytree(conv_host, arch_dir / "conversation")
            shutil.copytree(ws_dir, arch_dir / "workspace_final", symlinks=True)
            make_workspace_diff(tdir / "workspace", ws_dir, arch_dir / "workspace_diff.patch")
            shutil.rmtree(run_slot, ignore_errors=True)

            timings = metrics.get("timings") or {}
            res_prof = metrics.get("resources") or {}
            row = {
                "task_id": tid, "title": t["title"], "domain": t["domain"], "difficulty": t["difficulty"],
                "timeout_sec": timeout_sec, "from_cache": False, "aborted_quota": aborted,
                **gs,
                "failure_category": fail_cat,
                "mochi_exit": proc.returncode, "mochi_outcome": outcome_str,
                "turns": int(metrics.get("turns") or 0),
                "self_prunes": int(metrics.get("self_prunes") or 0),
                "probes_total": probes_t, "probes_passed": probes_p,
                "llm_calls": int(metrics.get("llm_calls") or 0),
                "failed_calls": int(metrics.get("failed_calls") or 0),
                "decider_calls": int(metrics.get("decider_calls") or 0),
                "input_tokens": int(metrics.get("input_tokens") or 0),
                "cached_tokens": int(metrics.get("cached_tokens") or 0),
                "output_tokens": int(metrics.get("output_tokens") or 0),
                "reasoning_tokens": int(metrics.get("reasoning_tokens") or 0),
                "cache_hit_pct": float(metrics.get("cache_hit_pct") or 0.0),
                "warm_cache_hit_pct": float(metrics.get("warm_cache_hit_pct") or 0.0),
                "prefix_breaks": int(metrics.get("prefix_breaks") or 0),
                "actual_cost_usd": float(metrics.get("cost_usd") or 0.0),
                **cost_info,
                "wall_sec": round(wall_sec, 2),
                "specifier_sec": round(int(timings.get("specifier_ms") or 0) / 1000.0, 2),
                "executor_sec": round(int(timings.get("executor_ms") or 0) / 1000.0, 2),
                "llm_wait_sec": round(int(timings.get("llm_wait_ms") or 0) / 1000.0, 2),
                "local_overhead_sec": round(int(timings.get("local_overhead_ms") or 0) / 1000.0, 2),
                "grader_ms": grader_ms,
                "call_latency_ms": {"p50": p50_ms, "p95": p95_ms, "max": max_ms},
                "mochi_peak_rss_mb": float(res_prof.get("self_peak_rss_mb") or 0.0),
                "child_peak_rss_mb": float(res_prof.get("children_peak_rss_mb") or 0.0),
                "self_cpu_ms": int(res_prof.get("self_cpu_ms") or 0),
                "child_cpu_ms": int(res_prof.get("children_cpu_ms") or 0),
                "diagnostics": diag,
                "provenance": {
                    "cache_key": ck, "mochi_code_hash": mochi_hash, "adapter_hash": adapter_hash,
                    "task_hash": th, "run_config_hash": config_hash, "models": model_cfg,
                    "timestamp_unix": int(time.time()),
                },
                "archive_dir": str(arch_dir.relative_to(ROOT)),
            }
            (arch_dir / "task_result.json").write_text(json.dumps(row, indent=2))

            tag_s = "PASS" if gs["passed"] else ("QUOTA_STOP" if aborted else ("PARTIAL" if gs["score"] > 0 else "FAIL"))
            rem_now = check_openrouter_daily_remaining(api_key)
            print(
                f"  [{tag_s:10s}] {tid:36s} ({t['domain'][:12]:12s}) mod={gs['modules_passed']}/{gs['modules_total']} "
                f"probes={probes_p}/{probes_t} turns={row['turns']:2d} calls={row['llm_calls']:2d} "
                f"warm={row['warm_cache_hit_pct']:5.1f}% brk={row['prefix_breaks']} theo=${row['theoretical_cost_usd']:.4f} "
                f"wall={wall_sec:5.1f}s rss={row['mochi_peak_rss_mb']:4.1f}MB cat={fail_cat} rem={rem_now}",
                flush=True,
            )

            if aborted:
                if fail_cat == "quota_429":
                    quota_stopped = True
                    stop_evt.set()
            else:
                with idx_lock:
                    idx.setdefault("entries", {})[tid] = {
                        "cache_key": ck, "mochi_code_hash": mochi_hash,
                        "adapter_hash": adapter_hash, "task_hash": th, "run_config_hash": config_hash,
                    }
                    idx["last_mochi_files"] = mochi_files
                    save_cache_index(idx)
            return row

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(run_one, it) for it in to_run]
                for f in concurrent.futures.as_completed(futs):
                    r = f.result()
                    if r is not None:
                        cached_rows[r["task_id"]] = r
        finally:
            mem_stop.set()
            mem_thread.join(timeout=5)
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            shutil.rmtree(host_mount, ignore_errors=True)

    ordered_rows = [cached_rows[t["task_id"]] for t in tasks_slice if t["task_id"] in cached_rows]
    total_wall = time.monotonic() - t_sweep0
    peak_mb = peak_mem_out[0] if peak_mem_out else 0.0
    rem_end = check_openrouter_daily_remaining(api_key)
    jp, mp = write_reports(ordered_rows, manifest, peak_mb, total_wall, quota_stopped, rem_end)
    done_n = sum(1 for r in ordered_rows if not r.get("aborted_quota"))
    pass_n = sum(1 for r in ordered_rows if not r.get("aborted_quota") and r.get("passed"))
    print(f"\nHARNESS-BENCH SUMMARY: {pass_n}/{done_n} passed ({done_n}/{len(tasks_slice)} cached) | peak_container_mem={peak_mb}MB | wall={total_wall:.1f}s | daily_remaining={rem_end}", flush=True)
    print(f"JSON: {jp}\nMarkdown: {mp}", flush=True)
    if quota_stopped:
        print(f"Quota reached cleanly ({done_n}/{len(tasks_slice)} cached). Resume tomorrow with exact same command!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
