"""Offline unit tests for Mochi's unified Harbor benchmark runner (`benchmarks/run.py`)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import run as bench_run  # noqa: E402


class TestBenchmarkRunner(unittest.TestCase):
    def test_task_filter_patterns_handles_bare_and_qualified_names(self) -> None:
        self.assertEqual(
            bench_run._task_filter_patterns("vllm-deepseek-streaming"),
            ["vllm-deepseek-streaming", "*/vllm-deepseek-streaming"],
        )
        self.assertEqual(
            bench_run._task_filter_patterns("terminal-bench/vllm-deepseek-streaming"),
            ["terminal-bench/vllm-deepseek-streaming"],
        )
        self.assertEqual(
            bench_run._task_filter_patterns("*deepseek*"),
            ["*deepseek*"],
        )

    def test_build_harbor_cmd_dataset_uses_include_and_exclude_patterns(self) -> None:
        cmd = bench_run.build_harbor_cmd(
            dataset="terminal-bench/terminal-bench-cpu-only",
            local_path=None,
            model="freellmapi:auto",
            sandbox="docker",
            k=1,
            concurrency=1,
            limit=5,
            jobs_dir=Path("/tmp/jobs"),
            job_name="job1",
            task="vllm-deepseek-streaming",
            exclude={"done-task", "terminal-bench/other-done"},
        )
        self.assertIn("-d", cmd)
        self.assertNotIn("-p", cmd)
        self.assertNotIn("-t", cmd)
        self.assertIn("freellmapi/auto", cmd)
        # Bare task name expands to both bare and org-prefixed fnmatch patterns.
        i_vals = [cmd[idx + 1] for idx, tok in enumerate(cmd) if tok == "-i"]
        self.assertEqual(i_vals, ["vllm-deepseek-streaming", "*/vllm-deepseek-streaming"])
        x_vals = [cmd[idx + 1] for idx, tok in enumerate(cmd) if tok == "-x"]
        self.assertEqual(x_vals, ["done-task", "*/done-task", "terminal-bench/other-done"])

    def test_build_harbor_cmd_local_path_uses_p_flag(self) -> None:
        local_dir = Path("/tmp/cve-bench-hard")
        cmd = bench_run.build_harbor_cmd(
            dataset=None,
            local_path=local_dir,
            model="openrouter:anthropic/claude-sonnet-4",
            sandbox="docker",
            k=1,
            concurrency=2,
            limit=None,
            jobs_dir=Path("/tmp/jobs"),
            job_name="cve_job",
            task=None,
            exclude=set(),
        )
        self.assertIn("-p", cmd)
        self.assertEqual(cmd[cmd.index("-p") + 1], str(local_dir))
        self.assertNotIn("-d", cmd)
        self.assertEqual(cmd[cmd.index("-m") + 1], "openrouter/anthropic/claude-sonnet-4")

    def test_resolve_dataset_source_cve_bench_hard_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"MOCHI_CVE_BENCH_HARD_PATH": tmp}, clear=False):
                ds, lp, label = bench_run.resolve_dataset_source("cve-bench-hard", None, None)
                self.assertIsNone(ds)
                self.assertEqual(lp, Path(tmp).resolve())
                self.assertTrue(label.startswith("local:"))

            # Explicit `--dataset` overrides local default once published to Harbor Hub.
            ds, lp, label = bench_run.resolve_dataset_source("cve-bench-hard", "org/cve-bench-hard@1.0", None)
            self.assertEqual(ds, "org/cve-bench-hard@1.0")
            self.assertIsNone(lp)
            self.assertEqual(label, "org/cve-bench-hard@1.0")

            # Passing both `--dataset` and `--path` fails closed.
            with self.assertRaises(SystemExit):
                bench_run.resolve_dataset_source("cve-bench-hard", "org/ds", tmp)

    def test_cve_bench_hard_missing_local_dir_fails_closed_and_dry_run_succeeds(self) -> None:
        env = dict(os.environ)
        env["MOCHI_CVE_BENCH_HARD_PATH"] = "/nonexistent/mochi-cve-bench-hard-missing"
        dry = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "run.py"), "--bench", "cve-bench-hard", "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("-p /nonexistent/mochi-cve-bench-hard-missing", dry.stdout)

        real = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "run.py"), "--bench", "cve-bench-hard"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(real.returncode, 0)
        self.assertIn("Local benchmark dataset not found", real.stderr)

    def test_ensure_linux_rust_bundle_reuses_cached_tarball(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            expected = cache_dir / "rust-minimal-linux-amd64.tar.gz"
            expected.write_bytes(b"fake-tarball")
            with mock.patch.object(bench_run, "BIN_CACHE_DIR", cache_dir), mock.patch.object(
                bench_run.subprocess, "run"
            ) as run_mock:
                got = bench_run.ensure_linux_rust_bundle("amd64")
                self.assertEqual(got, expected)
                run_mock.assert_not_called()

    def test_strip_provider_prefix_and_streaming_summarize_job(self) -> None:
        import json

        self.assertEqual(bench_run._strip_provider_prefix("openrouter:z-ai/glm-5.1"), "z-ai/glm-5.1")
        self.assertEqual(bench_run._strip_provider_prefix("opencode:muse-ember-1.1"), "muse-ember-1.1")
        self.assertEqual(bench_run._strip_provider_prefix("freellmapi:auto"), "auto")
        self.assertEqual(bench_run._strip_provider_prefix("anthropic/claude-sonnet-4"), "anthropic/claude-sonnet-4")

        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            trial_dir = job_dir / "t1"
            (trial_dir / "agent").mkdir(parents=True)
            (trial_dir / "result.json").write_text(json.dumps({
                "task_name": "demo-task",
                "verifier_result": {"rewards": {"reward": 1.0}},
            }), encoding="utf-8")
            (trial_dir / "agent" / "system.jsonl").write_text(
                json.dumps({"event": "llm_call", "session": "specifier", "model": "openrouter:z-ai/glm-5.1:free", "input_tokens": 1000, "cached_tokens": 500, "output_tokens": 200, "latency_ms": 400}) + "\n"
                + json.dumps({"event": "run_summary", "outcome": "done", "model": "openrouter:z-ai/glm-5.1:free", "input_tokens": 1000, "cached_tokens": 500, "output_tokens": 200, "timings": {"wall_ms": 1200, "llm_wait_ms": 400, "local_overhead_ms": 800}, "resources": {"self_peak_rss_mb": 42.5}}) + "\n",
                encoding="utf-8",
            )
            fake_pricing = {"openrouter:z-ai/glm-5.1:free": {"paid_model": "z-ai/glm-5.1", "input": 1e-6, "cache_read": 2.5e-7, "output": 4e-6}}
            with mock.patch.object(bench_run, "fetch_paid_pricing", return_value=fake_pricing):
                summary = bench_run.summarize_job("tbench-cpu", "ds", job_dir, "abc123456789")
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["by_role"]["specifier"]["calls"], 1)
            self.assertNotIn("calls", summary["trials"][0])
            self.assertGreater(summary["theoretical_paid_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
