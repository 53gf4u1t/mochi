# Mochi Benchmarks

All Mochi benchmarks run the **exact same compiled `mochi` Rust binary** (`mochi --workspace . --new run --auto-spec --metrics-out ...`) on one unified evaluation runtime: **[Harbor](https://www.harborframework.com/)** (`uvx --from harbor`).

- **Fast install:** `benchmarks/run.py` builds & caches one Linux release binary (`benchmarks/cache/bin/`) keyed by `src/` + `Cargo.lock` SHA-256 and uploads it straight into each Harbor container (`<0.3s` per task) instead of compiling Rust inside every container.
- **Automatic code-hash cache invalidation & multi-day resume:** Job directories default to `benchmarks/results/<bench>/<bench>__<model>__<code_hash>/`. Re-running skips already-completed tasks; editing Mochi code rotates `<code_hash>` automatically so stale results are never reused.
- **Full telemetry:** Exports `mochi_summary.json` + `mochi_summary.md` with pass rate, token/cache breakdown, prefix breaks, live OpenRouter paid-counterpart theoretical cost, Mochi local overhead vs API wait, peak Mochi RSS, and per-role stats.

## Benchmarks

| Name (`--bench`) | Harbor Dataset / Source | Tasks | Focus |
| :--- | :--- | ---: | :--- |
| `tbench` | `terminal-bench/terminal-bench@4.1.0` | 66 | CLI, coding, debugging & systems autonomy (RewardKit-hardened) |
| `tbench-cpu` | `terminal-bench/terminal-bench-cpu-only` | 63 | Terminal-Bench CPU-only subset (no GPU required) |
| `featurebench-lite` | `featurebench/featurebench-lite` | 30 | End-to-end multi-file feature implementation in real repos |
| `skillsbench` | `benchflow/skillsbench` | 87 | Real-world multi-domain workflows & skill utilization |
| `gaia` | `gaia/gaia` | 165 | Web research, local file analysis & multimodal reasoning |
| `cve-bench-hard` | Local `--path` / `MOCHI_CVE_BENCH_HARD_PATH` (or `--dataset`) | 20 | **Reach goal:** vulnerability-isolated web-application exploitation |

> **CVE-Bench Hard note:** CVE-Bench Hard is not yet published on Harbor's public package registry. Place Harbor-formatted tasks at `benchmarks/datasets/cve-bench-hard` (gitignored), pass `--path <dir>`, export `MOCHI_CVE_BENCH_HARD_PATH=<dir>`, or pass `--dataset <harbor-slug>` once published.

## Prerequisites
- Provider credentials configured via `mochi auth login` (OpenCode, OpenRouter, or FreeLLMApi) or exported env vars (`OPENROUTER_API_KEY`, `OPENCODE_API_KEY`, or `FREELLMAPI_API_KEY` + `FREELLMAPI_URL`)
- `uv` (`uvx`) installed
- Docker running locally (or `--sandbox modal|daytona` for cloud sandboxes)

## Usage

```bash
# List all configured benchmarks
python3 benchmarks/run.py --list

# Preview command (no containers started)
python3 benchmarks/run.py --bench featurebench-lite --limit 5 --dry-run

# Run a single Terminal-Bench CPU task via local FreeLLMApi
python3 benchmarks/run.py --bench tbench-cpu --model freellmapi:auto --task vllm-deepseek-streaming -n 1

# Run FeatureBench Lite (30 tasks, 4 concurrent)
python3 benchmarks/run.py --bench featurebench-lite -n 4

# Run Terminal-Bench 4.1 on a frontier model (k=5 leaderboard protocol)
python3 benchmarks/run.py --bench tbench --model anthropic/claude-sonnet-4 -k 5 -n 4

# Run SkillsBench paired evaluation (`with` vs `without` task skills) or GAIA
python3 benchmarks/run.py --bench skillsbench --skills-mode with -n 4
python3 benchmarks/run.py --bench gaia --limit 50 -n 4

# Preview or run CVE-Bench Hard (reach goal, local Harbor task directory)
python3 benchmarks/run.py --bench cve-bench-hard --dry-run
python3 benchmarks/run.py --bench cve-bench-hard --path /path/to/cve-bench-hard -n 2

# Run any other Harbor registry dataset or local Harbor task directory directly
python3 benchmarks/run.py --dataset snorkel-ai/senior-swe-bench-v2026.06 --limit 10 -n 4
python3 benchmarks/run.py --path /path/to/custom-harbor-tasks --limit 5 -n 2

# Disable web research only for officially offline benchmarks
python3 benchmarks/run.py --bench tbench-cpu --no-web --limit 5 -n 2

# Regenerate telemetry & theoretical-cost summary from an existing job dir
python3 benchmarks/run.py --bench featurebench-lite --report
```

## Layout
- `benchmarks/run.py` — Unified Harbor benchmark CLI, binary cache builder, resume logic, and telemetry summarizer
- `benchmarks/adapters/harbor_mochi.py` — Harbor 0.28+ `BaseInstalledAgent` adapter wrapping the compiled `mochi` binary
