# Mochi Benchmarks

All Mochi benchmarks run the **exact same compiled `mochi` Rust binary** (`mochi --workspace . --new run --auto-spec --metrics-out ...`) on one unified evaluation runtime: **[Harbor](https://www.harborframework.com/)** (`uvx --from harbor`).

- **Fast install:** `benchmarks/run.py` builds & caches one Linux release binary (`benchmarks/cache/bin/`) keyed by `src/` + `Cargo.lock` SHA-256 and uploads it straight into each Harbor container (`<0.3s` per task) instead of compiling Rust inside every container.
- **Automatic code-hash cache invalidation & multi-day resume:** Job directories default to `benchmarks/results/<bench>/<bench>__<model>__<code_hash>/`. Re-running skips already-completed tasks; editing Mochi code rotates `<code_hash>` automatically so stale results are never reused.
- **Full telemetry:** Exports `mochi_summary.json` + `mochi_summary.md` with pass rate, token/cache breakdown, prefix breaks, live OpenRouter paid-counterpart theoretical cost, Mochi local overhead vs API wait, peak Mochi RSS, and per-role stats.

## Benchmarks

| Name (`--bench`) | Harbor Dataset | Tasks | Focus |
| :--- | :--- | ---: | :--- |
| `tbench` | `terminal-bench/terminal-bench@4.1.0` | 66 | CLI, coding, debugging & systems autonomy (RewardKit-hardened) |
| `tbench-cpu` | `terminal-bench/terminal-bench-cpu-only` | 63 | Terminal-Bench CPU-only subset (no GPU required) |
| `featurebench-lite` | `featurebench/featurebench-lite` | 30 | End-to-end multi-file feature implementation in real repos |
| `skillsbench` | `benchflow/skillsbench` | 87 | Real-world multi-domain workflows & skill utilization |
| `gaia` | `gaia/gaia` | 165 | Web research, local file analysis & multimodal reasoning |

## Prerequisites
- `OPENROUTER_API_KEY` exported in your shell (or saved via `mochi setup` in `~/.config/mochi/config.json`)
- `uv` (`uvx`) installed
- Docker running locally (or `--sandbox modal|daytona` for cloud sandboxes)

## Usage

```bash
# List all configured benchmarks
python3 benchmarks/run.py --list

# Preview command (no containers started)
python3 benchmarks/run.py --bench featurebench-lite --limit 5 --dry-run

# Run FeatureBench Lite (30 tasks, 4 concurrent)
python3 benchmarks/run.py --bench featurebench-lite -n 4

# Run Terminal-Bench 4.1 on a frontier model (k=5 leaderboard protocol)
python3 benchmarks/run.py --bench tbench --model anthropic/claude-sonnet-4 -k 5 -n 4

# Run SkillsBench or GAIA (full or bounded subset)
python3 benchmarks/run.py --bench skillsbench -n 4
python3 benchmarks/run.py --bench gaia --limit 50 -n 4

# Run any other Harbor registry dataset directly
python3 benchmarks/run.py --dataset snorkel-ai/senior-swe-bench-v2026.06 --limit 10 -n 4

# Regenerate telemetry & theoretical-cost summary from an existing job dir
python3 benchmarks/run.py --bench featurebench-lite --report
```

## Layout
- `benchmarks/run.py` — Unified Harbor benchmark CLI, binary cache builder, resume logic, and telemetry summarizer
- `benchmarks/adapters/harbor_mochi.py` — Harbor 0.28+ `BaseInstalledAgent` adapter wrapping the compiled `mochi` binary
