# Mochi Benchmarks

Reproducible evaluation harness for **Mochi**, split cleanly into fast/cheap development sweeps and public release benchmarks.

## Runner Architecture

| Mode | Benchmarks | Runner | Purpose |
| :--- | :--- | :--- | :--- |
| `--mode dev` | Local `dev_fast.yaml` + **OpenBench** (`groq/openbench`) + optional 10-task TB-2.1 smoke | `MochiOpenBenchAgent` + `benchmarks/run.py` | Fast **$1–$2** iteration on loop turns, **KV prompt cache hit %**, `mark_prunable` GC, and token cost. |
| `--mode release` | **Terminal-Bench 2.1** (`terminal-bench/terminal-bench-2-1`, `-k 5`) + **Qihoo360 Harness-Bench** (300 tasks, 6 families) | **Harbor** (`--agent-import-path benchmarks.adapters.harbor_mochi:MochiHarborAgent`) + Harness-Bench Docker controller | Public README numbers proving both coding/CLI strength and research/general workflow strength. |

## Setup

```bash
# 1. Build the release binary
cargo build --release

# 2. Install isolated Python benchmark tooling via uv
uv sync --project benchmarks --extra all
# (or `uv tool install harbor` for standalone Harbor CLI)

# 3. Export API credentials (never hardcode keys)
export OPENROUTER_API_KEY="sk-or-v1-..."
export EXA_API_KEY="..."   # optional: enables Exa lite/auto web research during benchmarks
```

## Quick Commands

```bash
# Dev sweep ($1-$2 hard budget cap, prints cache hit % and baseline diff)
python3 benchmarks/run.py --mode dev --max-budget 2.00 --save-baseline

# Dev dry-run (verify commands & suite wiring at $0.00)
python3 benchmarks/run.py --mode dev --dry-run --include-tb-smoke

# Release: Terminal-Bench 2.1 (Harbor) + Qihoo360 Harness-Bench
python3 benchmarks/run.py --mode release \
  --model anthropic/claude-sonnet-4 \
  --sandbox docker -k 5 -n 4 \
  --harness-bench-dir /path/to/Qihoo360/harness-bench
```

## Headless Contract

All three adapters invoke Mochi's non-interactive autonomous harness mode:

```bash
mochi --workspace <dir> --new run --auto-spec --no-sandbox \
  --model <slug> --max-turns <n> --metrics-out <path> --task "<prompt>"
```

- Runs **Specifier → compiled Rust Probes → Parallel Executors → WebResearch** with zero stdin prompts.
- `--no-sandbox` disables nested `procage` inside Docker containers (Docker itself provides OS isolation).
- Emits exact token, cached-token %, self-prune, probe pass/fail, and USD cost telemetry to `--metrics-out`.
