# Mochi Benchmarks (`--mode dev` & `--mode release`)

All benchmarks run the **exact same compiled `mochi` Rust binary** (`mochi run --auto-spec --metrics-out ...`) through thin Python/Docker adapters. `uvx` runs **OpenBench** (`rich<14`, Python 3.12) and **Harbor** (`rich>=14`) in isolated cached environments with zero local `.venv` conflicts.

## Prerequisites
- `OPENROUTER_API_KEY` exported in your shell
- `uv` (`uvx`) installed
- Docker running locally (or `--sandbox daytona|modal` for Harbor cloud sandboxes)

## 1. Dev Mode — Real OpenBench (`groq/openbench` Exercism)
Fast, cheap (`$0–$2`) sweeps on real upstream OpenBench Exercism coding exercises (no self-invented tasks):

```bash
# Preview resolved command
python3 benchmarks/run.py --mode dev --limit 5 --languages python,rust --dry-run

# Run 5 real OpenBench tasks on a free or cheap model
python3 benchmarks/run.py --mode dev --model nvidia/nemotron-3.5-super-vl:free --limit 5 --languages python,rust

# Optional: also run a 5-task Terminal-Bench sample slice via Harbor
python3 benchmarks/run.py --mode dev --limit 5 --include-tb-smoke
```

## 2. Release Mode — Terminal-Bench (Harbor) + Qihoo360 Harness-Bench
Public README benchmark runs:

```bash
# Terminal-Bench via Harbor (k=5 trials/task)
python3 benchmarks/run.py --mode release \
  --model anthropic/claude-sonnet-4 \
  --tb-dataset terminal-bench@2.0 \
  --sandbox docker -k 5 -n 4

# Add Qihoo360 Harness-Bench (requires local checkout of Qihoo360/harness-bench)
python3 benchmarks/run.py --mode release \
  --model anthropic/claude-sonnet-4 \
  --harness-bench-dir ~/src/harness-bench \
  --hb-suite general
```

## Layout
- `benchmarks/run.py` — Unified CLI (`--mode dev` / `--mode release`)
- `benchmarks/adapters/openbench_mochi.py` — Thin `BaseCodeAgent` adapter registering `mochi` with OpenBench
- `benchmarks/adapters/harbor_mochi.py` — Thin Harbor 0.28+ `BaseInstalledAgent` adapter exporting tokens/cache/cost/RSS
- `benchmarks/adapters/harness_bench/` — Official Qihoo360 Harness-Bench `Dockerfile` + `entrypoint.sh`
