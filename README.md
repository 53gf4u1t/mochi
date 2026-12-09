# Mochi

**Mochi** is a blazing-fast, ultra-minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness).

![Mochi Architecture Blueprint](MochiBlueprint.png)

## Core Architecture & Engineering Highlights

1. **Orchestrator + Living Ledger:** Resolves ambiguity at a high level using `persona.md` + the local **Clone**'s probable predictions (strictly treated as predictions, never ground truth) and maintains `.mochi/ledger.json`.
2. **Specifier:** Translates snapshots of the living ledger into read-only executable **Probes** (and adjudicates 3-fail Appeals without blocking the Orchestrator).
3. **Freehand Executor (`bash` + `bash_batch`):** Runs raw shell commands with model-chosen `timeout_sec`, `[Turn | Context | Cost | Time]` resource meter on every turn, proactive 2-stage smart context pruning, and read-only Probe `blake3` tamper protection.
4. **Probe <-> Adapter `stdio` + Canonical `blake3` Cache:** Executes stateful NDJSON requests, intermediate cleanups, and mandatory final cleanup against any-language Adapters (`run_many` parallelizes independent Probes), caching canonicalized `(spec_code + action + payload + stdout + metadata)` in `.spec_cache/` (78–103 B per entry + in-RAM read-through).
5. **SOTA Local RAG Confidence Gate (`Qwen3-Embedding-0.6B-Q8_0` + `sqlite-vec` WAL):**
   - Pure-Rust Candle quantized `Qwen3-Embedding-0.6B-Q8_0` with **256-dim Matryoshka truncation (MRL)**, asymmetric `Instruct:` query prompting, and Apple Accelerate (`macos`).
   - Relevance-filtered, verdict-agreement-weighted scoring over `sqlite-vec` (`vec0` cosine distance) escalates unseen or contradictory high-stake topics to the user and feeds verdicts back into both `clone_rag.db` and `clone_training.jsonl`.
6. **3-Fail Circuit Breaker:** After 3 consecutive Probe failures, the Executor must either fix its own bug or submit a logical `Appeal` to the Specifier (`ProbeFixed` / `EscalateToUser` / `RejectedBySpecifier`).

## Strict `$0.00` OpenRouter Policy

Mochi blocks any model ID not ending with `:free` before any network request:

- **Orchestrator & Specifier:** `nvidia/nemotron-3-ultra-550b-a55b:free`
- **Executor:** `meta/muse-ember-1.1:free`

## Measured Metrics (macOS arm64)

- **Stripped Release Binary:** `5.9 MB` (`opt-level = "z"`, `lto = true`, `strip = true`, `panic = "abort"`)
- **Offline Test Suite:** 39 tests (35 unit + 4 integration) executing in `~0.4s` total (`cargo test`, 0 live API calls)
- **Local RAG Separation (`Qwen3-Embedding-0.6B-Q8_0`, 256-dim MRL):** paraphrase `0.7506` vs subtle UI detail `0.4355` vs unrelated topic `0.1666` (`97ms` query latency); conflicting verdicts drop confidence `0.7506 -> 0.4199` to force escalation.

## Quickstart (CLI & TUI)

```bash
# Build & run offline tests
cargo test

# Launch the 3-pane TUI (opens interactive Setup Wizard if no OpenRouter key is configured)
cargo run --

# Or configure OpenRouter via the CLI Setup Wizard (saved with 0600 permissions)
cargo run -- setup
cargo run -- config show

# Verify OpenRouter :free connectivity
cargo run -- smoke

# Run a Probe spec against an Adapter (with canonical .spec_cache/)
cargo run -- probe --spec path/to/probe.json

# Headless Executor run against a Probe spec
cargo run -- run --spec path/to/probe.json --task "Build adapter.py and pass all probes"

# Manage the local Qwen3 + sqlite-vec RAG store
cargo run -- rag add --prompt "Clean minimal Linear-inspired layout" --verdict PASS --reasoning "Crisp spacing"
cargo run -- rag query --text "Minimalist crisp UI without clutter"

# Check for updates
cargo run -- update --check
```

## Local MLX Clone (`clone/`, Apple Silicon)

Python tooling is isolated inside `clone/` via [`uv`](https://docs.astral.sh/uv/):

```bash
cd clone
uv sync --extra mlx

# Validate training data & gentle QLoRA config without heating your Mac
uv run python train_clone.py --dry-run --dataset ../.mochi/clone_training.jsonl

# Check / launch optiq serve with hot-swappable LoRA adapters
uv run python serve_clone.py --check
```

## License

Licensed under **GNU AGPL-3.0**. See [LICENSE](LICENSE).
