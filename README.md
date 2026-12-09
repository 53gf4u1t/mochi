# Mochi

**Mochi** is a minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness).

![Mochi Architecture Blueprint](MochiBlueprint.png)

## Core Architecture

1. **Orchestrator + Global Persona (`~/.config/mochi/persona.md`) + Living Ledger:**
   - Resolves ambiguity at a high level (zero code jargon, concrete trade-offs) using your editable `persona.md` and the local **Clone**'s probable prediction (never treated as ground truth), persisting `.mochi/ledger.json`.
2. **Specifier:** Translates snapshots of the living ledger into read-only executable **Probes** and adjudicates 3-fail Appeals without blocking Orchestrator chat.
3. **Freehand Executor (`bash` + `bash_batch` + Self-Editing `.mochi/transcript.jsonl`):**
   - Runs shell commands with model-chosen `timeout_sec`, `[Turn | Context | Cost | Time]` resource meter on every turn, and read-only Probe `blake3` tamper checks.
   - Live context is synced with `.mochi/transcript.jsonl`: when `MANDATORY COMPACTION` fires, the model prunes its own verbose turns via `bash` (with system prompt protection, malformed JSONL rollback, and emergency fallback compaction).
4. **Probe <-> Adapter `stdio` + Canonical `blake3` Cache:**
   - Runs stateful NDJSON `request`s, `intermediate` `cleanup`, and mandatory `finalize` against any-language Adapters (`run_many` parallelizes independent Probes).
   - `.spec_cache/` caches canonicalized `(spec_code + action + payload + stdout + metadata)` in 78–103 B files with an in-RAM read-through cache.
5. **Local RAG Confidence Gate (`Qwen3-Embedding-0.6B-Q8_0` + `sqlite-vec` WAL):**
   - Pure-Rust Candle `Qwen3-Embedding-0.6B-Q8_0` with **256-dim Matryoshka truncation (MRL)**, asymmetric `Instruct:` query prompting, and Apple Accelerate (`macos`).
   - Relevance-filtered, verdict-agreement-weighted scoring over `sqlite-vec` (`vec0` cosine distance) escalates unseen or contradictory high-stake topics to the user and feeds verdicts back into `clone_rag.db` and `clone_training.jsonl`.
6. **3-Fail Circuit Breaker:** After 3 consecutive Probe failures, the Executor must either fix its own bug or submit a logical `Appeal` to the Specifier (`ProbeFixed` / `EscalateToUser` / `RejectedBySpecifier`).

## Strict `$0.00` OpenRouter Policy

Mochi blocks any model ID not ending with `:free` before any network request:

- **Orchestrator & Specifier:** `nvidia/nemotron-3-ultra-550b-a55b:free`
- **Executor:** `meta/muse-ember-1.1:free`

## Measured Performance (macOS arm64)

- **Stripped Release Binary:** `5.9 MB` (`opt-level = "z"`, `lto = true`, `strip = true`, `panic = "abort"`)
- **CLI Peak RSS (`/usr/bin/time -l`):** `7.95 MB` (`--version`), `14.9 MB` (`probe` cold `50 ms` / warm `20 ms`), `1.31 GB` (`rag query` loading 639 MB `Qwen3-Embedding-0.6B-Q8_0` GGUF)
- **`sqlite-vec` 256-dim Exact KNN Scaling:**
  - `N = 100`: `4.53 ms` insert, `0.147 ms` query
  - `N = 1,000`: `11.93 ms` insert, `0.362 ms` query
  - `N = 10,000`: `119.42 ms` insert, `10.6 MB` DB, `4.369 ms` query
- **Offline Test Suite:** 42 tests (38 unit + 4 integration) in `~0.44s` (`cargo test`, 0 live API calls)

## Quickstart (CLI & TUI)

```bash
# Launch Mochi's 3-pane TUI (F2: OpenRouter setup wizard, F3: guided persona editor, /spec, /run)
cargo run --release

# Configure OpenRouter API key via CLI wizard (saved 0600 in ~/.config/mochi/config.json)
cargo run --release -- setup
cargo run --release -- config show

# View, guide, or update ~/.config/mochi/persona.md
cargo run --release -- persona guide
cargo run --release -- persona set --text "- Linear minimalism\n- Show concrete trade-offs"

# Verify OpenRouter :free models
cargo run --release -- smoke

# Run a Probe spec or headless Executor task
cargo run --release -- probe --spec path/to/probe.json
cargo run --release -- run --spec path/to/probe.json --task "Build adapter.py and pass all probes"

# Manage the local Qwen3 + sqlite-vec RAG store
cargo run --release -- rag add --prompt "Clean minimal Linear-inspired layout" --verdict PASS --reasoning "Crisp spacing"
cargo run --release -- rag query --text "Minimalist crisp UI without clutter"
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
