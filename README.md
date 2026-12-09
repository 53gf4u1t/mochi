# Mochi

**Mochi** is a blazing-fast, ultra-minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness).

![Mochi Architecture Blueprint](MochiBlueprint.png)

## Core Architecture

1. **Orchestrator:** Talks to the user at a high level, continuously resolves ambiguity using `persona.md` + a local **Clone** (4B taste proxy), and maintains a living requirements ledger.
2. **Specifier:** Translates the living ledger into read-only executable **Probes**.
3. **Executor:** Runs a Freehand loop (`bash` with model-chosen `timeout_sec` + `[Turn | Context | Cost | Time]` resource meter + mandatory context compaction) to build the deliverable and a language-agnostic `stdio` **Adapter**.
4. **Probe + `blake3` Hash Cache + Judge:** Runs stateful Probe requests against the Adapter over NDJSON `stdin`/`stdout`, hashes `(probe_code + stdin + stdout + metadata)` into `.spec_cache/` with `blake3`, and evaluates deterministic rules or subjective Clone rubrics.
5. **RAG-Based Confidence Gate & 3-Fail Circuit Breaker:**
   - **Confidence Gate:** Uses local ONNX embeddings (`fastembed`) + `sqlite-vec` (`vec0` cosine distance) to measure how close a rubric is to verified examples in the Clone's dataset. Unseen high-stake topics escalate to the user, feeding the verdict & reasoning back into both `clone_rag.db` and `clone_training.jsonl`.
   - **3-Fail Circuit Breaker:** After 3 consecutive Probe failures, the Executor can submit a structured logical `Appeal` to the Specifier to fix a faulty Probe or escalate contradictions to the user.

## Strict `$0.00` OpenRouter Policy

Mochi enforces `:free` models at the client boundary (requests to any model without `:free` are rejected before any HTTP call):

- **Orchestrator & Specifier:** `nvidia/nemotron-3-ultra-550b-a55b:free`
- **Executor:** `meta/muse-ember-1.1:free`

## Why Rust?

- Single static binary, tiny RSS footprint, and `opt-level = "z"` LTO release builds.
- Memory-safe subprocess orchestration (`kill_on_drop(true)` timeouts) for Adapters and Freehand bash execution.
- Native `blake3` hashing, `fastembed` ONNX embeddings, and embedded `sqlite-vec` vector search without Python runtime overhead in the core harness.

## Quickstart

```bash
# Run offline unit & integration tests (0 live API calls)
cargo test

# Lint strictly
cargo clippy --all-targets -- -D warnings

# Launch the 3-pane ratatui interface
cargo run -- tui

# Run a Probe spec against an Adapter
cargo run -- probe --spec path/to/probe.json

# Manage the local RAG vector store
cargo run -- rag add --prompt "Clean minimal linear-style buttons" --verdict PASS --reasoning "Matches Linear crispness"
cargo run -- rag query --text "Minimal button styling"

# Verify OpenRouter :free connectivity (requires OPENROUTER_API_KEY)
export OPENROUTER_API_KEY="sk-or-..."
cargo run -- smoke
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
