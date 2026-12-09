# Mochi

**Mochi** is a minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness). Instead of letting a coding agent guess ambiguous requirements or silently drift from what you want, Mochi separates clarification, specification, execution, and personalized taste judgment into tight, verifiable loops.

![Mochi Architecture Blueprint](MochiBlueprint.png)

## How Mochi Works

1. **Orchestrator, Written Persona & Living Ledger**
   - Talks with you at a high level without code jargon, asks follow-up questions to uncover *why* you want something (e.g., what "clean and minimal" actually means for your workflow), surfaces concrete trade-offs, and updates a structured `LivingLedger` (`.mochi/ledger.json`).
   - Your editable [`persona.md`](~/.config/mochi/persona.md) captures standing preferences (communication style, taste, decision rules) that are hard to infer from single prompts.

2. **Specifier, Read-Only Probes & Language-Agnostic Adapters**
   - Translates the Living Ledger into read-only **Probes** (`ProbeSpec` JSON) containing explicit functional and subjective checks.
   - Any deliverable talks to Probes over a simple newline-delimited JSON (`stdio`) **Adapter** (`request`, optional intermediate `cleanup`, and mandatory `finalize` reset).
   - Responses are canonicalized and hashed with `blake3` into `.spec_cache/` so unchanged runs finish immediately.

3. **Freehand Executor & Circuit Breaker**
   - Works in a raw `bash` / `bash_batch` loop with model-chosen timeouts, an isolated integrity hash over read-only Probe files, and a `[Turn | Context | Cost | Time]` resource meter attached to every turn.
   - Live conversation state mirrors `.mochi/transcript.jsonl`, allowing the model to prune verbose tool output when approaching `MANDATORY COMPACTION` (with automatic validation and rollback).
   - After repeated consecutive failures on the same Probe request, a **Circuit Breaker** stops brute-force retries and lets the Executor submit a reasoned **Appeal** (`ProbeFixed`, `EscalateToUser`, or `RejectedBySpecifier`) to the Specifier.

4. **User Clone & Cross-Project Memory (RAG Confidence Gate)**
   - **What is the User Clone?** You can optionally fine-tune a small local model (for example, via QLoRA on Apple Silicon) on your past answers, preferences, and design verdicts so it acts as a fast first-person **User Clone**.
   - **How it is used safely:** The Orchestrator may ask the Clone to predict how you would answer a draft question so it can tailor options to your taste—treating the guess purely as context and *always* asking you to confirm. For subjective Probes ("Does this feel cluttered?"), Mochi runs hybrid retrieval (dense `Qwen3-Embedding-0.6B-Q8_0` 256-dim `USearch` HNSW `I8` `mmap` + SQLite `FTS5` BM25 fused via RRF, with `blake3` query caching and incremental compaction) across your global cross-project decision history. High-confidence topics matching past verdicts pass to the Clone; unseen or conflicting high-stake topics escalate directly to you, and your verdict feeds right back into memory and training JSONL.
   - **Completely optional:** Mochi works out of the box without running any local Clone model.

## Quickstart

Requires **Rust 1.85+** (edition 2024) and an [OpenRouter](https://openrouter.ai/) API key. You can use **any model available on OpenRouter** (free defaults are pre-configured so new setups start safely with zero surprise spend).

```bash
# Build release binary
cargo build --release

# Configure your OpenRouter API key (stored with 0600 permissions in ~/.config/mochi/config.json)
cargo run --release -- setup

# Optionally select any OpenRouter models
cargo run --release -- config set \
  --orchestrator-model anthropic/claude-sonnet-4 \
  --executor-model openai/gpt-4.1

# Launch the 3-pane TUI (F2: setup, F3: persona editor, /spec, /run)
cargo run --release
```

## CLI Reference

```bash
# View or edit your global persona.md
mochi persona guide
mochi persona set --text "- Linear-inspired minimalism\n- Always present concrete trade-offs"

# Check connectivity with your configured models
mochi smoke

# Run a single Probe spec or headless Executor loop
mochi probe --spec path/to/probe.json
mochi run --spec path/to/probe.json --task "Build adapter.py and pass all probes"

# Manage your global per-user RAG memory (shared across projects & chats)
mochi rag add --project habit-tracker --prompt "Single-screen Linear layout" --verdict PASS --reasoning "Zero clutter"
mochi rag query --text "Minimalist dashboard layout"
mochi rag query --project habit-tracker --text "Minimalist layout"
mochi rag stats
mochi rag compact
```

## Optional: Local User Clone (`clone/`)

The `clone/` directory provides lightweight, Apple Silicon QLoRA training and serving scripts managed via [`uv`](https://docs.astral.sh/uv/) (only needed if you want to host a fine-tuned local Clone alongside Mochi):

```bash
cd clone
uv sync --extra mlx

# Validate training JSONL & QLoRA config without starting a heavy training run
uv run python train_clone.py --dry-run --dataset ~/.local/share/mochi/clone_training.jsonl

# Check or launch a local OpenAI-compatible Clone endpoint (default: http://127.0.0.1:8000/v1/chat/completions)
uv run python serve_clone.py --check
```

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for the full text.
