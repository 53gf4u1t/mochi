# Contributing to Mochi

Thank you for considering contributing to **Mochi**! Whether you are fixing a bug, improving documentation, tightening benchmarks, or refining agent protocols, your help is appreciated.

## Project Structure

Mochi uses a small, flat module layout so individual components stay focused and easy to follow:

```text
mochi/
├── src/
│   ├── config.rs         # Standard OS dirs (`directories`), UserSettings & MochiConfig
│   ├── session.rs        # Project metadata, scratchpad/asset paths & atomic store
│   ├── session_conv.rs   # Conversation & sub-conversation CRUD & cascade delete
│   ├── session_cli.rs    # `mochi chat` / `mochi project` CLI & TUI slash-command bridge
│   ├── setup.rs          # Mandatory readiness checks, embedded Clone runtime & unified setup wizard
│   ├── prompts.rs        # System prompts & structured JSON extraction
│   ├── orchestrator.rs   # Clarifying loop, Clone prediction & refinement, LivingLedger updates
│   ├── specifier.rs      # Freehand Specifier, Rust Probe creation & Appeal adjudication
│   ├── ledger.rs         # LivingLedger state serialization
│   ├── probe.rs          # ProbeSpec / Adapter JSON types & deterministic checks
│   ├── rust_probe.rs     # Compiled Rust Probe compiler/loader (blake3 cached) & adapter lookup
│   ├── probe_runner.rs   # Stateful Adapter runner, timeouts, cleanup/finalize & caching
│   ├── cache.rs          # Canonicalized blake3 verification cache (.spec_cache/)
│   ├── circuit.rs        # N-fail CircuitBreaker & Appeal validation
│   ├── embedder.rs       # Qwen3-Embedding-0.6B-Q8_0 (256-dim MRL), int8 quant & blake3 cache
│   ├── rag_index.rs      # USearch HNSW mmap, parallel indexing, filtered search & FTS5 helpers
│   ├── rag.rs            # Two-tier LSM-HNSW + FTS5 BM25/RRF hybrid store & SQLite WAL
│   ├── clone_data.rs     # Causal-chain <think> SFT dataset builder across Q&A & escalations
│   ├── clone.rs          # Confidence-gated subjective Judge & Clone HTTP client
│   ├── sandbox.rs        # SandboxPolicy, outside-path detector & PermissionApprover trait
│   ├── sandbox_procage.rs# OS-level Seatbelt / Landlock confinement & violation reporting (`procage`)
│   ├── shell.rs          # Sandboxed bash / bash_batch & Probe integrity hashes
│   ├── transcript.rs     # Self-editable JSONL transcript sync & fallback compaction
│   ├── executor.rs       # Freehand Executor loop & [Turn | Context | Cost | Time] meter
│   ├── worktree.rs       # Parallel per-Probe git worktree runner, merge & RAII cleanup
│   ├── tui_modals.rs     # Setup wizard, Persona editor & Sandbox permission modal
│   ├── tui_state.rs      # Terminal UI state & key handling
│   ├── tui.rs            # Minimal 3-pane ratatui renderer & async workers
│   ├── cli.rs            # CLI subcommand handlers
│   └── main.rs           # Entry point & `-c/--resume/--new` session resolution
├── tests/                # Offline unit, integration, USearch, sandbox & optional live evals
└── clone/                # Apple Silicon QLoRA training & serving scripts (uv project)
```

## Development Setup

### Prerequisites

- **Rust toolchain** (1.99+ / Edition 2024)
- **Python 3.11+** (used by test stdio Adapter fixtures and optional `clone/` scripts)
- **[`uv`](https://docs.astral.sh/uv/)** (optional, if working on Python scripts inside `clone/`)

### Running Checks Locally

All unit and integration tests run offline without requiring network access or an API key:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

If you modify files in `clone/`, you can verify syntax and inspect the isolated environment with:

```bash
python3 -m py_compile clone/train_clone.py clone/serve_clone.py
```

Running the optional live or hardware-heavy benchmarks (requires local Hugging Face cache or `OPENROUTER_API_KEY`):

```bash
cargo test --release --test rag_usearch -- --ignored --nocapture
OPENROUTER_API_KEY=... cargo test --test live_eval -- --ignored --nocapture
```

## Guidelines for Pull Requests

- **Keep modules focused and readable:** Prefer small, cohesive files (~100–250 lines) and extract clean helpers rather than growing monolithic files.
- **Test behavior changes:** Include offline regression tests in `tests/` using mocked LLM/Clone backends or temporary workspaces (`tempfile::tempdir()`).
- **Zero accidental spend in default tests:** Keep default `cargo test` runs completely offline so contributors can iterate freely without API keys.
- **Describe why:** In your PR description, summarize the motivation, behavioral impact, and which checks you ran.

## Reporting Bugs & Suggesting Features

Use the issue templates in `.github/ISSUE_TEMPLATE/` when filing bug reports or feature proposals. For architectural changes, opening a brief discussion issue first helps align on scope before writing code.

## License

By contributing to Mochi, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** in [LICENSE](LICENSE).
