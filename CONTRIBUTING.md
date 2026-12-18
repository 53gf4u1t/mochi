# Contributing to Mochi

Thank you for considering contributing to **Mochi**! Whether you are fixing a bug, improving documentation, tightening benchmarks, or refining agent protocols, your help is appreciated.

## Project Structure

Mochi uses a flat, modular layout under `src/` grouped by subsystem:

```text
mochi/
├── src/
│   ├── main.rs, cli.rs, cli_stateful.rs     # Entry point, sync CLI fast path & stateful workflows
│   ├── companion.rs, research.rs            # Companion alignment loop & persistent ProjectFactAgent
│   ├── probe_hub.rs, probe_workers.rs,      # Per-Probe Specifiers, concurrent Exploiter hardening
│   │   exploit_sandbox.rs                   #   & isolated exploit sandboxes
│   ├── probe.rs, rust_probe.rs,             # Rust 2024 Probe/Adapter compilation, shared crate pool,
│   │   probe_crates.rs, probe_runner.rs     #   stdio NDJSON runner & blake3 verification cache
│   ├── executor.rs, fast_path.rs,           # Worktree Executors, Fast Path, Merger, Circuit Breaker
│   │   worktree.rs, worktree_merge.rs, circuit.rs
│   ├── agent_bridge.rs, sandbox.rs,         # Authenticated loopback bridge, procage OS sandboxing,
│   │   sandbox_procage.rs, shell.rs         #   and capability-scoped command execution
│   ├── ext_*.rs, skills.rs, mcp_*.rs,       # Git-versioned Extensions (Skills, MCP, Plugins) &
│   │   plugins.rs                           #   SystemEnhancer self-evolution
│   ├── web_research.rs, web_search.rs,      # Async WebResearchAgent, TinyFish, Firecrawl, Exa,
│   │   web_fetch.rs, tinyfish.rs, exa.rs    #   FreeLLMApi, RustXNG & SSRF-guarded Readability fetcher
│   ├── scheduler.rs, freehand.rs,           # Native schedule timers/crons, mark_prunable GC,
│   │   transcript.rs, archive.rs, fuzzy.rs  #   append-only transcripts & unified fuzzy ranking
│   ├── clone.rs, clone_data.rs, rag.rs,     # User Clone Judge, QLoRA dataset/trainer, hybrid
│   │   rag_index.rs, ragd.rs, vl_embedder.rs#   USearch + FTS5 RAG & shared ragd daemon
│   ├── llm.rs, auth.rs, config.rs,          # Multi-provider LLM client (OpenCode/OpenRouter/FreeLLMApi),
│   │   prompts.rs, tools.rs, session*.rs    #   prompts, tool schemas & atomic project/session store
│   └── tui*.rs, setup*.rs, theme.rs         # OpenTUI (Zig/Yoga) 4-view Catppuccin Mocha TUI & wizard
├── tests/                                   # Offline unit, integration, TUI, sandbox & optional live evals
├── benchmarks/                              # Unified Harbor benchmark runner (`run.py`) & adapter
├── clone/                                   # Cross-platform QLoRA training & serving scripts (`uv`)
└── scripts/                                 # OpenTUI prebuilt/source setup scripts
```

## Development Setup

### Prerequisites

- **Rust toolchain** (1.85+ / Edition 2024)
- **`git`**
- **[`uv`](https://docs.astral.sh/uv/)** (used by `clone/` scripts and Harbor benchmarks)
- **OpenTUI native library** (installed once via `./scripts/setup-opentui.sh`)

### Running Checks Locally

All default unit and integration tests run offline without requiring network access or an API key:

```bash
./scripts/setup-opentui.sh
export OPENTUI_LIB_DIR="$PWD/.opentui-lib"

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 -m unittest benchmarks/test_run.py
```

If you modify files in `clone/`, verify syntax cleanly with:

```bash
python3 -m py_compile clone/train_clone.py clone/serve_clone.py
```

## Commit Messages & Changelog

Mochi uses **[Conventional Commits](https://www.conventionalcommits.org/)** (`feat:`, `fix:`, `perf:`, `security:`, `refactor:`, `docs:`, `test:`, `chore:`) and maintains **[CHANGELOG.md](CHANGELOG.md)** in **[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)** format (with `cliff.toml` configured for `git-cliff` release generation):

- Add a concise, human-readable bullet under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for every notable user-facing or architectural change.
- Group entries under `Added`, `Changed`, `Fixed`, `Performance`, `Security`, or `Removed`.

## Guidelines for Pull Requests

- **Keep modules focused and readable:** Prefer small, cohesive files and extract shared helpers instead of duplicating logic across modules.
- **Test behavior changes:** Include offline regression and failure-path tests in `tests/` (or `benchmarks/test_run.py`) using mocked backends or temporary workspaces.
- **Zero accidental spend in default tests:** Keep default `cargo test` runs completely offline so contributors can iterate freely without API keys.
- **Describe why:** In your PR description, summarize the motivation, behavioral impact, and which checks you ran.

## Reporting Bugs & Suggesting Features

Use the issue templates in `.github/ISSUE_TEMPLATE/` when filing bug reports or feature proposals. For architectural changes, opening a brief discussion issue first helps align on scope before writing code.

## License

By contributing to Mochi, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** in [LICENSE](LICENSE).
