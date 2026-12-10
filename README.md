# Mochi

**Mochi** is a minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness). Mochi aligns the agent with your actual goal, learns your taste over time via your local **User Clone**, writes verifiable Rust Probes from your conversations, and drives parallel Executors in isolated `git worktree`s until every Probe passes.

![Mochi Architecture Blueprint](MochiBlueprint.png)

## How Mochi Works

1. **Orchestrator (`AskQuestion` + Note Box) & Written Persona**
   - Detached from writing code, so conversations stay high-level and free of code jargon.
   - Uses only the structured `AskQuestion` tool: multiple-choice or checkboxes + custom response + an optional **Note Box** (`Ctrl+N`) where you can explain *why* you want something or share edge-case thinking.
   - Never stops at vague phrases (*"clean and minimal"*, *"not like Notion"*): digs into *why*, explores how you think, states concrete trade-offs instead of free lunches, and reads your editable [`persona.md`](~/.config/mochi/persona.md) for standing rules.
   - Standard OS paths resolved via `directories`: isolated hierarchy **Project -> Conversations -> Sub-conversations** (`<app_data>/projects/<project_id>/conversations/<conv_id>/`) containing `orchestrator.jsonl`, `ledger.json`, `scratchpad/`, `assets/`, `probes/`, `spec_cache/`, `worktrees/`, and `subconversations/{specifier.jsonl, executors/*.jsonl}` alongside project-level `scratchpad/`.

2. **User Clone & Hybrid RAG Confidence Gate (Core Loop)**
   - **Your 1st-Person Taste Proxy:** Powered locally by `mlx-community/Qwen3.5-2B-OptiQ-4bit` (`mlx-optiq` / `mlx-tune`), the **User Clone** sits inside **both** main loops:
     - **In Orchestrator:** Given a newly drafted question, the Clone predicts your probable 1st-person answer (thinking first in `<think>...</think>`) so the Orchestrator can tailor options and recalled preferences into your comfort zone before asking you to confirm. Clone predictions are never treated as ground truth.
     - **In Judge:** Subjective Probe Requests query a fresh stateless Clone instance and check confidence via hybrid search (**dense `Qwen3-Embedding-0.6B-Q8_0` 256-dim `USearch` HNSW `I8` `mmap` + SQLite `FTS5` BM25 fused via RRF**) over your global cross-project decision history (`rag.db`). Low-confidence **high-stake** checks escalate to you for your Verdict + Reasoning; low-confidence minor details pass without interrupting you.
   - **Causal-Chain Fine-Tuning:** Every Q&A turn (predicting your Note Box thinking before your chosen answer), high-stake Judge escalation verdict, and Specifier contradiction resolution is appended to global `clone_training.jsonl` and indexed into the global RAG store.

3. **System → Freehand Specifier & Compiled Rust Probes**
   - Each Orchestrator-User Q&A turn is summarized into one message sent asynchronously to a Freehand Specifier session (`subconversations/specifier.jsonl`), keeping Orchestrator interactive.
   - Specifier uses OS-sandboxed `bash` / `bash_batch` (`procage`: Seatbelt on macOS, Landlock/seccomp/namespaces on Linux) restricted to the Project root, Project data dir (scratchpads/assets), and `/tmp`, with interactive user prompts (`[y]` once / `[c]` conversation / `[p]` project / `[N]` deny) for outside paths, to inspect your repository and write read-only **Rust Probe modules** (`probes/<name>.rs`) supporting `--describe` and `--check <request_id>` assertions compiled via `rustc` and cached by `blake3`.

4. **Parallel `git worktree` Executors, Adapters & Circuit Breaker**
   - Independent Probes dispatch parallel Freehand Executors inside isolated **`git worktree`s**, building deliverables and 1-to-1 `stdio` **Adapters** (`request`, intermediate `cleanup`, mandatory `finalize`) with `blake3` caching before cleanly merging branches back and persisting per-thread transcripts in `subconversations/executors/<probe>.jsonl`.
   - After repeated consecutive failures on a Probe request, the Circuit Breaker stops brute-force retries and accepts a logical **Appeal** (`ProbeFixed`, `EscalateToUser`, or `RejectedBySpecifier`).

## Quickstart (One-Command Install)

```bash
# Installs Rust/uv if needed, builds mochi (self-contained), and launches the unified setup wizard
curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh
```

Or with Rust 1.99+ and [`uv`](https://docs.astral.sh/uv/) already installed:

```bash
cargo install --git https://github.com/53gf4u1t/mochi && mochi setup
```

`mochi setup` (and the TUI wizard, which auto-opens whenever mandatory config, host tools, Clone `.venv`, or RAG embedding weights are missing) handles everything in one place—saving `config.json` (`0600`), materializing the embedded Clone scripts into `<app_data>/resources/clone/` (`uv sync`), and installing the Qwen3-Embedding model into `<app_data>/resources/models/`. Any OpenRouter model ID is supported (free defaults are pre-configured).

```bash
# Optionally customize models
mochi config set --orchestrator-model anthropic/claude-sonnet-4 --clone-model mlx-community/Qwen3.5-2B-OptiQ-4bit

# Launch the 3-pane TUI (Ctrl+N: Reasoning Note, F2: setup, F3: persona, /chats /new /switch /attach /allow)
mochi              # continues active conversation (or use -c / --resume <id|title> / --new)
```

## CLI Reference

```bash
# Project -> Conversation isolation & sandbox permissions
mochi project show
mochi chat list
mochi chat new --title "Auth redesign"
mochi chat switch "Auth redesign"
mochi chat rename "Auth redesign" "Auth v2"
mochi chat attach ./mockup.png
mochi chat allow /path/to/shared-docs --project
mochi chat delete "Auth v2"

# Manage & train your User Clone (uses bundled <app_data>/resources/clone/)
mochi clone status
mochi clone dataset
mochi clone train --dry-run
mochi clone serve

# Edit persona.md, check connectivity, run Rust (.rs) or JSON Probes, or run parallel worktree Executors
mochi persona guide
mochi smoke
mochi probe --spec my_probe.rs
mochi run --spec probe_a.rs --spec probe_b.rs --parallel --task "Implement adapters and pass all probes"

# Query or compact the global cross-project RAG store
mochi rag query --text "Minimalist Linear-inspired layout"
mochi rag query --project habit-tracker --text "Minimalist layout"
mochi rag stats
mochi rag compact
# Uninstall binary & caches (keeps config, models & resources by default; add --delete-models, --delete-data, or --all)
mochi uninstall --all --yes
```

## TODO

Items planned for later (contributions welcome):

- [ ] **Polish TUI:** Improve layout ergonomics, scrolling, markdown/option rendering, interactive selection widgets for `AskQuestion`, and status feedback.
- [ ] **Prebuilt Releases & `mochi update`:** Add GitHub Actions release builds (macOS arm64/x86_64, Linux) so `install.sh` can fetch prebuilt binaries instead of compiling from source, and implement version checking + self-updating in `mochi update`.
- [ ] **Add Providers & Polish Setup Wizard:** Support additional LLM providers (Anthropic, OpenAI, local OpenAI-compatible/Ollama endpoints) alongside OpenRouter, and polish the TUI/CLI setup wizard with guided step navigation and live validation.
- [ ] **Cross-Platform Local Clone Runtime:** Add non-Apple-Silicon Clone serving/fine-tuning backends (e.g., CUDA / `llama.cpp`) alongside the Apple Silicon MLX (`mlx-optiq` / `mlx-tune`) runtime, plus optional managed background daemon lifecycle.
- [ ] **Auto-Archive Cold Conversations (`.tar.zst`):** On startup and periodically in the background, compress project/conversation folders untouched for >7 days into high-ratio `.tar.zst` archives (`zstd` level 19 for maximum cross-file JSONL deduplication with ~1 GB/s instant decompression), and transparently decompress on demand when resumed/switched.
- [ ] **Read-Only Factual Q&A Subagent for Orchestrator (`/btw`-style):** Allow Orchestrator to launch a lightweight read-only subagent when the user asks implementation questions (e.g., *"what database are you using?"*), returning plain non-jargon answers from actual project state without giving Orchestrator code-editing tools.

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
