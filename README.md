# Mochi — Done right, not just done.

**An AI agent built around one rule: never confuse "finished" with "right." Aligned to your standards, verified independently, and shaped by your taste.**

Most AI tools rush ahead on your first vague prompt, forget your preferences the next day, and hand back generic work you still have to fix yourself. Mochi treats "good enough" as a bug:

- **Alignment before execution:** Clarifies intent and surfaces real trade-offs upfront — in plain language, without code jargon.
- **Taste that compounds:** Builds a private, local model of how you think and judge quality across every project, only pulling you in when a high-stakes call is genuinely uncertain.
- **Independent verification:** Separates building from checking. Every requirement is verified against what you actually asked for, and contradictions are surfaced instead of papered over.
- **Parallel execution while you stay in flow:** Keep steering naturally while work runs isolated behind the scenes — fast, minimal, and sandboxed on your machine.

## Overview

**Mochi** is a minimal, spec-driven AI agent harness built in **Rust** (inspired by Microsoft Research's Freehand harness) using the OpenAI **Responses API** (`/api/v1/responses`). It separates user alignment (**Companion**), read-only executable verification (**Specifier** + compiled Rust **Probes**), isolated parallel implementation (**Executors** in `git worktree`s + `stdio` **Adapters**), and personal preference learning (continuous background Apple Silicon QLoRA **User Clone** + hybrid **USearch + FTS5** RAG confidence gating).

## How Mochi Works

1. **Companion (`ask_question` + `ask_project_fact` + Reasoning Note Box) & `PERSONA.md`**
   - Detached from writing code, so conversations stay high-level and free of code jargon.
   - Uses only `ask_question` (multiple-choice or checkboxes + always-on custom response + optional **Reasoning Note** box via `Tab` capturing *why* a choice feels right) and `ask_project_fact` (a factual analyst subagent with read-only workspace/probes access, kernel-sandboxed scratchpad-only `bash`, and web research that translates real codebase state into plain English without exposing code jargon).
   - Handles user input in two forms: **new requests/additions** (including Turn #0) are forwarded directly to `SpecifierOrchestrator` while Companion briefly acknowledges and keeps them in context to ask clarifying questions anytime; **answers to Companion's proactive questions** are packed as complete Q&A pairs and forwarded to `SpecifierOrchestrator` only once answered.
   - Standard OS paths resolved via `directories`: isolated hierarchy **Project -> Conversations -> Sub-conversations** (`<app_data>/projects/<project_id>/conversations/<conv_id>/`) storing pure OpenAI Responses JSONL transcripts (`companion.jsonl`, `subconversations/{specifier.jsonl, executors/*.jsonl}`), `ledger.json`, `scratchpad/`, `assets/`, `probes/`, `spec_cache/`, and `worktrees/`.

2. **Continuous Local User Clone & Hybrid RAG Confidence Gate**
   - **Your 1st-Person Taste Proxy:** Powered locally by `mlx-community/Qwen3.5-2B-OptiQ-4bit` (`mlx-optiq` / `mlx-tune`), the **User Clone** sits inside **both** main loops:
     - **In Companion (even→Clone, odd→User):** Even `ask_question` calls query the Clone (with the exact numbered options matching SFT) and return its prediction as a native `function_call_output` on the same KV-cache-hot thread; odd calls refine the question into your comfort circle while asking you to confirm. Clone predictions are never ground truth.
     - **In Judge:** Subjective Probe Requests always inject both `PERSONA.md` and multimodal RAG precedents (including up to 2 past approved/rejected screenshots from the BLAKE3 content-addressed `<app_data>/media/` store) via hybrid search (**dense 256-dim `USearch` HNSW `I8` `mmap` + SQLite `FTS5` BM25 fused via RRF**, backed by strictly ONE hardware-matched embedder per machine: `Qwen3-VL-Embedding-2B` Q4_K_M + `mmproj-Q8_0` on Apple Silicon / NVIDIA CUDA at ~1.5 GB warm / 0 MB idle, or `nomic-embed-vision-v1.5` + `nomic-embed-text-v1.5` ONNX at ~310 MB on CPU-only machines; served across all open Mochi instances by a single lazily-spawned `mochi ragd` Unix-domain-socket daemon at `<app_data>/run/ragd.sock` (`0600`) with 5 min idle unload) over your global cross-project decision history (`rag.db`). Stake (`stake >= 7`) gates escalation only: uncertain high-stake checks pause and escalate to you for your Verdict + Reasoning (parsed via OpenRouter's Decisions API `perplexity/pplx-decider-v1.3:free` or configurable LLM fallback, cached via `blake3`, and short-circuited in 0 extra LLM turns when all probes pass); lower-stake checks trust the Clone directly without interrupting you.
   - **Ultra-Light Continuous Background Fine-Tuning (`3 Clone` / `4 Settings`):** Every Q&A turn (predicting `<think>` reasoning before the chosen answer), Judge escalation verdict, and Specifier contradiction resolution is appended to global `clone_training.jsonl` and indexed into RAG in real time. A single OS-`flock`-guarded background QLoRA trainer (`<app_data>/run/clone_trainer.lock`, mirrored live across secondary TUI windows) runs continuously at bare-minimum load by default (`feather` preset: `r=4` on `q_proj/v_proj`, `seq=384`, `bs=1`, `800ms` cooldown, `256MB` MLX cache cap, macOS Efficiency-core `taskpolicy -b`), with `balanced`, `fast`, and `custom` presets plus a live Braille EMA loss curve in `3 Clone`.

3. **Two-Phase Specifier Architecture (`SpecifierOrchestrator` → N Parallel `Specifier ↔ Exploiter` Threads) & Programmatic Ledger**
   - **Phase 1 (`SpecifierOrchestrator`):** New user requests and completed Companion↔User Q&A pairs stream to a single persistent planner (`subconversations/specifier.jsonl`, kernel-enforced read-only workspace & `probes/`). For new/complex work (and whenever 0 Probes exist), it partitions complete, non-overlapping Probe ownership via `commit_probe_plan`. For small, localized changes when Probes already exist, it can take the **Fast Path (`dispatch_direct_executor`)** — running an Executor directly in an isolated git branch, rerunning the full Probe suite against `LivingLedger`'s BEFORE snapshot, and reviewing any newly failing tests black-box (accept → pure `Specifier` updates outdated Probe; reject → prompts Executor which tests still hold) without ever seeing Executor code.
   - **Phase 2 (N Parallel Per-Probe `Specifier ↔ Exploiter` Sub-Threads):** Each planned Probe spawns its own isolated sub-thread (`ProbeHub`): first, its **Specifier** authors & compiles v1 of `probes/<name>.rs` (supporting any Cargo crates via `//! @deps:` in the shared, auto-pruned `<app_data>/resources/probe_crates/` pool, cached by `blake3`) and immediately launches its matching Executor; then its adversarial **Exploiter** attacks `--check` (via `report_output_exploit` or full-runner `report_adapter_exploit` in an isolated detached worktree/CoW clone) while the same KV-cache-warm **Specifier** patches each loophole class and pushes live Probe upgrades to the Executor until the **Decision Model** approves `finalize_probe`.
   - Every `.rs` Probe carries strictly validated `//!` header metadata (`@id`, `@summary`, `@rationale`, `@context`, `@stake` 1–10) compiled programmatically into `LivingLedger` (`ledger.json`), which also records the latest per-Probe and per-request test results on every Probe run.

4. **Parallel `git worktree` Executors, Merger Reconciliation, Adapters & Circuit Breaker**
   - Independent Probes dispatch parallel Freehand Executors inside isolated **`git worktree`s** (monorepo-subdirectory aware), building deliverables and 1-to-1 `stdio` **Adapters** (`request`, intermediate `cleanup`, mandatory `finalize`) with `blake3` caching and per-thread Responses JSONL transcripts in `subconversations/executors/<probe>.jsonl`.
   - Clean branches merge back automatically and run a fast cross-Probe `ProbeRunner` verification; if any branch hits a git merge conflict or post-merge regression, a **Merger Executor** holding all read-only Probes reconciles the branches and verifies 100% of Probes pass together.
   - After repeated consecutive failures on a Probe request, the Circuit Breaker stops brute-force retries and accepts a logical **Appeal** (`ProbeFixed`, `EscalateToUser`, or `RejectedBySpecifier`).

5. **Async Web Research Pool (TinyFish + Exa + Optional `RustXNG`) & Ecosystem Extensions (Skills · MCP · Plugins)**
   - **Balanced Web Research:** Specifier, Executor, and `ProjectFactAgent` can spawn parallel, low-RAM non-reasoning `WebResearchAgent` workers (`web_research_spawn` / `send` / `kill`) backed by TinyFish (free-tier Search + Markdown/HTML/JSON Fetch with optional JS rendering), optional cost-controlled Exa (`lite` default, `auto` + `maxAgeHours=0` only when `fresh=true`, `highlights` only, `<=10` results), and opt-in local `RustXNG` metasearch (installed lazily only if enabled in Setup/Settings), paired with SSRF-guarded Readability Markdown `web_fetch`.
   - **Skills, MCP (`rmcp`), & Plugins:** Compatible with `agentskills.io` / `openskills` `SKILL.md` directories, standard `.mcp.json` (`stdio` + Streamable HTTP with `ToolAnnotations`, `Roots`, and `Resources`), and `.claude-plugin` / `.mochi-plugin` bundles + marketplaces. A 3-tier automatic multi-agent router (manifest hint → capability safety matrix keeping Companion code-blind and `ProjectFactAgent` strictly read-only → single multi-`noul` Decider call) routes each extension to the right agents with zero nag, manageable via CLI or `4 Settings` sections 7–8.

## Quickstart (One-Command Install)

```bash
# Installs Rust/uv if needed, builds mochi (self-contained), and launches the unified setup wizard
curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh
```

Or with Rust 1.85+ (edition 2024) and [`uv`](https://docs.astral.sh/uv/) already installed:

```bash
git clone https://github.com/53gf4u1t/mochi && cd mochi
./scripts/setup-opentui.sh   # builds lean video-free libopentui.a (or fetches prebuilt)
OPENTUI_LIB_DIR="$PWD/.opentui-lib" cargo install --path . && mochi setup
```

`mochi setup` (and the TUI wizard, which auto-opens whenever mandatory config, host tools, Clone `.venv`, or RAG embedding weights are missing) handles everything in one place—saving `config.json` & `auth.json` (`0600`), materializing the embedded Clone scripts into `<app_data>/resources/clone/` (`uv sync`), and installing the hardware-matched multimodal embedder (`Qwen3-VL-Embedding-2B` on GPU or `nomic-embed-vision-v1.5` + `nomic-embed-text-v1.5` on CPU) into `<app_data>/resources/models/`. Supports authenticating **OpenCode Console** (Browser OAuth *or* API key — strictly one method at a time) and **OpenRouter** simultaneously, assigning each role its own exact `(provider, model)` pair, and switching fast with named **Model Profiles** (`mochi profile` / `/profile`) with **zero silent auto-fallback** between providers.

> **Model Requirements:** Mochi's multi-agent architecture (Companion alignment, standalone Rust 2024 Probe synthesis, and verification-gated Executor loops) is designed for **large / frontier reasoning models** (e.g., Claude Sonnet/Opus, GPT-5, Gemini Pro, GLM-5.1, Muse Ember 1.1). Small or weak models are not recommended for Companion/Specifier/Executor roles (the local 2B Qwen3.5 model is used exclusively as your fine-tuned 1st-person User Clone).

```bash
# Authenticate one or both providers, switch Profiles, or customize per-role models
mochi auth login opencode --oauth
mochi auth login openrouter
mochi profile list | use <name> | save <name> | delete <name>
mochi config set --companion-model openrouter:anthropic/claude-sonnet-4 --executor-model opencode:muse-ember-1.1

# Launch the Catppuccin Mocha TUI (Ctrl+P: Palette, /models & /profile, 1-4: Views, s: Sessions, Tab: Reasoning Note, ?: Help, q×2: Safe Quit)
mochi              # continues active conversation (or use -c / --resume <id|title> / --new)
```

## Footprint & Performance

Built in pure Rust (`~12.3K LOC`, every `src/*.rs <= 250` lines, sync `main()` with zero Tokio threads on sync CLI commands, 24h OpenRouter model catalog disk cache, shared `ragd` UDS daemon, and lazy `SubjectiveJudge`):

- **Release binary:** `~9.5 MB` (macOS arm64, `opt-level="z"`, LTO, strip, `panic="abort"`)
- **Cold CLI startup (`--help` / `status`):** `~11–12 ms` at `~8.4–9.3 MB` Peak RSS
- **Active multi-agent Peak RSS (Mochi process):** `~16–20 MB` (shared `ragd` warm query: `~109 ms` at `~11 MB` client RSS)
- **KV Prompt Cache:** `0` prefix breaks (`blake3`-verified) with suffix-optimal `mark_prunable` GC and spaced HTTP/body retries

See [benchmarks/README.md](benchmarks/README.md) for running Mochi on **Terminal-Bench 4.1**, **FeatureBench Lite**, **SkillsBench**, and **GAIA** through a single unified Harbor runner.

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

# Manage, serve (MLX / CUDA / llama-server), & train your User Clone
mochi clone status
mochi clone dataset
mochi clone train --dry-run
mochi clone serve [--daemon] [--backend auto|mlx|cuda|llamacpp]
mochi clone stop

# Drive any workflow statefully from CLI (full TUI parity, JSON-ready)
mochi ask "Build a clean CLI habit tracker" [--wait] [--json]
mochi answer "1" --note "Zero nested menus keeps daily check-ins effortless" [--wait]
mochi status [--json]
mochi probes [--json]
mochi resolve "PASS — clean rhythm" --note "Spacing breathes well" [--wait]
mochi theme [show | path | reset]

# Providers, Model Profiles, Config & Theme
mochi auth status | login [opencode|openrouter] [--oauth] | logout [opencode|openrouter|--all]
mochi profile list | use <name> | save <name> | delete <name>
mochi config show | set [--profile <name>] [--companion-model <provider>:<model>] ...
mochi theme [show | path | reset]

# Edit PERSONA.md, check connectivity, run compiled Rust (.rs) Probes, or run parallel worktree Executors
mochi persona guide
mochi smoke
mochi probe --spec my_probe.rs
mochi run --spec probe_a.rs --spec probe_b.rs --parallel --task "Implement adapters and pass all probes"

# Web research (bundled RustXNG + Readability fetch) and Extensions (Skills · MCP · Plugins)
mochi web search "rust 2024 edition" --category it --limit 6
mochi web fetch https://doc.rust-lang.org/edition-guide
mochi skill list | add <path|git-url> | remove <name> | enable|disable <name> | route <name> --agents <csv|auto>
mochi mcp list | add <name> (--cmd <bin> | --url <url>) | test <name> | trust | route <name> --agents <csv|auto>
mochi plugin list | install <path|git-url|name@marketplace> | enable|disable <name> | remove <name> | marketplace add <src>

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

- [x] **Polish TUI (OpenTUI):** Catppuccin Mocha TUI powered by OpenTUI's native Zig/Yoga renderer (`1 Chat`, `2 Probes`, `3 Clone`, `4 Settings`), featuring built-in Markdown & multi-line composer, smooth ScrollBox with jump-to-latest, OpenCode-style floating toasts (errors & copy-on-select), `/` Command Palette, `s` Sessions switcher, Judge Escalation modal, customizable `theme.json`, zero `Alt`/`F`-key shortcuts, safe `q×2` quit, and exit receipt.
- [ ] **Shareable Usage Statistics (TUI & CLI — `mochi stats` / `/stats`):** Add an interactive TUI stats modal/view and CLI command inspired by Codex (`/status` token & prompt-cache breakdown), Claude Code (`/cost` & `/stats` daily activity heatmap, streaks, favorite models, cost/token totals), and OpenCode (per-session & aggregate cost/token summaries), plus Mochi-native metrics:
  - **Activity & Streaks:** 52-week / 90-day GitHub-style Braille/block activity heatmap, active days, current & longest coding streaks, peak hours, and sessions/turns completed across projects.
  - **Tokens, Cost & Prompt Cache:** Total input/output/reasoning/cached tokens, dollar spend, **KV prompt-cache hit rate (%) & estimated dollars saved**, broken down by time window (`today`, `7d`, `30d`, `all`), provider (`OpenCode`, `OpenRouter`), model, and agent role (`Companion`, `Specifier`, `Exploiter`, `Executor`, `Decider`, `Research`).
  - **Mochi Quality & Taste Metrics:** Probes compiled vs. first-pass / final pass rate, Exploiter loopholes caught before delivery, fast-path vs. full-probe ratio, and **User Clone impact** (decisions auto-judged locally, escalations avoided, QLoRA training steps & dataset size).
  - **One-Command Shareable Export:** Copy clean plain-text/Markdown summary to clipboard, output `--json` for scripts, or render a crisp Catppuccin Mocha shareable card (`SVG` / `PNG`) with privacy toggle (strips project names & dollar costs if desired) for posting to X/GitHub/Discord.
- [ ] **Additional TUI Themes:** Add more built-in color theme presets (e.g., Catppuccin Latte/Macchiato, Tokyo Night, Gruvbox, Rose Pine, Nord) on top of the customizable theme engine (Catppuccin Mocha default).
- [ ] **Prebuilt Releases & `mochi update`:** Add GitHub Actions release builds (macOS arm64/x86_64, Linux) so `install.sh` can fetch prebuilt binaries instead of compiling from source, and implement version checking + self-updating in `mochi update`.
- [x] **Polish Setup Wizard:** Interactive 6-step timeline wizard (`mochi setup` & `Ctrl+P` Command Palette) with banner, simultaneous OpenCode + OpenRouter sign-in, shared live searchable multi-provider model picker & Profiles, Web Search configuration (TinyFish / Exa / opt-in RustXNG), Clone fine-tuning preset selector, Decider mode toggle (`Decision API` / `LLM`), and animated runtime verification.
- [x] **Cross-Platform Local Clone Runtime:** Auto-detects Apple Silicon MLX (`mlx-optiq` / `mlx-tune`), NVIDIA CUDA (`llama-server -ngl 99` / CUDA 4-bit NF4 `bitsandbytes` + `peft` QLoRA), and `llama-server` GGUF inference for CPU/Vulkan/ROCm (no slow CPU PyTorch training — CPU-only machines continue learning via RAG), with managed background daemon lifecycle (`mochi clone serve --daemon`, `mochi clone stop`, `mochi clone status`).
- [x] **Auto-Archive Cold Conversations (`.tar.zst`):** On startup and periodically in the background, compress conversation folders untouched for >7 days into verified high-ratio `.tar.zst` archives (`zstd` level 6 with fast compression & ~1 GB/s instant decompression), and transparently decompress on demand when resumed/switched.
- [x] **Factual Q&A Subagent for Companion (`ask_project_fact`):** Native Rust analyst (`list_files`, `search_text`, `read_file_slice`, kernel-sandboxed scratchpad-only `bash`, plus async `WebResearchAgent` & read-only MCP/Skills) invoked by Companion for multi-turn back-and-forth jargon stripping so implementation answers reach the user in plain human language.
- [ ] **MCP OAuth 2.0 (`rmcp` `auth` feature):** Enable browser-based OAuth 2.0 / PKCE authorization and token refresh for authenticated remote Streamable HTTP MCP servers via `rmcp`'s `auth` feature.
- [ ] **MCP Elicitation (`rmcp` `elicitation` feature):** Support MCP server-initiated structured user prompts (elicitation) routed cleanly through Mochi's TUI / CLI modal prompt flow.

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
