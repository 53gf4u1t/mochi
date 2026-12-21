<div align="center">

# Mochi

**Done right, not just done.**

A spec-driven AI agent harness written in Rust that separates user alignment, adversarial verification, parallel execution, and local preference learning.

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange?style=flat-square)](Cargo.toml)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey?style=flat-square)](#quickstart)

[Quickstart](#quickstart) · [How It Works](#how-it-works) · [Key Capabilities](#key-capabilities) · [Footprint & Performance](#footprint--performance) · [CLI Reference](#cli-reference) · [Benchmarks](#benchmarks) · [Changelog](CHANGELOG.md) · [Roadmap](#roadmap)

</div>

---

Most AI agents rush ahead on a vague prompt, forget your preferences tomorrow, and grade their own homework. Mochi treats "good enough" as a bug:

- **Alignment before execution** — Clarifies intent and surfaces real trade-offs in plain human language, without code jargon.
- **Independent verification** — Separates building from checking via compiled, read-only Rust **Probes** hardened by an adversarial **Exploiter**.
- **Taste that compounds** — Learns how you think and judge quality locally across projects, escalating only when a high-stake decision is genuinely uncertain.
- **Fast parallel execution** — Runs independent workstreams concurrently in isolated `git worktree`s while you stay in flow.

---

## Quickstart

### One-Command Install

```bash
curl -fsSL https://raw.githubusercontent.com/53gf4u1t/mochi/main/install.sh | sh
```

### Build from Source

Requires Rust 1.85+ (Edition 2024), `git`, and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/53gf4u1t/mochi && cd mochi
./scripts/setup-opentui.sh
OPENTUI_LIB_DIR="$PWD/.opentui-lib" cargo install --path . --locked
mochi setup
```

### First Run

```bash
# Authenticate OpenCode, OpenRouter, and/or FreeLLMApi
mochi auth login opencode
mochi auth login openrouter
mochi auth login freellmapi --server http://127.0.0.1:31415

# Launch the interactive TUI (continues active conversation by default)
mochi

# Or start a fresh isolated conversation
mochi --new
```

> [!TIP]
> **Choosing models per role** (`mochi config set` / named Profiles):
>
> - **Companion:** Sharp, crisp, analytical, low-hallucination (multimodal if you attach screenshots/mockups).
> - **Specifier (+ Exploiter):** Your **smartest** model — defining _"done"_ and designing airtight Probes to enforce it is the hardest part (think CEO / technical PM).
> - **Executor:** Can be smaller and faster once Probes lock down acceptance, but strong instruction-following and a large context window are critical.
> - **Decider (`ToolGuard`):** Any solid System One Decision model (e.g., `perplexity/pplx-decider-v1.3:free`, `clef`, `nimble`, or `tev1`).
> - **Enhancer:** Medium-strong model for adapting skills, MCP servers, and plugins cleanly.
> - **Research:** Dirt-cheap, long-context, low-hallucination — it only searches and synthesizes web pages.
> - **User Clone:** The local 2B model (`Qwen3.5-2B`) is used exclusively as your fine-tuned 1st-person preference predictor.

---

## How It Works

```mermaid
flowchart TD
    User["You (TUI or CLI)"] <--> Companion["Companion (Align, Partition & Dispatch)"]
    Companion <-->|"Q&A & subjective verdicts"| Clone["User Clone (Local Qwen3.5-2B QLoRA + Hybrid RAG)"]

    Companion -->|"Codebase Q&A"| Fact["ProjectFactAgent (Persistent RO Workspace + Web)"]
    Companion -->|"Localized edit"| Fast["Fast-Path Executor (Isolated Git Branch)"]
    Companion -->|"Extensions"| Enhancer["SystemEnhancer (Skills, MCP & Plugins)"]
    Companion -->|"Deliverable Briefs (N parallel)"| Spec["Specifier (Root Cause, Pure Rust Probe & Adapter)"]

    Spec <-->|"Equivalence audits (3 tools)"| Exploit["Exploiter (Probe pass == Task pass)"]
    Spec -->|"Read-only probe.rs, adapter & public/ (private/ hidden)"| Exec["Worktree Executors (Parallel Git Worktrees)"]
    Exec -->|"Appeals (Probe/Adapter defects)"| Spec
    Exec --> Merge["Auto-Merge / Merger Executor (100% Probes Verified)"]
    Merge -->|"Subjective checks"| Clone
```

| Stage                 | Component                             | Responsibility                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Align & Partition** | **Companion** + **ProjectFactAgent**  | • Aligns with you in plain language, receives a zero-file-read Turn-1 workspace layout map to partition parallel worktrees accurately, and inspects attached images/inputs directly (offline read-only `bash` strictly for user inputs and own transcript — never source code).<br>• Routes read-only project/codebase questions to persistent **ProjectFactAgent**.<br>• Owns the living Probe plan and dispatches parallel **Specifier-Exploiter** loops (`commit_probe_plan`) or the git-isolated **Fast Path** (`dispatch_direct_executor`).                                                                             |
| **Specify & Harden**  | **Specifier-Exploiter Loop**          | • Per-Probe **Specifier** receives the latest verbatim user request alongside Companion's `DelegationPacket`, investigates root causes empirically, writes a self-contained Probe folder (`probes/<slug>/{probe.rs, adapter, [adapter.rs], public/*.json, private/*.json}`) with ONE pure Rust 2024 oracle (`//! @deps:`) and executable stdio NDJSON `adapter`, validates via `mochi probe check` + `mochi probe run`, and passes a mechanical baseline falsification gate at `publish_probe` (proving `adapter` runs cleanly and fails on unmodified baseline).<br>• **Exploiter** reads the full Probe folder (`probe.rs`, `adapter`, `public/`, `private/`) to verify `Probe pass == Task pass` using `report_false_output_accepted`, `report_broken_impl_accepted` (running Specifier's own `adapter` on throwaway broken/shortcutting git worktrees), and `report_valid_output_rejected` (catching invented over-constraints; default `3` rounds).<br>• Publishes live public contract updates to running Executors and locks hardened Probes via `finalize_probe`. |
| **Build & Verify**    | **Worktree Executors**                | • Work inside isolated `git worktree`s with read-only access to `probes/<slug>/{probe.rs, adapter, [adapter.rs], public/*.json}` while `probes/<slug>/private/` stays kernel-hidden (`Access::Hide`) both in `bash` and inside caged `ProbeRunner` adapter runs, and redacted on failure (`private#N`), preventing hardcoded solutions while giving full clarity on public cases and invocation.<br>• Implement ONLY the requested workspace deliverables (zero Adapter authoring) and verify all public + private cases via `mochi probe run`.<br>• Trip the Circuit Breaker on repeated failures and send structured SBAR **Appeals** directly to the owning Probe's Specifier; merge cleanly once 100% of Probes pass together.              |
| **Evolve**            | **SystemEnhancer**                    | • Owns Mochi's git-versioned extensions repo (`skills/`, `mcp.json`, `plugins/`).<br>• Extracts verified corrections and workflows on demand (`mochi learn [focus]` / `/learn [focus]`), adapts external skills/links into Mochi multi-agent role slices, promotes verified post-task workflows, and runs `git revert` if Probe telemetry detects a regression.                                                                                                                                               |
| **Judge**             | **User Clone** + **Hybrid RAG**       | • Predicts subjective verdicts from `PERSONA.md`, multimodal `USearch` + SQLite `FTS5` RAG precedents (shared `ragd` daemon), and continuous background QLoRA fine-tuning (`Qwen3.5-2B`).<br>• Escalates uncertain high-stake checks to you once and caches verified verdicts via `blake3`.                                                                                                                                                                                                                               |

---

## Key Capabilities

- **Peer-Addressed Envelopes, TOML Plans & Lightweight Two-Stage `ToolGuard`:** Every agent turn arrives in an immutable `MochiEnvelope` naming its sender, event, and target channel. All tools use lean flat `strict: true` JSON schemas (`DelegationPacket`, `FollowUpPacket`, SBAR `EscalationPacket`, and mandatory Turn-1/Turn-2 role-aware TOML `plan`s) gated by 0ms Stage-1 checks plus single-batch Stage-2 Decision Model milestone audits (OpenRouter `/api/v1/decisions` or FreeLLMApi Decisions, asymmetric `0.45` hard-block + `0.45..0.65` Amber advisory notes, working-agent `bash` governed structurally by `procage` + mechanical `workspace_readonly` guard) with runtime-managed `probes/<slug>/meta.json` and automatic prohibition propagation.
- **OS Kernel Sandboxing & Public/Private Probe Isolation:** Commands run inside `procage` OS sandboxes with exact leaf-directory permissions. Compiled Probe `--describe`/`--check` binaries execute in a zero-workspace, `Network::None` cage running the exact same Rust logic over `public/*.json` and `private/*.json` data cases; Specifier-owned `probes/<slug>/adapter` subprocesses run inside a `procage` cage with `probes/*/private/` kernel-hidden (`Access::Hide`), `probes/<slug>/` write-protected, and API secrets/bridge tokens stripped; Executors read `probe.rs`, `adapter`, and `public/` read-only while `probes/<slug>/private/` stays hidden and redacted (`private#N`), talking to host builds (`mochi probe check`, `mochi rust build`), `mochi probe run`, and MCP servers over a role-scoped 256-bit token-authenticated `127.0.0.1` loopback bridge.
- **KV-Cache Stability, Lazy Pruning & Bounded Spillover:** Append-only transcripts, compact count-only context meters, lazy KV-cache-safe `mark_prunable` (supporting inclusive ranges like `"c1-c10"`), a `min(80% auto-cut, 64k)` `ContextGate`, and reasoning-paired suffix-optimal GC keep working context crisp without busting prefix caches. `bash` stays inline with a fast-output filter guard; verbose Probe/MCP/subagent outputs spill to auto-expiring `tool_outputs/` logs (30m TTL), while un-compacted `*_full.jsonl` logs remain read-only searchable and cold conversations auto-archive to `.tar.zst`.
- **Offline-First Local User Clone Trainer:** Background QLoRA fine-tuning (`Qwen3.5-2B` on Apple Silicon MLX or NVIDIA CUDA) resolves cached Hugging Face snapshots locally with zero network calls once downloaded, resumes interrupted downloads automatically, reports live loss/EMA telemetry, and throttles cleanly via Feather, Balanced, Fast, or Custom presets.
- **Unified System Log (`system.jsonl`) & Usage Statistics (`mochi stats` / `/stats`):** One append-only log (`<data_dir>/logs/system.jsonl` + `--log-out` mirror) records startup timings, CLI/TUI events, LLM & Decision calls, `ToolGuard` verdicts, tool runs, probes, and shutdown RSS/CPU (`mochi log`), rolled up incrementally into `<data_dir>/usage.db` for instant lifetime/windowed token & cost metrics, streaks, peaks, 52-week GitHub-style activity heatmaps, and shareable Catppuccin SVG / Markdown cards.
- **Verified Result Reports / Walk-throughs (`mochi report` / `/report`):** Every completed run automatically writes a `$0` evidence-backed proof bundle (`evidence.json`, `walkthrough.md`, and self-contained offline `walkthrough.html` with base64-embedded visual proof gallery & lightbox) inside `<conv_dir>/reports/<run_id>/` (zero workspace git pollution), backed by real `git diff --stat`, `probe.rs` BLAKE3 hashes, archived Adapter screenshots, reproducible `mochi probe run` commands, and live drift detection (`mochi report --verify`).
- **Native Catppuccin Mocha TUI (`OpenTUI`) & CLI Parity:** Zig/Yoga 4-view workspace (`Chat`, `Probes`, `Clone`, `Settings`) with a live Project → Conversation → Thread tree, Probe progress rail, fuzzy pickers, `Ctrl+P` Command Palette, `Ctrl+T` tabs, `Ctrl+S` sessions, and full `--json` CLI parity.
- **Scheduling, Async Web Research & Git-Versioned Extensions:** Built-in `schedule` timers/crons/daemons, parallel `WebResearchAgent` workers (TinyFish, **Firecrawl v2** search & JS/PDF/DOCX Markdown scraping, Exa, FreeLLMApi search, opt-in local `RustXNG`), and role-sliced Skills, `rmcp` MCP servers (with fail-closed `confirm_new_mcps`), and Plugins searchable via 3-tier SQLite `FTS5` + fuzzy matching.
- **Simultaneous Multi-Provider Auth & Profiles:** Authenticate OpenCode Console, OpenRouter, and FreeLLMApi side by side, assign exact `(provider, model)` pairs per role, and switch via named Profiles with zero silent provider fallback.

---

## Footprint & Performance

Pure Rust host binary with a synchronous CLI fast path (zero Tokio threads on sync commands), lazy shared `ragd` embedding daemon, and 24-hour model catalog caching:

| Metric                                        | Measurement                                                                                                                                       |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Release binary**                            | `12.3 MiB` (`12,932,032` bytes; macOS arm64, `opt-level = "z"`, LTO, stripped, `0` test mocks)                                                    |
| **Core Rust codebase**                        | `27,234` LOC across `94` source modules (`src/*.rs`)                                                                                              |
| **CLI startup (`--version` / `config show`)** | `9.0–9.9 ms` median (`10.0–11.6 MiB` peak RSS)                                                                                                    |
| **Stateful CLI (`status --json`)**            | `15.8 ms` median (`11.6 MiB` peak RSS)                                                                                                            |
| **Active 4-agent host peak RSS**              | `45.6 MB` observed during a full 118-call parallel benchmark run (`Companion` + `Specifier` + `Exploiter` + `Executor`)                           |
| **Observed KV prompt cache hit**              | `86.9%` overall (`88.2%` Specifier, `88.1%` Executor; `-63%` theoretical paid cost) via append-only prefixes + reasoning-paired suffix-optimal GC |

_Last measured `2026-12-18` (macOS arm64; multi-agent RSS and cache hit from `mvcc-lsm-compaction` Harbor run on commit `24678c3`)._

---

## CLI Reference

Every workflow works identically from the terminal UI or scriptable CLI (`--json` ready):

```bash
# Stateful interactive workflows
mochi ask "Build a clean CLI habit tracker" [--wait] [--json]
mochi answer "1" --note "Zero nested menus keeps daily check-ins effortless" [--wait]
mochi status [--json]
mochi probes [--json]
mochi resolve "PASS — clean rhythm" --note "Spacing breathes well" [--wait]

# Compile, validate, and run Rust Probes & Adapters (shared by humans and sandboxed agents)
mochi probe check probes/habit [--case r1 --input '{"count":1}']
mochi probe run [--probe habit] [--json]
mochi rust build probes/habit/adapter.rs -o probes/habit/adapter
mochi run --spec probes/a --spec probes/b --parallel --log-out ./system.jsonl --task "Pass all probes"
mochi report [run_id] [--list] [--open] [--verify] [--export ./walkthrough.html] [--json]
mochi stats [--project] [--range 7d|30d|90d|1y|all] [--card] [--export ./mochi-stats.svg] [--open] [--json]
mochi log [--tail 40] [--kind tool_guard] [--agent companion] [--summary] [--json] [--file ./system.jsonl]

# Providers, Model Profiles, Config & Persona
mochi auth status | login [opencode|openrouter|freellmapi] [--server <url>] | logout [opencode|openrouter|freellmapi|--all]
mochi profile list | use <name> | save <name> | delete <name>
mochi config show | set [--companion-model <provider>:<model>] [--executor-model <provider>:<model>] [--max-timeout-sec 600] [--allow-network|--deny-network]
mochi persona show | guide | set --text "..."
mochi theme [show | path | reset]
mochi update [--check]
mochi smoke

# Projects, Conversations & Sandbox Permissions
mochi project show
mochi chat list | new --title "Auth redesign" | switch "Auth redesign" | rename <old> <new> | delete <id>
mochi chat attach ./mockup.png
mochi chat allow /path/to/shared-docs --project

# Local User Clone & Cross-Project RAG
mochi clone status | dataset | train [--dry-run] | serve [--daemon] | stop
mochi rag query --text "Minimalist single-screen layout" [--project habit-tracker]
mochi rag stats | compact

# Scheduling, Web Research & Unified Extensions (Skills · MCP · Plugins)
mochi schedule list | cancel <id>
mochi web search "rust 2024 edition" --category it --limit 6
mochi web fetch https://doc.rust-lang.org/edition-guide
mochi learn [focus]
mochi ext status | sources [list|enable|disable|add-dir|rm-dir] | sync | history | search "<query>" | adapt <url...> | policy
mochi skill list | add <path|git-url> | read <name> [--file <rel>] | route <name> --agents <csv|auto>
mochi mcp list | add <name> (--cmd <bin> | --url <url>) | call <srv> <tool> '<json>' | read <srv> <uri> | trust [name]
mochi plugin list | install <path|git-url|name@marketplace> | marketplace add <src>

# Uninstall (preserves config, models & data by default; add --delete-models, --delete-data, or --all)
mochi uninstall [--all] [--yes]
```

---

## Benchmarks

Mochi ships a unified Harbor benchmark runner covering **Terminal-Bench 4.1**, **FeatureBench Lite**, **SkillsBench**, **GAIA**, and **CVE-Bench Hard** (reach goal), supporting single-model overrides as well as role-profile runs (`--model openrouter:profile`). See [benchmarks/README.md](benchmarks/README.md) for setup and execution instructions.

---

## Roadmap

- **Additional Built-in Themes:** Presets beyond the 4 built-in Catppuccin flavors (Tokyo Night, Gruvbox, Rose Pine, Nord).
- **Prebuilt Release Binaries & Automated Upgrades:** GitHub Actions release binaries (macOS arm64/x86_64, Linux) wired into `mochi update`.
- **MCP OAuth 2.0 & Elicitation:** Browser PKCE auth for remote Streamable HTTP MCP servers and server-initiated structured user prompts.

---

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md) to get started.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
