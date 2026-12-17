<div align="center">

# Mochi

**Done right, not just done.**

A spec-driven AI agent harness written in Rust that separates user alignment, adversarial verification, parallel execution, and local preference learning.

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange?style=flat-square)](Cargo.toml)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey?style=flat-square)](#quickstart)

[Quickstart](#quickstart) · [How It Works](#how-it-works) · [Highlights](#highlights) · [CLI Reference](#cli-reference) · [Benchmarks](#benchmarks) · [Changelog](CHANGELOG.md) · [Roadmap](#roadmap)

</div>

---

Most AI agents rush ahead on your first vague prompt, forget your preferences tomorrow, and grade their own homework. Mochi treats "good enough" as a bug:

- **Alignment before execution** — Clarifies intent and surfaces real trade-offs in plain human language, without code jargon.
- **Independent verification** — Separates building from checking via read-only compiled Rust **Probes** hardened by an adversarial **Exploiter**.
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
# Authenticate OpenCode (API key or OAuth), OpenRouter, and/or FreeLLMApi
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
> - **Companion:** Sharp, crisp, analytical, low-hallucination (multimodal if you attach screenshots/mockups).
> - **Specifier (+ Exploiter):** Your **smartest** model — defining *"done"* and designing airtight Probes to enforce it is the hardest part (think CEO / technical PM).
> - **Executor:** Can be smaller and faster once Probes lock down acceptance, but strong instruction-following and a large context window are critical.
> - **Decider (`ToolGuard`):** Any solid System One Decision model (e.g., `perplexity/pplx-decider-v1.3:free`, `clef`, `nimble`, or `jev-1.13`).
> - **Enhancer:** Medium-strong model for adapting skills, MCP servers, and plugins cleanly.
> - **Research:** Dirt-cheap, long-context, low-hallucination — it only searches and synthesizes web pages.
> - **User Clone:** The local 2B model (`Qwen3.5-2B`) is used exclusively as your fine-tuned 1st-person preference predictor.

---

## How It Works

```text
                    ┌──────────────────────────────────────────┐
                    │  You  <──>  Companion  <──>  User Clone  │
                    │    (align + WHAT & Probe partitioning) ▲ │
                    └───────────────┬────────────────────────┼─┘
                                    │                        │ Q&A + Verdicts
          ┌─────────────────────────┼────────────────────────┤ (QLoRA + Hybrid RAG)
          ▼                         ▼ (N parallel loops)     ▼ (small localized edits)
  ProjectFactAgent      Specifier  <──>  Exploiter      Fast-Path Executor
  (persistent RO         (WHY & .rs       (adversarial   (isolated git branch +
   workspace + web)       Probe oracle)    hardening)     black-box regression check)
                                │
                                ▼ (read-only compiled Probes)
                  Parallel git worktree Executors  ──>  Auto-Merge / Merger Executor
                  (HOW + stdio Adapters)                (100% Probes verified together)
```

| Stage | Component | Responsibility |
|---|---|---|
| **Align & Partition** | **Companion** + **ProjectFactAgent** | Keeps dialogue jargon-free, sees user images/inputs directly (strictly offline read-only `bash` for mandatory inputs & full transcript), routes codebase/implementation questions to persistent `ProjectFactAgent`, owns the living Probe plan, and dispatches either parallel `Specifier-Exploiter` loops (`commit_probe_plan`) or the git-isolated Fast Path (`dispatch_direct_executor`). |
| **Specify & Harden** | **Specifier-Exploiter Loop** + **Decision Gate** | Per-Probe `Specifier` investigates root causes empirically via live execution, authors single-file pure Rust 2024 Probes (`//! @deps:`), and verifies via `mochi probe check` while `Exploiter` concurrently attacks published Probes against the Deliverable Brief via wrong outputs (`report_output_exploit`) and unfixed/shortcutting workspaces with honest Adapters (`report_shortcut_exploit`) in throwaway git worktrees. |
| **Build** | **Worktree Executors** + **Adapters** | Follow a first-principles leverage & **Build-vs-Reuse** protocol across code and non-code domains, implement deliverables inside isolated `git worktree`s alongside 1-to-1 OS-native executable/`#!` `stdio` NDJSON Adapters (including fast single-file Rust builds via `mochi rust build`), and verify via `mochi probe run`. Repeated failures trip the Circuit Breaker and route structured **Appeals** directly to the owning Probe's Specifier. |
| **Evolve** | **SystemEnhancer** | Dedicated text-only agent owning Mochi's git-versioned extensions repo (`skills/`, `mcp.json`, `plugins/`). Clones and adapts external links into Mochi multi-agent role slices on request, promotes verified post-task workflows, and runs `git revert` if Probe telemetry detects a regression. |
| **Judge** | **User Clone** + **Hybrid RAG** | Evaluates subjective checks using your `PERSONA.md`, multimodal `USearch` + SQLite `FTS5` RAG precedents (shared `ragd` daemon), and continuous background QLoRA fine-tuning (`Qwen3.5-2B`). High-stake uncertain checks escalate to you once and cache via `blake3`. |

---

## Highlights

- **Universal Message Envelopes, Strict Tool Governance & TOML Plans:** Every agent turn arrives inside a structured `MochiEnvelope` (`[Message from: <Entity> | Event: ... | <UTC>]` + `<message>...</message>`) with explicit peer legends and reply channels. All agent tools use flat OpenAI `strict: true` JSON schemas (`DelegationPacket`, `FollowUpPacket`, SBAR `EscalationPacket`, and mandatory Turn-1 / Turn-2 grounded TOML `plan`s), passing two-stage `ToolGuard` (0ms Stage-1 completeness + single-batch Stage-2 Decision Model audit against verbatim user turns and `AgentReceipt` summaries with fail-closed `0.65` gating and mechanical `//! @constraints:` propagation).
- **Unified System Log (`system.jsonl`):** One append-only structured log (`<data_dir>/logs/system.jsonl` + `--log-out <path>` mirroring) captures startup timings, CLI/TUI events, settings/auth changes, downloads, sandbox escalations, LLM calls, Decision Model batch scores, `ToolGuard` verdicts, tool executions, and run summaries — inspectable via `mochi log [--summary] [--kind] [--agent] [--tail] [--json]`.
- **Catppuccin Mocha TUI (`OpenTUI`):** Native Zig/Yoga 4-view workspace (`Chat`, `Probes`, `Clone`, `Settings`) with a live Project → Conversation → Thread navigation tree, real-time Probe progress rail, Markdown streaming, unified fuzzy/typo-tolerant search across pickers, `Ctrl+P` Command Palette, `Ctrl+T` tabs, `Ctrl+S` sessions, and `Ctrl+/` help.
- **OS Kernel Sandboxing, Pure-Probe Isolation & Authenticated Bridge:** Commands execute inside `procage` OS sandboxes with exact leaf-directory read/write boundaries: compiled Probe `--describe` / `--check` binaries run inside a zero-workspace, `Network::None` cage (`presets::minimal::v3()`), and Executors have `probes/` hidden via kernel `Access::Hide` (receiving live public `ProbeSpec` contract updates via `ProbeHub`). Sandboxed agents talk to host-side `cargo` compilation (`mochi probe check`, `mochi rust build`), live `ProbeRunner` verification, and warm MCP servers over an ephemeral per-session `127.0.0.1` loopback bridge with a 256-bit bearer token — zero outbound internet unless explicitly approved by the user.
- **KV-Cache-Optimal Context, Pre-Compaction Gate & Bounded Spillover:** Append-only transcripts with immutable UTC `sent`/`delivered` metadata, 0ms Stage-1 `ContextGate` at 80% of auto-cut forcing `mark_prunable` before emergency compaction, reasoning-paired suffix-optimal KV-cache GC, strictly inline `bash` capture paired with universal bounded spillover for large external/Probe/MCP/subagent outputs (`<conv_dir>/tool_outputs/`, 30m TTL, auto-evicted & stripped on archive), exact 4-layer Probe/Adapter file+error attribution, kernel-read-only un-compacted `*_full.jsonl` archives searchable via `rg`/`grep`, and automatic `.tar.zst` cold conversation archiving.
- **Native Scheduling & Async Web Research:** Unified `schedule` tool (one-shot timers, `wake_at`, 5-field UTC crons, event conditions, and persisted Companion daemon jobs via `mochi schedule`) alongside parallel low-RAM `WebResearchAgent` workers backed by TinyFish, **Firecrawl v2** (keyed or keyless search & JS/PDF/DOCX Markdown scraping), cost-controlled Exa, FreeLLMApi search, and opt-in local `RustXNG` metasearch with SSRF-guarded Readability Markdown fetching.
- **Self-Evolving, Git-Versioned Extensions:** Unifies role-sliced Skills (`SKILL.md` + `roles/{companion,specifier,exploiter,executor,fact_agent}.md`), MCP servers (`stdio` + Streamable HTTP via `rmcp`, with fail-closed `confirm_new_mcps` approval), and Plugins inside a git repo (`<data_dir>/extensions/`) with 3-tier SQLite `FTS5` (`porter` + `trigram` + fuzzy) batch search, opt-in read-only mirroring of shared external folders (default: **None**), copy-on-edit preservation, and autonomous post-task self-improvement / `git revert` via `SystemEnhancer`.
- **Simultaneous Multi-Provider Auth & Profiles:** Authenticate OpenCode Console, OpenRouter, and FreeLLMApi (`Auto` routing with tool-use filtering) side by side, assign exact `(provider, model)` pairs per agent role, and switch via named Model Profiles with zero silent provider fallback.

---

## Footprint & Performance

Built in pure Rust with a synchronous CLI fast path (zero Tokio threads on sync commands), lazy shared `ragd` embedding daemon, and 24-hour model catalog caching:

| Metric | Measurement |
|---|---|
| **Release binary** | ~12 MB (macOS arm64, `opt-level = "z"`, LTO, stripped) |
| **Cold CLI startup** | ~11–12 ms at ~8–9 MB peak RSS |
| **Active multi-agent RSS** | ~16–20 MB (Mochi host process) |
| **KV prompt cache** | Append-only prefix stability (`blake3`-verified) + suffix-optimal GC |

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
mochi probe check probes/habit.rs [--req req_1 --input '{"count":1}']
mochi probe run [--probe habit] [--json]
mochi rust build adapters/habit.rs -o adapters/habit
mochi run --spec probes/a.rs --spec probes/b.rs --parallel --log-out ./system.jsonl --task "Pass all probes"
mochi log [--tail 40] [--kind tool_guard] [--agent companion] [--summary] [--json] [--file ./system.jsonl]

# Providers, Model Profiles, Config & Persona
mochi auth status | login [opencode|openrouter|freellmapi] [--oauth] [--server <url>] | logout [opencode|openrouter|freellmapi|--all]
mochi profile list | use <name> | save <name> | delete <name>
mochi config show | set [--companion-model <provider>:<model>] [--executor-model <provider>:<model>] [--enhancer-model <provider>:<model>]
mochi persona show | guide | edit
mochi theme [show | path | reset]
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
mochi ext status | sources [list|enable|disable|add-dir|rm-dir] | sync | history | search "<query>" | adapt <url...> | policy
mochi skill list | add <path|git-url> | read <name> [--file <rel>] | route <name> --agents <csv|auto>
mochi mcp list | add <name> (--cmd <bin> | --url <url>) | call <srv> <tool> '<json>' | read <srv> <uri> | trust [name]
mochi plugin list | install <path|git-url|name@marketplace> | marketplace add <src>

# Uninstall (preserves config, models & data by default; add --delete-models, --delete-data, or --all)
mochi uninstall [--all] [--yes]
```

---

## Benchmarks

Mochi ships a unified Harbor benchmark runner covering **Terminal-Bench 4.1**, **FeatureBench Lite**, **SkillsBench**, **GAIA**, and **CVE-Bench Hard** (reach goal). See [benchmarks/README.md](benchmarks/README.md) for setup and execution instructions.

---

## Roadmap

- **Usage Statistics (`mochi stats` / `/stats`):** Interactive TUI & CLI breakdown of tokens, cost, KV prompt-cache hit rates, Probe pass/hardening rates, User Clone impact, and shareable summary cards.
- **Additional Built-in Themes:** Presets beyond Catppuccin Mocha (Catppuccin Latte/Macchiato, Tokyo Night, Gruvbox, Rose Pine, Nord).
- **Prebuilt Release Binaries & Automated Upgrades:** GitHub Actions release binaries (macOS arm64/x86_64, Linux) wired into `mochi update`.
- **MCP OAuth 2.0 & Elicitation:** Browser PKCE auth for remote Streamable HTTP MCP servers and server-initiated structured user prompts.

---

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md) to get started.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
