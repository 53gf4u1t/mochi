# Changelog

All notable changes to Mochi are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Structured Multi-Agent Communication Protocols & Universal Tool Governance (`src/protocol.rs`, `src/tool_guard.rs`):**
  - Replaced free-form inter-agent string handoffs with typed JSON-input → canonical TOML-delivered protocols: `DelegationPacket` (`mission`, `situation`, `boundaries.{requirements,prohibitions,non_goals}`, `acceptance`, `contingency`), `FollowUpPacket`, and SBAR `EscalationPacket` (`submit_appeal`), with Core-vs-Conditional discipline blocking both omissions and padded placeholder filler (`"none"`, `"N/A"`, schema echoes).
  - Propagated active prohibitions mechanically from Probes to Executors via `//! @constraints:` headers (`ProbeSpec.constraints`).
  - Added two-stage `ToolGuard` across all 7 agents and all 21 tools (46 `(agent, tool)` pairs): deterministic Stage-1 contract/completeness/prohibition-propagation validation + command-agnostic Fast-Output Budget Guard (`<=2s` & `>32 KiB` spills losslessly with a token-efficiency nudge) and single-batch Stage-2 Decision Model `type: "choice"` semantic classification over lean factual JSON state (`decide_batch`, structured `record_guard_verdict` LLM fallback, fail-closed `0.65` threshold, surgical reinforcements).
  - Bounded Decision Model context via Companion's persistent incremental `UserIntentTracker` (`<conv_dir>/intent_state.toml`, extracting verbatim prohibitions from Turn 1 onward whenever Companion delegates), compact delegation packets, and per-agent `AgentReceipt` summaries (zero raw transcript dumps).
- **Unified System Log (`src/system_log.rs`, `mochi log`):**
  - Replaced separate `mochi_metrics.json` telemetry (`src/bench_metrics.rs`) with one append-only structured `system.jsonl` (`<data_dir>/logs/system.jsonl` + optional `--log-out <path>` mirror) capturing process startup timings, shutdown RSS/CPU, CLI commands, TUI events, settings/auth changes, downloads, archive/schedule/extension/sandbox/clone events, user messages, LLM calls, Decision Model batch scores, `ToolGuard` verdicts, tool executions, and run summaries.
  - Added `mochi log [--tail N] [--kind <k>] [--agent <a>] [--summary] [--json] [--file <path>]` CLI viewer with bounded streaming reads and updated Harbor benchmark adapters to read `/logs/agent/system.jsonl`.
- **Multi-Agent Architecture (Align → Specify → Harden → Build → Judge):**
  - **Companion** (unified alignment + living Probe plan owner) with plain-language dialogue, two-beat **User Clone** personalization (`AskQuestion` + `Note`), Funnel → Laddering → Saturation pacing, offline kernel-sandboxed read-only workspace + RW scratchpads/assets `bash` (strictly for mandatory user inputs and full transcript search), `ProjectFactAgent` delegation for codebase Q&A, `commit_probe_plan` dispatching parallel **Specifier-Exploiter loops** via `ProbeHub`, and git-isolated **Fast Path** (`dispatch_direct_executor`) for localized edits.
  - Project-persistent, strictly read-only **ProjectFactAgent** with kernel-sandboxed `bash` and async web research.
  - Per-Probe **Specifier-Exploiter loops** coordinated by `ProbeHub`: parallel **Specifiers** (WHY & compiled Rust 2024 verification oracles) paired with concurrent adversarial **Exploiters** (`report_output_exploit` and throwaway-worktree `report_adapter_exploit`) and Decision Gate finalization.
  - Parallel `git worktree` **Executors** with automatic **Merger Executor** reconciliation, Circuit Breaker + per-Probe **Appeal** adjudication, and a git-isolated **Fast Path** for localized edits.
  - Universal OS-native Adapter contract (`{adapters_dir}/<probe_name>` accepting any executable binary or `#!` shebang script in any language) plus `mochi rust build <src.rs> -o <out>` exposing Mochi's warm shared Cargo crate pool (`//! @deps:` semver validation, `blake3` caching, automatic 30-day / 1.5 GB LRU pruning).
- **Local User Clone & Hybrid Multimodal RAG:**
  - Hybrid `USearch` int8 LSM-HNSW + SQLite `FTS5` (`porter unicode61`) RAG store with shared lazy `ragd` Unix-domain-socket embedding daemon (`NomicVL` ONNX CPU / `Qwen3-VL-Embedding-2B`), `BLAKE3` content-addressed media store, and continuous background QLoRA fine-tuning (`Qwen3.5-2B`, cross-platform MLX / CUDA / `llama-server`) with Feather / Balanced / Fast / Custom presets.
  - High-stake subjective Judge escalation (with Decisions API or LLM verdict parser), `blake3` verdict caching, and zero-LLM-turn resume.
- **Self-Evolving, Git-Versioned Extensions (`Skills` · `MCP` · `Plugins`):**
  - Unified git-versioned `<data_dir>/extensions/` repository owned by dedicated **SystemEnhancer** (`mochi ext adapt`, autonomous post-task self-improvement, and automatic `git revert` on verified Probe regressions).
  - Role-sliced Skills (`SKILL.md` + `roles/*.md`), `rmcp` MCP client (`stdio` + Streamable HTTP with fail-closed `confirm_new_mcps` approval), Plugin marketplaces, opt-in read-only sync from shared external folders (default: **None**) with copy-on-edit preservation, and 3-tier FTS5 (`porter` BM25 + SQLite `trigram` + `strsim` fuzzy) batch extension search (`search_extensions(queries[])`).
- **Scheduling, Web Research & Multi-Provider Auth:**
  - Unified native `schedule` tool (one-shot duration, RFC3339 `wake_at`, 5-field UTC `cron`, event conditions, and persisted Companion daemon jobs) plus `mochi schedule list|cancel`.
  - Async `WebResearchAgent` worker pool backed by TinyFish Search & Batch Fetch (auto-escalating JS SPAs), Exa lite/auto, FreeLLMApi search, and opt-in local `RustXNG` metasearch with SSRF-guarded Readability Markdown fetching.
  - Simultaneous multi-provider authentication (`auth.json` with `0600` permissions) for OpenCode Console (API key & OAuth subscription), OpenRouter, and FreeLLMApi (`Auto` routing with tool-use filtering), decoupled named Model Profiles, and explicit per-role `(provider, model)` assignment.
- **Catppuccin Mocha TUI (`OpenTUI`) & Scriptable CLI:**
  - Native Zig/Yoga 4-view workspace (`Chat`, `Probes`, `Clone`, `Settings`) with responsive 3-pane Workspace Tree, live sub-thread zoom/steering, Probes Progress rail, inline Question & Permission cards, unified fuzzy-ranked Model Picker, Command Palette (`Ctrl+P`), and Sessions Switcher (`Ctrl+S`).
  - Full stateful CLI parity (`ask`, `answer`, `status`, `probes`, `resolve`, `probe check|run`, `rust build`, `ext`, `skill`, `mcp`, `plugin`, `web`, `schedule`, `clone`, `rag`, `chat`, `project`, `auth`, `profile`, `persona`, `setup`, `uninstall`), one-command `install.sh`, and `.tar.zst` cold conversation auto-archiving.
- **Unified Harbor Benchmark Suite:**
  - Reproducible Harbor runner (`benchmarks/run.py`) with cached Linux binary upload, code-hash-keyed resume, local `--path` dataset support, theoretical paid-counterpart cost & KV-cache telemetry for Terminal-Bench 4.1, FeatureBench Lite, SkillsBench, GAIA, and CVE-Bench Hard (reach goal).

### Changed
- **Prompts & Agent Pacing:** Standardized agent prompts on concise, modular ASD-STE100 rules (~80% internal, ~60% Companion; `<think>` unconstrained), universal parallel tool batching with reactive sleep-until-wakeup, first-principles leverage & limitation awareness, high-bar problem ownership (anti-satisficing), iterative depth-vs-speed pacing, and architectural Probe-splitting guidance.
- **Turn Budgets:** Replaced hardcoded internal subagent step caps (`MAX_*_STEPS`) and panic budget notices with user-configured turn limits (`max_specifier_turns` / `max_executor_turns`, `0` = unlimited).
- **Context & Transcripts:** Append-only transcripts with immutable UTC `sent`/`delivered` metadata, compact sequential tool handles (`[c1]`, `[c2]`, ...) globally across all agents for frictionless `mark_prunable` pruning, honest `(auto-cut @ N)` thresholds in `ResourceMeter`, cache-block-aware (`B_block = 2048`) & note-cost-adjusted Freehand GC math that batches small tail marks without premature prefix breaks, live cross-subagent `self_prunes` telemetry aggregation, command-preserving fallback auto-cut, and kernel-read-only `*_full.jsonl` archives.
- **Prompts & Tool Schemas:** Compressed base system prompts via progressive disclosure (moving detailed corrective rules into `ToolGuard` failure-mode reinforcements), replaced hardcoded `cat` command bans with token-efficiency reasoning, added mandatory `reason` on every `bash` tool, reframed `mark_prunable` explicitly as permanent raw-output deletion, eliminated duplicate `Extensions:` footers, and rendered Specifier appeals in canonical TOML.
- **Bash Output Capture:** Replaced double head/tail truncation with a single 4 MiB RAM pipe cap, command-agnostic Fast-Output Budget Guard (`<=2s` & `>32 KiB` withheld + spilled losslessly), and 64 KiB verbatim / lossless scratchpad spillover for long-running outputs.
- **Search:** Unified multi-token fuzzy & relevance ranking (`src/fuzzy.rs`, reusing `strsim`) across Model Picker, Command Palette, Sessions Switcher, and Extensions search; enabled `porter` stemming on Clone RAG FTS5 with automatic migration.
- **Build Profile:** Configured `[profile.dev] debug = "line-tables-only"` to keep local `target/debug` artifacts compact.

### Fixed
- Decoupled kernel filesystem read-only confinement from network access in `procage`/`shell.rs` so `ProjectFactAgent` and approved read-only agents can access live networks without weakening read-only filesystem guarantees.
- Guarded Exploiter against mutating read-only Probes even under `--no-sandbox` (automatic rollback + diagnostic) and removed legacy `worktree.rs` `state_dir` override that hid parallel worktree Adapters from the conversation directory.
- Fixed Harbor task filtering (`-i` / `-x` with bare and `org/task` package patterns), artifact archiving depth (`-maxdepth 6` + `subconversations` fallback), and FreeLLMApi `host.docker.internal` container forwarding.
- Fixed copy-on-edit extension sync so intentionally deleted or reverted synced extensions are never resurrected.
- Fixed `mark_prunable` amnesia loops by rejecting already-marked and unknown `call_id`s, always collecting pruned housekeeping calls without duplicating notes or leaving few-shot `mark_prunable` chains in the prefix (while appending a 1-line cue only when a standalone tail prune leaves earlier messages after `cut_k`), deduplicated running and completed `web_research_spawn` plans, prevented failed/polling `web_research_*` calls from triggering auto-sleep across all agent loops, and tagged `web_research_*`/`schedule` tool outputs with `[cN]` handles.
- Fixed Decisions API batching to parallel-chunk >4 questions (`<= 4` per request) and fail closed on non-404 HTTP errors instead of silently falling back; restored full `ToolGuard` Stage-2 `prohibition_preservation`, `context_preservation`, `constraint_propagation`, full-field `filler_check`, and `receipt` fields (`blocked_bypasses`, `exploits_patched`, `last_probe_summary`, `recent_commands`), aligned targeted file/keyword discovery in `bash` guards across Specifier/ProjectFactAgent/Executor, fixed Executor Probe constraints + TOML serialization reaching `ToolGuard`, and fixed headless Companion persisting & sending headless instructions cleanly without `ask_question`.

### Removed
- Eradicated `src/specifier.rs` (`SpecifierSession`, `SpecifierOrchestrator`, `forward_to_specifier`, `specifier.jsonl`, `pending_specifier_turns`, `ThreadTarget::Specifier`, `RetryableAction::SpecifierTurn`, and all `Phase 1/2/3` concepts) by merging Companion + Probe planning into one unified `Companion` backed directly by `ProbeHub::adjudicator`.
- Removed dead shell-free extension tool wrappers (`AgentExtensions::augment`, `search_extensions_tool_def`, `read_skill_tool_def`, `mcp_tool_defs`, and dual `via_cli` branches) now that every agent uses Mochi's single CLI extension path via `AgentBridge`.
- Removed the Chat Completions API client path for OpenRouter and OpenCode (both API key and OAuth now use `/v1/responses` exclusively with per-session prompt caching); kept a minimal Chat Completions path strictly for FreeLLMApi because FreeLLMApi's `/v1/responses` shim drops upstream KV prompt caching.
- Removed unnecessary OpenCode client/org spoofing (`x-opencode-client`, `x-opencode-org-id`, `org_id`/`org_name`/`/api/orgs` lookup, hardcoded `ses_*` session IDs, and `workspace_dir` payload rewriting) while keeping OpenCode OAuth device-code login and automatic token refresh.
- Removed redundant/single-use provider endpoint and workspace helper wrappers across `config.rs`, `provider_chain.rs`, `llm.rs`, `models_cache.rs`, `cli.rs`, `tui_state.rs`, and `bg_worker.rs`.
- Removed arbitrary wall-clock `WEB_WAIT_TIMEOUT_SECS` on `sleep_until_next_result` and added panic-safe worker `Drop` guards.
- Eradicated hardcoded 12-language Adapter extension tables, `ts_runner_cmd()` interpreter guessing, extension denylists, and multi-directory Adapter fallback sprawl in favor of the universal executable/`#!` contract.

### Security
- Hardened SSE decoding, HTTP 200 error-body retries, truncated tool-call JSON recovery, and symlink/traversal validation across Skills, Plugins, MCPs, Archives, and `AgentBridge`.
- Kernel-enforced `procage` OS sandboxing (macOS Seatbelt / Linux Landlock) with single-file literal write grants for per-Probe Specifiers, scratchpad-only writes for Exploiters/FactAgent, and fail-closed network approval escalation.
- Ephemeral per-session authenticated loopback `AgentBridge` (`127.0.0.1` + 256-bit bearer token) with strict read/write root containment for `probe check`, `probe run`, `rust build`, and extensions.
- Fail-closed SSRF guard blocking loopback, private ranges, IPv6-mapped addresses, and redirect hops on `web_fetch`; fail-closed read-only MCP tool filtering requiring explicit `readOnlyHint: true`.

### Performance
- Unified TLS on `rustls`, lazy dynamic ONNX Runtime loading, sync CLI fast path (~11–12 ms startup, ~8–9 MB RSS), ~12 MB stripped LTO release binary, and O(1) append-only transcript persistence.

[Unreleased]: https://github.com/53gf4u1t/mochi/commits/main
