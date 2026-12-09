# Mochi v1 — Architecture & Engineering Plan

Mochi is a minimal, spec-driven AI agent harness written in Rust (inspired by Microsoft Research's Freehand harness) that enforces ambiguity resolution, deterministic + RAG-gated subjective verification, content-addressed caching, and a 3-fail circuit breaker.

---

## 1. Repository Layout

```text
mochi/
├── Cargo.toml
├── PLAN.md
├── LICENSE                       # GNU AGPL-3.0
├── README.md
├── CONTRIBUTING.md
├── persona.example.md
├── .gitignore
├── MochiBlueprint.png
├── .github/
│   └── ISSUE_TEMPLATE/
│       ├── bug_report.md
│       └── feature_request.md
├── clone/
│   ├── pyproject.toml            # uv-managed isolated Python project
│   ├── train_clone.py            # Gentle Apple Silicon QLoRA trainer (`mlx-tune` / `mlx-vlm`)
│   └── serve_clone.py            # `optiq serve` hot-swap LoRA launcher
├── src/
│   ├── main.rs                   # Minimal `clap` CLI (`tui`, `probe`, `rag`, `run`, `smoke`)
│   ├── lib.rs                    # Module exports
│   ├── config.rs                 # `:free` model enforcement, paths, thresholds, persona loader
│   ├── ledger.rs                 # Living Requirements Ledger (requirements, rationale, status badges)
│   ├── cache.rs                  # `blake3` Hash Cache in `.spec_cache/` (atomic writes, framed hashing)
│   ├── probe.rs                  # Probe <-> Adapter stdio NDJSON protocol, stateful requests, cleanup
│   ├── rag.rs                    # `Embedder` trait + `FastEmbedder` (`fastembed`) + `RagStore` (`sqlite-vec` `vec0` cosine)
│   ├── clone.rs                  # Stateless Clone client (`optiq serve`) + RAG Confidence Gate + Judge + verdict feedback loop
│   ├── llm.rs                    # OpenRouter `:free`-enforced client + `LlmClient` trait + `MockLlmClient` + `ResourceMeter`
│   ├── circuit.rs                # 3-Fail Circuit Breaker, `Appeal` validation, Specifier resolution / User escalation
│   ├── executor.rs               # Freehand Executor bash loop (model-chosen `timeout_sec`, resource meter, mandatory compaction)
│   ├── orchestrator.rs           # High-level Orchestrator (`persona.md` + Clone probable prediction) & Specifier hand-off
│   └── tui.rs                    # Minimal 3-pane `ratatui` + `crossterm` TUI (Chat | Spec Ledger & Probes | Executor Feed)
└── tests/
    └── integration.rs            # End-to-end tests for all 5 core innovations (0 live API calls)
```

---

## 2. Chosen Crates & Engineering Rationale

| Crate | Purpose | Why it is the right tool |
|---|---|---|
| `blake3` | Spec hash cache keys | Fast, cryptographic, zero-allocation streaming hash for `(probe_code + stdin + stdout + metadata)` |
| `fastembed` | Local ONNX embeddings | Offline `BGESmallENV15` (384-dim) embeddings in Rust without external API calls or DIY tokenizers |
| `sqlite-vec` + `rusqlite` (`bundled`) | Vector index + metadata | Single-file SQLite + C `vec0` extension (`distance_metric=cosine`) with transactional atomicity |
| `bytemuck` | Zero-copy vector bytes | Casts `&[f32]` directly to `&[u8]` for `sqlite-vec` without intermediate serialization |
| `tokio` | Async runtime & subprocesses | Bounded `timeout`, `kill_on_drop(true)` subprocess management for Adapters and bash commands |
| `reqwest` | OpenRouter & Clone HTTP | Async JSON client with rustls for OpenRouter `:free` endpoints and local `optiq serve` |
| `serde` / `serde_json` | NDJSON & config serialization | Canonical protocol parsing for Probes, Adapters, Ledger, and LLM actions |
| `ratatui` + `crossterm` | Minimal 3-pane TUI | Clean, low-overhead terminal interface without bloat |
| `clap` | CLI subcommands | Minimal derive-based routing (`tui`, `probe`, `rag`, `run`, `smoke`) |
| `thiserror` / `anyhow` | Error handling | Typed domain errors (e.g., `PaidModelBlocked`) + ergonomic application context |

---

## 3. Probe <-> Adapter `stdin`/`stdout` NDJSON Protocol

A **Probe** is read-only to the Executor; an **Adapter** is written by the Executor in any language and communicates over line-delimited JSON (`stdin`/`stdout`) on a single long-lived child process per Probe run.

1. **Stateful Requests (`op: "request"`):**
   - Probe -> Adapter (`stdin`):
     ```json
     {"op":"request","id":"req_1","action":"add_task","scope":"request","payload":{"task":"task_a"}}
     ```
   - Adapter -> Probe (`stdout`):
     ```json
     {"id":"req_1","ok":true,"output":{"tasks":["task_a"]},"error":null,"metadata":{"version":"v1"}}
     ```
   - Requests inside one Probe execute sequentially against the **same** Adapter process so state persists naturally across steps (`task_a` then `task_b`).
2. **Intermediate Cleanup (`op: "cleanup"`, `scope: "intermediate"`):**
   - Issued explicitly by a `ProbeRequest` when a test step requires resetting intermediate state mid-probe.
   - `{"op":"cleanup","id":"req_1_cleanup","action":"reset_tasks","scope":"intermediate","payload":{}}`
3. **Mandatory Final Cleanup (`op: "finalize"`, `scope: "final"`):**
   - Always sent by `ProbeRunner` before exiting—even if an earlier request failed—so the Adapter resets all databases, temp state, and resources.
   - `{"op":"finalize","id":"__final_cleanup__","action":"finalize","scope":"final","payload":{}}`
   - If `finalize` fails or times out, `report.cleanup_ok = false` and `report.all_passed() = false`.
   - `kill_on_drop(true)` guarantees no orphan processes survive timeouts or errors.

---

## 4. `.spec_cache/` `blake3` Hash Cache Design

Each `ProbeRequest` computes a domain-separated, length-prefixed `blake3` digest:

```text
blake3(
  "mochi-spec-cache-v1"
  || len_le64(probe_code) || probe_code
  || len_le64(stdin_line) || stdin_line
  || len_le64(stdout_line) || stdout_line
  || len_le64(metadata_json) || metadata_json
)
```

- Length-prefixing prevents boundary-collision ambiguity (`("ab", "c")` != `("a", "bc")`).
- Cache entries are written atomically to `.spec_cache/<hash>.json` via `<hash>.tmp.<pid>` + rename.
- `Escalated` outcomes are never cached until resolved by a user verdict.

---

## 5. RAG Confidence Gate & Feedback Loop

- **Embeddings:** `fastembed` (`BGESmallENV15`, 384-dim) via `Embedder` trait.
- **Vector Store:** `sqlite-vec` `vec0` virtual table configured with `distance_metric=cosine`, joined transactionally with `clone_examples` in `.mochi/clone_rag.db`.
- **Confidence Score:** Cosine distance `d` maps to similarity `s = (1.0 - d).clamp(0.0, 1.0)`. Score combines top-1 and top-k mean (`0.7 * s_1 + 0.3 * mean(s_1..s_k)`), defaulting to `0.0` when empty.
- **Gate Routing:**
  - `confidence >= threshold` (`0.75`): **TrustedVerdict** (Clone decides PASS/FAIL).
  - `confidence < threshold && !high_stake`: **LowStakeFallback** (non-blocking best-effort judgment).
  - `confidence < threshold && high_stake`: **EscalateToUser** (requests User Verdict + Reasoning).
- **Closed Feedback Loop:** Every user verdict + reasoning is immediately embedded into `clone_rag.db` (raising future confidence on that topic) AND appended as a chat-SFT JSONL entry to `.mochi/clone_training.jsonl`.

---

## 6. 3-Fail Circuit Breaker & Appeal Loop

1. `CircuitBreaker` tracks consecutive probe failures (default threshold: `3`; resets to `0` on any pass).
2. On the 3rd consecutive failure, `CircuitBreaker` trips and instructs the Executor either to fix its own bug OR submit a structured `Appeal { probe_name, request_id, is_executor_fault, flaw_description, tried_and_failed, logical_proof }`.
3. Local guardrail rejects any appeal where `is_executor_fault == true`, `tried_and_failed` is empty, or `logical_proof` is empty.
4. Valid appeals go to `SpecifierAdjudicator`:
   - **Specifier-introduced fault:** returns `ProbeFixed` (updates Probe spec, resets streak).
   - **Contradictory / Ambiguous requirement:** returns `EscalateToUser`.
   - **Valid Probe:** returns `RejectedBySpecifier` with guidance.

---

## 7. Freehand Executor Loop & `:free` OpenRouter Policy

- **Models (strictly `:free`):**
  - Orchestrator & Specifier: `nvidia/nemotron-3-ultra-550b-a55b:free`
  - Executor: `meta/muse-ember-1.1:free`
  - `validate_free_model()` hard-rejects any model ID not ending in `:free` before any HTTP call.
- **Tools:** Raw `bash -c` in the target workspace with model-chosen `timeout_sec` (clamped to `1..=max_timeout_sec`) and `kill_on_drop(true)`.
- **Resource Meter:** Appended to every tool/probe response:
  `[Turn N/M | Context X/1,000,000 (Y%) | Cost $0.0000 | Time Z.Zs]`
- **Mandatory Compaction:** When estimated transcript tokens exceed the compaction threshold, older middle turns are compacted into a summary while retaining the system prompt, recent turns, and latest Probe report.

---

## 8. Apple Silicon MLX Clone (`clone/`)

Managed strictly in an isolated `uv` project (`clone/pyproject.toml`):
- `clone/train_clone.py`: Gentle QLoRA trainer via `mlx-tune` / `mlx-vlm` (`load_in_4bit=True`, `r=8`, `lora_alpha=16`, `batch_size=1`, `grad_accum=4`, `max_seq_length=1024`, gradient checkpointing, `os.nice(10)`, `--dry-run` validation).
- `clone/serve_clone.py`: Launches `optiq serve` (`mlx-optiq`) with hot-swappable LoRA adapters over OpenAI-compatible `/v1/chat/completions`, invoked statelessly per call by `OptiqCloneClient`.
