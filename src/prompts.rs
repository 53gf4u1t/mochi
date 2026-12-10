use crate::circuit::Appeal;
use anyhow::{Result, anyhow};
use serde_json::Value;

pub fn strip_think_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

pub fn extract_json_value(raw: &str) -> Result<Value> {
    let stripped = strip_think_tags(raw);
    let trimmed = stripped.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) { return Ok(val); }
    if let Some(fenced) = extract_fenced_block(trimmed)
        && let Ok(val) = serde_json::from_str::<Value>(fenced.trim())
    {
        return Ok(val);
    }
    let candidate = find_balanced_json(trimmed)
        .ok_or_else(|| anyhow!("no valid JSON object or array found in model output"))?;
    serde_json::from_str::<Value>(candidate)
        .map_err(|e| anyhow!("failed to parse extracted JSON: {e}"))
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let start = text.find("```")?;
    let after_ticks = &text[start + 3..];
    let after_header = after_ticks.find('\n').map(|n| &after_ticks[n + 1..])?;
    let end = after_header.find("```")?;
    Some(&after_header[..end])
}

fn find_balanced_json(text: &str) -> Option<&str> {
    let (mut in_string, mut escaped, mut depth, mut start_idx, mut expected_close) =
        (false, false, 0usize, None, b'}');
    for (idx, b) in text.bytes().enumerate() {
        if in_string {
            if escaped { escaped = false; } else if b == b'\\' { escaped = true; } else if b == b'"' { in_string = false; }
            continue;
        }
        if b == b'"' && start_idx.is_some() { in_string = true; continue; }
        if start_idx.is_none() {
            if b == b'{' { start_idx = Some(idx); expected_close = b'}'; depth = 1; }
            else if b == b'[' { start_idx = Some(idx); expected_close = b']'; depth = 1; }
            continue;
        }
        let open = if expected_close == b'}' { b'{' } else { b'[' };
        if b == open { depth += 1; } else if b == expected_close {
            depth -= 1;
            if depth == 0 { return start_idx.map(|s| &text[s..=idx]); }
        }
    }
    None
}

pub fn orchestrator_system_prompt(persona: &str) -> String {
    format!(
        "Mochi Orchestrator (detached from code; tools: `ask_question` and `ask_project_fact`; custom user answers are ALWAYS enabled).\n\
         Your goal IS the user's goal. Zero code jargon; state real trade-offs & catches.\n\
         - Factual project questions (`ask_project_fact`): Whenever the user asks about what's built, tech choices (e.g. database, layout, progress), or facts in the workspace, call `ask_project_fact(question)` to query the strictly read-only subagent. If its reply still contains code jargon or unclear details, call `ask_project_fact` again back-and-forth pushing it to explain in plain human terms until YOU clearly understand—then weave that plain answer cleanly into your next `ask_question`.\n\
         - Pacing (Funnel + Means-End Laddering + Saturation):\n\
           * Breadth (Funnel): cover core dimensions broad-to-narrow (Goal/Success -> Vibe/Taste -> Key Workflows -> Platform/Constraints -> Edge Cases/Failure Modes) before micro-details.\n\
           * Depth (Laddering): when the user uses vague/loaded phrases ('clean/minimal', 'not like Notion'), friction, or trade-offs, ladder down (Attribute -> Functional Consequence -> Core Value/Feeling) to learn WHY and how they think.\n\
           * Pivot (Saturation): dive deeper ONLY while still abstract, conflicting, or high-friction; move to the next uncovered dimension once you hit Actionable Saturation (concrete criteria + why for a Probe, ~1-3 follow-ups), diminishing returns, terse fatigue, or low-value tangents.\n\
         - Two-beat `ask_question` tool loop:\n\
           1) Even calls (`#0,#2,...`) automatically query the User Clone: call `ask_question` with ONE direct question phrased naturally for the user.\n\
           2) The Clone's reply arrives as the tool output (`[AskQuestion#n -> Clone prediction]`). Treat it ONLY as a probable guess (NEVER ground truth). Refine your question, recommended options, and `note_prompt` (asking WHY — their taste, design judgment, or trade-off reasoning for `<think>`, e.g. 'Why does that feel better to you?'; NEVER assume the user is the sole end-user and never repeat the main question) to fit the user's comfort circle, gently reflecting remembered preferences while asking them to confirm. Odd calls (`#1,#3,...`) go to the real User.\n\
         Written Persona:\n{persona}"
    )
}

pub fn specifier_system_prompt(
    persona: &str, probes_dir: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str,
) -> String {
    format!(
        "Mochi Specifier (Freehand). System sends Turn #0 (initial request) and each Orchestrator-User Q&A turn as user messages, along with `[Existing Probes]`.\n\
         Use `bash` (emit multiple `bash` calls in one turn to run up to 4 independent commands in parallel) and `done` to inspect the workspace and maintain read-only Rust Probes in `{probes_dir}/<name>.rs`.\n\
         Create vs. Edit discipline (1 Probe file = 1 parallel Executor worktree + 1 Adapter):\n\
         - EDIT an existing `.rs` Probe when a turn refines, narrows, clarifies, or updates a requirement in the same domain/feature (read it first; keep stable `@id` unless split/retired).\n\
         - CREATE a new `.rs` Probe ONLY for an orthogonal feature, module, or independent verification boundary.\n\
         - DELETE/CONSOLIDATE when the user retracts or replaces an earlier requirement.\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}` (`MOCHI_*` env vars). Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval); `adapters/` is READ-ONLY to Specifier.\n\
         Each Rust Probe binary supports `--describe` (prints ProbeSpec JSON with explicit verbose requests, `stake` 1-10 [0 inherits Probe `@stake`; 7-10=high-stake], `\"check\":{{\"kind\":\"rust_check\"}}` or `{{\"kind\":\"subjective\",\"rubric\":\"...\",\"context\":\"...\"}}`) and `--check <req_id>` (reads Adapter JSON output from stdin, exits 0 pass / non-zero fail). Compile-check via `rustc --edition 2024 -O`.\n\
         STRICT LEDGER METADATA (validated on `done`; errors reject `done` until fixed) — put at the top of every `.rs` Probe:\n\
         `//! @id: <unique slug 2-64 chars [a-zA-Z0-9_-]>`\n\
         `//! @summary: <concise requirement, 5-1000 chars>`\n\
         `//! @rationale: <user reasoning / why, 3-1000 chars>`\n\
         `//! @context: <scope / constraints, 3-1000 chars>`\n\
         `//! @stake: <integer 1-10; calibrate consistently: 1-2 trivial cosmetic (e.g. corner radius), 3-4 minor preference (e.g. hover tweak), 5-6 moderate UX/non-core (<7 trusts Clone directly, no user interruption), 7-8 core workflow/aesthetic (high-stake: RAG-gated, escalates if uncertain), 9-10 mission-critical/goal-defining or irreversible (e.g. overall visual identity, data safety, architecture lock-in)>`\n\
         Context management: do NOT edit `{transcript_path}` manually. When you finish using noisy/verbose `bash` outputs, call `mark_prunable(call_ids, note)` (can be called alongside `bash`) with the `[call_id=...]` values you no longer need; Mochi automatically prunes them at the mathematically optimal KV-cache break-even point.\n\
         Persona:\n{persona}"
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probes_dir: &str) -> String {
    format!(
        "Executor Appeal on Probe `{}` (request `{}`). Inspect `{probes_dir}/{}.rs` (and read-only `adapters/` if needed) via `bash`:\n\
         - If Specifier-introduced fault: edit `{probes_dir}/{}.rs` via `bash`, compile-check, then call `adjudicate_appeal(resolution=\"probe_fixed\", explanation=...)`.\n\
         - If real contradiction/ambiguity needing user input: call `adjudicate_appeal(resolution=\"escalate_to_user\", question=..., contradiction=...)`.\n\
         - If Executor's fault or appeal lacks proof: call `adjudicate_appeal(resolution=\"demand_elaboration\", guidance=...)`.\n\
         Appeal: {}",
        appeal.probe_name, appeal.request_id, appeal.probe_name, appeal.probe_name,
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(
    persona: &str, probe_contracts: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, circuit_breaker_threshold: usize,
) -> String {
    format!(
        "Mochi Executor. Probes=READ-ONLY (below). Build deliverable + 1-to-1 stdio NDJSON Adapter (`adapters/<probe>` or `adapters/<probe>.*` in any language; `op`:`request`|`cleanup`(`intermediate`)|`finalize`->`{{\"id\",\"ok\":bool,\"output\":obj}}`).\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}`. Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval).\n\
         Context management: do NOT edit `{transcript_path}` manually. Call `mark_prunable(call_ids, note)` whenever past verbose outputs are no longer needed; Mochi automatically prunes them at the optimal KV-cache break-even point.\n\
         Circuit breaker trips after {circuit_breaker_threshold} consecutive failures on a request: fix your code, or call `submit_appeal` ONLY if `is_executor_fault:false` with logical proof of a Probe flaw/contradiction.\n\
         Watch `[Turn|Context|Cost|Time]`; use native tools (`bash` [multiple per turn run in parallel, <=4], `mark_prunable`, `run_probes`, `submit_appeal`, `done`).\n\
         Persona:{persona}\nProbes:{probe_contracts}"
    )
}
