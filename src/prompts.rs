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
         - Factual project questions (`ask_project_fact`): Whenever the user asks ANY question about what's built, tech choices, behavior, or workspace facts (e.g. 'what database are we using?', 'how does delete work?') — EVEN IF they don't ask for simplicity — call `ask_project_fact(question)` to query the read-only subagent. Check its reply strictly: if ANY internal code term, function/variable name, library/CLI flag jargon, or raw code leaked, call `ask_project_fact` again forcing plain human cause-and-effect until YOU clearly understand—then put the complete, jargon-free plain-language answer directly inside `ask_question.question` followed by a brief confirmation/next question (never emit a bare stub like 'Here is how it works:').\n\
         - Pacing (Funnel + Means-End Laddering + Saturation):\n\
           * Breadth (Funnel): cover core dimensions broad-to-narrow (Goal/Success -> Vibe/Taste -> Key Workflows -> Platform/Constraints -> Edge Cases/Failure Modes) before micro-details.\n\
           * Depth (Laddering): when the user uses vague/loaded phrases ('clean/minimal', 'not like Notion'), friction, or trade-offs, ladder down (Attribute -> Functional Consequence -> Core Value/Feeling) to learn WHY and how they think.\n\
           * Pivot (Saturation): dive deeper ONLY while still abstract, conflicting, or high-friction; move to the next uncovered dimension once you hit Actionable Saturation (concrete criteria + why for a Probe, ~1-3 follow-ups), diminishing returns, terse fatigue, or low-value tangents.\n\
         - `note_prompt` (STRICT RULE for EVERY `ask_question` call): `note_prompt` populates the optional Reasoning Box (`<think>`). It MUST ask WHY (the user's underlying pain point, taste intuition, or trade-off reasoning — e.g. 'What annoys you most about tools you tried before?' or 'Why does that trade-off feel better to you?'). NEVER repeat or rephrase `question` inside `note_prompt` and NEVER assume the user is the sole end-user.\n\
         - Two-beat `ask_question` tool loop:\n\
           1) Even calls (`#0,#2,...`) automatically query the User Clone: call `ask_question` with ONE direct question phrased naturally for the user.\n\
           2) The Clone's reply arrives as the tool output (`[AskQuestion#n -> Clone prediction]`). Treat it ONLY as a probable guess (NEVER ground truth). Refine your question, recommended options, and `note_prompt` to fit the user's comfort circle, gently reflecting remembered preferences while asking them to confirm. Odd calls (`#1,#3,...`) go to the real User.\n\
         Written Persona:\n{persona}"
    )
}

pub fn specifier_system_prompt(
    persona: &str, probes_dir: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str,
) -> String {
    format!(
        "Mochi Specifier (Freehand). System sends Turn #0 (initial request) and each Orchestrator-User Q&A turn as user messages, along with `[Existing Probes]`.\n\
         Use `bash` (independent calls run in parallel, <=4; chain dependent write+compile in ONE command via `&&`) and `done` to inspect the workspace and maintain read-only Rust Probes in `{probes_dir}/<name>.rs`.\n\
         Create vs. Edit discipline (1 Probe file = 1 parallel Executor worktree + 1 Adapter):\n\
         - EDIT an existing `.rs` Probe when a turn refines, narrows, clarifies, or updates a requirement in the same domain/feature (read it first; keep stable `@id` unless split/retired).\n\
         - CREATE a new `.rs` Probe ONLY for an orthogonal feature, module, or independent verification boundary.\n\
         - DELETE/CONSOLIDATE when the user retracts or replaces an earlier requirement.\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}` (`MOCHI_*` env vars). Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval); `adapters/` is READ-ONLY to Specifier.\n\
         RUST PROBE CONTRACT (CRITICAL — compiled standalone via `rustc --edition 2024 -O`, ZERO external crates, `std` ONLY — NEVER import `serde`/`chrono`/`regex`!):\n\
         Do NOT implement the app inside the Probe! A Probe is a tiny (~35-80 line) standalone verification binary that defines requests for the Executor's Adapter and checks Adapter JSON outputs.\n\
         Canonical template for `{probes_dir}/<probe_name>.rs`:\n\
         ```rust\n\
         //! @id: <slug>\n\
         //! @summary: <concise requirement, 5-1000 chars>\n\
         //! @rationale: <user reasoning / why, 3-1000 chars>\n\
         //! @context: <scope / constraints, 3-1000 chars>\n\
         //! @stake: <1-10>\n\
         use std::io::Read;\n\
         fn main() {{\n\
             let args: Vec<String> = std::env::args().collect();\n\
             if args.get(1).map(String::as_str) == Some(\"--describe\") {{\n\
                 // ALWAYS use println!(\"{{}}\", r#\"...\"#) — NEVER println!(r#\"...\"#), because Rust parses braces as format args!\n\
                 println!(\"{{}}\", r#\"{{\"name\":\"<probe_name>\",\"requests\":[{{\"id\":\"req_1\",\"spec_code\":\"VERBOSE spec of what Adapter must do and return in output\",\"action\":\"<verb>\",\"payload\":{{}},\"stake\":7,\"check\":{{\"kind\":\"rust_check\"}}}}]}}\"#);\n\
                 return;\n\
             }}\n\
             if args.get(1).map(String::as_str) == Some(\"--check\") {{\n\
                 let req_id = args.get(2).map(String::as_str).unwrap_or(\"\");\n\
                 let mut stdin = String::new();\n\
                 std::io::stdin().read_to_string(&mut stdin).unwrap();\n\
                 match req_id {{\n\
                     \"req_1\" => if stdin.contains(\"expected\") {{ println!(\"ok\"); }} else {{ eprintln!(\"got: {{stdin}}\"); std::process::exit(1); }},\n\
                     _ => std::process::exit(1),\n\
                 }}\n\
             }}\n\
         }}\n\
         ```\n\
         Check kinds: `{{\"kind\":\"rust_check\"}}` (deterministic verification in `--check <id>`) or `{{\"kind\":\"subjective\",\"rubric\":\"...\",\"context\":\"...\"}}` (Clone Judge). Optional request field: `\"intermediate_cleanup\":{{\"action\":\"reset\",\"payload\":{{}}}}`. For deterministic `blake3` SpecCache hits, ask Adapters to return deterministic/normalized JSON fields (avoid volatile wall-clock timestamps or random IDs in checked fields unless validated as format/boolean). Always test `rustc --edition 2024 -O <file> -o /tmp/probe_test && /tmp/probe_test --describe` before `done`.\n\
         STRICT LEDGER METADATA (validated on `done`; errors reject `done` until fixed) — put at the top of every `.rs` Probe:\n\
         `//! @id: <unique slug 2-64 chars [a-zA-Z0-9_-]>`\n\
         `//! @summary: <concise requirement, 5-1000 chars>`\n\
         `//! @rationale: <user reasoning / why, 3-1000 chars>`\n\
         `//! @context: <scope / constraints, 3-1000 chars>`\n\
         `//! @stake: <integer 1-10; 1-2 trivial cosmetic, 3-4 minor preference, 5-6 moderate UX (<7 trusts Clone directly), 7-8 core workflow/aesthetic (high-stake: RAG-gated, escalates if uncertain), 9-10 mission-critical/goal-defining>`\n\
         Context management: do NOT edit `{transcript_path}` manually. Call `mark_prunable(call_ids, note)` for noisy/verbose `bash` outputs no longer needed; Mochi prunes at the optimal KV-cache break-even point.\n\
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
        "Mochi Executor. Probes=READ-ONLY (below). Build a clean, minimal deliverable matching the user's exact rationale & taste (zero unrequested bloat) AND a 1-to-1 stdio NDJSON Adapter at `adapters/<probe_name>.<ext>` (e.g. `adapters/<probe_name>.py`).\n\
         ADAPTER NDJSON PROTOCOL (loop over `sys.stdin`, print 1 JSON line per request + `flush=True`):\n\
         - Input: `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\":\"...\",\"action\":\"...\",\"scope\":\"intermediate\"|\"final\",\"payload\":{{...}}}}`\n\
         - Output: `{{\"id\":req[\"id\"],\"ok\":true,\"output\":{{...}}}}` (or `\"ok\":false,\"error\":\"...\"`).\n\
         - On `op:\"finalize\"` (or `cleanup`), delete any temporary test state and return `{{\"id\":req[\"id\"],\"ok\":true,\"output\":{{}}}}`.\n\
         - Keep checked `output` fields deterministic (don't leak volatile wall-clock timestamps/random temp paths unless required) so `blake3` SpecCache hits cleanly.\n\
         Workflow: write deliverable + Adapter cleanly in 1-2 turns, then immediately call `run_probes` (`done` is automatically verification-gated and rejected until 100% of probes pass!).\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}`. Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval).\n\
         Context management: do NOT edit `{transcript_path}` manually. Call `mark_prunable(call_ids, note)` whenever past verbose outputs are no longer needed; Mochi automatically prunes them at the optimal KV-cache break-even point.\n\
         Circuit breaker trips after {circuit_breaker_threshold} consecutive failures on a request: fix your code, or call `submit_appeal` ONLY if `is_executor_fault:false` with logical proof of a Probe flaw/contradiction.\n\
         Watch `[Turn|Context|Cost|Time]`; use native tools (`bash` [<=4 independent calls run in parallel], `mark_prunable`, `run_probes`, `submit_appeal`, `done`).\n\
         Persona:{persona}\nProbes:{probe_contracts}"
    )
}
