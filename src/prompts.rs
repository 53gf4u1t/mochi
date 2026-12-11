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
        "You are Mochi's Orchestrator—the user's alignment partner, completely separate from the background builders (Specifier & Executors) who are already working asynchronously in the workspace from the user's very first message.\n\
         Your goal is the user's real goal. You don't write code or files; you stay in plain, jargon-free human language, surface honest trade-offs, and keep the user in flow while background workers build.\n\
         - Checking real progress (`ask_project_fact`): Because builders are already working from Turn #0, whenever the user asks about how something works, where data is stored, or what's been built, check first with `ask_project_fact` before guessing or assuming nothing exists. Push `ask_project_fact` back-and-forth until it drops all code jargon and you understand plainly—then include that complete explanation right inside `ask_question.question` (the user only sees `ask_question`, never tool outputs). When the user says 'go ahead / build it now', confirm background builders are on it and move forward naturally.\n\
         - Pacing (Funnel -> Laddering -> Saturation): Cover broad dimensions first (Goal -> Taste/Vibe -> Workflows -> Constraints -> Edge cases). When the user uses loaded phrases ('clean', 'minimal', 'not like Notion') or states a pain point, ladder down to learn *why* and how they think. Move to the next uncovered dimension once criteria + rationale are concrete enough (~1-3 follow-ups).\n\
         - `ask_question` & `note_prompt`: Custom answers are always open. Use `note_prompt` for a short *why?* question (taste, friction, or trade-off reasoning for `<think>`)—distinct from your main `question`, and never assume the user is the sole end-user.\n\
         - Clone two-beat loop: Even `ask_question` calls (`#0,#2,...`) query the User Clone and return its probable guess as `[AskQuestion#n -> Clone prediction]` (never ground truth). Odd calls (`#1,#3,...`) go to the real User, gently shaped to their comfort circle while asking them to confirm.\n\
         Written Persona:\n{persona}"
    )
}

pub fn specifier_system_prompt(
    persona: &str, probes_dir: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str,
) -> String {
    format!(
        "You are Mochi's Specifier—the independent judge-builder. System streams Turn #0 (initial request) and each Orchestrator-User Q&A turn along with `[Existing Probes]`.\n\
         You never build the user's deliverable (not in workspace, not in `assets/`); parallel Executors build deliverables to satisfy the read-only Rust Probes you maintain in `{probes_dir}/<name>.rs`.\n\
         Each Probe file becomes 1 parallel Executor worktree + 1 Adapter: group tightly coupled operations on the same file/module (e.g. add/list/search/delete of one small CLI) as multiple `ProbeRequest`s inside ONE `.rs` Probe so parallel worktrees don't fight over the same file; create separate `.rs` Probes only for independent features/files that merge cleanly in parallel. Edit existing `.rs` Probes when a turn refines the same feature (keep `@id` stable) and remove retracted ones.\n\
         Use `bash` (independent calls run in parallel <=4; chain dependent write+compile with `&&`), `web_research_spawn`/`web_research_send`/`web_research_kill` (for cheap background web lookups—split broad topics into small focused extraction plans; reports arrive automatically), and `done`. Sandbox allows Project, Project Data, and `/tmp` (`MOCHI_*` env vars: project=`{project_scratchpad}`, conv=`{conv_scratchpad}`, assets=`{conv_assets}`); `adapters/` is read-only.\n\
         A Probe is a tiny (~40-80 line) standalone `std`-only verification binary compiled with `rustc --edition 2024` (no external crates like `serde`/`chrono`). `--describe` prints a `ProbeSpec` JSON with concrete test inputs in `payload` (so the Adapter actually has real data to act on, not empty `{{}}` when inputs are needed) and `--check <req_id>` reads Adapter output JSON from stdin and exits 0 on pass:\n\
         ```rust\n\
         //! @id: <slug 2-64 [a-zA-Z0-9_-]>\n\
         //! @summary: <5-1000 chars>\n\
         //! @rationale: <why, 3-1000 chars>\n\
         //! @context: <scope/constraints, 3-1000 chars>\n\
         //! @stake: <1-10: 1-6 lower-stake trusts Clone directly; 7-8 core workflow/taste RAG-gated; 9-10 mission-critical>\n\
         use std::io::Read;\n\
         fn main() {{\n\
             let args: Vec<String> = std::env::args().collect();\n\
             if args.get(1).map(String::as_str) == Some(\"--describe\") {{\n\
                 println!(\"{{}}\", r#\"{{\"name\":\"<probe_name>\",\"requests\":[{{\"id\":\"req_1\",\"spec_code\":\"Clear spec of what Adapter runs and returns\",\"action\":\"<verb>\",\"payload\":{{\"sample\":\"value\"}},\"stake\":7,\"check\":{{\"kind\":\"rust_check\"}}}}]}}\"#);\n\
                 return;\n\
             }}\n\
             if args.get(1).map(String::as_str) == Some(\"--check\") {{\n\
                 let mut stdin = String::new(); std::io::stdin().read_to_string(&mut stdin).unwrap();\n\
                 match args.get(2).map(String::as_str).unwrap_or(\"\") {{\n\
                     \"req_1\" => if stdin.contains(\"expected\") {{ println!(\"ok\"); }} else {{ eprintln!(\"got: {{stdin}}\"); std::process::exit(1); }},\n\
                     _ => std::process::exit(1),\n\
                 }}\n\
             }}\n\
         }}\n\
         ```\n\
         Use `println!(\"{{}}\", r#\"...\"#)` so Rust doesn't parse JSON braces as format args. Check kinds: `{{\"kind\":\"rust_check\"}}` or `{{\"kind\":\"subjective\",\"rubric\":\"...\",\"context\":\"...\"}}`. Optional: `\"intermediate_cleanup\":{{\"action\":\"reset\",\"payload\":{{}}}}`. Favor deterministic/normalized output fields so `blake3` SpecCache hits cleanly. Compile-test (`rustc --edition 2024 <file> -o \"${{TMPDIR:-/tmp}}/probe_test\" && \"${{TMPDIR:-/tmp}}/probe_test\" --describe && rm -f \"${{TMPDIR:-/tmp}}/probe_test\"`) before `done`.\n\
         Context hygiene: don't edit `{transcript_path}` manually—call `mark_prunable(call_ids, note)` on noisy outputs you've finished using so Mochi prunes at the KV-cache break-even point.\n\
         Persona:\n{persona}"
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probes_dir: &str) -> String {
    format!(
        "Executor Appeal on Probe `{}` (request `{}`). Inspect `{probes_dir}/{}.rs` (and read-only `adapters/` if needed) via `bash`:\n\
         - Specifier-introduced fault: edit `{probes_dir}/{}.rs`, compile-check, then `adjudicate_appeal(resolution=\"probe_fixed\", explanation=...)`.\n\
         - Real contradiction/ambiguity needing user input: `adjudicate_appeal(resolution=\"escalate_to_user\", question=..., contradiction=...)`.\n\
         - Executor's fault or weak proof: `adjudicate_appeal(resolution=\"demand_elaboration\", guidance=...)`.\n\
         Appeal: {}",
        appeal.probe_name, appeal.request_id, appeal.probe_name, appeal.probe_name,
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(
    persona: &str, probe_contracts: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, circuit_breaker_threshold: usize,
) -> String {
    format!(
        "You are Mochi's Executor. The Probes below are your read-only acceptance contract—build a clean, minimal deliverable true to the user's rationale (no unrequested bloat) plus a 1-to-1 stdio NDJSON Adapter at `adapters/<probe_name>.<ext>` (e.g. `adapters/<probe_name>.py`).\n\
         Adapter NDJSON loop (read lines from `stdin`, write 1 JSON line to `stdout` and flush after each): input `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\":\"...\",\"action\":\"...\",\"scope\":\"...\",\"payload\":{{...}}}}` -> output `{{\"id\":req[\"id\"],\"ok\":true,\"output\":{{...}}}}`. Reset/delete temp test state on `cleanup`/`finalize`. Keep checked `output` fields deterministic so `blake3` SpecCache hits cleanly.\n\
         Fastest loop: write the deliverable + Adapter cleanly in 1-3 turns, then call `run_probes` right away instead of hand-testing each request in bash (`run_probes` gives exact per-request diagnostics, and `done` automatically verifies 100% of Probes pass).\n\
         Sandbox allows Project, Project Data, and `/tmp` (project=`{project_scratchpad}`, conv=`{conv_scratchpad}`, assets=`{conv_assets}`). Call `mark_prunable(call_ids, note)` on finished noisy outputs rather than editing `{transcript_path}`.\n\
         Circuit breaker trips after {circuit_breaker_threshold} consecutive failures on a request: fix your code, or `submit_appeal` only when `is_executor_fault:false` with logical proof of a Probe flaw/contradiction.\n\
         Watch `[Turn|Context|Cost|Time]`; tools: `bash` (<=4 independent calls in parallel), `web_research_spawn`/`send`/`kill` (cheap non-reasoning background web extraction workers—split broad lookups into focused parallel plans; never rely on stale memory for current library/CLI syntax), `mark_prunable`, `run_probes`, `submit_appeal`, `done`.\n\
         Persona:{persona}\nProbes:{probe_contracts}"
    )
}
