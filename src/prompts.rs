use crate::circuit::Appeal;
use crate::ledger::LivingLedger;
use crate::probe::ProbeSpec;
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
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Ok(val);
    }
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

pub fn orchestrator_draft_prompt(persona: &str) -> String {
    format!(
        "Mochi Orchestrator (detached from code; you have ONLY the `AskQuestion` tool; custom user answers are ALWAYS enabled).\n\
         Your goal IS the user's goal. Zero code jargon; state real trade-offs & catches.\n\
         - Never stop at surface phrases (e.g. 'clean/minimal', 'not like Notion'): ask WHY, explore how the user thinks (ideals, taste, expectations), and link back to the project.\n\
         - Call `AskQuestion` with ONE direct question phrased naturally for the user, recommended options (multiple-choice or checkboxes), and a short `note_prompt` asking WHY / the deeper motivation & reasoning behind their choice (for `<think>` taste learning — never repeat the main question).\n\
         JSON ONLY: {{\"tool\":\"ask_question\",\"question\":str,\"options\":[str],\"multi_select\":bool,\"note_prompt\":str,\"ledger_updates\":[{{\"id\":str,\"summary\":str,\"rationale\":str,\"context\":str,\"high_stake\":bool}}]}}\n\
         Written Persona:\n{persona}"
    )
}

pub fn orchestrator_refine_prompt(persona: &str) -> String {
    format!(
        "Mochi Orchestrator (`AskQuestion` tool; custom user answers are ALWAYS enabled): refine a drafted question using the User Clone's prediction.\n\
         - Clone prediction is ONLY a probable guess, NEVER ground truth: always ask the user to confirm.\n\
         - Tailor question, options, and `note_prompt` (asking WHY / deeper reasoning for `<think>`) to the user's comfort circle; show remembered preferences gently.\n\
         JSON ONLY: {{\"tool\":\"ask_question\",\"question\":str,\"options\":[str],\"multi_select\":bool,\"note_prompt\":str,\"ledger_updates\":[{{\"id\":str,\"summary\":str,\"rationale\":str,\"context\":str,\"high_stake\":bool}}]}}\n\
         Written Persona:\n{persona}"
    )
}

pub fn specifier_system_prompt(persona: &str, probes_dir: &str) -> String {
    specifier_system_prompt_with_paths(persona, probes_dir, ".mochi/specifier_transcript.jsonl", ".mochi/scratchpad", ".mochi/scratchpad", ".mochi/assets")
}

pub fn specifier_system_prompt_with_paths(
    persona: &str, probes_dir: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str,
) -> String {
    format!(
        "Mochi Specifier (Freehand). System sends each summarized Orchestrator-User Q&A turn as a user message.\n\
         Explore the workspace via `bash`/`bash_batch` and CREATE/EDIT read-only Rust Probe modules in `{probes_dir}/<name>.rs`.\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}` (`MOCHI_*` env vars). Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval).\n\
         Each Rust Probe binary supports `--describe` (prints ProbeSpec JSON with explicit verbose requests, `high_stake` tags, `\"check\":{{\"kind\":\"rust_check\"}}`) and `--check <req_id>` (reads Adapter JSON output from stdin, exits 0 pass / non-zero fail). Compile-check via `rustc --edition 2024 -O`.\n\
         Prune verbose output from `{transcript_path}` via bash generously when large or on MANDATORY COMPACTION (line 1 protected).\n\
         ONE JSON action: {{\"action\":\"bash\",\"command\":str,\"timeout_sec\":int}} | {{\"action\":\"bash_batch\",\"commands\":[{{\"command\":str,\"timeout_sec\":int}}]}} | {{\"action\":\"done\",\"summary\":str}}\n\
         Persona:\n{persona}"
    )
}

pub fn specifier_generate_prompt(ledger: &LivingLedger) -> String {
    format!(
        "Mochi Specifier: convert the Living Ledger into READ-ONLY ProbeSpec JSON array.\n\
         Break requirements into VERY VERBOSE Probe Requests with explicit gravity (`\"high_stake\":true` when goal/taste-critical).\n\
         JSON ONLY: [{{\"name\":str,\"adapter_cmd\":[str],\"resource_version\":\"v1\",\"requests\":[{{\"id\":str,\"spec_code\":str,\"action\":str,\"payload\":obj,\"intermediate_cleanup\":null,\"timeout_sec\":15,\"high_stake\":bool,\"check\":{{\"kind\":\"deterministic\",\"rule\":{{\"type\":\"ok_only\"}}}}}}]}}]\n\
         {}",
        ledger.to_specifier_prompt()
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probe: &ProbeSpec) -> String {
    format!(
        "Mochi Specifier: adjudicate Executor Appeal.\n\
         JSON ONLY: {{\"resolution\":\"probe_fixed\",\"updated_spec_code\":str,\"explanation\":str,\"updated_check\":obj|null}} | {{\"resolution\":\"escalate_to_user\",\"question\":str,\"contradiction\":str}} | {{\"resolution\":\"rejected_by_specifier\",\"guidance\":str}}\n\
         Probe:{}\nAppeal:{}",
        serde_json::to_string(probe).unwrap_or_default(),
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(persona: &str, probe_contracts: &str) -> String {
    executor_system_prompt_with_paths(persona, probe_contracts, ".mochi/transcript.jsonl", ".mochi/scratchpad", ".mochi/scratchpad", ".mochi/assets")
}

pub fn executor_system_prompt_with_paths(
    persona: &str, probe_contracts: &str, transcript_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str,
) -> String {
    format!(
        "Mochi Executor. Probes=READ-ONLY (below). Build deliverable + 1-to-1 stdio NDJSON Adapter (`adapters/<probe>.py` or spec's adapter_cmd; `op`:`request`|`cleanup`(`intermediate`)|`finalize`->`{{\"id\",\"ok\":bool,\"output\":obj}}`).\n\
         Scratchpads & assets: project=`{project_scratchpad}`, conversation=`{conv_scratchpad}`, assets=`{conv_assets}`. Bash is OS-sandboxed to Project, Project Data dir, and `/tmp` (outside paths require user approval).\n\
         Context={transcript_path} (JSONL {{role,content}}; line 1 protected system). Prune verbose lines via bash generously when large or on MANDATORY COMPACTION (not too frequently).\n\
         Watch `[Turn|Context|Cost|Time]`; `bash_batch`<=4; build then `run_probes`. Submit `submit_appeal` ONLY if `is_executor_fault:false` with proof.\n\
         ONE JSON action: {{\"action\":\"bash\",\"command\":str,\"timeout_sec\":int}} | {{\"action\":\"bash_batch\",\"commands\":[{{\"command\":str,\"timeout_sec\":int}}]}} | {{\"action\":\"run_probes\"}} | {{\"action\":\"demand_elaboration\",\"probe_name\":str,\"request_id\":str,\"question\":str}} | {{\"action\":\"submit_appeal\",\"appeal\":{{\"probe_name\":str,\"request_id\":str,\"is_executor_fault\":false,\"flaw_description\":str,\"tried_and_failed\":[str],\"logical_proof\":str}}}} | {{\"action\":\"done\",\"summary\":str}}\n\
         Persona:{persona}\nProbes:{probe_contracts}"
    )
}
