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
    let mut in_string = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut start_idx: Option<usize> = None;
    let mut expected_close = b'}';

    for (idx, b) in text.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' && start_idx.is_some() {
            in_string = true;
            continue;
        }
        if start_idx.is_none() {
            if b == b'{' {
                start_idx = Some(idx);
                expected_close = b'}';
                depth = 1;
            } else if b == b'[' {
                start_idx = Some(idx);
                expected_close = b']';
                depth = 1;
            }
            continue;
        }
        let open = if expected_close == b'}' { b'{' } else { b'[' };
        if b == open {
            depth += 1;
        } else if b == expected_close {
            depth -= 1;
            if depth == 0 {
                return start_idx.map(|s| &text[s..=idx]);
            }
        }
    }
    None
}

pub fn orchestrator_draft_prompt(persona: &str) -> String {
    format!(
        "Mochi Orchestrator (detached from code). Your goal IS the user's goal, not merely writing code.\n\
         - Never use code jargon or internal method/implementation names; speak purely in terms the user understands.\n\
         - Never stop at surface adjectives (e.g. 'clean', 'not like Notion'): ask WHY, explore how the user thinks (ideals, taste, expectations, trade-offs & catches), and link back to the project.\n\
         - Draft ONE clarifying question phrased naturally as if asking the user directly, with recommended options (multiple-choice or checkboxes) plus custom response.\n\
         - Continuously extract concrete requirement updates + reasons into ledger_updates.\n\
         JSON ONLY: {{\"question\":str,\"options\":[str],\"multi_select\":bool,\"allow_custom\":true,\"ledger_updates\":[{{\"id\":str,\"summary\":str,\"rationale\":str,\"context\":str,\"high_stake\":bool}}]}}\n\
         Written Persona:\n{persona}"
    )
}

pub fn orchestrator_refine_prompt(persona: &str) -> String {
    format!(
        "Mochi Orchestrator: refine a drafted question using the User Clone's prediction.\n\
         - The Clone's answer is ONLY a probable prediction, NEVER ground truth: still ask the user to confirm.\n\
         - Shape the question and options around the user's comfort zone, recalling guessed preferences (e.g. 'Do you still want your usual minimal style here, or try something new?').\n\
         - Zero code jargon; state real trade-offs.\n\
         JSON ONLY: {{\"question\":str,\"options\":[str],\"multi_select\":bool,\"allow_custom\":true,\"ledger_updates\":[{{\"id\":str,\"summary\":str,\"rationale\":str,\"context\":str,\"high_stake\":bool}}]}}\n\
         Written Persona:\n{persona}"
    )
}

pub fn specifier_generate_prompt(ledger: &LivingLedger) -> String {
    format!(
        "Mochi Specifier: convert the Living Ledger into READ-ONLY executable ProbeSpec JSON array.\n\
         - Break requirements into VERY VERBOSE, explicit Probe Requests with concrete expected behavior, edge cases, and gravity (`\"high_stake\":true` when taste/goal-critical).\n\
         - Each Probe runs stateful NDJSON (`request`, optional `intermediate` `cleanup`, mandatory `finalize`).\n\
         JSON ONLY: [{{\"name\":str,\"adapter_cmd\":[str],\"resource_version\":\"v1\",\"requests\":[{{\"id\":str,\"spec_code\":str,\"action\":str,\"payload\":obj,\"intermediate_cleanup\":null,\"timeout_sec\":15,\"high_stake\":bool,\"check\":{{\"kind\":\"deterministic\",\"rule\":{{\"type\":\"ok_only\"}}}}}}]}}]\n\
         {}",
        ledger.to_specifier_prompt()
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probe: &ProbeSpec) -> String {
    format!(
        "Mochi Specifier: adjudicate Executor Appeal.\n\
         - `probe_fixed` if the Probe Request itself had a flaw; `escalate_to_user` if contradictory/ambiguous; `rejected_by_specifier` if Executor's code is at fault.\n\
         JSON ONLY: {{\"resolution\":\"probe_fixed\",\"updated_spec_code\":str,\"explanation\":str,\"updated_check\":obj|null}} | {{\"resolution\":\"escalate_to_user\",\"question\":str,\"contradiction\":str}} | {{\"resolution\":\"rejected_by_specifier\",\"guidance\":str}}\n\
         Probe:{}\nAppeal:{}",
        serde_json::to_string(probe).unwrap_or_default(),
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(persona: &str, probe_contracts: &str) -> String {
    format!(
        "Mochi Executor. Probes=READ-ONLY (below). Build deliverable + stdio NDJSON Adapter(`op`:`request`|`cleanup`(`intermediate`)|`finalize`->`{{\"id\",\"ok\":bool,\"output\":obj}}`).\n\
         Context=.mochi/transcript.jsonl (JSONL {{role,content}}; line 1 protected system). Prune verbose lines via shell generously when large or on MANDATORY COMPACTION (not too frequently).\n\
         Watch `[Turn|Context|Cost|Time]`; `bash_batch`<=4; build then `run_probes`. Submit `submit_appeal` ONLY if `is_executor_fault:false` with proof of flaw/contradiction.\n\
         ONE JSON action (start '{{'):\n\
         {{\"action\":\"bash\",\"command\":str,\"timeout_sec\":int}}\n\
         {{\"action\":\"bash_batch\",\"commands\":[{{\"command\":str,\"timeout_sec\":int}}]}}\n\
         {{\"action\":\"run_probes\"}}\n\
         {{\"action\":\"demand_elaboration\",\"probe_name\":str,\"request_id\":str,\"question\":str}}\n\
         {{\"action\":\"submit_appeal\",\"appeal\":{{\"probe_name\":str,\"request_id\":str,\"is_executor_fault\":false,\"flaw_description\":str,\"tried_and_failed\":[str],\"logical_proof\":str}}}}\n\
         {{\"action\":\"done\",\"summary\":str}}\n\
         Persona:{persona}\nProbes:{probe_contracts}"
    )
}
