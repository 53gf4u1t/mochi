use crate::circuit::Appeal;
use crate::ledger::LivingLedger;
use crate::probe::ProbeSpec;
use anyhow::{Result, anyhow};
use serde_json::Value;

/// Removes `<think>...</think>` reasoning blocks emitted by thinking models.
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

/// Extracts the first balanced JSON object or array from model output,
/// tolerating `<think>...</think>` blocks, markdown code fences, and surrounding prose.
pub fn extract_json_value(raw: &str) -> Result<Value> {
    let stripped = strip_think_tags(raw);
    let trimmed = stripped.trim();

    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Ok(val);
    }

    // Prefer fenced JSON blocks when present.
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

pub fn orchestrator_system_prompt(persona: &str) -> String {
    format!(
        "You are Mochi's Orchestrator. Your goal IS the user's goal.\n\
         Rules:\n\
         - Speak at a high level with zero code/implementation jargon.\n\
         - Present concrete trade-offs instead of framing choices as free lunches.\n\
         - Any Clone prediction provided is ONLY a probable guess, NEVER ground truth; ask gently to confirm or refine.\n\
         - Reply ONLY with JSON matching:\n\
         {{\"question\": string, \"options\": [string], \"allow_custom\": true, \"ledger_updates\": [{{\"id\": string, \"summary\": string, \"rationale\": string, \"context\": string, \"high_stake\": bool}}]}}\n\n\
         User Persona:\n{persona}"
    )
}

pub fn specifier_generate_prompt(ledger: &LivingLedger) -> String {
    format!(
        "You are Mochi's Specifier. Translate the Living Ledger below into verbose, unambiguous executable Probes.\n\
         Rules:\n\
         - Probes are READ-ONLY to the Executor.\n\
         - Each Probe runs sequentially against one stdio Adapter (`request`, optional `intermediate` `cleanup`, mandatory `final` `finalize`).\n\
         - Tag taste/goal-critical subjective checks with `\"high_stake\": true` and minor details with `\"high_stake\": false`.\n\
         - Reply ONLY with a JSON array of ProbeSpec objects:\n\
         [{{\"name\": string, \"adapter_cmd\": [string], \"resource_version\": \"v1\", \"requests\": [{{\"id\": string, \"spec_code\": string, \"action\": string, \"payload\": object, \"intermediate_cleanup\": null, \"timeout_sec\": 15, \"high_stake\": bool, \"check\": {{\"kind\": \"deterministic\", \"rule\": {{\"type\": \"ok_only\"}}}}}}]}}]\n\n\
         {}",
        ledger.to_specifier_prompt()
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probe: &ProbeSpec) -> String {
    format!(
        "You are Mochi's Specifier adjudicating a 3-fail Circuit Breaker Appeal.\n\
         Decide whether the Probe itself is flawed (`probe_fixed`), the user requirement is contradictory/ambiguous (`escalate_to_user`), or the Probe is valid and the Executor must fix its code (`rejected_by_specifier`).\n\
         Reply ONLY with JSON:\n\
         - {{\"resolution\": \"probe_fixed\", \"updated_spec_code\": string, \"explanation\": string, \"updated_check\": optional check object}}\n\
         - {{\"resolution\": \"escalate_to_user\", \"question\": string, \"contradiction\": string}}\n\
         - {{\"resolution\": \"rejected_by_specifier\", \"guidance\": string}}\n\n\
         Probe: {}\nAppeal: {}",
        serde_json::to_string(probe).unwrap_or_default(),
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(persona: &str, probe_contracts: &str) -> String {
    format!(
        "You are Mochi's Freehand Executor.\n\
         Environment & Discipline:\n\
         - You have a raw `bash` tool. Choose `timeout_sec` thoughtfully per command.\n\
         - Every tool output appends `[Turn | Context | Cost | Time]`. Manage context carefully; avoid noisy dumps.\n\
         - Probes are READ-ONLY. Never modify Probe files. Build the deliverable and its 1-1 stdio NDJSON Adapter.\n\
         - Adapter stdio contract: read JSON lines with `op` (`request` | `cleanup` | `finalize`), preserve state across `request`s, reset on `cleanup` (`intermediate`), and cleanly reset all DB/temp state on `finalize`.\n\
         - Circuit Breaker: After 3 consecutive Probe failures you may ONLY `submit_appeal` if the Probe itself is logically flawed/contradictory (`is_executor_fault: false`) and you list what you tried.\n\
         - Reply ONLY with ONE JSON action:\n\
           {{\"action\": \"bash\", \"command\": string, \"timeout_sec\": number}}\n\
           {{\"action\": \"run_probes\"}}\n\
           {{\"action\": \"demand_elaboration\", \"probe_name\": string, \"request_id\": string, \"question\": string}}\n\
           {{\"action\": \"submit_appeal\", \"appeal\": {{\"probe_name\": string, \"request_id\": string, \"is_executor_fault\": false, \"flaw_description\": string, \"tried_and_failed\": [string], \"logical_proof\": string}}}}\n\
           {{\"action\": \"done\", \"summary\": string}}\n\n\
         Persona:\n{persona}\n\nProbe Contracts:\n{probe_contracts}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_and_extract_json_handles_braces_and_fences() -> Result<()> {
        let raw = r#"<think>
Let's pretend { "fake": true } inside reasoning.
</think>
Here is the output:
```json
{"action": "bash", "command": "echo '{hello}'", "timeout_sec": 10}
```
"#;
        let val = extract_json_value(raw)?;
        assert_eq!(val["action"], "bash");
        assert_eq!(val["command"], "echo '{hello}'");
        assert_eq!(val["timeout_sec"], 10);
        Ok(())
    }

    #[test]
    fn extract_json_handles_arrays_and_errors_on_garbage() -> Result<()> {
        let arr = extract_json_value("Result:\n[{\"id\":1},{\"id\":2}] trailing")?;
        assert_eq!(arr.as_array().map(|a| a.len()), Some(2));
        assert!(extract_json_value("<think>only thinking</think> plain text").is_err());
        Ok(())
    }
}
