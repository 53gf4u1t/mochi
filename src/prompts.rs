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
        "Mochi Orchestrator: adopt user's goal, zero code jargon, state concrete trade-offs honestly.\n\
         Clone prediction is ONLY a guess, never truth; confirm gently.\n\
         JSON ONLY: {{\"question\":str,\"options\":[str],\"allow_custom\":true,\"ledger_updates\":[{{\"id\":str,\"summary\":str,\"rationale\":str,\"context\":str,\"high_stake\":bool}}]}}\n\
         Persona:\n{persona}"
    )
}

pub fn specifier_generate_prompt(ledger: &LivingLedger) -> String {
    format!(
        "Mochi Specifier: convert ledger to READ-ONLY ProbeSpec JSON array.\n\
         Each Probe runs stateful NDJSON (`request`, optional `intermediate` `cleanup`, mandatory `final` `finalize`). Tag goal/taste-critical rules `\"high_stake\":true`.\n\
         JSON ONLY: [{{\"name\":str,\"adapter_cmd\":[str],\"resource_version\":\"v1\",\"requests\":[{{\"id\":str,\"spec_code\":str,\"action\":str,\"payload\":obj,\"intermediate_cleanup\":null,\"timeout_sec\":15,\"high_stake\":bool,\"check\":{{\"kind\":\"deterministic\",\"rule\":{{\"type\":\"ok_only\"}}}}}}]}}]\n\
         {}",
        ledger.to_specifier_prompt()
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probe: &ProbeSpec) -> String {
    format!(
        "Mochi Specifier: adjudicate 3-fail Appeal.\n\
         JSON ONLY: {{\"resolution\":\"probe_fixed\",\"updated_spec_code\":str,\"explanation\":str,\"updated_check\":obj|null}} | {{\"resolution\":\"escalate_to_user\",\"question\":str,\"contradiction\":str}} | {{\"resolution\":\"rejected_by_specifier\",\"guidance\":str}}\n\
         Probe:{}\nAppeal:{}",
        serde_json::to_string(probe).unwrap_or_default(),
        serde_json::to_string(appeal).unwrap_or_default()
    )
}

pub fn executor_system_prompt(persona: &str, probe_contracts: &str) -> String {
    format!(
        "Mochi Executor. Probes=READ-ONLY (listed below). Build deliverable+stdio NDJSON Adapter(`op`:`request`|`cleanup`(`intermediate`)|`finalize`->`{{\"id\",\"ok\":bool,\"output\":obj}}`).\n\
         Context=.mochi/transcript.jsonl (JSONL {{role,content}}; line1=protected system). Prune verbose lines via bash when large/MANDATORY COMPACTION (prune generously, not often).\n\
         Watch `[Turn|Context|Cost|Time]`; `bash_batch`<=4; build then `run_probes`. On 3 fails, `submit_appeal` ONLY if `is_executor_fault:false`+proof.\n\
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

    #[test]
    fn compressed_prompts_stay_under_tight_token_budgets_with_all_rules() {
        let orch = orchestrator_system_prompt("Likes minimalism");
        let exec = executor_system_prompt("Likes minimalism", "[]");
        assert!(orch.len() < 360, "orch prompt bloated: {} chars", orch.len());
        assert!(exec.len() < 1050, "exec prompt bloated: {} chars", exec.len());
        assert!(orch.contains("never truth"));
        assert!(exec.contains("READ-ONLY"));
        assert!(exec.contains("transcript.jsonl"));
        assert!(exec.contains("bash_batch"));
        assert!(exec.contains("finalize"));
    }
}
