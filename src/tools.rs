use crate::openai_types::ToolDefinition;
use crate::web_research::parent_web_research_tools;
use serde_json::json;
use std::sync::OnceLock;

pub fn companion_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        ToolDefinition::function(
            "ask_question",
            "Ask ONE clarifying question with recommended options and a reasoning note_prompt. Even calls query the User Clone; odd calls go to the real User.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "One clear, jargon-free question phrased naturally for the user." },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "Recommended options (custom user answer is always enabled)." },
                    "multi_select": { "type": "boolean", "description": "True for checkboxes, false for single-choice." },
                    "note_prompt": { "type": "string", "description": "Short prompt asking WHY / the taste, trade-off reasoning, or design judgment behind their choice for <think> (never assume the user is the sole end-user)." }
                },
                "required": ["question", "options", "multi_select", "note_prompt"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "ask_project_fact",
            "Ask Mochi's persistent, strictly read-only ProjectFactAgent a factual question about workspace files, spreadsheets, documents, data, probes, progress, or live web info. Call again to ask follow-up clarifications until all internal jargon is removed.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "Factual question or jargon-simplification follow-up for the persistent ProjectFactAgent." }
                },
                "required": ["question"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "forward_to_specifier",
            "Forward a concrete deliverable requirement, task request, fix, revision, or steering instruction from the user to Mochi's background Specifier & Executor builders. Do NOT call this for casual greetings, simple chat, or purely factual questions.",
            json!({
                "type": "object",
                "properties": {
                    "requirement": { "type": "string", "description": "Clear, complete summary of the user's requirement, addition, or steering change for Specifier." }
                },
                "required": ["requirement"],
                "additionalProperties": false
            }),
        ),
    ]).clone()
}

pub(crate) fn bash_tool() -> ToolDefinition {
    ToolDefinition::function(
        "bash",
        "Execute a sandboxed bash command inside the workspace with a self-chosen timeout in seconds. You may invoke multiple `bash` calls in one turn to run independent commands in parallel (up to 4 concurrent).",
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to run." },
                "timeout_sec": { "type": "integer", "minimum": 1, "description": "Timeout in seconds." }
            },
            "required": ["command", "timeout_sec"],
            "additionalProperties": false
        }),
    )
}

fn done_tool(description: &str) -> ToolDefinition {
    ToolDefinition::function(
        "done",
        description,
        json!({
            "type": "object",
            "properties": {
                "summary": { "type": "string", "description": "Concise summary of completed work." }
            },
            "required": ["summary"],
            "additionalProperties": false
        }),
    )
}

pub(crate) fn mark_prunable_tool() -> ToolDefinition {
    ToolDefinition::function(
        "mark_prunable",
        "Mark past tool call_ids whose verbose outputs are no longer needed so Mochi automatically prunes them at the optimal KV-cache break-even point. May be called alongside `bash`.",
        json!({
            "type": "object",
            "properties": {
                "call_ids": { "type": "array", "items": { "type": "string" }, "description": "Past call_id strings whose outputs can be pruned." },
                "note": { "type": ["string", "null"], "description": "Optional brief takeaway to preserve when those outputs are pruned." }
            },
            "required": ["call_ids", "note"],
            "additionalProperties": false
        }),
    )
}

pub fn specifier_companion_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            bash_tool(),
            mark_prunable_tool(),
            ToolDefinition::function(
                "commit_probe_plan",
                "Commit the complete, non-overlapping Probe plan covering 100% of requirements and dispatch N parallel per-Probe Specifiers.",
                json!({
                    "type": "object",
                    "properties": {
                        "upsert_probes": {
                            "type": "array",
                            "description": "Probes to create (new) or edit/refine (existing) in parallel (non-overlapping scopes); omit unchanged Probes.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "probe_name": { "type": "string", "description": "Filename stem [a-z0-9_-] for `probes/<probe_name>.rs`. Reuse an existing name to route an update to that Probe's live Specifier; use a new name to spawn a new Specifier." },
                                    "probe_id": { "type": "string", "description": "Stable `@id` slug (keep unchanged when editing an existing Probe)." },
                                    "stake": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Default importance stake (1-10)." },
                                    "scope_and_requirements": { "type": "string", "description": "Complete statement of WHAT must be delivered or fixed for this slice (requirements, constraints, boundaries). Do not pre-solve." },
                                    "suggested_context": { "type": "string", "description": "Optional non-exhaustive leads Phase 1 happened to notice (relevant files, sheets, tables, commands, or clues); empty string if none. Phase 2 explores freely on its own." }
                                },
                                "required": ["probe_name", "probe_id", "stake", "scope_and_requirements", "suggested_context"],
                                "additionalProperties": false
                            }
                        },
                        "remove_probes": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Probe names (stems) retracted by the user to delete from `probes/` (empty array if none)."
                        },
                        "summary": { "type": "string", "description": "Concise summary of the complete Probe partition." }
                    },
                    "required": ["upsert_probes", "remove_probes", "summary"],
                    "additionalProperties": false
                }),
            ),
        ];
        t.extend(crate::fast_path::direct_executor_tools());
        t
    }).clone()
}

pub fn specifier_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            bash_tool(),
            mark_prunable_tool(),
            ToolDefinition::function(
                "publish_probe",
                "Compile, validate metadata, and publish this Probe `.rs` file (launches Executor on v1 or pushes live upgrade on v2+).",
                json!({
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string", "description": "Concise 1-line summary of this Probe revision." }
                    },
                    "required": ["summary"],
                    "additionalProperties": false
                }),
            ),
        ];
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn verdict_decider_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![ToolDefinition::function(
        "decide_verdict",
        "Classify the judge response (from User or User Clone) into a strict PASS/FAIL verdict with brief reasoning.",
        json!({
            "type": "object",
            "properties": {
                "passed": { "type": "boolean", "description": "True if the response approves/passes the deliverable; false if it rejects/fails or requests changes." },
                "reasoning": { "type": "string", "description": "Concise 1-sentence justification extracted from the response." }
            },
            "required": ["passed", "reasoning"],
            "additionalProperties": false
        }),
    )]).clone()
}

pub fn specifier_adjudicate_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        bash_tool(),
        mark_prunable_tool(),
        ToolDefinition::function(
            "adjudicate_appeal",
            "Submit final adjudication for an Executor Appeal. If `probe_fixed`, first edit the `.rs` Probe file directly on disk via `bash` (Mochi compiles & validates it automatically—never run `cargo`/`rustc` manually).",
            json!({
                "type": "object",
                "properties": {
                    "resolution": { "type": "string", "enum": ["probe_fixed", "escalate_to_user", "demand_elaboration"] },
                    "explanation": { "type": ["string", "null"], "description": "Required when resolution=probe_fixed: what was fixed in probes/<name>.rs." },
                    "question": { "type": ["string", "null"], "description": "Required when resolution=escalate_to_user: question for the user." },
                    "contradiction": { "type": ["string", "null"], "description": "Required when resolution=escalate_to_user: logical contradiction/ambiguity." },
                    "guidance": { "type": ["string", "null"], "description": "Required when resolution=demand_elaboration: clarification or concrete guidance back to Executor." }
                },
                "required": ["resolution", "explanation", "question", "contradiction", "guidance"],
                "additionalProperties": false
            }),
        ),
    ]).clone()
}

pub fn executor_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            bash_tool(), mark_prunable_tool(),
            ToolDefinition::function("run_probes", "Execute all read-only Probes against your Adapter(s) and return pass/fail results.", json!({ "type": "object", "properties": {}, "additionalProperties": false })),
            ToolDefinition::function("submit_appeal", "Submit a logical Appeal to Specifier ONLY when a Probe is flawed/contradictory (is_executor_fault must be false).", json!({
                "type": "object",
                "properties": { "probe_name": { "type": "string" }, "request_id": { "type": "string" }, "is_executor_fault": { "type": "boolean" }, "flaw_description": { "type": "string" }, "tried_and_failed": { "type": "array", "items": { "type": "string" } }, "logical_proof": { "type": "string" } },
                "required": ["probe_name", "request_id", "is_executor_fault", "flaw_description", "tried_and_failed", "logical_proof"], "additionalProperties": false
            })),
            done_tool("Finish execution after all Probes pass."),
        ];
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn exploiter_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        bash_tool(),
        mark_prunable_tool(),
        ToolDefinition::function("report_output_exploit", "Fast bypass: submit a concrete, intentionally WRONG Adapter output JSON that STILL passes `--check <request_id>` (Mochi executes `<probe_bin> --check` mechanically before forwarding to Specifier).", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Concise explanation of why this output violates the Probe's @summary/@rationale/spec_code." },
                "request_id": { "type": "string", "description": "Probe request id to exploit." },
                "exploit_output_json": { "type": "string", "description": "Raw JSON string of the wrong Adapter output to pipe into `<probe_bin> --check <request_id>`." }
            },
            "required": ["why_wrong", "request_id", "exploit_output_json"], "additionalProperties": false
        })),
        ToolDefinition::function("report_adapter_exploit", "End-to-end bypass: submit a fake/wrong NDJSON Adapter script written in your scratchpad (plus optional setup_command to stage wrong files or side effects in an isolated detached git worktree / CoW workspace). Mochi runs the real ProbeRunner across ALL requests and auto-cleans the throwaway workspace.", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Concise explanation of why this wrong implementation/Adapter violates the Probe's intent or workspace boundaries." },
                "adapter_path": { "type": "string", "description": "Path to your fake NDJSON Adapter file inside your scratchpad (or /tmp)." },
                "setup_command": { "type": "string", "description": "Optional shell command run inside the isolated throwaway workspace before ProbeRunner (e.g., to stage a wrong deliverable or pollute input/); pass empty string if none." }
            },
            "required": ["why_wrong", "adapter_path", "setup_command"], "additionalProperties": false
        })),
        ToolDefinition::function("finalize_probe", "Request to finalize and lock this Probe ONLY after you tried concrete attacks and can no longer break it easily. Reviewed by the Decision Model.", json!({
            "type": "object",
            "properties": { "summary": { "type": "string", "description": "Concise summary (<=2000 chars) of concrete attacks you tried, why each failed, and why the Probe now holds." } },
            "required": ["summary"], "additionalProperties": false
        })),
    ]).clone()
}
