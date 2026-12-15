use crate::openai_types::ToolDefinition;
use crate::scheduler::schedule_tool_def;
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
                    "note_prompt": { "type": "string", "description": "Short, natural follow-up prompt (distinct from `question`) inviting the user to share their reasoning or context so the User Clone can learn how they think." }
                },
                "required": ["question", "options", "multi_select", "note_prompt"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "ask_project_fact",
            "Ask Mochi's persistent, strictly read-only ProjectFactAgent a factual question about workspace files, spreadsheets, documents, data, probes, progress, or live web info. ProjectFactAgent does not see your chat with the user—make every question self-contained.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "Self-contained factual question or jargon-simplification follow-up for ProjectFactAgent, including relevant context, hypotheses, and any active rules or bans." }
                },
                "required": ["question"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "forward_to_specifier",
            "Forward a concrete deliverable requirement, task request, fix, revision, or steering instruction from the user to Mochi's background Specifier & Executor builders. Specifier receives ONLY this text—it CANNOT see your chat, images, screenshots, mockups, or attachments. Translate every visual detail (style, layout, palette, typography, spacing, likes/dislikes) into concrete prose alongside every verbatim path, schema, constraint, and prohibition. Do NOT call this for casual greetings, simple chat, or purely factual questions.",
            json!({
                "type": "object",
                "properties": {
                    "requirement": { "type": "string", "description": "Self-contained summary of the user's requirement, addition, or steering change for Specifier, including complete prose descriptions of any images/style references the user showed you plus all verbatim constraints and prohibitions." }
                },
                "required": ["requirement"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "manage_extension",
            "Ask Mochi's SystemEnhancer (with full bash + git + web access to Mochi's extensions repo) to inspect, install, clone & adapt external skills/MCPs/plugins into Mochi's multi-agent roles, improve an existing extension, or revert a bad change. SystemEnhancer does not see your chat—make the request self-contained.",
            json!({
                "type": "object",
                "properties": {
                    "request": { "type": "string", "description": "Self-contained user request including URLs, local paths, extension names, active constraints, and desired Mochi behavior." }
                },
                "required": ["request"],
                "additionalProperties": false
            }),
        ),
        schedule_tool_def(true),
    ]).clone()
}

pub(crate) fn bash_tool() -> ToolDefinition {
    ToolDefinition::function(
        "bash",
        "Run a sandboxed bash command in the workspace with a self-chosen timeout in seconds. Batch independent commands in one turn to run them concurrently. Keep stdout surgical: use targeted searches, bounded line ranges, or short scripts that print only the derived answer instead of dumping whole files or raw logs.",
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
        "Drop finished tool outputs (small or large, via short IDs like `c1`, `c2`) once you truly no longer need their verbatim text. Never drop code/data you are still actively diagnosing; when dropping a useful output, put exact reusable facts (paths, symbols, line numbers, verified findings) in `note`, or pass `null` for dead ends and superseded outputs. Batch with your next tool calls in the same turn.",
        json!({
            "type": "object",
            "properties": {
                "call_ids": { "type": "array", "items": { "type": "string" }, "description": "Short output IDs (e.g. `c1`, `c2`) whose outputs you finished using and will not need to re-read." },
                "note": { "type": ["string", "null"], "description": "Exact durable facts to keep (paths, symbols, line numbers, verified behavior), or `null` to drop dead-end, empty, or superseded outputs completely." }
            },
            "required": ["call_ids", "note"],
            "additionalProperties": false
        }),
    )
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        bash_tool(),
        mark_prunable_tool(),
        done_tool("Finish the extension task and return a concise plain-language summary (or `no-op` if no change was warranted)."),
    ];
    if web_enabled {
        t.extend(parent_web_research_tools());
    }
    t
}

pub fn specifier_companion_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            mark_prunable_tool(),
            ToolDefinition::function(
                "commit_probe_plan",
                "Commit the complete, non-overlapping Probe plan covering 100% of requirements and dispatch N parallel per-Probe Specifiers.",
                json!({
                    "type": "object",
                    "properties": {
                        "upsert_probes": {
                            "type": "array",
                            "description": "Observable deliverable or behavior-invariant Probes to create or edit in parallel (never process steps like explore/analyze); omit unchanged Probes.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "probe_name": { "type": "string", "description": "Filename stem [a-z0-9_-] for `probes/<probe_name>.rs`. Reuse an existing name to route an update to that Probe's live Specifier; use a new name to spawn a new Specifier." },
                                    "probe_id": { "type": "string", "description": "Stable `@id` slug (keep unchanged when editing an existing Probe)." },
                                    "stake": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Default importance stake (1-10)." },
                                    "scope_and_requirements": { "type": "string", "description": "Self-contained statement of WHAT must be delivered or fixed. Each Per-Probe Specifier starts fresh with no memory of Phase 1—include all verbatim user requirements, visual/style details, any user-mentioned paths/schemas/attachments, constraints, prohibitions, and external domain causes or quality bars to verify." }
                                },
                                "required": ["probe_name", "probe_id", "stake", "scope_and_requirements"],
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
        t.extend(parent_web_research_tools());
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
            "Submit final adjudication for an Executor Appeal. If `probe_fixed`, first edit & verify via `mochi probe check` in `bash`.",
            json!({
                "type": "object",
                "properties": {
                    "resolution": { "type": "string", "enum": ["probe_fixed", "escalate_to_user", "demand_elaboration"], "description": "Adjudication decision: `probe_fixed` (after editing and verifying the Probe), `escalate_to_user`, or `demand_elaboration`." },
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
            bash_tool(), mark_prunable_tool(), schedule_tool_def(false),
            ToolDefinition::function("submit_appeal", "Submit a structured Appeal to the owning Probe's Specifier ONLY when a Probe is flawed or contradictory (`is_executor_fault` must be false). Specifier cannot see your private bash history—include complete evidence.", json!({
                "type": "object",
                "properties": {
                    "probe_name": { "type": "string", "description": "Name of the Probe with the flaw." },
                    "request_id": { "type": "string", "description": "Specific request ID inside that Probe." },
                    "is_executor_fault": { "type": "boolean", "description": "Must be false; do not appeal your own implementation bugs." },
                    "flaw_description": { "type": "string", "description": "Self-contained description of the Probe defect, ambiguity, or contradiction." },
                    "tried_and_failed": { "type": "array", "items": { "type": "string" }, "description": "Concrete fixes or checks you already tried." },
                    "logical_proof": { "type": "string", "description": "Self-contained evidence (exact Probe stderr, Adapter output, commands run, and why valid behavior fails)." }
                },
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
        ToolDefinition::function("report_output_exploit", "Fast bypass: submit an intentionally wrong Adapter output JSON that still passes `--check <request_id>`. Mochi verifies it mechanically before notifying Specifier.", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Why this output violates the Probe's stated requirement or quality bar." },
                "request_id": { "type": "string", "description": "Probe request ID to test." },
                "exploit_output_json": { "type": "string", "description": "Raw JSON string of the wrong Adapter output to pipe into `--check <request_id>`." }
            },
            "required": ["why_wrong", "request_id", "exploit_output_json"], "additionalProperties": false
        })),
        ToolDefinition::function("report_adapter_exploit", "End-to-end bypass: submit a fake or wrong executable/`#!` NDJSON Adapter in your scratchpad (plus optional `setup_command` to stage wrong files in an isolated throwaway workspace). Mochi runs all Probe requests and cleans up automatically.", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Why this wrong implementation or Adapter violates the Probe's intent or workspace rules." },
                "adapter_path": { "type": "string", "description": "Path to your fake NDJSON Adapter inside your scratchpad or `/tmp`." },
                "setup_command": { "type": "string", "description": "Optional shell command run in the throwaway workspace before testing (empty string if none)." }
            },
            "required": ["why_wrong", "adapter_path", "setup_command"], "additionalProperties": false
        })),
        ToolDefinition::function("finalize_probe", "Request to lock this Probe ONLY after concrete attacks fail to break it. Reviewed before locking.", json!({
            "type": "object",
            "properties": { "summary": { "type": "string", "description": "Concise summary (<=2000 chars) of concrete attacks tried, why each failed, and why the Probe holds." } },
            "required": ["summary"], "additionalProperties": false
        })),
    ]).clone()
}
