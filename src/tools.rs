use crate::openai_types::ToolDefinition;
use crate::scheduler::schedule_tool_def;
use crate::web_research::parent_web_research_tools;
use serde_json::json;
use std::sync::OnceLock;

pub fn companion_tools(headless: bool, web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = Vec::with_capacity(13);
    if !headless {
        t.push(ToolDefinition::function(
            "ask_question",
            "Ask ONE clarifying question with options and a `note_prompt`. Even calls query User Clone; odd calls ask the real User.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "One clear, jargon-free question phrased naturally for the user." },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "Recommended options (custom user answer is always enabled)." },
                    "multi_select": { "type": "boolean", "description": "True for checkboxes, false for single-choice." },
                    "note_prompt": { "type": "string", "description": "Short prompt (distinct from `question`) inviting user reasoning so User Clone learns their trade-offs." }
                },
                "required": ["question", "options", "multi_select", "note_prompt"],
                "additionalProperties": false
            }),
        ));
    }
    t.extend([
        ToolDefinition::function(
            "ask_project_fact",
            "Ask persistent read-only ProjectFactAgent a factual question about workspace code, implementation, progress, or live web info. ProjectFactAgent does not see your chat—make every question self-contained.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "Self-contained factual question or jargon-simplification follow-up, including hypotheses and active rules/bans." }
                },
                "required": ["question"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "commit_probe_plan",
            "Commit the complete, non-overlapping Probe plan covering 100% of requirements and dispatch parallel Specifier-Exploiter loops and Executors.",
            json!({
                "type": "object",
                "properties": {
                    "upsert_probes": {
                        "type": "array",
                        "description": "Observable deliverable or behavior-invariant Probes to create or edit in parallel (never process steps like explore/analyze); omit unchanged Probes.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "probe_name": { "type": "string", "description": "Filename stem [a-z0-9_-] for `probes/<probe_name>.rs`. Reuse existing name to route updates to its live Specifier." },
                                "probe_id": { "type": "string", "description": "Stable `@id` slug (keep unchanged when editing an existing Probe)." },
                                "stake": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Default importance stake (1-10)." },
                                "scope_and_requirements": { "type": "string", "description": "Self-contained statement of WHAT must be delivered or fixed. Each Specifier starts fresh—include all verbatim requirements, visual/style details, paths, attachment paths, schemas, constraints, prohibitions, and quality bars." }
                            },
                            "required": ["probe_name", "probe_id", "stake", "scope_and_requirements"],
                            "additionalProperties": false
                        }
                    },
                    "remove_probes": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Probe stems retracted by the user to delete from `probes/` (empty array if none)."
                    },
                    "summary": { "type": "string", "description": "Concise summary of the complete Probe partition." }
                },
                "required": ["upsert_probes", "remove_probes", "summary"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "manage_extension",
            "Ask SystemEnhancer (full bash+git+web access to Mochi's extensions repo) to install, adapt, improve, or revert skills/MCPs/plugins. Self-contained request required.",
            json!({
                "type": "object",
                "properties": {
                    "request": { "type": "string", "description": "Self-contained request with URLs, paths, names, constraints, and desired behavior." }
                },
                "required": ["request"],
                "additionalProperties": false
            }),
        ),
        bash_tool(),
        mark_prunable_tool(),
        schedule_tool_def(true),
    ]);
    t.extend(crate::fast_path::direct_executor_tools());
    if web_enabled {
        t.extend(parent_web_research_tools());
    }
    t
}

pub(crate) fn bash_tool() -> ToolDefinition {
    ToolDefinition::function(
        "bash",
        "Run a sandboxed bash command with a timeout in seconds. Batch independent commands in one turn. Never `cat` whole files or dump raw logs; use `grep -rn`/`rg -n`, bounded `sed -n`/`head` slices, or short scripts printing derived facts.",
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
        "PERMANENTLY DELETE finished `[cN]` outputs from your view (NOT a progress checkpoint). Drop dead ends/listings/errors with `note: null`; drop finished code/data reads only after recording exact durable facts (paths, symbols, lines) in `note`. Never mark outputs you still need to examine.",
        json!({
            "type": "object",
            "properties": {
                "call_ids": { "type": "array", "items": { "type": "string" }, "description": "Short IDs (e.g. `c1`, `c2`) whose raw text you will never need again." },
                "note": { "type": ["string", "null"], "description": "Exact durable facts to keep (paths, symbols, line numbers, verified findings), or `null` to drop dead ends completely." }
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
