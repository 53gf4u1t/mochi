use crate::openai_types::ToolDefinition;
use crate::protocol::{
    DELEGATION_REQUIRED_KEYS, delegation_packet_schema, delegation_schema_properties,
    escalation_packet_schema,
};
use crate::scheduler::schedule_tool_def;
use crate::web_research::parent_web_research_tools;
use serde_json::{Value, json};
use std::sync::OnceLock;

pub fn probe_plan_item_schema() -> Value {
    let mut props = delegation_schema_properties();
    props.insert("probe_name".into(), json!({ "type": "string", "description": "Filename stem [a-z0-9_-] for probes/<probe_name>.rs." }));
    props.insert("probe_id".into(), json!({ "type": "string", "description": "Stable @id slug (keep unchanged on edits)." }));
    props.insert("stake".into(), json!({ "type": "integer", "minimum": 1, "maximum": 10, "description": "Importance stake (1-10)." }));
    let mut req: Vec<&str> = vec!["probe_name", "probe_id", "stake"];
    req.extend_from_slice(DELEGATION_REQUIRED_KEYS);
    json!({
        "type": "object",
        "properties": Value::Object(props),
        "required": req,
        "additionalProperties": false
    })
}

pub fn companion_tools(headless: bool, web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = Vec::with_capacity(13);
    if !headless {
        t.push(ToolDefinition::function(
            "ask_question",
            "Ask ONE plain-language clarifying question with options and a distinct `note_prompt`.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "One clear, jargon-free user decision." },
                    "options": { "type": "array", "items": { "type": "string" }, "minItems": 2, "description": "Concrete choices (custom answer stays open)." },
                    "multi_select": { "type": "boolean", "description": "True for multi-select, false for single-choice." },
                    "note_prompt": { "type": "string", "description": "Distinct prompt inviting trade-off reasoning." },
                    "reason": { "type": "string", "description": "Why this unresolved question is needed to define WHAT." }
                },
                "required": ["question", "options", "multi_select", "note_prompt", "reason"],
                "additionalProperties": false
            }),
        ));
    }
    t.extend([
        ToolDefinition::function(
            "ask_project_fact",
            "Delegate a self-contained factual question about codebase, workspace, or progress to read-only ProjectFactAgent.",
            delegation_packet_schema(),
        ),
        ToolDefinition::function(
            "commit_probe_plan",
            "Commit non-overlapping deliverable Probes and dispatch Specifier-Exploiter loops and Executors.",
            json!({
                "type": "object",
                "properties": {
                    "upsert_probes": {
                        "type": "array",
                        "description": "Deliverable or behavior-invariant Probes to create or update.",
                        "items": probe_plan_item_schema()
                    },
                    "remove_probes": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Retracted Probe stems to delete ([] if none)."
                    },
                    "summary": { "type": "string", "description": "Concise summary of this Probe partition." }
                },
                "required": ["upsert_probes", "remove_probes", "summary"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "manage_extension",
            "Delegate Mochi skill, MCP server, or plugin management to SystemEnhancer.",
            delegation_packet_schema(),
        ),
        bash_tool_with_reason(
            "Run an offline read-only shell command strictly to read your own transcript or mandatory user-supplied input artifacts.",
            "Exact user-supplied input artifact or transcript entry needed and why WHAT cannot be partitioned without it.",
        ),
        mark_prunable_tool(),
        schedule_tool_def(true),
    ]);
    t.extend(crate::fast_path::direct_executor_tools());
    if web_enabled {
        t.extend(parent_web_research_tools());
    }
    t
}

pub(crate) fn bash_tool_with_reason(desc: &str, reason_desc: &str) -> ToolDefinition {
    ToolDefinition::function(
        "bash",
        desc,
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Token-efficient shell command to execute." },
                "timeout_sec": { "type": "integer", "minimum": 1, "description": "Timeout in seconds." },
                "reason": { "type": "string", "description": reason_desc }
            },
            "required": ["command", "timeout_sec", "reason"],
            "additionalProperties": false
        }),
    )
}

pub(crate) fn bash_tool() -> ToolDefinition {
    bash_tool_with_reason(
        "Run a sandboxed, token-efficient bash command with a concrete `reason` tied to your role.",
        "Specific task step, hypothesis, test, or check justifying this exact command.",
    )
}

fn done_tool(description: &str) -> ToolDefinition {
    ToolDefinition::function(
        "done",
        description,
        json!({
            "type": "object",
            "properties": {
                "summary": { "type": "string", "description": "Concise summary of verified completed work." },
                "reason": { "type": "string", "description": "Why all completion criteria and hygiene checks are satisfied." }
            },
            "required": ["summary", "reason"],
            "additionalProperties": false
        }),
    )
}

pub(crate) fn mark_prunable_tool() -> ToolDefinition {
    ToolDefinition::function(
        "mark_prunable",
        "PERMANENTLY DELETE finished `[cN]` outputs from working context (never a progress checkpoint).",
        json!({
            "type": "object",
            "properties": {
                "call_ids": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Finished `[cN]` IDs whose raw text is no longer needed." },
                "note": { "type": ["string", "null"], "description": "Exact durable facts to retain (paths, symbols, lines, values), or null for dead ends." },
                "reason": { "type": "string", "description": "Why these specific `[cN]` outputs are finished or superseded." }
            },
            "required": ["call_ids", "note", "reason"],
            "additionalProperties": false
        }),
    )
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        bash_tool_with_reason(
            "Run a sandboxed bash command strictly inside Mochi's extensions repo or scratchpads.",
            "Specific extension inspection, adaptation, test, or git step.",
        ),
        mark_prunable_tool(),
        done_tool("Finish the extension task after verifying and committing changes (or justifying no-op)."),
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
            bash_tool_with_reason(
                "Run a sandboxed bash command (workspace read-only; assigned Probe & scratchpads writable).",
                "Specific empirical repro, targeted lookup, Probe write, or `mochi probe check` step.",
            ),
            mark_prunable_tool(),
            ToolDefinition::function(
                "publish_probe",
                "Compile, validate metadata and constraints, and publish this Probe `.rs` revision.",
                json!({
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string", "description": "Concise 1-line summary of this Probe revision." },
                        "reason": { "type": "string", "description": "Empirical proof and `mochi probe check` evidence showing this Probe is ready." }
                    },
                    "required": ["summary", "reason"],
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
        "Classify the judge response into a strict PASS/FAIL verdict with brief reasoning.",
        json!({
            "type": "object",
            "properties": {
                "passed": { "type": "boolean", "description": "True for PASS/approve, false for FAIL/reject." },
                "reasoning": { "type": "string", "description": "Concise 1-sentence justification." }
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
            "Submit final adjudication for an Executor SBAR Appeal (verify any Probe edit via `mochi probe check` first).",
            json!({
                "type": "object",
                "properties": {
                    "resolution": { "type": "string", "enum": ["probe_fixed", "escalate_to_user", "demand_elaboration"], "description": "Adjudication outcome." },
                    "explanation": { "type": ["string", "null"], "description": "What was fixed when resolution=probe_fixed (null otherwise)." },
                    "question": { "type": ["string", "null"], "description": "User question when resolution=escalate_to_user (null otherwise)." },
                    "contradiction": { "type": ["string", "null"], "description": "Contradiction statement when resolution=escalate_to_user (null otherwise)." },
                    "guidance": { "type": ["string", "null"], "description": "Concrete technical guidance when resolution=demand_elaboration (null otherwise)." },
                    "reason": { "type": "string", "description": "Why this resolution addresses Executor's evidence without weakening the Probe bar." }
                },
                "required": ["resolution", "explanation", "question", "contradiction", "guidance", "reason"],
                "additionalProperties": false
            }),
        ),
    ]).clone()
}

pub fn executor_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            bash_tool(),
            mark_prunable_tool(),
            schedule_tool_def(false),
            ToolDefinition::function(
                "submit_appeal",
                "Submit an SBAR Escalation Appeal to the owning Probe's Specifier ONLY for genuine Probe defects or contradictions.",
                escalation_packet_schema(),
            ),
            done_tool("Finish execution after all Probes pass cleanly."),
        ];
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn exploiter_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        bash_tool_with_reason(
            "Run a sandboxed bash command to build, stage, or execute concrete bypass attacks in scratchpad.",
            "Concrete adversarial attack, generator, fake Adapter, or `mochi probe check` step.",
        ),
        mark_prunable_tool(),
        ToolDefinition::function("report_output_exploit", "Submit an intentionally wrong Adapter output JSON that wrongly passes `--check <request_id>`.", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Exact requirement violation and loophole class." },
                "request_id": { "type": "string", "description": "Probe request ID to test." },
                "exploit_output_json": { "type": "string", "description": "Raw JSON string of the wrong Adapter output." }
            },
            "required": ["why_wrong", "request_id", "exploit_output_json"], "additionalProperties": false
        })),
        ToolDefinition::function("report_adapter_exploit", "Submit a fake/wrong executable NDJSON Adapter in scratchpad that wrongly passes all Probe requests.", json!({
            "type": "object",
            "properties": {
                "why_wrong": { "type": "string", "description": "Exact requirement violation and loophole class." },
                "adapter_path": { "type": "string", "description": "Path to fake NDJSON Adapter inside scratchpad or /tmp." },
                "setup_command": { "type": "string", "description": "Optional throwaway workspace setup command (empty string if none)." }
            },
            "required": ["why_wrong", "adapter_path", "setup_command"], "additionalProperties": false
        })),
        ToolDefinition::function("finalize_probe", "Request to lock this Probe ONLY after concrete adversarial attacks fail to break it.", json!({
            "type": "object",
            "properties": {
                "summary": { "type": "string", "description": "Concrete attacks tried, why each failed, and loophole classes covered (<=2000 chars)." },
                "reason": { "type": "string", "description": "Why no untested realistic shortcut or boundary loophole remains." }
            },
            "required": ["summary", "reason"], "additionalProperties": false
        })),
    ]).clone()
}
