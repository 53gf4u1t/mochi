use crate::openai_types::ToolDefinition;
use crate::protocol::{
    DELEGATION_REQUIRED_KEYS, agent_plan_schema, delegation_packet_schema,
    delegation_schema_properties, escalation_packet_schema,
};
use crate::scheduler::schedule_tool_def;
use crate::web_research::parent_web_research_tools;
use serde_json::{Value, json};
use std::sync::OnceLock;

fn s(description: &str) -> Value { json!({"type": "string", "description": description}) }
fn s_opt(description: &str) -> Value { json!({"type": ["string", "null"], "description": description}) }
fn td(name: &str, desc: &str, props: Value, req: &[&str]) -> ToolDefinition {
    ToolDefinition::function(name, desc, json!({"type": "object", "properties": props, "required": req, "additionalProperties": false}))
}

pub fn probe_plan_item_schema() -> Value {
    let mut props = delegation_schema_properties();
    props.insert("probe_name".into(), s("Filename stem [a-z0-9_-] for probes/<probe_name>.rs."));
    props.insert("probe_id".into(), s("Stable @id slug (keep unchanged on edits)."));
    props.insert("stake".into(), json!({"type": "integer", "minimum": 1, "maximum": 10, "description": "Importance stake (1-10)."}));
    let mut req: Vec<&str> = vec!["probe_name", "probe_id", "stake"];
    req.extend_from_slice(DELEGATION_REQUIRED_KEYS);
    json!({"type": "object", "properties": Value::Object(props), "required": req, "additionalProperties": false})
}

pub fn companion_tools(headless: bool, web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = Vec::with_capacity(13);
    if !headless {
        t.push(td(
            "ask_question",
            "Ask ONE plain-language clarifying question with options and a distinct `note_prompt`.",
            json!({
                "question": s("One clear, jargon-free user decision."),
                "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "description": "Concrete choices (custom answer stays open)."},
                "multi_select": {"type": "boolean", "description": "True for multi-select, false for single-choice."},
                "note_prompt": s("Distinct prompt inviting trade-off reasoning."),
                "reason": s("Why this unresolved question is needed to define WHAT.")
            }),
            &["question", "options", "multi_select", "note_prompt", "reason"],
        ));
    }
    t.extend([
        ToolDefinition::function("ask_project_fact", "Delegate a self-contained factual question about codebase, workspace, or progress to read-only ProjectFactAgent.", delegation_packet_schema()),
        td(
            "commit_probe_plan",
            "Commit non-overlapping deliverable Probes and dispatch Specifier-Exploiter loops and Executors.",
            json!({
                "upsert_probes": {"type": "array", "description": "Deliverable or behavior-invariant Probes to create or update.", "items": probe_plan_item_schema()},
                "remove_probes": {"type": "array", "items": {"type": "string"}, "description": "Retracted Probe stems to delete ([] if none)."},
                "summary": s("Concise summary of this Probe partition.")
            }),
            &["upsert_probes", "remove_probes", "summary"],
        ),
        ToolDefinition::function("manage_extension", "Delegate Mochi skill, MCP server, or plugin management to SystemEnhancer.", delegation_packet_schema()),
        bash_tool_with_reason(
            "Run an offline read-only shell command strictly to read your own transcript or mandatory user-supplied input artifacts.",
            "Exact user-supplied input artifact or transcript entry needed and why WHAT cannot be partitioned without it.",
        ),
        mark_prunable_tool(),
        schedule_tool_def(true),
    ]);
    t.extend(crate::fast_path::direct_executor_tools());
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub(crate) fn bash_tool_with_reason(desc: &str, reason_desc: &str) -> ToolDefinition {
    td("bash", desc, json!({
        "command": s("Token-efficient shell command to execute."),
        "timeout_sec": {"type": "integer", "minimum": 1, "description": "Timeout in seconds."},
        "reason": s(reason_desc)
    }), &["command", "timeout_sec", "reason"])
}

pub(crate) fn bash_tool() -> ToolDefinition {
    bash_tool_with_reason(
        "Run a sandboxed, token-efficient bash command with a concrete `reason` tied to your role.",
        "Specific task step, hypothesis, test, or check justifying this exact command.",
    )
}

fn done_tool(description: &str) -> ToolDefinition {
    td("done", description, json!({
        "summary": s("Concise summary of verified completed work."),
        "reason": s("Why all completion criteria and hygiene checks are satisfied.")
    }), &["summary", "reason"])
}

pub(crate) fn plan_tool() -> ToolDefinition {
    ToolDefinition::function(
        "plan",
        "Submit or revise your structured TOML execution plan (parallel batch DAG, hypotheses, pre-mortem, verification gate). Required on Turn 1 before other tools, and again after recon with observed `known_facts` before editing, publishing, or finalizing.",
        agent_plan_schema(),
    )
}

pub(crate) fn mark_prunable_tool() -> ToolDefinition {
    td("mark_prunable", "Prune finished, superseded, or dead-end `[cN]` outputs to keep working context sharp and cheap (never a checkpoint for outputs you still need).", json!({
        "call_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Finished `[cN]` IDs whose raw text is no longer needed."},
        "note": s_opt("Exact durable facts to retain (paths, symbols, lines, values). Pass literal JSON null for dead ends (never \"None\")."),
        "reason": s("Why these specific `[cN]` outputs are finished or superseded.")
    }), &["call_ids", "note", "reason"])
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool(),
        bash_tool_with_reason("Run a sandboxed bash command strictly inside Mochi's extensions repo or scratchpads.", "Specific extension inspection, adaptation, test, or git step."),
        mark_prunable_tool(),
        done_tool("Finish the extension task after verifying and committing changes (or justifying no-op)."),
    ];
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub fn specifier_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            plan_tool(),
            bash_tool_with_reason("Run a sandboxed bash command (workspace read-only; assigned Probe & scratchpads writable).", "Specific empirical repro, targeted lookup, Probe write, or `mochi probe check` step."),
            mark_prunable_tool(),
            td("publish_probe", "Compile, validate metadata and constraints, and publish this Probe `.rs` revision.", json!({
                "summary": s("Concise 1-line summary of this Probe revision."),
                "reason": s("Empirical proof and `mochi probe check` evidence showing this Probe is ready.")
            }), &["summary", "reason"]),
        ];
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn verdict_decider_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![td("decide_verdict", "Classify the judge response into a strict PASS/FAIL verdict with brief reasoning.", json!({
        "passed": {"type": "boolean", "description": "True for PASS/approve, false for FAIL/reject."},
        "reasoning": s("Concise 1-sentence justification.")
    }), &["passed", "reasoning"])]).clone()
}

pub fn specifier_adjudicate_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        bash_tool(),
        mark_prunable_tool(),
        td("adjudicate_appeal", "Submit final adjudication for an Executor SBAR Appeal (verify any Probe edit via `mochi probe check` first).", json!({
            "resolution": {"type": "string", "enum": ["probe_fixed", "reject_appeal", "escalate_to_user"], "description": "`probe_fixed`: ONLY after fixing a verified defect in the Probe `.rs` file; `reject_appeal`: Probe is valid and fault is in Executor's code, Adapter, or proof; `escalate_to_user`: irreconcilable user-requirement contradiction."},
            "explanation": s_opt("Required when resolution=probe_fixed — exact defect fixed in the Probe `.rs` file. Pass literal JSON null otherwise."),
            "question": s_opt("Required when resolution=escalate_to_user — plain-language user question. Pass literal JSON null otherwise."),
            "contradiction": s_opt("Required when resolution=escalate_to_user — exact requirement contradiction. Pass literal JSON null otherwise."),
            "guidance": s_opt("Required when resolution=reject_appeal — concrete diagnosis of why the Probe is valid and what Executor must fix in its code or Adapter. Pass literal JSON null otherwise."),
            "reason": s("Why this resolution matches the observed Probe and Adapter evidence without weakening the Probe bar.")
        }), &["resolution", "explanation", "question", "contradiction", "guidance", "reason"]),
    ]).clone()
}

pub fn executor_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            plan_tool(),
            bash_tool(),
            mark_prunable_tool(),
            schedule_tool_def(false),
            ToolDefinition::function("submit_appeal", "Submit an SBAR Escalation Appeal to the owning Probe's Specifier ONLY for genuine Probe defects or contradictions.", escalation_packet_schema()),
            done_tool("Finish execution after all Probes pass cleanly."),
        ];
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn exploiter_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        plan_tool(),
        bash_tool_with_reason("Run a sandboxed bash command to test weak checks or stage an honest Adapter in scratchpad.", "Concrete loophole test, stress input check, honest Adapter build, or `mochi probe check` step."),
        mark_prunable_tool(),
        td("report_output_exploit", "Submit a genuinely WRONG, contradictory, incomplete, or vacuous self-report output JSON that mistakenly passes `--check <request_id>` (never hand-typed valid output).", json!({
            "why_wrong": s("Exact requirement violation and loophole class in the output data itself."),
            "request_id": s("Probe request ID to test."),
            "exploit_output_json": s("Raw JSON string of the defective/wrong output.")
        }), &["why_wrong", "request_id", "exploit_output_json"]),
        td("report_shortcut_exploit", "Prove an unfixed baseline or shortcutting/broken workspace implementation (via `setup_command` + honest NDJSON Adapter exercising the workspace) still passes all Probe checks.", json!({
            "why_wrong": s("Exact Deliverable Brief requirement violated by the unfixed/shortcutting workspace implementation."),
            "adapter_path": s("Path to honest executable/#! NDJSON Adapter in scratchpad or /tmp exercising the workspace."),
            "setup_command": s_opt("Shell command applying a broken/shortcutting patch to the isolated workspace copy, or literal JSON null to test the unfixed baseline workspace.")
        }), &["why_wrong", "adapter_path", "setup_command"]),
        td("finalize_probe", "Request to lock this Probe ONLY after concrete adversarial attacks fail to break it.", json!({
            "summary": s("Concrete attacks tried, why each failed, and loophole classes covered (<=2000 chars)."),
            "reason": s("Why no untested realistic shortcut or boundary loophole remains.")
        }), &["summary", "reason"]),
    ]).clone()
}
