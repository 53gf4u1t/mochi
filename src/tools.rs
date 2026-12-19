use crate::envelope::Entity;
use crate::openai_types::ToolDefinition;
use crate::protocol::{DELEGATION_PROBE_REQUIRED_KEYS, agent_plan_schema, delegation_lookup_schema_for, delegation_probe_schema_properties, escalation_packet_schema};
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
    let mut props = delegation_probe_schema_properties();
    props.insert("probe_name".into(), s("Folder & requirement slug [a-z0-9_-]."));
    props.insert("stake".into(), json!({"type": "integer", "minimum": 1, "maximum": 10, "description": "Importance 1-10."}));
    let mut req: Vec<&str> = vec!["probe_name", "stake"];
    req.extend_from_slice(DELEGATION_PROBE_REQUIRED_KEYS);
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
        ToolDefinition::function("ask_project_fact", "Send a read-only factual codebase question directly to ProjectFactAgent (for User Q&A only).", delegation_lookup_schema_for(Entity::ProjectFactAgent, true)),
        td("commit_probe_plan", "Dispatch Probe Deliverable Briefs to isolated Specifiers (they also receive the latest verbatim user request automatically; never read by User). Add earlier-turn context, scope partitions, and task-wide user bans.", json!({
            "upsert_probes": {"type": "array", "description": "Probe Deliverable Briefs defining finished working end-states to verify.", "items": probe_plan_item_schema()},
            "remove_probes": {"type": "array", "items": {"type": "string"}, "description": "Probe stems to delete ([] if none)."},
            "prohibitions": {"type": "array", "items": {"type": "string"}, "description": "Task-wide explicit user bans (auto-propagated to every Probe/Specifier/Exploiter/Executor; [] if none). Put positive invariants in `requirements`."},
            "summary": s("Concise partition summary.")
        }), &["upsert_probes", "remove_probes", "prohibitions", "summary"]),
        ToolDefinition::function("manage_extension", "Send a Mochi skill, MCP, or plugin task directly to SystemEnhancer.", delegation_lookup_schema_for(Entity::SystemEnhancer, true)),
        bash_tool_with_reason(
            "Run offline RO bash strictly for user-supplied input files or your own transcript (never source code).",
            "Exact user input file or transcript entry needed to define WHAT.",
        ),
        mark_prunable_tool(),
        schedule_tool_def(true),
    ]);
    t.extend(crate::fast_path::direct_executor_tools());
    if web_enabled { t.extend(parent_web_research_tools(true)); }
    t
}

pub(crate) fn bash_tool_with_reason(desc: &str, reason_desc: &str) -> ToolDefinition {
    td("bash", desc, json!({
        "command": s("Token-efficient shell command."),
        "timeout_sec": {"type": ["integer", "null"], "minimum": 1, "description": "Timeout sec (null = 120s)."},
        "reason": s(reason_desc)
    }), &["command", "timeout_sec", "reason"])
}

pub(crate) fn bash_tool_desc(desc: &str) -> ToolDefinition {
    td("bash", desc, json!({
        "command": s("Token-efficient shell command."),
        "timeout_sec": {"type": ["integer", "null"], "minimum": 1, "description": "Timeout sec (null = 120s)."}
    }), &["command", "timeout_sec"])
}

pub(crate) fn bash_tool() -> ToolDefinition {
    bash_tool_desc("Run a sandboxed, token-efficient bash command (print only needed slices/derived facts; keep temp files in scratchpad or /tmp).")
}

fn done_tool(description: &str) -> ToolDefinition {
    td("done", description, json!({
        "summary": s("Concise summary of verified completed work and completion evidence.")
    }), &["summary"])
}

pub(crate) fn plan_tool_for(role: Entity) -> ToolDefinition {
    let before = match role {
        Entity::Specifier => "before authoring Probe/Adapter or `publish_probe` (RO recon + Probe folder only—never workspace edits)",
        Entity::Exploiter => "before reporting loopholes or `finalize_probe` (RO attacks only—never workspace or Probe edits)",
        Entity::SystemEnhancer => "before editing extensions or `done`",
        _ => "before editing workspace or `done`",
    };
    ToolDefinition::function(
        "plan",
        format!("Submit/revise TOML execution plan (parallel batch DAG, hypotheses, pre-mortem, verification gate). Required Turn 1, and revised with observed `known_facts` {before}. Prohibitions auto-stamped."),
        agent_plan_schema(),
    )
}

pub(crate) fn mark_prunable_tool() -> ToolDefinition {
    td("mark_prunable", "Lazily tag finished/failed/superseded `[cN]` outputs as prunable (KV-cache-safe; batch with next call for zero extra turns).", json!({
        "call_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "`[cN]` IDs or ranges (e.g. `[\"c1-c10\", \"c14\"]`)."},
        "note": s_opt("Exact durable facts/paths to keep, or JSON null for dead ends.")
    }), &["call_ids", "note"])
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool_for(Entity::SystemEnhancer),
        bash_tool_desc("Run sandboxed bash strictly inside Mochi's extensions repo or scratchpads."),
        mark_prunable_tool(),
        done_tool("Finish after verifying and committing changes (or `no-op: <why>`)."),
    ];
    if web_enabled { t.extend(parent_web_research_tools(false)); }
    t
}

pub fn specifier_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            plan_tool_for(Entity::Specifier),
            bash_tool_desc("Run RO-workspace bash (ONLY Probe folder, scratchpads, `/tmp` writable—never workspace)."),
            mark_prunable_tool(),
            td("publish_probe", "Compile `probe.rs`, verify `smoke_observed` positive pass + `adapter` + `public/`/`private/` + baseline falsification on unmodified workspace, and publish Probe revision (metadata/prohibitions auto-propagated).", json!({
                "summary": s("Concise Probe + Adapter revision summary and verified `mochi probe run` baseline result."),
                "baseline_already_passing": {"type": "boolean", "description": "Must be false for bugfixes/features/optimizations (unmodified baseline MUST fail). True ONLY if the user explicitly asked for a regression Probe locking in already-working behavior."},
                "smoke_observed": {"type": ["object", "null"], "description": "Map of `<case_id>` -> raw valid Adapter `output` JSON (`observed`) covering >=1 deterministic case per distinct `action` (or literal JSON null ONLY if Probe has 0 deterministic cases). Verified in-memory to exit 0 cleanly without panicking (never written to `public/`)."}
            }), &["summary", "baseline_already_passing", "smoke_observed"]),
        ];
        t.extend(parent_web_research_tools(false));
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
        td("adjudicate_appeal", "Send final Appeal adjudication back to Executor (or escalate irreconcilable requirement conflicts to User); verify any Probe/Adapter edit via `mochi probe check` + `mochi probe run` first.", json!({
            "resolution": {"type": "string", "enum": ["probe_fixed", "reject_appeal", "escalate_to_user"], "description": "`probe_fixed`: ONLY after fixing a verified defect in `probe.rs`, `adapter`, or case JSONs; `reject_appeal`: Probe + Adapter are valid and fault is in Executor's workspace implementation or proof; `escalate_to_user`: irreconcilable user-requirement contradiction."},
            "explanation": s_opt("Required when resolution=probe_fixed — exact defect fixed in the Probe folder. Pass literal JSON null otherwise."),
            "question": s_opt("Required when resolution=escalate_to_user — plain-language user question. Pass literal JSON null otherwise."),
            "contradiction": s_opt("Required when resolution=escalate_to_user — exact requirement contradiction. Pass literal JSON null otherwise."),
            "guidance": s_opt("Required when resolution=reject_appeal — concrete diagnosis of why the Probe + Adapter are valid and what Executor must fix in workspace code. Pass literal JSON null otherwise."),
            "smoke_observed": {"type": ["object", "null"], "description": "Required when resolution=probe_fixed (for Probes with deterministic cases): map of `<case_id>` -> raw valid `observed` JSON covering >=1 deterministic case per distinct `action`. Pass literal JSON null otherwise."}
        }), &["resolution", "explanation", "question", "contradiction", "guidance", "smoke_observed"]),
    ]).clone()
}

pub fn executor_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            plan_tool_for(Entity::Executor),
            bash_tool(),
            mark_prunable_tool(),
            schedule_tool_def(false),
            ToolDefinition::function("submit_appeal", "Send an SBAR Escalation Appeal directly to the owning Probe's Specifier ONLY for genuine Probe defects or contradictions.", escalation_packet_schema()),
            done_tool("Finish execution after all Probes pass cleanly."),
        ];
        t.extend(parent_web_research_tools(false));
        t
    }).clone()
}

pub fn exploiter_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        plan_tool_for(Entity::Exploiter),
        bash_tool_desc("Run RO bash to test `mochi probe check`/`mochi probe run` or scratch experiments (workspace + Probe folder are RO)."),
        mark_prunable_tool(),
        td("report_false_output_accepted", "Report a detrimental loophole where `--check <case_id>` exits 0 on wrong, incomplete, or vacuous observed JSON (`Probe pass` while `Task fails`). Never submit valid output.", json!({
            "why_wrong": s("Exact user/brief violation and loophole class."),
            "case_id": s("Case ID from `public/` or `private/`."),
            "false_output_json": s("Raw wrong `observed` JSON string ONLY (do NOT wrap in `{case_id,payload,expected,observed}`).")
        }), &["why_wrong", "case_id", "false_output_json"]),
        td("report_broken_impl_accepted", "Report a detrimental loophole proving an unfixed baseline (`setup_command: null`) or broken/shortcutting/public-hardcoded workspace patch passes 100% of deterministic cases via Specifier's own `probes/<slug>/adapter` + `probe.rs` (`Probe pass` while `Task fails`).", json!({
            "why_wrong": s("Requirement violated by unfixed/shortcutting workspace or simulator Adapter."),
            "setup_command": s_opt("Broken/shortcutting patch shell command in throwaway workspace, or JSON null for unfixed baseline.")
        }), &["why_wrong", "setup_command"]),
        td("report_valid_output_rejected", "Report an over-constraint defect where `--check <case_id>` wrongly rejects genuinely valid observed JSON satisfying the Authoritative User Request (`Task passes` while `Probe fails`).", json!({
            "why_valid": s("Why this output satisfies the user request and why rejection is an invented constraint."),
            "case_id": s("Case ID from `public/` or `private/`."),
            "valid_output_json": s("Raw valid `observed` JSON string ONLY (do NOT wrap in `{case_id,payload,expected,observed}`).")
        }), &["why_valid", "case_id", "valid_output_json"]),
        td("finalize_probe", "Lock Probe ONLY after concrete checks confirm `Probe pass == Task pass` across `public/` and `private/`.", json!({
            "summary": s("Concrete attacks/valid-output checks tried and requirements covered (<=2000 chars).")
        }), &["summary"]),
    ]).clone()
}
