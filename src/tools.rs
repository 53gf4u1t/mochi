use crate::envelope::Entity;
use crate::openai_types::ToolDefinition;
use crate::protocol::{DELEGATION_PROBE_REQUIRED_KEYS, agent_plan_schema, delegation_packet_schema_for, delegation_probe_schema_properties, escalation_packet_schema};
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
        ToolDefinition::function("ask_project_fact", "Send a self-contained read-only factual question directly to ProjectFactAgent (returns evidence to Companion for User Q&A).", delegation_packet_schema_for(Entity::ProjectFactAgent)),
        td("commit_probe_plan", "Dispatch Probe Deliverable Briefs directly to isolated Specifier agents (who also receive the latest verbatim user request automatically—never read by User). Use the brief to contribute earlier-turn decisions, scope partition, workspace facts, interpretation notes, and task-wide user prohibitions.", json!({
            "upsert_probes": {"type": "array", "description": "JSON array (not a string) of Probe Deliverable Brief objects defining the finished, working end-state to verify.", "items": probe_plan_item_schema()},
            "remove_probes": {"type": "array", "items": {"type": "string"}, "description": "Retracted Probe stems to delete ([] if none)."},
            "prohibitions": {"type": "array", "items": {"type": "string"}, "description": "Task-wide explicit user-stated bans, do-not rules, or forbidden-source limits (auto-propagated to every Probe, Specifier, Exploiter, and Executor; pass [] if User stated no bans). Put positive functional invariants in each Probe's `requirements`, NOT here."},
            "summary": s("Concise summary of this Probe partition.")
        }), &["upsert_probes", "remove_probes", "prohibitions", "summary"]),
        ToolDefinition::function("manage_extension", "Send a self-contained extension task directly to SystemEnhancer to install, adapt, or fix Mochi skills, MCP servers, or plugins.", delegation_packet_schema_for(Entity::SystemEnhancer)),
        bash_tool_with_reason(
            "Run an offline read-only shell command strictly to read your own transcript or mandatory user-supplied input artifacts (never project source code).",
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
        Entity::Specifier => "before authoring your Probe folder or calling `publish_probe` (plan ONLY read-only recon/repro and Probe authoring—never workspace edits)",
        Entity::Exploiter => "before reporting loopholes or calling `finalize_probe` (plan ONLY read-only attacks and scratchpad Adapters—never workspace or Probe edits)",
        Entity::SystemEnhancer => "before editing extensions or calling `done`",
        _ => "before editing workspace files or calling `done`",
    };
    ToolDefinition::function(
        "plan",
        format!("Submit or revise your structured TOML execution plan (parallel batch DAG, hypotheses, pre-mortem, verification gate). Required on Turn 1 before other tools, and again after recon with observed `known_facts` {before}. Active prohibitions are stamped into your saved plan automatically."),
        agent_plan_schema(),
    )
}

pub(crate) fn mark_prunable_tool() -> ToolDefinition {
    td("mark_prunable", "Lazily tag finished, failed, or superseded `[cN]` outputs as prunable (KV-cache-safe—Mochi sweeps only when cache-optimal; batch with your next tool call right away for zero extra turns).", json!({
        "call_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Finished, failed, or superseded `[cN]` IDs or inclusive ranges (e.g. `[\"c1-c10\", \"c14\"]`)."},
        "note": s_opt("Exact durable facts to retain (paths, symbols, lines, values). Pass literal JSON null for dead ends (never \"None\").")
    }), &["call_ids", "note"])
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool_for(Entity::SystemEnhancer),
        bash_tool_desc("Run a sandboxed bash command strictly inside Mochi's extensions repo or scratchpads."),
        mark_prunable_tool(),
        done_tool("Finish the extension task after verifying and committing changes (or `no-op: <why>` when no reusable change is warranted)."),
    ];
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub fn specifier_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut t = vec![
            plan_tool_for(Entity::Specifier),
            bash_tool_desc("Run a read-only-workspace bash command (ONLY your assigned Probe folder, scratchpads, and /tmp are writable—never modify workspace files)."),
            mark_prunable_tool(),
            td("publish_probe", "Compile, validate `public/`/`private/` cases and purity, then publish this Probe folder revision (metadata and prohibitions are propagated automatically).", json!({
                "summary": s("Concise summary of this Probe revision and verified `mochi probe check` result.")
            }), &["summary"]),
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
        td("adjudicate_appeal", "Send final Appeal adjudication back to Executor (or escalate irreconcilable requirement conflicts to User); verify any Probe edit via `mochi probe check` first.", json!({
            "resolution": {"type": "string", "enum": ["probe_fixed", "reject_appeal", "escalate_to_user"], "description": "`probe_fixed`: ONLY after fixing a verified defect in the Probe `.rs` file; `reject_appeal`: Probe is valid and fault is in Executor's code, Adapter, or proof; `escalate_to_user`: irreconcilable user-requirement contradiction."},
            "explanation": s_opt("Required when resolution=probe_fixed — exact defect fixed in the Probe `.rs` file. Pass literal JSON null otherwise."),
            "question": s_opt("Required when resolution=escalate_to_user — plain-language user question. Pass literal JSON null otherwise."),
            "contradiction": s_opt("Required when resolution=escalate_to_user — exact requirement contradiction. Pass literal JSON null otherwise."),
            "guidance": s_opt("Required when resolution=reject_appeal — concrete diagnosis of why the Probe is valid and what Executor must fix in its code or Adapter. Pass literal JSON null otherwise.")
        }), &["resolution", "explanation", "question", "contradiction", "guidance"]),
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
        t.extend(parent_web_research_tools());
        t
    }).clone()
}

pub fn exploiter_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        plan_tool_for(Entity::Exploiter),
        bash_tool_desc("Run a sandboxed bash command to test weak checks or stage an honest Adapter in scratchpad (workspace and Probe folder are read-only)."),
        mark_prunable_tool(),
        td("report_false_output_accepted", "Report a detrimental loophole where Probe `--check <case_id>` mistakenly exits 0 on genuinely wrong, incomplete, contradictory, or vacuous observed output JSON (`Probe pass` while `Task fails`). Never submit valid output.", json!({
            "why_wrong": s("Exact Authoritative User Request or Deliverable Brief violation and loophole class in the false output."),
            "case_id": s("Case ID from `public/` or `private/` to test."),
            "false_output_json": s("Raw JSON string of the genuinely wrong, incomplete, or vacuous observed output that mistakenly passes `--check`.")
        }), &["why_wrong", "case_id", "false_output_json"]),
        td("report_broken_impl_accepted", "Report a detrimental loophole proving an unfixed baseline or broken/shortcutting workspace implementation (tested through an honest NDJSON Adapter) still passes all Probe checks (`Probe pass` while `Task fails`).", json!({
            "why_wrong": s("Exact requirement violated by the unfixed or shortcutting workspace implementation."),
            "adapter_path": s("Path to an honest executable/#! NDJSON Adapter in scratchpad or /tmp exercising the real workspace."),
            "setup_command": s_opt("Shell command applying a broken/shortcutting patch to the isolated workspace copy, or literal JSON null to test the unfixed baseline workspace.")
        }), &["why_wrong", "adapter_path", "setup_command"]),
        td("report_valid_output_rejected", "Report an over-constraint defect where Probe `--check <case_id>` wrongly rejects a genuinely valid observed output JSON that satisfies the Authoritative User Request (`Task passes` while `Probe fails`).", json!({
            "why_valid": s("Why this observed output satisfies the Authoritative User Request and why the Probe's rejection is an invented or contradictory constraint."),
            "case_id": s("Case ID from `public/` or `private/` that wrongly rejects this valid output."),
            "valid_output_json": s("Raw JSON string of a genuinely valid observed output satisfying the Authoritative User Request that `--check` wrongly rejects.")
        }), &["why_valid", "case_id", "valid_output_json"]),
        td("finalize_probe", "Lock this Probe ONLY after concrete checks confirm `Probe pass == Task pass` with no detrimental loopholes or false rejections remaining.", json!({
            "summary": s("Concrete attacks and valid-output checks tried, why each behaved correctly, and requirement classes covered (<=2000 chars).")
        }), &["summary"]),
    ]).clone()
}
