//! Minimal flat `strict: false` tool catalog (16 tools total across all 5 agents).

use crate::{openai_types::ToolDefinition, scheduler::schedule_tool_def, web_research::parent_web_research_tools};
use serde_json::{Value, json};
use std::sync::OnceLock;

fn str_t() -> Value { json!({"type": "string"}) }
fn bool_t() -> Value { json!({"type": "boolean"}) }
fn int_t() -> Value { json!({"type": "integer"}) }
fn td(name: &str, desc: &str, props: Value, req: &[&str]) -> ToolDefinition {
    ToolDefinition::function(name, desc, json!({"type": "object", "properties": props, "required": req}))
}

pub fn plan_tool() -> ToolDefinition {
    td("plan", "Write/update markdown plan (req Turn 1).", json!({"plan": str_t()}), &["plan"])
}

pub fn bash_tool(desc: &str) -> ToolDefinition {
    td("bash", desc, json!({"command": str_t(), "timeout_sec": int_t()}), &["command"])
}

pub fn mark_prunable_tool() -> ToolDefinition {
    td("mark_prunable", "Tag [cN] outputs prunable (e.g. [\"c1-c8\"]); opt note keeps facts.", json!({
        "call_ids": {"type": "array", "items": str_t()}, "note": str_t()
    }), &["call_ids"])
}

pub fn update_steps_tool() -> ToolDefinition {
    td("update_steps", "Update step checklist.", json!({
        "steps": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": str_t(), "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]}},
            "required": ["title", "status"]
        }}
    }), &["steps"])
}

pub fn done_tool(desc: &str) -> ToolDefinition {
    td("done", desc, json!({"summary": str_t()}), &[])
}

pub fn specifier_tools(headless: bool, web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool(),
        bash_tool("RO-workspace bash (probes/, scratch, /tmp RW; def 120s)."),
        mark_prunable_tool(),
    ];
    if !headless {
        t.push(td("ask_question", "Ask user one question with options.", json!({
            "question": str_t(), "options": {"type": "array", "items": str_t()},
            "multi_select": bool_t(), "note_prompt": str_t()
        }), &["question", "options"]));
    }
    t.extend([
        td("message_hardener", "Discuss Probe with Hardener (fresh/Probe; reset=true restarts).", json!({"message": str_t(), "reset": bool_t()}), &["message"]),
        td("publish_probe", "Validate & publish ONE Probe, spawning worktree Executor. stake 1-10 (def 5); smoke_observed: case_id->output.", json!({
            "probe_name": str_t(), "stake": int_t(), "smoke_observed": {"type": "object"}, "baseline_already_passing": bool_t()
        }), &["probe_name"]),
        td("remove_probe", "Cancel Executor, delete worktree and Probe.", json!({"probe_name": str_t()}), &["probe_name"]),
        td("message_executor", "Steer running or resume blocked Executor.", json!({"probe_name": str_t(), "message": str_t()}), &["probe_name", "message"]),
        td("check_status", "Inspect Executor/Hardener status and steps.", json!({"probe_name": str_t()}), &[]),
        td("manage_extension", "Delegate skill/MCP/plugin task to SystemEnhancer.", json!({"prompt": str_t()}), &["prompt"]),
        schedule_tool_def(),
    ]);
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub fn hardener_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![
        bash_tool("RO bash (probes/ RO, /tmp RW; def 120s)."),
        update_steps_tool(),
        mark_prunable_tool(),
    ]).clone()
}

pub fn executor_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool(),
        bash_tool("Worktree bash (def 120s)."),
        update_steps_tool(),
        mark_prunable_tool(),
        done_tool("Finish after all Probe cases pass (terse ASD-STE100)."),
        schedule_tool_def(),
    ];
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub fn system_enhancer_tools(web_enabled: bool) -> Vec<ToolDefinition> {
    let mut t = vec![
        plan_tool(),
        bash_tool("Extensions repo & scratch bash (def 120s)."),
        update_steps_tool(),
        mark_prunable_tool(),
        done_tool("Finish after verify & commit (or no-op: <why>)."),
    ];
    if web_enabled { t.extend(parent_web_research_tools()); }
    t
}

pub fn verdict_decider_tools() -> Vec<ToolDefinition> {
    static CACHE: OnceLock<Vec<ToolDefinition>> = OnceLock::new();
    CACHE.get_or_init(|| vec![td("decide_verdict", "Classify PASS or FAIL.", json!({
        "passed": bool_t(), "reasoning": str_t()
    }), &["passed", "reasoning"])]).clone()
}
