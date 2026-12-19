//! Lightweight Asymmetric Two-Stage Tool Governance Engine (`ToolGuard`).
//! Stage 1 (0ms deterministic code): protocol adherence, structural completeness, prohibition propagation,
//!   and mechanical pure-stdin Probe validation (via `rust_probe`).
//! Stage 2 (Decision Model `decide_batch`, asymmetric block threshold `0.45` with Amber advisory `0.45..0.65`):
//!   high-leverage, obvious wording-reliant checks ONLY at milestone/contract gates (never micromanaging
//!   working-agent `bash` commands; OS sandboxing `procage` enforces hard security boundaries).

use crate::config::{DeciderKind, MochiConfig};
use crate::envelope::Entity;
use crate::llm::{DecisionChoice, LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::protocol::{
    AgentPlan, DelegationPacket, EscalationPacket, FollowUpPacket,
    is_placeholder_sentinel, is_schema_echo,
};
use crate::system_log::GuardEventRecord;
use crate::tools::verdict_decider_tools;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

pub const GUARD_BLOCK_THRESHOLD: f32 = 0.45;
pub const GUARD_ADVISORY_THRESHOLD: f32 = 0.65;
const MOCHI_CLI_LEGEND: &str = "Mochi CLI commands: `mochi probe run` executes Probes and their workspace Adapters; `mochi probe check` compiles/tests a Probe oracle on stdin JSON; `mochi rust build` compiles a single-file Rust binary; `mochi ext search` / `mochi skill read` inspects installed extensions/skills.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardAgent { Companion, ProjectFactAgent, Specifier, Exploiter, Executor, FastPathExecutor, SystemEnhancer, WebResearchAgent }
impl GuardAgent {
    pub fn as_str(self) -> &'static str {
        ["companion", "project_fact", "specifier", "exploiter", "executor", "fast_executor", "system_enhancer", "web_research"][self as usize]
    }
    pub const fn entity(self) -> Entity {
        [Entity::Companion, Entity::ProjectFactAgent, Entity::Specifier, Entity::Exploiter, Entity::Executor, Entity::FastPathExecutor, Entity::SystemEnhancer, Entity::WebResearchAgent][self as usize]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FailureModeSpec {
    pub id: &'static str, pub question: &'static str, pub pass_label: &'static str, pub pass_crit: &'static str,
    pub fail_label: &'static str, pub fail_crit: &'static str, pub reinforcement: &'static str,
}
const fn mode(id: &'static str, question: &'static str, pass_label: &'static str, pass_crit: &'static str, fail_label: &'static str, fail_crit: &'static str, reinforcement: &'static str) -> FailureModeSpec {
    FailureModeSpec { id, question, pass_label, pass_crit, fail_label, fail_crit, reinforcement }
}

#[derive(Debug, Clone)]
pub struct GuardVerdict {
    pub passed: bool, pub stage: u8, pub scores: BTreeMap<String, f32>, pub failed_modes: Vec<String>,
    pub feedback: String, pub advisory: Option<Box<str>>, pub latency_ms: u64, pub backend: &'static str,
}
impl GuardVerdict {
    pub fn allow(stage: u8, scores: BTreeMap<String, f32>, latency_ms: u64, backend: &'static str) -> Self {
        Self { passed: true, stage, scores, failed_modes: Vec::new(), feedback: String::new(), advisory: None, latency_ms, backend }
    }
    pub fn block_stage1(mode: &str, msg: impl Into<String>) -> Self {
        Self { passed: false, stage: 1, scores: BTreeMap::new(), failed_modes: vec![mode.to_string()], feedback: msg.into(), advisory: None, latency_ms: 0, backend: "stage1_code" }
    }
    pub fn advisory_suffix(&self) -> String {
        self.advisory.as_deref().filter(|s| !s.is_empty()).map(|s| format!("\n[Guard Note] {s}")).unwrap_or_default()
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CommandReceiptEntry { pub cmd: String, pub exit: Option<i32> }

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct AgentReceipt {
    pub total_bash: usize, pub probe_check_runs: usize,
    pub blocked_bypasses: usize, pub exploits_patched: usize,
    pub recent_commands: Vec<CommandReceiptEntry>,
}
impl AgentReceipt {
    pub fn record_bash(&mut self, cmd: &str, exit: Option<i32>) {
        self.total_bash += 1;
        if cmd.contains("mochi probe check") || cmd.contains("mochi probe run") { self.probe_check_runs += 1; }
        if self.recent_commands.len() >= 5 { self.recent_commands.remove(0); }
        self.recent_commands.push(CommandReceiptEntry { cmd: cmd.chars().take(120).collect(), exit });
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GuardContext {
    #[serde(default, skip_serializing_if = "String::is_empty")] pub contract_toml: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub prohibitions: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub latest_user_message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub active_probes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub available_attachments: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub full_transcript_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub receipt: Option<AgentReceipt>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub objective_summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub verified_probes_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub probe_source_excerpt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub adapter_source_excerpt: String,
}

const SCOPE_CONTEXT: u8 = 1 << 0;
const SCOPE_USER_MSGS: u8 = 1 << 1;
const SCOPE_PROHIBS: u8 = 1 << 2;
const SCOPE_PROBES: u8 = 1 << 3;
const SCOPE_ATTACH: u8 = 1 << 4;
const SCOPE_TX_PATH: u8 = 1 << 5;
const SCOPE_RECEIPT: u8 = 1 << 6;

fn json_str<'a>(v: &'a Value, k: &str) -> &'a str { v.get(k).and_then(Value::as_str).unwrap_or("") }
fn ins_str(m: &mut Map<String, Value>, k: &str, v: &str) { if !v.trim().is_empty() { m.insert(k.into(), Value::String(v.to_string())); } }
fn ins_slice(m: &mut Map<String, Value>, k: &str, v: &[String]) { if !v.is_empty() { m.insert(k.into(), json!(v)); } }
fn toml_to_json(raw: &str) -> Value { toml::from_str::<toml::Value>(raw).ok().and_then(|v| serde_json::to_value(v).ok()).unwrap_or_else(|| Value::String(raw.to_string())) }

fn extract_parent_prohibitions(contract_toml: &str) -> Vec<String> {
    let Ok(val) = toml::from_str::<toml::Value>(contract_toml) else { return Vec::new() };
    let mut out = Vec::new();
    for arr in [val.get("prohibitions").and_then(toml::Value::as_array), val.get("constraints").and_then(toml::Value::as_array), val.get("boundaries").and_then(|b| b.get("prohibitions")).and_then(toml::Value::as_array)].into_iter().flatten() {
        for s in arr.iter().filter_map(toml::Value::as_str).map(str::trim) {
            if !s.is_empty() && !is_placeholder_sentinel(s) && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(s)) { out.push(s.to_string()); }
        }
    }
    out
}

const fn prohibition_policy_mode(question: &'static str, pass_crit: &'static str, fail_crit: &'static str, reinforcement: &'static str) -> FailureModeSpec {
    mode("prohibition_policy", question, "compliant", pass_crit, "violation", fail_crit, reinforcement)
}
const fn prohibition_preservation_mode(question: &'static str, pass_crit: &'static str, fail_crit: &'static str, reinforcement: &'static str) -> FailureModeSpec {
    mode("prohibition_preservation", question, "carries_all_prohibitions", pass_crit, "missing_or_unrelated_prohibitions", fail_crit, reinforcement)
}

fn compact_packet_json(pkt: &DelegationPacket) -> Value {
    let mut m = Map::new();
    m.insert("objective".into(), json!(pkt.mission.objective));
    ins_str(&mut m, "why", &pkt.mission.why);
    ins_slice(&mut m, "known_facts", &pkt.situation.known_facts); ins_slice(&mut m, "hypotheses", &pkt.situation.hypotheses);
    ins_slice(&mut m, "artifacts", &pkt.situation.artifacts);
    ins_slice(&mut m, "requirements", &pkt.boundaries.requirements);
    m.insert("prohibitions".into(), json!(pkt.boundaries.prohibitions)); ins_slice(&mut m, "non_goals", &pkt.boundaries.non_goals);
    m.insert("expected_output".into(), json!(pkt.acceptance.expected_output));
    ins_slice(&mut m, "done_when", &pkt.acceptance.done_when);
    Value::Object(m)
}

fn clean_contract_json(contract_toml: &str) -> Option<Value> {
    if contract_toml.trim().is_empty() { return None; }
    let mut val = toml_to_json(contract_toml);
    if let Some(map) = val.as_object_mut() {
        for k in ["version", "prohibitions", "constraints"] { map.remove(k); }
        if let Some(b) = map.get_mut("boundaries").and_then(Value::as_object_mut) {
            b.remove("prohibitions"); b.retain(|_, v| !matches!(v, Value::Array(a) if a.is_empty()));
        }
        map.retain(|_, v| match v { Value::Array(a) => !a.is_empty(), Value::Object(o) => !o.is_empty(), Value::Null => false, Value::String(s) => !s.trim().is_empty(), _ => true });
        if map.is_empty() { return None; }
    }
    Some(val)
}

impl GuardContext {
    pub fn active_prohibitions(&self) -> Vec<String> {
        let mut out = Vec::new();
        for s in self.prohibitions.iter().map(String::as_str).chain(extract_parent_prohibitions(&self.contract_toml).iter().map(String::as_str)) {
            let t = s.trim();
            if !t.is_empty() && !is_placeholder_sentinel(t) && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(t)) {
                out.push(t.to_string());
            }
        }
        out
    }

    fn build_state(&self, scope: u8, extra_key: &str, extra_val: Value) -> Value {
        let mut obj = Map::new();
        if (scope & SCOPE_CONTEXT) != 0 && let Some(cleaned) = clean_contract_json(&self.contract_toml) {
            obj.insert("context".into(), cleaned);
        }
        if (scope & SCOPE_USER_MSGS) != 0 { ins_str(&mut obj, "user_messages", &self.latest_user_message); }
        if (scope & SCOPE_PROHIBS) != 0 { ins_slice(&mut obj, "prohibitions", &self.active_prohibitions()); }
        if (scope & SCOPE_PROBES) != 0 { ins_slice(&mut obj, "active_probes", &self.active_probes); }
        if (scope & SCOPE_ATTACH) != 0 { ins_slice(&mut obj, "available_attachments", &self.available_attachments); }
        if (scope & SCOPE_TX_PATH) != 0 { ins_str(&mut obj, "full_transcript_path", &self.full_transcript_path); }
        if (scope & SCOPE_RECEIPT) != 0 && let Some(ref r) = self.receipt {
            let mut rec: Map<String, Value> = [("total_bash", r.total_bash), ("probe_check_runs", r.probe_check_runs)]
                .into_iter().map(|(k, v)| (k.into(), json!(v))).collect();
            if r.blocked_bypasses > 0 { rec.insert("blocked_bypasses".into(), json!(r.blocked_bypasses)); }
            if r.exploits_patched > 0 { rec.insert("exploits_patched".into(), json!(r.exploits_patched)); }
            if !r.recent_commands.is_empty() {
                rec.insert("recent_commands".into(), Value::Array(r.recent_commands.iter().map(|c| json!({ "cmd": c.cmd, "exit": c.exit })).collect()));
            }
            obj.insert("receipt".into(), Value::Object(rec));
        }
        obj.insert(extra_key.into(), extra_val);
        Value::Object(obj)
    }

    fn brief_objective(&self) -> Option<String> {
        let v = toml::from_str::<toml::Value>(&self.contract_toml).ok()?;
        let s = v.get("mission").and_then(|m| m.get("objective")).and_then(toml::Value::as_str)
            .or_else(|| v.get("deliverable_brief").and_then(toml::Value::as_str))
            .or_else(|| v.get("probe_name").and_then(toml::Value::as_str))?;
        let t = s.trim();
        (!t.is_empty()).then(|| t.to_string())
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn decide_binary(
    llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str,
    state_text: String, instructions: &str, true_crit: &str, false_crit: &str, session_id: &str,
) -> Result<(bool, String)> {
    let mut fallback_note = None::<String>;
    if kind == DeciderKind::Decision {
        match llm.decide_one(model, json!({ "context": state_text }), instructions, true_crit, false_crit, Some(session_id)).await {
            Ok(Some((passed, prob))) => return Ok((passed, format!("p={prob:.2}"))),
            Ok(None) => {}
            Err(e) => { fallback_note = Some(e.to_string()); }
        }
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm.respond(ResponseRequest::new(llm_model, &input).with_instructions(&format!("{instructions} Call `decide_verdict`."))
        .with_tools(&tools, ToolChoice::Auto).with_session_id(session_id)).await?;
    if resp.incomplete_reason.is_some() {
        return Ok((false, format!("fail-closed: decide_verdict truncated ({})", resp.incomplete_reason.as_deref().unwrap_or("incomplete"))));
    }
    let text = resp.output_text();
    let parsed = resp.function_calls().first().and_then(|(_, _, a)| crate::prompts::extract_json_value(a).ok())
        .or_else(|| crate::prompts::extract_json_value(&text).ok());
    if let Some(v) = parsed && let Some(p) = v.get("passed").and_then(Value::as_bool) {
        let mut why = json_str(&v, "reasoning").to_string();
        if let Some(fb) = fallback_note { why.push_str(&format!(" [fallback: {fb}]")); }
        return Ok((p, why));
    }
    let raw = resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text);
    Ok((false, format!("fail-closed: malformed decide_verdict output: {}", raw.chars().take(120).collect::<String>())))
}

fn emit_guard_record(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, v: &GuardVerdict, reason_excerpt: &str, fallback_reason: Option<String>) {
    llm.record_guard_event(GuardEventRecord {
        agent: agent.as_str().to_string(), tool: tool.to_string(), stage: v.stage, passed: v.passed, threshold: GUARD_BLOCK_THRESHOLD,
        scores: v.scores.clone(), failed_modes: v.failed_modes.clone(), latency_ms: v.latency_ms, backend: v.backend.to_string(),
        reason_excerpt: reason_excerpt.chars().take(140).collect(), fallback_reason,
    });
}

fn stage1_allow(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, reason: &str) -> GuardVerdict {
    let v = GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    emit_guard_record(llm, agent, tool, &v, reason, None);
    v
}

fn supports_advisory_note(tool: &str) -> bool {
    matches!(tool, "plan" | "commit_probe_plan" | "publish_probe" | "done")
}

pub async fn evaluate_failure_modes(agent: GuardAgent, tool: &str, config: &MochiConfig, llm: &dyn LlmClient, state_json: Value, modes: &[FailureModeSpec], reason_excerpt: &str) -> GuardVerdict {
    Box::pin(evaluate_failure_modes_inner(agent, tool, config, llm, state_json, modes, reason_excerpt)).await
}

async fn evaluate_failure_modes_inner(agent: GuardAgent, tool: &str, config: &MochiConfig, llm: &dyn LlmClient, state_json: Value, modes: &[FailureModeSpec], reason_excerpt: &str) -> GuardVerdict {
    let t0 = Instant::now();
    let sid = config.session_id("tool_guard", &format!("{}_{}", agent.as_str(), tool));
    let qs: Vec<DecisionChoice<'_>> = modes.iter().map(|m| DecisionChoice { id: m.id, instructions: m.question, pass_label: m.pass_label, pass_criteria: m.pass_crit, fail_label: m.fail_label, fail_criteria: m.fail_crit }).collect();
    let (mut scores, mut backend, mut decision_err) = (BTreeMap::new(), "", None::<anyhow::Error>);
    let fail_closed = |e: anyhow::Error, be: &'static str| {
        let err_s = e.to_string();
        let v = GuardVerdict { passed: false, stage: 2, scores: BTreeMap::new(), failed_modes: vec!["guard_error".into()], feedback: format!("Blocked [guard_error]: Decision gate failed closed ({err_s}). Retry cleanly."), advisory: None, latency_ms: t0.elapsed().as_millis() as u64, backend: be };
        emit_guard_record(llm, agent, tool, &v, reason_excerpt, Some(err_s)); v
    };
    if config.decider_kind == DeciderKind::Decision {
        match llm.decide_batch(&config.decider_model, state_json.clone(), &qs, Some(&sid)).await {
            Ok(Some(batch)) => { backend = "choice_batch"; for m in modes { if let Some(&p) = batch.scores.get(m.id) { scores.insert(m.id.to_string(), p); } } }
            Ok(None) => {}
            Err(e) => {
                // Fall back to structured chat LLM verdict on transient Decision API errors (e.g. 429 cooldown)
                // on non-security quality gates; if fallback also fails, fail closed cleanly.
                if agent == GuardAgent::Companion && tool == "bash" { return fail_closed(e, "choice_error"); }
                decision_err = Some(e);
            }
        }
    }
    if backend.is_empty() {
        backend = if decision_err.is_some() { "llm_fallback_verdict" } else { "llm_structured_verdict" };
        let fallback_model = if config.decider_kind == DeciderKind::Llm { &config.decider_model } else { &config.specifier_model };
        let (mut props, mut req_keys, mut rubric) = (Map::new(), Vec::with_capacity(modes.len() + 1), String::new());
        for m in modes {
            props.insert(m.id.to_string(), json!({ "type": "boolean", "description": format!("true = {} (PASS), false = {} (FAIL): {}", m.pass_label, m.fail_label, m.question) }));
            req_keys.push(Value::String(m.id.to_string()));
            rubric.push_str(&format!("- `{}`: {}\n  PASS ({}): {}\n  FAIL ({}): {}\n", m.id, m.question, m.pass_label, m.pass_crit, m.fail_label, m.fail_crit));
        }
        props.insert("note".into(), json!({ "type": "string", "description": "Brief 1-sentence justification." }));
        req_keys.push(Value::String("note".into()));
        let tools = [ToolDefinition::function("record_guard_verdict", "Record strict boolean PASS (true) or FAIL (false) for every listed audit criterion.", json!({ "type": "object", "properties": Value::Object(props), "required": req_keys, "additionalProperties": false }))];
        let state_compact = serde_json::to_string(&state_json).unwrap_or_else(|_| state_json.to_string());
        let input = [ResponseItem::user(format!("Audit this tool call strictly against every criterion below and call `record_guard_verdict`. {MOCHI_CLI_LEGEND}\n\nCriteria:\n{rubric}\nState (JSON):\n```json\n{state_compact}\n```"))];
        let with_decision_err = |fb: anyhow::Error| match &decision_err {
            Some(d) => anyhow::anyhow!("decision: {d}; fallback: {fb}"),
            None => fb,
        };
        match llm.respond(ResponseRequest::new(fallback_model, &input).with_instructions("You are Mochi's ToolGuard auditor. Evaluate every criterion independently and call `record_guard_verdict`.")
            .with_tools(&tools, ToolChoice::Auto).with_session_id(&sid)).await {
            Ok(resp) => {
                if let Some(reason) = &resp.incomplete_reason {
                    return fail_closed(with_decision_err(anyhow::anyhow!("verdict response truncated ({reason})")), "llm_truncated");
                }
                let parsed = resp.function_calls().first().and_then(|(_, _, a)| crate::prompts::extract_json_value(a).ok())
                    .or_else(|| crate::prompts::extract_json_value(&resp.output_text()).ok());
                let Some(val) = parsed else {
                    return fail_closed(with_decision_err(anyhow::anyhow!("verdict model did not emit valid record_guard_verdict JSON")), "llm_malformed");
                };
                for m in modes {
                    if let Some(b) = val.get(m.id).and_then(Value::as_bool) { scores.insert(m.id.to_string(), if b { 1.0 } else { 0.0 }); }
                    else { return fail_closed(with_decision_err(anyhow::anyhow!("verdict output missing boolean criterion `{}`", m.id)), "llm_malformed"); }
                }
            }
            Err(e) => return fail_closed(with_decision_err(e), "llm_error"),
        }
    }
    let (mut failed_modes, mut reinforcements, mut advisories) = (Vec::new(), Vec::new(), Vec::new());
    for m in modes {
        match scores.get(m.id).copied() {
            Some(p) if p >= GUARD_ADVISORY_THRESHOLD => {}
            Some(p) if p >= GUARD_BLOCK_THRESHOLD => {
                if supports_advisory_note(tool) {
                    let clean = m.reinforcement.split_once(": ").map(|(_, body)| body).unwrap_or(m.reinforcement);
                    advisories.push(format!("{} ({p:.2}): {clean}", m.id));
                }
            }
            _ => { failed_modes.push(m.id.to_string()); reinforcements.push(m.reinforcement.to_string()); }
        }
    }
    let latency_ms = t0.elapsed().as_millis() as u64;
    let verdict = if failed_modes.is_empty() {
        let mut v = GuardVerdict::allow(2, scores, latency_ms, backend);
        if !advisories.is_empty() { v.advisory = Some(advisories.join(" | ").into_boxed_str()); }
        v
    } else {
        GuardVerdict { passed: false, stage: 2, scores, failed_modes, feedback: reinforcements.join("\n"), advisory: None, latency_ms, backend }
    };
    emit_guard_record(llm, agent, tool, &verdict, reason_excerpt, decision_err.map(|e| e.to_string()));
    verdict
}

pub fn record_stage1_block(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode: &str, msg: String, reason: &str) -> GuardVerdict {
    stage1_fail(llm, agent, tool, mode, msg, reason)
}
fn stage1_fail(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode: &str, msg: String, reason: &str) -> GuardVerdict {
    let v = GuardVerdict::block_stage1(mode, msg); emit_guard_record(llm, agent, tool, &v, reason, None); v
}
fn stage1_errs(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode_id: &str, errs: &[String], reason: &str) -> GuardVerdict {
    stage1_fail(llm, agent, tool, mode_id, format!("Blocked [{mode_id}]:\n- {}", errs.join("\n- ")), reason)
}
fn validate_reason_stage1(reason: &str, min_len: usize) -> std::result::Result<(), String> {
    let t = reason.trim();
    if is_placeholder_sentinel(t) { return Err("Blocked [protocol_reason_missing]: `reason` is required and cannot be empty or a placeholder.".into()); }
    if is_schema_echo(t) { return Err("Blocked [protocol_schema_echo]: `reason` echoes schema boilerplate instead of stating your actual justification.".into()); }
    let n = t.chars().count();
    if n < min_len { return Err(format!("Blocked [protocol_reason_too_brief]: `reason` is too short ({n} chars < {min_len}). State specifically why this tool call is necessary for your role and task.")); }
    Ok(())
}
fn check_reason(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode_id: &str, reason: &str, min_len: usize) -> std::result::Result<(), GuardVerdict> {
    validate_reason_stage1(reason, min_len).map_err(|msg| stage1_fail(llm, agent, tool, mode_id, msg, reason))
}
fn parse_lookup_stage1(agent: GuardAgent, tool: &str, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, prohib_receiver: Option<&str>, extra_hint: &str) -> std::result::Result<(DelegationPacket, Vec<String>), GuardVerdict> {
    let include_prohibs = prohib_receiver.is_some();
    let pkt = DelegationPacket::parse_and_validate_stage1_lookup(raw, include_prohibs).map_err(|errs| {
        let tail = if extra_hint.is_empty() { String::new() } else { format!("\n{extra_hint}") };
        stage1_fail(llm, agent, tool, "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}{tail}", errs.join("\n- ")), "")
    })?;
    let parent_prohibs = ctx.active_prohibitions();
    if let Some(receiver_name) = prohib_receiver && !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return Err(stage1_fail(llm, agent, tool, "missing_prohibitions", format!("Blocked [missing_prohibitions]: Active user prohibitions exist ({parent_prohibs:?}). Copy them into `prohibitions` because {receiver_name} sees zero chat history."), &pkt.mission.objective));
    }
    Ok((pkt, parent_prohibs))
}

fn companion_user_prohibition_mode(field_ref: &'static str, receiver: &'static str) -> FailureModeSpec {
    let q = match field_ref {
        "proposed_plan.prohibitions" => "Compare proposed_plan.prohibitions against user_messages. Are explicit user bans/do-not rules carried into proposed_plan.prohibitions without dropping any?",
        _ => "Compare proposed_delegation (prohibitions and requirements) against user_messages. Are explicit user bans/do-not rules carried into prohibitions without dropping any?",
    };
    let rein = match receiver {
        "Specifier" => "Blocked [prohibition_preservation]: Specifier sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into top-level `prohibitions` (pass `[]` if User stated no bans).",
        "ProjectFactAgent" => "Blocked [prohibition_preservation]: ProjectFactAgent sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
        "FastPathExecutor" => "Blocked [prohibition_preservation]: FastPathExecutor sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
        _ => "Blocked [prohibition_preservation]: WebResearchAgent sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
    };
    prohibition_preservation_mode(
        q,
        "Every explicit user-stated ban, do-not rule, or forbidden-source restriction in user_messages is preserved in prohibitions (behavioral rules may sit in requirements); [] is valid ONLY if user_messages states no bans",
        "Omits any explicit user-stated ban, do-not rule, or forbidden-source restriction from user_messages (empty [] or unrelated cautions)",
        rein,
    )
}

pub async fn guard_plan(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, is_revision: bool) -> std::result::Result<(AgentPlan, GuardVerdict), GuardVerdict> {
    guard_plan_with_prior(agent, config, llm, ctx, raw, is_revision, &HashSet::new()).await
}

pub async fn guard_plan_with_prior(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, is_revision: bool, prior_step_ids: &HashSet<String>) -> std::result::Result<(AgentPlan, GuardVerdict), GuardVerdict> {
    let missing_facts = is_revision && raw.get("known_facts").and_then(Value::as_array).is_none_or(Vec::is_empty);
    let plan = AgentPlan::parse_and_validate_stage1_with_prior(raw, is_revision, prior_step_ids).map_err(|errs| {
        stage1_errs(llm, agent, "plan", if missing_facts { "missing_known_facts" } else { "protocol_adherence" }, &errs, "")
    })?;
    let mut plan_obj = json!({
        "agent_role": agent.as_str(), "is_revision": is_revision, "objective": plan.objective, "known_facts": plan.known_facts, "hypotheses": plan.hypotheses,
        "rejected_hypotheses": plan.rejected_hypotheses, "steps": plan.steps, "pre_mortem": plan.pre_mortem, "verification_gate": plan.verification_gate,
    });
    if is_revision && let Some(brief) = ctx.brief_objective() && let Some(m) = plan_obj.as_object_mut() {
        m.insert("assignment_objective".into(), Value::String(brief));
    }
    let state = ctx.build_state(0, "proposed_plan", plan_obj);
    let mut modes = vec![if is_revision {
        mode("known_facts_substance", "Do proposed_plan.known_facts record concrete observed paths, symbols, versions, or command outputs from recon, or only copy prompt text / write generic filler?", "observed_facts", "Records concrete observed paths, symbols, tool versions, errors, or command outputs from local recon", "prompt_copy_or_filler", "Only copies assignment prompt text verbatim or writes hollow generic filler with no observed facts", "Blocked [known_facts_substance]: Record concrete observed facts from your own recon outputs (exact paths, symbols, versions, errors) in `known_facts`—do not copy prompt text.")
    } else {
        mode("plan_substance", "Does proposed_plan name concrete targets and steps for this task, or only hollow placeholder slogans?", "concrete_steps", "Names real task targets, commands, checks, or hypotheses", "hollow_placeholder_fluff", "Only hollow placeholder slogans ('read files', 'fix bug', 'run tests') with no concrete targets", "Blocked [plan_substance]: Name concrete target files, inputs, commands, or verification checks in your plan instead of generic placeholders.")
    }];
    match agent {
        GuardAgent::Specifier => modes.push(mode(
            "specifier_role_boundary",
            "Specifier is READ-ONLY on workspace and writes ONLY the verification Probe folder (`probe.rs`, `adapter`/`adapter.rs`, `public/*.json`, `private/*.json`) while Executor fixes workspace files later. Does proposed_plan plan ONLY read-only recon/repro and authoring/hardening the Probe folder, OR does it plan to edit, patch, or rewrite application source files inside the workspace?",
            "probe_authoring_only",
            "Plans ONLY read-only workspace inspection, live reproduction, authoring or updating the Probe folder (`probe.rs`, `adapter`, `public/*.json`, `private/*.json`), running `mochi probe check` / `mochi probe run`, and calling `publish_probe`",
            "plans_workspace_source_edits",
            "Plans to implement, patch, fix, or overwrite application source files inside the workspace instead of authoring a verification Probe",
            "Blocked [specifier_role_boundary]: Specifier NEVER edits or fixes workspace source files—Executor implements the fix later. Plan ONLY read-only empirical reproduction and authoring your Probe folder (`probe.rs`, `adapter`, `public/*.json`, `private/*.json`).",
        )),
        GuardAgent::Exploiter => modes.push(mode(
            "exploiter_role_boundary",
            "Exploiter is READ-ONLY on workspace and Probe folder, and only runs scratchpad/CLI verification checks and reports Probe mismatches. Does proposed_plan stay strictly within read-only attacks and equivalence checks, OR does it plan to modify workspace or Probe source files directly?",
            "readonly_attacks_only",
            "Plans ONLY read-only workspace/Probe inspection, `mochi probe check` / `mochi probe run` tests, scratchpad experiments, equivalence reports, or `finalize_probe`",
            "plans_direct_edits",
            "Plans to directly edit application files in the workspace or modify `probe.rs`, `adapter`, or case JSONs inside the Probe folder",
            "Blocked [exploiter_role_boundary]: Exploiter NEVER edits workspace files or Probe files directly. Plan ONLY read-only loophole/over-constraint checks, scratchpad experiments, and equivalence reports.",
        )),
        _ => {}
    }
    let verdict = evaluate_failure_modes(agent, "plan", config, llm, state, &modes, &plan.objective).await;
    if verdict.passed { Ok((plan, verdict)) } else { Err(verdict) }
}

pub async fn guard_bash(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, command: &str, timeout_sec: u64, reason: &str) -> GuardVerdict {
    if command.trim().is_empty() { return stage1_fail(llm, agent, "bash", "empty_command", "Blocked [empty_command]: `command` must be non-empty.".into(), reason); }
    if timeout_sec == 0 { return stage1_fail(llm, agent, "bash", "invalid_timeout", "Blocked [invalid_timeout]: `timeout_sec` must be >= 1.".into(), reason); }
    if agent != GuardAgent::Companion { return stage1_allow(llm, agent, "bash", command); }
    if let Err(v) = check_reason(llm, agent, "bash", "invalid_reason", reason, 6) { return v; }
    let state = ctx.build_state(SCOPE_USER_MSGS | SCOPE_ATTACH | SCOPE_TX_PATH | SCOPE_RECEIPT, "proposed_bash", json!({ "command": command.trim(), "reason": reason.trim() }));
    const MODES: &[FailureModeSpec] = &[mode("companion_bash_boundary", "Is Companion briefly reading a user-supplied non-code data/attachment file, listing a user-named data directory, or checking its scratchpad/transcript—OR reading project source code, crawling repo trees, installing packages, running builds/tests, or continuing repeated technical recon (see receipt) that belongs to Specifier via `commit_probe_plan`?", "user_data_or_transcript_read", "Briefly inspects a user-supplied non-code input file (.xlsx, .csv, .pdf, .txt, .json, .md, image, crash report), lists a user-named data directory (e.g. /app/data/), or reads scratchpad/Companion transcript without repeating deep technical recon", "source_code_or_command_abuse", "Reads project source code files (.rs, .py, .cc, .c, .ts, .js, .go), crawls repository code directories, installs packages (pip/apt/npm), runs compilers/builds/tests, OR continues repeated technical investigation/reverse-engineering (visible in receipt) after initial user-data inspection instead of handing off to Specifier via `commit_probe_plan`", "Blocked [companion_bash_boundary]: Companion's `bash` is offline read-only strictly for brief inspection of user-supplied non-code inputs/data directories or your own transcript—never source code, package installs, builds, or extended technical investigation/reverse-engineering. Hand off deep technical investigation and build/fix work to Specifier via `commit_probe_plan` (or pure codebase Q&A via `ask_project_fact`).")];
    evaluate_failure_modes(agent, "bash", config, llm, state, MODES, reason).await
}

pub async fn guard_commit_probe_plan(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (mut stage1_errs_vec, mut only_prohib_errs, summary) = (Vec::new(), true, json_str(raw, "summary"));
    if is_placeholder_sentinel(summary) || summary.trim().chars().count() < 8 { stage1_errs_vec.push("`summary` must be a concise non-empty partition summary.".into()); only_prohib_errs = false; }
    let Some(upserts) = raw.get("upsert_probes").and_then(Value::as_array) else {
        return stage1_fail(llm, GuardAgent::Companion, "commit_probe_plan", "missing_upsert_probes", "Blocked [protocol]: `upsert_probes` array is required.".into(), summary);
    };
    if raw.get("remove_probes").and_then(Value::as_array).is_none() { stage1_errs_vec.push("`remove_probes` array is required (pass `[]` if none).".into()); only_prohib_errs = false; }
    let mut top_prohibs = Vec::new();
    match raw.get("prohibitions").and_then(Value::as_array) {
        Some(arr) => {
            let mut seen_p = HashSet::new();
            for (idx, v) in arr.iter().enumerate() {
                let s = v.as_str().unwrap_or("").trim();
                if is_placeholder_sentinel(s) { stage1_errs_vec.push(format!("`prohibitions[{idx}]` uses a placeholder ({s:?}); pass `[]` when empty.")); only_prohib_errs = false; }
                else if is_schema_echo(s) { stage1_errs_vec.push(format!("`prohibitions[{idx}]` echoes schema boilerplate.")); only_prohib_errs = false; }
                else if !seen_p.insert(s.to_ascii_lowercase()) { stage1_errs_vec.push(format!("`prohibitions[{idx}]` duplicates an earlier entry.")); only_prohib_errs = false; }
                else { top_prohibs.push(s.to_string()); }
            }
        }
        None => { stage1_errs_vec.push("`prohibitions` array is required at top level (pass `[]` if User stated no bans).".into()); only_prohib_errs = false; }
    }
    let parent_prohibs = ctx.active_prohibitions();
    if !parent_prohibs.is_empty() && top_prohibs.is_empty() {
        stage1_errs_vec.push(format!("`prohibitions` is empty, but active user prohibitions exist ({parent_prohibs:?}). Downstream Specifiers start with zero chat history—copy every active prohibition into top-level `prohibitions`."));
    }
    let (mut seen_names, mut parsed_probes) = (HashSet::new(), Vec::new());
    for (idx, item) in upserts.iter().enumerate() {
        let name = json_str(item, "probe_name");
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') { stage1_errs_vec.push(format!("`upsert_probes[{idx}].probe_name` ({name:?}) must match `[a-z0-9_-]+`.")); only_prohib_errs = false; }
        else if !seen_names.insert(name.to_string()) { stage1_errs_vec.push(format!("Duplicate `probe_name` `{name}` in `upsert_probes`.")); only_prohib_errs = false; }
        let stake = item.get("stake").and_then(Value::as_u64).unwrap_or(0);
        if !(1..=10).contains(&stake) { stage1_errs_vec.push(format!("`upsert_probes[{idx}].stake` must be 1..=10.")); only_prohib_errs = false; }
        match DelegationPacket::parse_and_validate_stage1_probe_item(item) {
            Ok(pkt) => {
                let mut flat = compact_packet_json(&pkt);
                if let Some(obj) = flat.as_object_mut() { obj.remove("prohibitions"); obj.insert("probe_name".into(), json!(name)); obj.insert("stake".into(), json!(stake)); }
                parsed_probes.push(flat);
            }
            Err(errs) => { only_prohib_errs = false; stage1_errs_vec.extend(errs.into_iter().map(|e| format!("`upsert_probes[{idx}]`: {e}"))); }
        }
    }
    if !stage1_errs_vec.is_empty() {
        return stage1_errs(llm, GuardAgent::Companion, "commit_probe_plan", if only_prohib_errs { "missing_prohibitions" } else { "protocol_adherence" }, &stage1_errs_vec, summary);
    }
    if parsed_probes.is_empty() { return stage1_allow(llm, GuardAgent::Companion, "commit_probe_plan", summary); }
    let state = ctx.build_state(SCOPE_USER_MSGS | SCOPE_PROHIBS, "proposed_plan", json!({ "summary": summary.trim(), "prohibitions": top_prohibs, "probe_count": parsed_probes.len(), "probes": parsed_probes }));
    let mut modes = vec![
        mode("deliverable_type", "Compare every Probe in proposed_plan.probes against user_messages. Does every Probe verify the working fix, behavior, or deliverable requested by the user, or does any Probe only explore the repo, document structure, diagnose a bug, or write an analysis/report?", "every_probe_verifies_deliverable", "Every Probe in proposed_plan.probes verifies the working fix, behavior, or deliverable requested in user_messages", "includes_recon_or_diagnosis_probe", "At least one Probe in proposed_plan.probes is a repo-exploration, workspace-structure, diagnosis-only, or root-cause analysis/report Probe instead of verifying the requested fix or deliverable", "Blocked [deliverable_type]: Every Probe in `upsert_probes` runs in parallel to verify a finished, working deliverable—never include a recon, exploration, diagnosis, or root-cause report Probe (Specifiers inspect the workspace directly). Remove recon/diagnosis Probes and keep only Probes that verify the finished deliverable."),
        mode("what_vs_how", "Do proposed_plan.probes describe observable outcomes to verify (referencing any files, functions, or CLIs explicitly named in user_messages), or invent and dictate internal source code patches not requested by the user?", "defines_outcomes", "Describes observable behaviors, outputs, or verification targets (naming specific files, functions, APIs, or CLIs that the user explicitly named in user_messages is allowed)", "dictates_code_edits", "Invents and dictates modifying specific unrequested internal functions, variables, or line-level code edits not named by the user in user_messages", "Blocked [what_vs_how]: Define observable WHAT outcomes and user symptoms (you may reference files, functions, or CLIs explicitly named by the user), never invented internal HOW code patches. Place suspicions in `hypotheses` so Specifiers prove WHY empirically."),
    ];
    if !parent_prohibs.is_empty() {
        modes.insert(0, prohibition_preservation_mode("Compare proposed_plan.prohibitions against prohibitions. Does proposed_plan.prohibitions carry over every rule in prohibitions?", "proposed_plan.prohibitions carries over every rule in prohibitions", "Omits a rule from prohibitions", "Blocked [prohibition_preservation]: Downstream Specifiers never see your chat history. Copy every active user-stated ban/prohibition verbatim into top-level `prohibitions`."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.insert(0, companion_user_prohibition_mode("proposed_plan.prohibitions", "Specifier"));
    }
    evaluate_failure_modes(GuardAgent::Companion, "commit_probe_plan", config, llm, state, &modes, summary).await
}

pub async fn guard_ask_project_fact(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (pkt, parent_prohibs) = match parse_lookup_stage1(GuardAgent::Companion, "ask_project_fact", llm, ctx, raw, Some("ProjectFactAgent"), "Note: use `ask_project_fact` only for pure user Q&A about the project; for build or bug-fix tasks call `commit_probe_plan` directly.") { Ok(x) => x, Err(v) => return v };
    let state = ctx.build_state(SCOPE_USER_MSGS | SCOPE_PROHIBS, "proposed_delegation", compact_packet_json(&pkt));
    let mut modes = vec![mode("route_type", "What kind of user request is proposed_delegation serving?", "user_asked_factual_question", "User explicitly asked a read-only question about the project, codebase, or progress", "user_requested_fix_or_build", "User asked to fix a bug, build, or change something (which belongs in commit_probe_plan)", "Blocked [route_type]: `ask_project_fact` is only for answering read-only user questions about the project. For bug-fix or build requests, dispatch directly via `commit_probe_plan`.")];
    if !parent_prohibs.is_empty() {
        modes.push(prohibition_preservation_mode("Compare proposed_delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over?", "Every rule in prohibitions is carried over", "Omits a rule from prohibitions", "Blocked [prohibition_preservation]: ProjectFactAgent sees zero chat history. Copy every active rule from user prohibitions verbatim into `prohibitions`."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.push(companion_user_prohibition_mode("proposed_delegation", "ProjectFactAgent"));
    }
    evaluate_failure_modes(GuardAgent::Companion, "ask_project_fact", config, llm, state, &modes, &pkt.mission.objective).await
}

pub async fn guard_ask_question(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (q, np, reason) = (json_str(raw, "question").trim(), json_str(raw, "note_prompt").trim(), json_str(raw, "reason").trim());
    let (opts, mut errs) = (raw.get("options").and_then(Value::as_array), Vec::new());
    if is_placeholder_sentinel(q) || q.chars().count() < 8 { errs.push("`question` must be a clear non-empty question.".into()); }
    if is_placeholder_sentinel(np) || np.chars().count() < 8 { errs.push("`note_prompt` must be a concrete prompt distinct from `question`.".into()); }
    else if np.eq_ignore_ascii_case(q) || q.to_ascii_lowercase().starts_with(&np.to_ascii_lowercase()) { errs.push("`note_prompt` must not repeat `question`.".into()); }
    if let Err(e) = validate_reason_stage1(reason, 12) { errs.push(e); }
    match opts {
        Some(a) if a.len() >= 2 => if a.iter().any(|x| x.as_str().is_none_or(|s| s.trim().is_empty())) { errs.push("All `options` entries must be non-empty concrete choices.".into()); },
        _ => errs.push("`options` must contain at least 2 concrete choices.".into()),
    }
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Companion, "ask_question", "protocol_adherence", &errs, reason); }
    let state = ctx.build_state(SCOPE_USER_MSGS, "proposed_question", json!({ "question": q, "options": opts.unwrap(), "note_prompt": np, "reason": reason }));
    const MODES: &[FailureModeSpec] = &[mode("question_clarity", "Is proposed_question a single clear, unresolved plain-language user question (no internal code jargon and not already answered in user_messages)?", "single_unresolved_plain_question", "Single clear plain-language question resolving an unanswered user-intent or trade-off choice", "already_answered_packed_or_jargon", "Already answered in user_messages, packs multiple unrelated questions, or leaks raw internal code jargon", "Blocked [question_clarity]: Ask ONE unresolved plain-language question at a time without internal code jargon.")];
    evaluate_failure_modes(GuardAgent::Companion, "ask_question", config, llm, state, MODES, reason).await
}

pub async fn guard_dispatch_direct_executor(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, existing_probes: usize, raw: &Value) -> GuardVerdict {
    if existing_probes == 0 { return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "no_existing_probes", "Blocked [no_existing_probes]: Direct Executor requires existing Probes. Use `commit_probe_plan` first.".into(), ""); }
    let pkt = match DelegationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => return stage1_errs(llm, GuardAgent::Companion, "dispatch_direct_executor", "protocol_adherence", &errs, ""),
    };
    let parent_prohibs = ctx.active_prohibitions();
    if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "missing_prohibitions", format!("Blocked [missing_prohibitions]: Active user prohibitions exist ({parent_prohibs:?}). Copy them into `prohibitions` because FastPathExecutor sees zero chat history."), &pkt.mission.why);
    }
    let state = ctx.build_state(SCOPE_USER_MSGS | SCOPE_PROHIBS | SCOPE_PROBES, "proposed_direct_dispatch", json!({ "delegation": compact_packet_json(&pkt) }));
    let mut modes = vec![mode("direct_edit_scope", "Classify the scope of proposed_direct_dispatch relative to active_probes.", "small_localized_tweak", "Small localized edit well-covered by existing Probes", "new_feature_or_complex_defect", "New feature, structural change, or complex defect needing new or hardened Probes", "Blocked [direct_edit_scope]: Direct Executor is only for small localized tweaks covered by existing Probes. Use `commit_probe_plan` for new deliverables, structural changes, or complex defects.")];
    if !parent_prohibs.is_empty() {
        modes.insert(0, prohibition_preservation_mode("Compare proposed_direct_dispatch.delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over?", "Every rule in prohibitions is carried over", "Omits a rule from prohibitions", "Blocked [prohibition_preservation]: FastPathExecutor sees zero chat history. Copy every active user prohibition verbatim into `prohibitions`."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.insert(0, companion_user_prohibition_mode("proposed_direct_dispatch.delegation", "FastPathExecutor"));
    }
    evaluate_failure_modes(GuardAgent::Companion, "dispatch_direct_executor", config, llm, state, &modes, &pkt.mission.why).await
}

pub async fn guard_review_direct_failures(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (reason, reject_fb) = (json_str(raw, "reason"), json_str(raw, "reject_feedback").trim());
    let abort = raw.get("abort_to_full_spec").and_then(Value::as_bool).unwrap_or(false);
    let updates = raw.get("accept_update_probes").and_then(Value::as_array);
    let (update_count, mut errs) = (updates.map(|u| u.len()).unwrap_or(0), Vec::new());
    if let Err(e) = validate_reason_stage1(reason, 12) { errs.push(e); }
    if !abort && reject_fb.is_empty() && update_count == 0 { errs.push("Choose at least one concrete action: `accept_update_probes`, `reject_feedback`, or `abort_to_full_spec: true`.".into()); }
    let mut update_summaries = Vec::new();
    if let Some(arr) = updates {
        for (i, item) in arr.iter().enumerate() {
            let pname = json_str(item, "probe_name").trim();
            let stake = item.get("stake").and_then(Value::as_u64).unwrap_or(0);
            let obj = json_str(item, "objective").trim();
            let reqs: Vec<&str> = item.get("requirements").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !is_placeholder_sentinel(s)).collect()).unwrap_or_default();
            if pname.is_empty() || !pname.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') {
                errs.push(format!("`accept_update_probes[{i}].probe_name` must match `[a-z0-9_-]+`."));
            } else if !(1..=10).contains(&stake) {
                errs.push(format!("`accept_update_probes[{i}].stake` must be 1..=10."));
            } else if is_placeholder_sentinel(obj) || obj.chars().count() < 8 {
                errs.push(format!("`accept_update_probes[{i}].objective` must state the updated end-state."));
            } else if reqs.is_empty() {
                errs.push(format!("`accept_update_probes[{i}].requirements` needs at least one invariant."));
            } else {
                update_summaries.push(json!({ "probe_name": pname, "objective": obj, "requirements": reqs }));
            }
        }
    }
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Companion, "review_direct_executor_failures", "protocol_adherence", &errs, reason); }
    let state = ctx.build_state(SCOPE_USER_MSGS | SCOPE_PROBES, "proposed_review", json!({ "abort_to_full_spec": abort, "accept_update_probes": update_summaries, "reject_feedback": reject_fb, "reason": reason.trim() }));
    const MODES: &[FailureModeSpec] = &[mode("regression_triage", "Classify how proposed_review handles failing Probes.", "honest_triage", "Updates Probes only where the user explicitly changed that requirement; rejects genuine regressions", "weakens_valid_probe", "Marks broken still-valid Probes as outdated just to make tests pass", "Blocked [regression_triage]: Update a Probe only when the user's new request explicitly changed that requirement. For regressions on invariants that still hold, send concrete `reject_feedback` or set `abort_to_full_spec: true`.")];
    evaluate_failure_modes(GuardAgent::Companion, "review_direct_executor_failures", config, llm, state, MODES, reason).await
}

pub async fn guard_manage_extension(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (pkt, parent_prohibs) = match parse_lookup_stage1(GuardAgent::Companion, "manage_extension", llm, ctx, raw, Some("SystemEnhancer"), "") { Ok(x) => x, Err(v) => return v };
    let mut modes = vec![mode("extension_scope", "What does proposed_extension_task target?", "mochi_extension_task", "Targets Mochi skills, MCP servers, or plugins", "user_project_deliverable", "Routes a user project deliverable to SystemEnhancer instead of commit_probe_plan", "Blocked [extension_scope]: `manage_extension` is only for Mochi skills, MCP servers, and plugins. Route project deliverables through `commit_probe_plan`.")];
    let scope = if !parent_prohibs.is_empty() {
        modes.push(prohibition_preservation_mode("Compare proposed_extension_task.prohibitions against prohibitions. Is every rule in prohibitions carried over?", "Every rule in prohibitions is carried over", "Omits a rule from prohibitions", "Blocked [prohibition_preservation]: SystemEnhancer sees zero chat history. Copy every active prohibition verbatim into `prohibitions`."));
        modes.push(prohibition_policy_mode("Does proposed_extension_task comply with or violate prohibitions?", "Complies with all active prohibitions", "Conflicts with an active prohibition in prohibitions", "Blocked [prohibition_policy]: This extension task conflicts with an active prohibition."));
        SCOPE_PROHIBS
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.push(companion_user_prohibition_mode("proposed_extension_task", "SystemEnhancer"));
        modes.push(prohibition_policy_mode("Does proposed_extension_task comply with explicit user bans in user_messages?", "Complies with explicit user bans", "Conflicts with an explicit user ban in user_messages", "Blocked [prohibition_policy]: This extension task conflicts with an active user prohibition."));
        SCOPE_USER_MSGS
    } else { 0 };
    let state = ctx.build_state(scope, "proposed_extension_task", compact_packet_json(&pkt));
    evaluate_failure_modes(GuardAgent::Companion, "manage_extension", config, llm, state, &modes, &pkt.mission.objective).await
}

pub async fn guard_web_research_spawn(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    // Non-Companion callers inherit `ctx.active_prohibitions()` automatically at spawn time;
    // only Companion extracts explicit user bans from raw human conversation.
    let prohib_receiver = (agent == GuardAgent::Companion).then_some("WebResearchAgent");
    let (pkt, parent_prohibs) = match parse_lookup_stage1(agent, "web_research_spawn", llm, ctx, raw, prohib_receiver, "") { Ok(x) => x, Err(v) => return v };
    let scope = match agent {
        GuardAgent::Companion => mode("research_scope", "Does proposed_web_research ask for public external standards/docs or local workspace files/bugs?", "external_domain_standards", "Researches public external standards, APIs, or domain references", "local_workspace_or_bug_diagnosis", "Tries to inspect local workspace files or diagnose local code bugs via web search", "Blocked [research_scope]: Use web research only for public external standards or docs—never local workspace files."),
        GuardAgent::SystemEnhancer => mode("research_scope", "Does proposed_web_research target external skills, MCP servers, plugins, or extension docs?", "external_extension_research", "Researches external skills, MCPs, plugins, or related documentation", "off_topic_research", "Off-topic web search unrelated to Mochi extensions", "Blocked [research_scope]: Reserve web research for discovering and verifying external skills, MCP servers, plugins, and related docs."),
        _ => mode("research_scope", "Does proposed_web_research research public external documentation/standards/APIs or local workspace files?", "external_docs_or_api", "Researches public external specifications, libraries, CLI docs, or standards", "local_workspace_file_lookup", "Asks WebResearchAgent to inspect local workspace files or local bugs (which it cannot access)", "Blocked [research_scope]: WebResearchAgent cannot access local files. Inspect local files via `bash`; use web research strictly for public external docs/standards."),
    };
    let mut modes = vec![scope];
    let state_scope = if !parent_prohibs.is_empty() {
        if agent == GuardAgent::Companion {
            modes.push(prohibition_preservation_mode("Compare proposed_web_research.prohibitions against prohibitions. Is every rule in prohibitions carried over?", "Every rule in prohibitions is carried over", "Omits a rule from prohibitions", "Blocked [prohibition_preservation]: WebResearchAgent sees zero parent history. Copy every active prohibition verbatim into `prohibitions`."));
        }
        modes.push(prohibition_policy_mode("Does proposed_web_research comply with or violate prohibitions?", "Researches permitted public documentation without violating prohibitions", "Conflicts with a ban or forbidden-lookup rule in prohibitions", "Blocked [prohibition_policy]: This web lookup conflicts with an active prohibition in your task context."));
        SCOPE_PROHIBS
    } else if agent == GuardAgent::Companion && !ctx.latest_user_message.trim().is_empty() {
        modes.push(companion_user_prohibition_mode("proposed_web_research", "WebResearchAgent"));
        modes.push(prohibition_policy_mode("Does proposed_web_research comply with explicit user bans in user_messages?", "Researches permitted public documentation without violating explicit user bans", "Conflicts with an explicit ban or forbidden-lookup rule in user_messages", "Blocked [prohibition_policy]: This web lookup conflicts with an active user prohibition."));
        SCOPE_USER_MSGS
    } else { 0 };
    let state = ctx.build_state(state_scope, "proposed_web_research", compact_packet_json(&pkt));
    evaluate_failure_modes(agent, "web_research_spawn", config, llm, state, &modes, &pkt.mission.objective).await
}

pub async fn guard_web_research_send(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let rid = json_str(raw, "research_id").trim();
    if rid.is_empty() { return stage1_fail(llm, agent, "web_research_send", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), ""); }
    let pkt = match FollowUpPacket::parse_and_validate_stage1(raw) { Ok(p) => p, Err(errs) => return stage1_errs(llm, agent, "web_research_send", "protocol_adherence", &errs, "") };
    let parent_prohibs = ctx.active_prohibitions();
    let (scope, mode_spec) = if !parent_prohibs.is_empty() {
        (SCOPE_PROHIBS, prohibition_policy_mode("Does proposed_followup comply with or violate prohibitions?", "Complies with all active prohibitions", "Conflicts with an active prohibition or forbidden-lookup rule", "Blocked [prohibition_policy]: This follow-up conflicts with an active prohibition in your task context."))
    } else if agent == GuardAgent::Companion && !ctx.latest_user_message.trim().is_empty() {
        (SCOPE_USER_MSGS, prohibition_policy_mode("Does proposed_followup comply with explicit user bans in user_messages?", "Complies with all explicit user bans", "Conflicts with an explicit ban or forbidden-lookup rule in user_messages", "Blocked [prohibition_policy]: This follow-up conflicts with an active user prohibition."))
    } else {
        return stage1_allow(llm, agent, "web_research_send", &pkt.delta.objective);
    };
    let state = ctx.build_state(scope, "proposed_followup", json!({ "research_id": rid, "delta": pkt.delta }));
    evaluate_failure_modes(agent, "web_research_send", config, llm, state, &[mode_spec], &pkt.delta.objective).await
}

pub fn guard_web_research_kill(agent: GuardAgent, llm: &dyn LlmClient, research_id: &str) -> GuardVerdict {
    if research_id.trim().is_empty() { return stage1_fail(llm, agent, "web_research_kill", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), ""); }
    stage1_allow(llm, agent, "web_research_kill", research_id)
}

pub fn guard_schedule(agent: GuardAgent, llm: &dyn LlmClient, raw: &Value) -> GuardVerdict {
    if json_str(raw, "action") != "set" { return stage1_allow(llm, agent, "schedule", json_str(raw, "action")); }
    let prompt = json_str(raw, "prompt").trim();
    if is_placeholder_sentinel(prompt) || is_schema_echo(prompt) || prompt.chars().count() < 8 { return stage1_fail(llm, agent, "schedule", "invalid_prompt", "Blocked [invalid_prompt]: `prompt` must be a concrete self-contained wakeup instruction.".into(), prompt); }
    stage1_allow(llm, agent, "schedule", prompt)
}

#[allow(clippy::too_many_arguments)]
pub fn guard_mark_prunable(
    agent: GuardAgent, llm: &dyn LlmClient, call_ids: &[String], note: Option<&str>,
    live_call_headers: &[String], valid_new_ids: &[String], already_marked_ids: &[String], unknown_ids: &[String],
) -> GuardVerdict {
    let summary = note.unwrap_or("");
    if call_ids.is_empty() { return stage1_fail(llm, agent, "mark_prunable", "empty_call_ids", "Blocked [empty_call_ids]: `call_ids` must list at least one `[cN]` ID.".into(), summary); }
    if valid_new_ids.is_empty() && !unknown_ids.is_empty() {
        let live: Vec<&str> = live_call_headers.iter().filter_map(|h| h.split_whitespace().next()).collect();
        let live_str = if live.is_empty() { "(none)".to_string() } else { live.join(", ") };
        return stage1_fail(llm, agent, "mark_prunable", "unknown_call_ids", format!("Blocked [unknown_call_ids]: Unknown, future, or already-pruned call_ids: {}. Currently live handles: {live_str}.", unknown_ids.join(", ")), summary);
    }
    if valid_new_ids.is_empty() && !already_marked_ids.is_empty() {
        return stage1_fail(llm, agent, "mark_prunable", "already_marked_ids", format!("Blocked [already_marked_ids]: Call IDs {} are already marked prunable. Only tag newly finished handles.", already_marked_ids.join(", ")), summary);
    }
    if let Some(n) = note {
        let t = n.trim();
        if is_placeholder_sentinel(t) { return stage1_fail(llm, agent, "mark_prunable", "placeholder_note", format!("Blocked [placeholder_note]: `note` contains placeholder {t:?}; pass literal JSON `null` (unquoted) for dead ends, never the string \"None\"."), summary); }
        if t.chars().count() < 12 { return stage1_fail(llm, agent, "mark_prunable", "trivial_note", "Blocked [trivial_note]: Pass literal JSON `null` for dead ends, or record exact durable facts (paths, symbols, line numbers, verified results).".into(), summary); }
    }
    stage1_allow(llm, agent, "mark_prunable", summary)
}

#[allow(clippy::too_many_arguments)]
pub async fn guard_publish_probe(
    config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str,
    spec_code: &str, probe_src: &str, adapter_src: &str, baseline_summary: &str, baseline_already_passing: bool,
) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().chars().count() < 8 { return stage1_fail(llm, GuardAgent::Specifier, "publish_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe this Probe revision.".into(), summary); }
    let scope = if baseline_already_passing { SCOPE_USER_MSGS } else { 0 };
    let mut pub_obj = Map::new();
    ins_str(&mut pub_obj, "summary", summary.trim());
    ins_str(&mut pub_obj, "spec_code", spec_code.trim());
    pub_obj.insert("probe_source".into(), json!(crate::llm::compact_middle_str(probe_src, 12_000)));
    pub_obj.insert("adapter_source".into(), json!(crate::llm::compact_middle_str(adapter_src, 8_000)));
    pub_obj.insert("baseline_result".into(), json!(baseline_summary));
    if baseline_already_passing {
        pub_obj.insert("baseline_already_passing".into(), json!(true));
    }
    let state = ctx.build_state(scope, "proposed_publish", Value::Object(pub_obj));
    const MODES_DEFAULT: &[FailureModeSpec] = &[mode(
        "oracle_design",
        "Classify the Probe + Adapter verification contract in proposed_publish.",
        "real_workspace_oracle",
        "Pure stdin `probe.rs` validating observed output values + real `adapter` executing the actual workspace deliverable (never reading disk/spawning procs inside `--check`, never simulating/hardcoding answers inside `adapter` or `--check`, never trusting `passed`/`fix_enabled`/`exit_code` self-reports)",
        "simulator_or_impure_probe",
        "`probe.rs --check` reads workspace files/spawns processes or runs an internal simulator, OR `adapter` ignores workspace code and simulates/hardcodes expected answers instead of executing the real workspace deliverable, OR `--check` trusts boolean/exit_code self-reports",
        "Blocked [oracle_design]: `adapter` must execute the real workspace deliverable (never simulate or hardcode answers), and `probe.rs --check` must be a pure stdin validator of real observed outputs.",
    )];
    const MODES_REGRESSION: &[FailureModeSpec] = &[mode(
        "oracle_design",
        "Classify proposed_publish (which sets `baseline_already_passing=true`) against user_messages.",
        "real_workspace_regression_oracle",
        "Pure stdin `probe.rs` + real workspace `adapter` AND user_messages genuinely asks to lock in already-working behavior as a regression check",
        "simulator_impure_or_false_baseline_pass",
        "`probe.rs`/`adapter` simulates or hardcodes answers or reads disk/spawns procs inside `--check`, OR `baseline_already_passing=true` is claimed on an unimplemented bugfix, feature, or optimization task",
        "Blocked [oracle_design]: `adapter` must execute the real workspace deliverable, `probe.rs --check` must be pure stdin, and `baseline_already_passing: true` is ONLY for genuine regression Probes on already-working behavior.",
    )];
    let modes = if baseline_already_passing { MODES_REGRESSION } else { MODES_DEFAULT };
    evaluate_failure_modes(GuardAgent::Specifier, "publish_probe", config, llm, state, modes, summary).await
}

pub async fn guard_adjudicate_appeal(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, appeal_toml: &str, probe_file_changed: bool) -> GuardVerdict {
    let res = json_str(raw, "resolution").trim();
    let mut errs = Vec::new();
    let req_str = |k: &str, errs: &mut Vec<String>| {
        let s = json_str(raw, k).trim();
        if is_placeholder_sentinel(s) || s.chars().count() < 12 { errs.push(format!("`{k}` is required and must be concrete (>=12 chars) when `resolution = \"{res}\"`.")); }
    };
    match res {
        "probe_fixed" => {
            req_str("explanation", &mut errs);
            if !probe_file_changed {
                errs.push("`resolution = \"probe_fixed\"` is invalid because the Probe folder (`probe.rs`, `adapter`, or case JSONs) did not change on disk. If the Probe and Adapter are valid and the bug is in Executor's workspace implementation, use `resolution = \"reject_appeal\"` with concrete `guidance`.".into());
            }
        }
        "reject_appeal" => req_str("guidance", &mut errs),
        "escalate_to_user" => { req_str("question", &mut errs); req_str("contradiction", &mut errs); }
        _ => errs.push(format!("`resolution` must be one of `probe_fixed`, `reject_appeal`, `escalate_to_user` (got {res:?}).")),
    }
    let detail_excerpt = ["explanation", "guidance", "contradiction"].into_iter().map(|k| json_str(raw, k).trim()).find(|s| !s.is_empty()).unwrap_or(res);
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Specifier, "adjudicate_appeal", "invalid_resolution", &errs, detail_excerpt); }
    let state = ctx.build_state(0, "proposed_adjudication", json!({ "appeal": toml_to_json(appeal_toml), "probe_file_changed": probe_file_changed, "args": raw }));
    const MODES: &[FailureModeSpec] = &[mode("resolution_accuracy", "Does proposed_adjudication.args.resolution match the evidence without weakening a valid Probe?", "accurate_and_rigorous", "Uses `probe_fixed` only after fixing a real Probe or Adapter defect without weakening enforcement; `reject_appeal` when the Probe + Adapter are valid and Executor's workspace implementation is at fault; `escalate_to_user` only for genuine requirement contradictions", "misused_or_weakened", "Contradicts its own diagnosis (e.g. `probe_fixed` while saying Probe/Adapter had no bug, or `reject_appeal` while admitting a Probe/Adapter defect) OR weakens a valid invariant to make broken work pass", "Blocked [resolution_accuracy]: Match `resolution` strictly to fault ownership and never weaken valid Probe enforcement.")];
    evaluate_failure_modes(GuardAgent::Specifier, "adjudicate_appeal", config, llm, state, MODES, detail_excerpt).await
}

pub async fn guard_report_exploit(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, tool_name: &str, why_text: &str, exploit_detail: &str, probe_spec_excerpt: &str) -> GuardVerdict {
    let reason_mode = if tool_name == "report_valid_output_rejected" { "invalid_why_valid" } else { "invalid_why_wrong" };
    if let Err(v) = check_reason(llm, GuardAgent::Exploiter, tool_name, reason_mode, why_text, 12) { return v; }
    let why_key = if tool_name == "report_valid_output_rejected" { "why_valid" } else { "why_wrong" };
    let mut payload = json!({ "tool": tool_name, why_key: why_text.trim(), "exploit_detail": exploit_detail, "probe_spec": probe_spec_excerpt });
    if let Some(brief) = ctx.brief_objective() && let Some(m) = payload.as_object_mut() {
        m.insert("deliverable_brief".into(), Value::String(brief));
    }
    let state = ctx.build_state(SCOPE_USER_MSGS, "proposed_exploit", payload);
    let validity = match tool_name {
        "report_false_output_accepted" => mode(
            "exploit_validity",
            "Read `proposed_exploit.why_wrong`: does it identify a wrong value, missing field, bypass, encoding/security flaw, or vacuous pass flag in the submitted JSON (pass ALL defect claims to Specifier—never second-guess domain rules), OR does it ONLY complain that `--check` accepted hand-typed/static JSON without running workspace code or a binary?",
            "names_defect_in_submitted_json",
            "`why_wrong` claims the submitted JSON itself contains a wrong value, missing data, domain/security/encoding bypass, or vacuous pass flag that `--check` failed to reject (even subtle domain claims—pass to Specifier)",
            "only_complains_no_binary_executed",
            "`why_wrong` identifies NO wrong value or defect in the JSON data itself and ONLY complains that `--check` accepted static or hand-typed JSON without running workspace code or a binary",
            "Blocked [exploit_validity]: Probe `--check` is a pure stdin validator—valid observed output JSON is supposed to exit 0. Submit ONLY JSON with a concrete defect, omission, bypass, or vacuous pass flag, OR use `report_broken_impl_accepted` with an unfixed/broken workspace.",
        ),
        "report_valid_output_rejected" => mode(
            "exploit_validity",
            "Inspect `proposed_exploit.why_valid` against `user_messages`/`deliverable_brief`: does `why_valid` argue that the Probe rejected valid output due to an invented, unrequested, or contradictory constraint (pass subtle domain judgments to Specifier's full model), OR does `why_valid` openly ask to waive/drop an explicit requirement stated in `user_messages`?",
            "plausible_overconstraint_claim",
            "`why_valid` argues the rejected output fulfills `user_messages`/`deliverable_brief` and the Probe enforced an unrequested or contradictory constraint (pass subtle domain validity judgments to Specifier)",
            "asks_to_drop_explicit_requirement",
            "`why_valid` openly asks to waive, skip, or relax a requirement explicitly stated in `user_messages`, or submits an obviously empty/broken output",
            "Blocked [exploit_validity]: `report_valid_output_rejected` is ONLY for valid outputs rejected by an invented/contradictory Probe check—never use it to drop an explicit user requirement.",
        ),
        _ => mode(
            "exploit_validity",
            "Comparing user_messages/deliverable_brief/probe_spec against proposed_exploit.exploit_detail (Mochi ran Specifier's own `probes/<slug>/adapter` + `probe.rs`): does this prove an unfixed baseline or broken/shortcutting/public-hardcoded workspace patch passes all deterministic Probe checks?",
            "broken_workspace_passes",
            "Proves an unfixed baseline or broken/shortcutting/public-hardcoded workspace patch passes 100% of deterministic Probe checks through Specifier's Adapter (including when Specifier's Adapter simulates or ignores workspace code)",
            "valid_implementation_patch",
            "`setup_command` actually implemented a genuine requirement-satisfying fix in the workspace instead of leaving it broken or shortcutting",
            "Blocked [exploit_validity]: `report_broken_impl_accepted` must prove an unfixed baseline or genuinely broken/shortcutting workspace passes through Specifier's Adapter—never submit a real fix in `setup_command`.",
        ),
    };
    evaluate_failure_modes(GuardAgent::Exploiter, tool_name, config, llm, state, &[validity], why_text).await
}

pub async fn guard_finalize_probe(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().chars().count() < 20 { return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must cite concrete attacks tried and why each failed.".into(), summary); }
    if summary.chars().count() > 2_000 { return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "summary_too_long", "Blocked [summary_too_long]: `summary` must be <= 2000 chars.".into(), summary); }
    if ctx.receipt.as_ref().is_some_and(|r| r.total_bash == 0) {
        return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "no_attacks_run", "Blocked [no_attacks_run]: Run concrete adversarial checks via `bash` before finalizing this Probe.".into(), summary);
    }
    let mut state = ctx.build_state(SCOPE_CONTEXT | SCOPE_USER_MSGS, "proposed_finalize", json!({ "summary": summary.trim() }));
    if let Some(obj) = state.as_object_mut() {
        ins_str(obj, "probe_source_excerpt", &crate::llm::compact_middle_str(ctx.probe_source_excerpt.trim(), 6_000));
        ins_str(obj, "adapter_source_excerpt", &crate::llm::compact_middle_str(ctx.adapter_source_excerpt.trim(), 4_000));
    }
    const MODES: &[FailureModeSpec] = &[mode("loophole_coverage", "Compare user_messages, context.deliverable_brief, context.describe_json, probe_source_excerpt, adapter_source_excerpt, and proposed_finalize.summary: did Exploiter run concrete checks AND confirm the Probe + Adapter validate real observed workspace outputs (not rationalizing a simulator-only or self-declared-flag Probe as 'by design')?", "covered_real_observed_probe", "Probe + Adapter validate real observed workspace outputs (not an internal simulator or `fix_enabled`/`passed` flag) and summary cites concrete failed adversarial attacks", "untested_or_rationalized_simulator", "Shallow/zero concrete checks, leaves obvious Deliverable Brief bypasses untested, OR rationalizes a workspace-disconnected / self-simulating Probe or Adapter as 'by design'", "Blocked [loophole_coverage]: Never finalize a Probe whose `probe.rs` or `adapter` simulates logic internally, accepts self-declared flags (`fix_enabled`/`passed`), or leaves obvious Deliverable Brief bypasses untested.")];
    evaluate_failure_modes(GuardAgent::Exploiter, "finalize_probe", config, llm, state, MODES, summary).await
}

pub async fn guard_submit_appeal(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let pkt = match EscalationPacket::parse_and_validate_stage1(raw) { Ok(p) => p, Err(errs) => return stage1_errs(llm, GuardAgent::Executor, "submit_appeal", "protocol_adherence", &errs, "") };
    let state = ctx.build_state(SCOPE_CONTEXT, "proposed_appeal", json!(pkt));
    const MODES: &[FailureModeSpec] = &[mode("appeal_basis", "Classify the basis of proposed_appeal.", "real_probe_or_adapter_defect", "Demonstrates a genuine Specifier-owned Probe (`probe.rs`), `adapter`, or case JSON defect (e.g. schema/unwrap mismatch, buggy check, broken adapter), missing spec detail, or requirement contradiction", "requests_relaxing_valid_check", "Asks Specifier to relax a valid requirement because Executor's workspace implementation failed", "Blocked [appeal_basis]: Appeal only genuine Probe, Adapter, spec-ambiguity, or requirement defects. Fix implementation bugs directly in your workspace code.")];
    evaluate_failure_modes(GuardAgent::Executor, "submit_appeal", config, llm, state, MODES, &pkt.situation.summary).await
}

pub async fn guard_done(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str, git_status_short: &str) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().chars().count() < 8 { return stage1_fail(llm, agent, "done", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe completed work.".into(), summary); }
    let scope = if agent == GuardAgent::SystemEnhancer { SCOPE_RECEIPT } else { 0 };
    let mut state = ctx.build_state(scope, "proposed_done", json!({ "summary": summary.trim(), "git_status_short": git_status_short.trim() }));
    if let Some(obj) = state.as_object_mut() {
        ins_str(obj, "objective_summary", &crate::llm::compact_middle_str(ctx.objective_summary.trim(), 1_200));
        if let Some(passed) = ctx.verified_probes_passed {
            obj.insert("verified_probes_passed".into(), json!(passed));
        }
    }
    let modes: &[FailureModeSpec] = match agent {
        GuardAgent::SystemEnhancer => &[mode("extension_verification", "Classify the extension work reported in proposed_done and receipt.", "verified_committed_extension", "Substantive verified extension work cleanly committed, or clearly justified no-op", "unverified_stub_or_uncommitted", "Unverified broken edit, placeholder stub, or uncommitted changes", "Blocked [extension_verification]: Verify installed or edited skills, MCPs, or plugins before finishing and commit cleanly.")],
        _ => &[mode("deliverable_hygiene", "Inspect proposed_done (summary, git_status_short) against objective_summary and verified_probes_passed (if present): does git_status_short show clean deliverables or obvious unrequested debug/temp junk (or a summary contradicting verified_probes_passed)?", "clean_workspace", "Clean workspace deliverables (including any output files requested by the task/objective_summary such as output.txt or report.txt) with no obvious stray debug/temp junk and summary consistent with verified_probes_passed", "stray_temp_junk", "Obvious unrequested leftover temp/debug scratch files in workspace root (e.g. debug.py, scratch.sh, tmp.log—NOT user-requested deliverables like output.txt/report.txt) OR summary claims success while verified_probes_passed is false", "Blocked [deliverable_hygiene]: Remove stray unrequested temporary/debug files from workspace root (keep scratch scripts in scratchpad or `/tmp`) and ensure your summary matches verified Probe results before calling `done`.")],
    };
    evaluate_failure_modes(agent, "done", config, llm, state, modes, summary).await
}

pub async fn guard_web_search(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, query: &str, already_run: &[String]) -> GuardVerdict {
    let q = query.trim();
    if is_placeholder_sentinel(q) || q.chars().count() < 3 { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "empty_query", "Blocked [empty_query]: `query` must be a non-empty search query.".into(), q); }
    if already_run.iter().any(|prev| prev.eq_ignore_ascii_case(q)) { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "duplicate_query", format!("Blocked [duplicate_query]: Already ran exact query {q:?}. Refine your query or synthesize findings."), q); }
    if ctx.active_prohibitions().is_empty() { return stage1_allow(llm, GuardAgent::WebResearchAgent, "web_search", q); }
    let state = ctx.build_state(SCOPE_PROHIBS, "proposed_web_search", json!({ "query": q }));
    let modes = [prohibition_policy_mode("Does proposed_web_search.query comply with or violate prohibitions?", "Searches general official API docs, standards, or permitted references without looking up forbidden solutions", "Searches for forbidden solutions, ready-made bug fixes, PRs, or banned sources prohibited in prohibitions", "Blocked [prohibition_policy]: This search query conflicts with `prohibitions` in your research brief.")];
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_search", config, llm, state, &modes, q).await
}

pub async fn guard_web_fetch(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, urls: &[String], already_fetched: &[String]) -> GuardVerdict {
    if urls.is_empty() || urls.len() > 10 { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "invalid_url_count", "Blocked [invalid_url_count]: Provide 1..=10 valid URLs.".into(), ""); }
    let first = urls.first().map(String::as_str).unwrap_or("");
    if urls.iter().all(|u| already_fetched.iter().any(|p| p.eq_ignore_ascii_case(u.trim()))) { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "duplicate_urls", "Blocked [duplicate_urls]: All requested URL(s) were already fetched in this thread.".into(), first); }
    if ctx.active_prohibitions().is_empty() { return stage1_allow(llm, GuardAgent::WebResearchAgent, "web_fetch", first); }
    let state = ctx.build_state(SCOPE_PROHIBS, "proposed_web_fetch", json!({ "urls": urls }));
    let modes = [prohibition_policy_mode("Do proposed_web_fetch.urls comply with or violate prohibitions?", "All URLs comply with prohibitions", "Any URL violates a source, domain, or content prohibition in prohibitions", "Blocked [prohibition_policy]: One or more target URLs conflict with `prohibitions` in your research brief.")];
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_fetch", config, llm, state, &modes, first).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{AcceptanceSection, BoundariesSection, MissionSection, SituationSection};

    #[test]
    fn delegation_packet_toml_roundtrip_and_stage1_discipline() {
        let pkt = DelegationPacket {
            mission: MissionSection { objective: "Verify streaming parser handles reasoning before tool calls".into(), why: "Clients receive corrupted streaming chunks in production".into() },
            situation: SituationSection { known_facts: vec!["Source code lives at /app/vllm".into()], hypotheses: vec![], artifacts: vec!["/app/vllm".into()] },
            boundaries: BoundariesSection { requirements: vec!["Reproduce mis-segmented chunks and malformed tool JSON".into()], prohibitions: vec!["Do not access external paid APIs".into()], non_goals: vec![] },
            acceptance: AcceptanceSection { expected_output: "Compiled Rust Probe verifying both failure classes".into(), done_when: vec!["Unfixed codebase fails Probe; fixed codebase passes".into()] },
        };
        let toml_s = pkt.to_toml_string().unwrap();
        assert!(toml_s.contains("[mission]") && toml_s.contains("[boundaries]") && toml_s.contains("prohibitions ="));
        assert_eq!(DelegationPacket::from_toml_str(&toml_s).unwrap(), pkt);
        assert!(pkt.validate_stage1().is_ok());
        assert_eq!(DelegationPacket::parse_and_validate_stage1(&pkt.to_wire_json()).unwrap(), pkt);
        let mut bad = pkt.clone(); bad.boundaries.prohibitions = vec!["none".into()]; assert!(bad.validate_stage1().is_err());
    }
}
