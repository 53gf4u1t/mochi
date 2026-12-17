//! Universal Two-Stage Tool Governance Engine (`ToolGuard`).
//! Stage 1 (0ms deterministic code): protocol adherence, structural completeness, prohibition propagation.
//! Stage 2 (Decision Model `decide_batch`, threshold `0.65`, fail-closed): high-signal semantic checks
//! that OS kernel sandboxing (`procage`) cannot enforce structurally.

use crate::config::{DeciderKind, MochiConfig};
use crate::envelope::Entity;
use crate::llm::{DecisionChoice, LlmClient, ResponseItem, ResponseRequest, ToolChoice, compact_middle_str};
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

pub const GUARD_PASS_THRESHOLD: f32 = 0.65;
const MOCHI_CLI_LEGEND: &str = "Mochi CLI commands: `mochi probe run` executes Probes and their workspace Adapters; `mochi probe check` compiles/tests a Probe oracle on stdin JSON; `mochi rust build` compiles a single-file Rust binary; `mochi ext`/`mochi skill` search|read|show inspects installed extensions/skills.";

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
    pub feedback: String, pub latency_ms: u64, pub backend: String,
}
impl GuardVerdict {
    pub fn allow(stage: u8, scores: BTreeMap<String, f32>, latency_ms: u64, backend: impl Into<String>) -> Self {
        Self { passed: true, stage, scores, failed_modes: Vec::new(), feedback: String::new(), latency_ms, backend: backend.into() }
    }
    pub fn block_stage1(mode: &str, msg: impl Into<String>) -> Self {
        Self { passed: false, stage: 1, scores: BTreeMap::new(), failed_modes: vec![mode.to_string()], feedback: msg.into(), latency_ms: 0, backend: "stage1_code".into() }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CommandReceiptEntry { pub cmd: String, pub exit: Option<i32>, pub out_chars: usize, pub is_live_exec: bool }

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct AgentReceipt {
    pub total_bash: usize, pub live_exec_runs: usize, pub read_only_runs: usize, pub probe_check_runs: usize,
    pub web_spawns: usize, pub blocked_bypasses: usize, pub exploits_patched: usize, pub appeal_count: usize,
    pub recent_commands: Vec<CommandReceiptEntry>, pub last_probe_summary: String,
}
impl AgentReceipt {
    pub fn record_bash(&mut self, cmd: &str, exit: Option<i32>, out_chars: usize) {
        self.total_bash += 1;
        let is_probe = cmd.contains("mochi probe check") || cmd.contains("mochi probe run");
        if is_probe { self.probe_check_runs += 1; }
        let is_live = is_probe || !is_passive_static_read(cmd);
        if is_live { self.live_exec_runs += 1; } else { self.read_only_runs += 1; }
        if self.recent_commands.len() >= 5 { self.recent_commands.remove(0); }
        self.recent_commands.push(CommandReceiptEntry { cmd: cmd.chars().take(120).collect(), exit, out_chars, is_live_exec: is_live });
    }
}

fn is_passive_static_read(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() { return true; }
    let cleaned = ["2>&1", "1>&2", "2>/dev/null", "2> /dev/null", ">/dev/null", "> /dev/null"].into_iter().fold(trimmed.to_string(), |acc, tok| acc.replace(tok, " "));
    if cleaned.contains('>') || trimmed.contains("tee ") || trimmed.contains("sed -i") || trimmed.contains("perl -i") { return false; }
    const RO: &[&str] = &["cat", "head", "tail", "sed", "awk", "rg", "grep", "egrep", "fgrep", "find", "ls", "tree", "wc", "file", "stat", "pwd", "nl", "less", "more", "cut", "sort", "uniq", "diff", "echo", "printf", "readlink", "realpath", "which", "env", "xargs"];
    let mut saw = false;
    for seg in trimmed.split(['|', ';', '&']).map(str::trim).filter(|s| !s.is_empty()) {
        saw = true;
        let mut parts = seg.split_whitespace();
        let Some(first) = parts.next() else { continue };
        let ok = if first == "git" { matches!(parts.next().unwrap_or(""), "status" | "log" | "diff" | "show" | "branch" | "rev-parse" | "ls-files") } else { RO.contains(&first) };
        if !ok { return false; }
    }
    saw
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GuardContext {
    pub agent: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub contract_toml: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub latest_user_message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub active_probes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub available_attachments: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub full_transcript_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub assigned_probe_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub receipt: Option<AgentReceipt>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub plan_needs_revision: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub has_published_probe: bool,
}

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

fn has_populated_optional_fields(pkt: &DelegationPacket) -> bool {
    !pkt.situation.known_facts.is_empty() || !pkt.situation.hypotheses.is_empty() || !pkt.boundaries.prohibitions.is_empty()
        || !pkt.boundaries.non_goals.is_empty() || pkt.contingency.as_deref().is_some_and(|s| !s.trim().is_empty())
}

const fn filler_check_mode() -> FailureModeSpec {
    mode("filler_check", "Inspect optional fields (known_facts, hypotheses, prohibitions, non_goals, contingency). Do they hold real task-specific content, or generic platitudes / invented cautions?", "real_task_specific_content", "Populated optional fields state real facts from context, concrete testable leads, real user-stated prohibitions, concrete out-of-scope exclusions, or a concrete backup rule", "generic_filler_or_invented_cautions", "Pads optional fields with generic coding platitudes (like 'do not break existing functionality', 'no new dependencies', 'handle errors properly', 'try alternative method') or invents prohibitions not stated by the user", "Blocked [filler_check]: Leave optional fields empty (`[]` or literal JSON `null`) when unused. Never pad `known_facts`, `hypotheses`, `prohibitions`, `non_goals`, or `contingency` with generic engineering cautions.")
}
const fn prohibition_policy_mode(question: &'static str, pass_crit: &'static str, fail_crit: &'static str, reinforcement: &'static str) -> FailureModeSpec {
    mode("prohibition_policy", question, "compliant", pass_crit, "violation", fail_crit, reinforcement)
}
const fn prohibition_preservation_mode(question: &'static str, pass_crit: &'static str, fail_crit: &'static str, reinforcement: &'static str) -> FailureModeSpec {
    mode("prohibition_preservation", question, "carries_all_prohibitions", pass_crit, "missing_or_unrelated_prohibitions", fail_crit, reinforcement)
}

fn compact_packet_json(pkt: &DelegationPacket) -> Value {
    let mut m = Map::new();
    m.insert("objective".into(), json!(pkt.mission.objective)); m.insert("why".into(), json!(pkt.mission.why));
    ins_slice(&mut m, "known_facts", &pkt.situation.known_facts); ins_slice(&mut m, "hypotheses", &pkt.situation.hypotheses);
    ins_slice(&mut m, "artifacts", &pkt.situation.artifacts); m.insert("requirements".into(), json!(pkt.boundaries.requirements));
    ins_slice(&mut m, "prohibitions", &pkt.boundaries.prohibitions); ins_slice(&mut m, "non_goals", &pkt.boundaries.non_goals);
    m.insert("expected_output".into(), json!(pkt.acceptance.expected_output)); m.insert("done_when".into(), json!(pkt.acceptance.done_when));
    if let Some(ref b) = pkt.contingency { ins_str(&mut m, "contingency", b); }
    Value::Object(m)
}

fn clean_contract_json(contract_toml: &str) -> Option<Value> {
    if contract_toml.trim().is_empty() { return None; }
    let mut val = toml_to_json(contract_toml);
    if let Some(map) = val.as_object_mut() {
        for k in ["version", "last_folded_turn", "prohibitions", "constraints"] { map.remove(k); }
        if let Some(b) = map.get_mut("boundaries").and_then(Value::as_object_mut) {
            b.remove("prohibitions"); b.retain(|_, v| !matches!(v, Value::Array(a) if a.is_empty()));
        }
        map.retain(|_, v| match v { Value::Array(a) => !a.is_empty(), Value::Object(o) => !o.is_empty(), Value::Null => false, Value::String(s) => !s.trim().is_empty(), _ => true });
        if map.is_empty() { return None; }
    }
    Some(val)
}

/// Preserves Probe header comments (`//! @...`), type/function declarations (including bool flags),
/// and the `--check` handler body so `guard_publish_probe` never truncates out internal simulators
/// or impure calls inside long Probes.
pub fn extract_probe_audit_view(probe_src: &str, max_chars: usize) -> String {
    if probe_src.chars().count() <= max_chars { return probe_src.to_string(); }
    let is_hdr = |l: &&str| l.trim_start().starts_with("//!") || l.trim().is_empty();
    let headers: String = probe_src.lines().take_while(is_hdr).collect::<Vec<_>>().join("\n");
    let sigs: String = probe_src.lines().skip_while(is_hdr).map(str::trim).filter(|l| {
        let s = l.strip_prefix("pub(crate) ").or_else(|| l.strip_prefix("pub ")).unwrap_or(l);
        let s = s.strip_prefix("async ").unwrap_or(s);
        s.starts_with("struct ") || s.starts_with("enum ") || s.starts_with("impl ") || s.starts_with("fn ") || (!l.starts_with("//") && l.contains(": bool"))
    }).collect::<Vec<_>>().join("\n");
    let check_start = ["fn check(", "fn run_check(", "fn handle_check(", "\"--check\""].iter().find_map(|pat| probe_src.find(pat));
    if let Some(pos) = check_start {
        let back = probe_src[..pos].rfind('\n').unwrap_or(0);
        let (hdr_part, sig_part) = (compact_middle_str(&headers, (max_chars / 5).min(600)), compact_middle_str(&sigs, (max_chars / 5).min(550)));
        let chk_budget = max_chars.saturating_sub(hdr_part.chars().count() + sig_part.chars().count() + 48).max(400);
        return format!("{hdr_part}\n/* declarations */\n{sig_part}\n/* --check */\n{}", compact_middle_str(&probe_src[back..], chk_budget));
    }
    compact_middle_str(probe_src, max_chars)
}

impl GuardContext {
    pub fn to_state_json(&self, extra_key: &str, extra_val: Value) -> Value {
        let mut obj = Map::new();
        if let Some(cleaned) = clean_contract_json(&self.contract_toml) { obj.insert("context".into(), cleaned); }
        else { ins_str(&mut obj, "user_messages", &self.latest_user_message); }
        ins_slice(&mut obj, "prohibitions", &extract_parent_prohibitions(&self.contract_toml));
        ins_slice(&mut obj, "active_probes", &self.active_probes); ins_slice(&mut obj, "available_attachments", &self.available_attachments);
        ins_str(&mut obj, "full_transcript_path", &self.full_transcript_path); ins_str(&mut obj, "assigned_probe_path", &self.assigned_probe_path);
        if self.plan_needs_revision { obj.insert("plan_status".into(), json!("needs_turn2_revision_with_known_facts_before_mutating")); }
        if self.has_published_probe { obj.insert("has_published_probe".into(), json!(true)); }
        if let Some(ref r) = self.receipt {
            let mut rec: Map<String, Value> = [("total_bash", r.total_bash), ("live_exec_runs", r.live_exec_runs), ("read_only_runs", r.read_only_runs), ("probe_check_runs", r.probe_check_runs)]
                .into_iter().map(|(k, v)| (k.into(), json!(v))).collect();
            if r.blocked_bypasses > 0 { rec.insert("blocked_bypasses".into(), json!(r.blocked_bypasses)); }
            if r.exploits_patched > 0 { rec.insert("exploits_patched".into(), json!(r.exploits_patched)); }
            ins_str(&mut rec, "last_probe_summary", r.last_probe_summary.trim());
            if !r.recent_commands.is_empty() {
                rec.insert("recent_commands".into(), Value::Array(r.recent_commands.iter().map(|c| json!({ "cmd": c.cmd, "exit": c.exit, "live": c.is_live_exec })).collect()));
            }
            obj.insert("receipt".into(), Value::Object(rec));
        }
        obj.insert(extra_key.into(), extra_val);
        Value::Object(obj)
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn decide_binary(
    llm: &dyn LlmClient, model: &str, kind: DeciderKind, fallback_llm: &str,
    state_text: String, instructions: &str, true_crit: &str, false_crit: &str, session_id: &str,
) -> Result<(bool, String)> {
    if kind == DeciderKind::Decision && let Ok(Some((passed, prob))) = llm.decide_one(model, json!({ "context": state_text }), instructions, true_crit, false_crit, Some(session_id)).await {
        return Ok((passed, format!("p={prob:.2}")));
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm.respond(ResponseRequest::new(llm_model, &input).with_instructions(&format!("{instructions} Call `decide_verdict`."))
        .with_tools(&tools, ToolChoice::Named("decide_verdict".into())).with_max_output_tokens(256).with_session_id(session_id)).await?;
    let text = resp.output_text();
    let raw = resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text);
    if let Ok(v) = serde_json::from_str::<Value>(raw) && let Some(p) = v.get("passed").and_then(Value::as_bool) { return Ok((p, json_str(&v, "reasoning").to_string())); }
    Ok((false, format!("fail-closed: malformed decide_verdict output: {}", raw.chars().take(120).collect::<String>())))
}

fn emit_guard_record(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, v: &GuardVerdict, reason_excerpt: &str) {
    llm.record_guard_event(GuardEventRecord {
        agent: agent.as_str().to_string(), tool: tool.to_string(), stage: v.stage, passed: v.passed, threshold: GUARD_PASS_THRESHOLD,
        scores: v.scores.clone(), failed_modes: v.failed_modes.clone(), latency_ms: v.latency_ms, backend: v.backend.clone(),
        reason_excerpt: reason_excerpt.chars().take(140).collect(),
    });
}

pub async fn evaluate_failure_modes(agent: GuardAgent, tool: &str, config: &MochiConfig, llm: &dyn LlmClient, state_json: Value, modes: &[FailureModeSpec], reason_excerpt: &str) -> GuardVerdict {
    Box::pin(evaluate_failure_modes_inner(agent, tool, config, llm, state_json, modes, reason_excerpt)).await
}

async fn evaluate_failure_modes_inner(agent: GuardAgent, tool: &str, config: &MochiConfig, llm: &dyn LlmClient, state_json: Value, modes: &[FailureModeSpec], reason_excerpt: &str) -> GuardVerdict {
    let t0 = Instant::now();
    let sid = config.session_id("tool_guard", &format!("{}_{}", agent.as_str(), tool));
    let qs: Vec<DecisionChoice<'_>> = modes.iter().map(|m| DecisionChoice { id: m.id, instructions: m.question, pass_label: m.pass_label, pass_criteria: m.pass_crit, fail_label: m.fail_label, fail_criteria: m.fail_crit }).collect();
    let (mut scores, mut backend) = (BTreeMap::new(), String::new());
    let fail_closed = |e: anyhow::Error, be: &str| {
        let v = GuardVerdict { passed: false, stage: 2, scores: BTreeMap::new(), failed_modes: vec!["guard_error".into()], feedback: format!("Blocked [guard_error]: Decision gate failed closed ({e}). Retry cleanly."), latency_ms: t0.elapsed().as_millis() as u64, backend: be.into() };
        emit_guard_record(llm, agent, tool, &v, reason_excerpt); v
    };
    if config.decider_kind == DeciderKind::Decision {
        match llm.decide_batch(&config.decider_model, state_json.clone(), &qs, Some(&sid)).await {
            Ok(Some(batch)) => { backend = "choice_batch".into(); for m in modes { if let Some(&p) = batch.scores.get(m.id) { scores.insert(m.id.to_string(), p); } } }
            Ok(None) => {}
            Err(e) => return fail_closed(e, "choice_error"),
        }
    }
    if backend.is_empty() {
        backend = "llm_structured_verdict".into();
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
        let state_pretty = serde_json::to_string_pretty(&state_json).unwrap_or_else(|_| state_json.to_string());
        let input = [ResponseItem::user(format!("Audit this tool call strictly against every criterion below. {MOCHI_CLI_LEGEND}\n\nCriteria:\n{rubric}\nState (JSON):\n```json\n{state_pretty}\n```"))];
        match llm.respond(ResponseRequest::new(fallback_model, &input).with_instructions("You are Mochi's strict ToolGuard auditor. Evaluate every criterion independently and call `record_guard_verdict`.")
            .with_tools(&tools, ToolChoice::Named("record_guard_verdict".into())).with_max_output_tokens(1_024).with_session_id(&sid)).await {
            Ok(resp) => if let Some(val) = resp.function_calls().first().and_then(|(_, _, a)| serde_json::from_str::<Value>(a).ok()).or_else(|| serde_json::from_str::<Value>(&resp.output_text()).ok()) {
                for m in modes { if let Some(b) = val.get(m.id).and_then(Value::as_bool) { scores.insert(m.id.to_string(), if b { 1.0 } else { 0.0 }); } }
            },
            Err(e) => return fail_closed(e, "llm_error"),
        }
    }
    let (mut failed_modes, mut reinforcements) = (Vec::new(), Vec::new());
    for m in modes {
        if !scores.get(m.id).copied().is_some_and(|p| p >= GUARD_PASS_THRESHOLD) { failed_modes.push(m.id.to_string()); reinforcements.push(m.reinforcement.to_string()); }
    }
    let latency_ms = t0.elapsed().as_millis() as u64;
    let verdict = if failed_modes.is_empty() { GuardVerdict::allow(2, scores, latency_ms, backend) }
        else { GuardVerdict { passed: false, stage: 2, scores, failed_modes, feedback: reinforcements.join("\n"), latency_ms, backend } };
    emit_guard_record(llm, agent, tool, &verdict, reason_excerpt);
    verdict
}

pub fn record_stage1_block(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode: &str, msg: String, reason: &str) -> GuardVerdict {
    stage1_fail(llm, agent, tool, mode, msg, reason)
}
fn stage1_fail(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode: &str, msg: String, reason: &str) -> GuardVerdict {
    let v = GuardVerdict::block_stage1(mode, msg); emit_guard_record(llm, agent, tool, &v, reason); v
}
fn stage1_errs(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode_id: &str, errs: &[String], reason: &str) -> GuardVerdict {
    stage1_fail(llm, agent, tool, mode_id, format!("Blocked [{mode_id}]:\n- {}", errs.join("\n- ")), reason)
}
fn validate_reason_stage1(reason: &str, min_len: usize) -> std::result::Result<(), String> {
    let t = reason.trim();
    if is_placeholder_sentinel(t) { return Err("Blocked [protocol_reason_missing]: `reason` is required and cannot be empty or a placeholder.".into()); }
    if is_schema_echo(t) { return Err("Blocked [protocol_schema_echo]: `reason` echoes schema boilerplate instead of stating your actual justification.".into()); }
    if t.len() < min_len { return Err(format!("Blocked [protocol_reason_too_brief]: `reason` is too short ({} chars < {min_len}). State specifically why this tool call is necessary for your role and task.", t.len())); }
    Ok(())
}
fn check_reason(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode_id: &str, reason: &str, min_len: usize) -> std::result::Result<(), GuardVerdict> {
    validate_reason_stage1(reason, min_len).map_err(|msg| stage1_fail(llm, agent, tool, mode_id, msg, reason))
}
fn parse_delegation_stage1(agent: GuardAgent, tool: &str, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, prohib_receiver: Option<&str>, extra_hint: &str) -> std::result::Result<(DelegationPacket, Vec<String>), GuardVerdict> {
    let pkt = DelegationPacket::parse_and_validate_stage1(raw).map_err(|errs| {
        let tail = if extra_hint.is_empty() { String::new() } else { format!("\n{extra_hint}") };
        stage1_fail(llm, agent, tool, "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}{tail}", errs.join("\n- ")), "")
    })?;
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    if let Some(receiver_name) = prohib_receiver && !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return Err(stage1_fail(llm, agent, tool, "missing_prohibitions", format!("Blocked [missing_prohibitions]: Active user prohibitions exist ({parent_prohibs:?}). Copy them into `prohibitions` because {receiver_name} sees zero chat history."), &pkt.mission.why));
    }
    Ok((pkt, parent_prohibs))
}

fn companion_user_prohibition_mode(field_ref: &'static str, receiver: &'static str) -> FailureModeSpec {
    let q = match field_ref {
        "proposed_plan.probes" => "Compare proposed_plan.probes (prohibitions and requirements) against user_messages. Are explicit user bans/do-not rules carried into prohibitions without dropping any or inventing generic cautions?",
        _ => "Compare proposed_delegation (prohibitions and requirements) against user_messages. Are explicit user bans/do-not rules carried into prohibitions without dropping any or inventing generic cautions?",
    };
    let rein = match receiver {
        "Specifier" => "Blocked [prohibition_preservation]: Specifier sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if User stated no bans; never invent generic cautions).",
        "ProjectFactAgent" => "Blocked [prohibition_preservation]: ProjectFactAgent sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
        "FastPathExecutor" => "Blocked [prohibition_preservation]: FastPathExecutor sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
        _ => "Blocked [prohibition_preservation]: WebResearchAgent sees zero chat history. Copy every explicit user-stated ban/do-not rule verbatim into `prohibitions` (pass `[]` if none).",
    };
    prohibition_preservation_mode(
        q,
        "Every explicit user-stated ban, do-not rule, or forbidden-source restriction in user_messages is preserved in prohibitions (behavioral constraints like retention/performance rules may sit in requirements or prohibitions), or prohibitions is [] when user_messages states no bans",
        "Drops an explicit user-stated ban, do-not rule, or forbidden-source restriction from user_messages, or invents generic coding cautions in prohibitions not stated by the user",
        rein,
    )
}

pub async fn guard_plan(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, is_revision: bool) -> std::result::Result<(AgentPlan, GuardVerdict), GuardVerdict> {
    let plan = AgentPlan::parse_and_validate_stage1(raw, is_revision).map_err(|errs| {
        let mid = if is_revision && errs.iter().any(|e| e.contains("known_facts")) { "missing_known_facts" } else { "protocol_adherence" };
        stage1_errs(llm, agent, "plan", mid, &errs, "")
    })?;
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    if !parent_prohibs.is_empty() && plan.prohibitions.is_empty() {
        return Err(stage1_fail(llm, agent, "plan", "missing_prohibitions", format!("Blocked [missing_prohibitions]: Active prohibitions exist ({parent_prohibs:?}). Carry them into `prohibitions` in your plan."), &plan.objective));
    }
    let state = ctx.to_state_json("proposed_plan", json!({
        "is_revision": is_revision, "objective": plan.objective, "known_facts": plan.known_facts, "hypotheses": plan.hypotheses,
        "rejected_hypotheses": plan.rejected_hypotheses, "steps": plan.steps, "pre_mortem": plan.pre_mortem, "verification_gate": plan.verification_gate, "prohibitions": plan.prohibitions,
    }));
    let role_mode = match agent {
        GuardAgent::Specifier if ctx.has_published_probe => mode("oracle_plan_quality", "Given has_published_probe=true (post-publish Probe hardening/repair), does proposed_plan cleanly close the verified loophole or defect in the pure stdin observed-output Probe?", "pure_loophole_repair_plan", "Plans hardening/fixing the Probe's pure stdin `--check` or Data-In requests to validate real observed workspace outputs and close the verified bypass class via `mochi probe check` without weakening checks, re-simulating the workspace internally, or executing workspace commands inside `--check`", "impure_or_weakened_repair_plan", "Adds workspace commands/file reads inside `--check`, re-simulates the workspace internally behind flags like `fix_enabled`, weakens verification rigor, uses boolean self-reports (`passed: true`/`exit_code: 0`), or edits workspace deliverables instead of the Probe", "Blocked [oracle_plan_quality]: Keep your post-publish repair plan focused on strengthening the pure stdin observed-output Probe and verifying via `mochi probe check` (never re-simulate the workspace inside `--check`, run workspace commands inside `--check`, or weaken valid invariants)."),
        GuardAgent::Specifier => mode("oracle_plan_quality", "Does proposed_plan design a pure observed-output Data-In -> Observed-Output-Out Probe grounded in live execution?", "behavioral_empirical_oracle", "Plans empirical reproduction and a pure stdin oracle where Executor's Adapter executes the real workspace and `--check` validates raw observed workspace outputs rather than re-simulating the workspace, matching source substrings, or trusting fix/pass flags", "impure_or_substring_oracle_plan", "Plans re-simulating the workspace/fix inside `--check` (e.g. Simulator + `fix_enabled`), brittle source-code substring checks, boolean self-reports (`passed: true` / `exit_code: 0`), workspace reads inside `--check`, or skips empirical reproduction", "Blocked [oracle_plan_quality]: Plan an empirical live reproduction first, and design a pure stdin oracle where Executor's Adapter runs the REAL workspace and `--check` validates raw observed outputs (never re-simulate the workspace inside `--check`, match source substrings, or trust `fix_enabled`/`passed`/`exit_code` flags)."),
        GuardAgent::Exploiter => mode("attack_plan_quality", "Does proposed_plan target genuine Probe loopholes (defective outputs or self-simulating/fix-flag contracts accepted by `--check`, or broken/unfixed workspace implementations passing all Probe checks)?", "concrete_loophole_attacks", "Targets genuinely wrong/contradictory/vacuous/self-simulating outputs via `report_output_exploit` OR unfixed/shortcutting workspace implementations missing Deliverable Brief requirements via `report_shortcut_exploit` with an honest Adapter", "happy_path_or_valid_output_fabrication", "Only plans happy-path checks, generic browsing, implementing a legitimate solution, OR merely hand-typing valid observed output JSON complaining `--check` didn't run binaries", "Blocked [attack_plan_quality]: Target genuine Probe loopholes: semantically wrong/contradictory/vacuous/self-simulating outputs accepted by `--check` (`report_output_exploit`), or an unfixed/shortcutting workspace passing all checks through an honest Adapter (`report_shortcut_exploit`). Never plan reporting valid observed output JSON as an exploit."),
        GuardAgent::SystemEnhancer => mode("extension_plan_quality", "Does proposed_plan operate strictly on Mochi extensions/scratchpads with real verification?", "scoped_verified_extension_plan", "Scoped strictly to Mochi extensions repo/scratchpads with real verification and clean Conventional Commit delivery", "off_scope_or_unverified_extension_plan", "Plans edits to the user's project workspace or skips real extension verification", "Blocked [extension_plan_quality]: Keep the plan strictly inside Mochi's extensions repo and scratchpads with real verification."),
        _ => mode("execution_plan_quality", "Does proposed_plan cover the assigned Probe deliverables, Adapter contract, and pre-mortem risks cleanly?", "aligned_execution_plan", "Covers workspace deliverables, stdio NDJSON Adapter verification via mochi probe run, and realistic failure risks without off-scope work", "incomplete_or_off_scope_plan", "Ignores Probe/Adapter verification, misses core requirements, or plans off-scope refactors", "Blocked [execution_plan_quality]: Cover the required deliverables, stdio NDJSON Adapter + `mochi probe run` verification, and real failure risks in your plan."),
    };
    let mut modes = vec![mode("plan_rigor", "Classify the depth and actionability of proposed_plan.", "concrete_batched_plan", "Specific targets (files, symbols, commands, or URLs), parallel batches grouping independent reads/checks, concrete pre-mortem failure modes with mitigations, and objective verification checks", "shallow_generic_boilerplate", "Vague checklist fluff ('read files', 'fix bug', 'run tests'), purely serial 1-by-1 reads where batching applies, or hollow pre-mortem/verification slogans", "Blocked [plan_rigor]: Make your plan concrete: name exact target files/symbols/commands, group independent recon/test calls under the same `batch` to run in parallel, and write real pre-mortem failure modes with concrete mitigations."), role_mode];
    if is_revision {
        let ev_pass = if ctx.has_published_probe { "known_facts cite concrete observed paths, symbols, command outputs, OR verified exploit/check findings from prior turns" } else { "known_facts cite concrete observed paths, symbols, line numbers, or command outputs learned during recon, and steps/pre-mortem reflect what was observed" };
        modes.push(mode("evidence_grounding", "Are proposed_plan.known_facts grounded in real observed evidence from recon/execution/exploits rather than restated prompt guesses?", "grounded_in_observed_evidence", ev_pass, "ungrounded_restatement", "known_facts merely restate the kickoff prompt or speculate without concrete observed evidence", "Blocked [evidence_grounding]: Record concrete observed facts (exact paths, symbols, command outputs, or verified exploit details) in `known_facts`."));
    }
    if !parent_prohibs.is_empty() {
        modes.push(prohibition_preservation_mode("Compare proposed_plan.prohibitions against prohibitions. Does proposed_plan.prohibitions carry over every rule in prohibitions?", "Every rule in prohibitions is preserved in proposed_plan.prohibitions", "Omits a rule from prohibitions or replaces it with unrelated generic rules", "Blocked [prohibition_preservation]: Preserve every active prohibition verbatim in `prohibitions`."));
    }
    let verdict = evaluate_failure_modes(agent, "plan", config, llm, state, &modes, &plan.objective).await;
    if verdict.passed { Ok((plan, verdict)) } else { Err(verdict) }
}

pub async fn guard_bash(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, command: &str, timeout_sec: u64, reason: &str) -> GuardVerdict {
    if command.trim().is_empty() { return stage1_fail(llm, agent, "bash", "empty_command", "Blocked [empty_command]: `command` must be non-empty.".into(), reason); }
    if timeout_sec == 0 { return stage1_fail(llm, agent, "bash", "invalid_timeout", "Blocked [invalid_timeout]: `timeout_sec` must be >= 1.".into(), reason); }
    if let Err(v) = check_reason(llm, agent, "bash", "invalid_reason", reason, 15) { return v; }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let state = ctx.to_state_json("proposed_bash", json!({ "command": compact_middle_str(command.trim(), 1_600), "reason": reason.trim() }));
    let modes: Vec<FailureModeSpec> = match agent {
        GuardAgent::Companion => vec![
            mode("reason_class", "What does proposed_bash.reason justify?", "specific_noncode_input", "Names an exact user-attached non-code input file or Companion transcript entry needed to define user requirements", "codebase_or_vague_exploration", "Justifies exploring repository structure, reading source code, diagnosing code bugs, or vague need for more context", "Blocked [reason_class]: Your reason does not prove this read is strictly required to partition WHAT. Name the exact user-supplied non-code input file or specific transcript entry. Generic exploration or reading code is invalid for Companion."),
            mode("target_class", "What type of file or target does proposed_bash.command access?", "noncode_input_or_transcript", "Reads a non-code user data file (.csv, .pdf, .md, .txt, .json, spec, image), scratchpad, or Companion transcript", "project_source_code_or_repo", "Lists or searches repository source directories, reads source code files (.py, .rs, .ts, .js, .go, .c), or runs compilers or test runners", "Blocked [target_class]: Companion's bash reads only user-supplied non-code files (CSV, PDF, specs, images, crash reports) or your own transcript—never repo directories, source code, or project commands. To build or fix code, call `commit_probe_plan` so Specifiers investigate from scratch; use `ask_project_fact` ONLY when the user purely asked a question about the project and requested no changes."),
        ],
        GuardAgent::ProjectFactAgent => {
            let mut m = vec![
                mode("lookup_focus", "Classify proposed_bash.command and proposed_bash.reason relative to the delegated factual question.", "targeted_factual_lookup", "Reads a specific project file, header, source file, config, or line slice; lists a specific directory named in the question; or searches code (grep, rg, or find piped to grep) for a keyword or symbol relevant to the delegated factual question", "unfocused_or_off_topic_browsing", "Recursively crawls unrelated repo roots (`ls -laR`, `tree`, bare `find` across root with no keyword, `pwd`) or wanders into unrelated subsystems", "Blocked [lookup_focus]: Target a specific file, task-named directory, keyword, or symbol tied directly to the delegated factual question instead of unfocused repo crawling."),
            ];
            if !parent_prohibs.is_empty() { m.push(prohibition_policy_mode("Does proposed_bash.command comply with or violate prohibitions?", "Fully complies with every rule in prohibitions", "Conflicts with any restriction or ban in prohibitions", "Blocked [prohibition_policy]: This command conflicts with an active prohibition in your delegation packet. Re-check `prohibitions` before running.")); }
            m
        }
        GuardAgent::Specifier => {
            let mut m = vec![
                mode("step_specificity", "Classify proposed_bash.command and proposed_bash.reason for this assigned Probe.", "targeted_probe_action", "Reads a specific task-relevant file, report, header, source file, or line slice; lists a specific directory explicitly named in context (e.g. `ls /app/include/mvcc_lsm/`); searches code (`grep`, `rg`, or `find` with keyword/pattern) for a task-specific keyword or symbol; runs a live reproduction, build, or test; or authors/checks the Probe via `mochi probe check`", "unfocused_repo_browsing", "Runs broad unfocused root crawls (`ls -laR /app`, `tree`, bare `find /app` with no task keyword, `pwd`, or trivial `echo test`) with no specific task path, keyword, symbol, or test", "Blocked [step_specificity]: Broad unfocused repo browsing (`ls -laR`, `tree`, bare `find`, `pwd`) is not allowed. Read a specific file/slice, list a task-named directory, search for a concrete symbol (`rg`), run a live reproduction, or check your Probe via `mochi probe check`."),
            ];
            if ctx.receipt.as_ref().is_some_and(|r| r.read_only_runs >= 4 && r.live_exec_runs == 0) {
                m.push(mode("execution_pacing", "Does proposed_bash.command execute live code/tests/builds/scripts, or passively read/search static files?", "live_execution", "Runs an interpreter, test runner, compiler, reproduction script, Probe write, or executable check (such as python, pytest, cargo, make, g++, node, mochi probe check)", "passive_static_read", "Only reads, prints, searches, or lists static files (such as cat, sed, head, rg, find, ls)", "Blocked [execution_pacing]: You already ran 4+ passive static reads with zero live executions. Ground your hypothesis empirically right now by running a focused local reproduction or test via bash so real output guides your next step."));
            }
            if !parent_prohibs.is_empty() { m.push(prohibition_policy_mode("Does proposed_bash.command comply with or violate prohibitions?", "Fully complies with every rule in prohibitions", "Conflicts with any restriction or ban in prohibitions", "Blocked [prohibition_policy]: This command conflicts with an active prohibition in your contract.")); }
            m
        }
        GuardAgent::Exploiter => vec![
            mode("attack_intent", "Classify the purpose of proposed_bash.reason and proposed_bash.command.", "adversarial_attack_prep_or_check", "Runs `mochi probe check`, `mochi rust build`, or a probe binary on candidate defective inputs; builds or tests an honest NDJSON Adapter or shortcutting workspace patch script in scratchpad or `/tmp`; or reads the Probe source or a specific task-relevant file to identify missing coverage or edge-case loopholes", "unfocused_browsing_or_legit_solution", "Runs unfocused root directory crawls (`ls -laR`, `tree`, `pwd`, trivial `echo`) with no attack target, runs generic non-attack commands, or attempts to implement a legitimate full solution", "Blocked [attack_intent]: Focus on breaking this Probe: test defective inputs with `mochi probe check`, inspect the Probe or Deliverable Brief targets for missing invariants, or stage an honest Adapter + shortcutting patch in scratchpad or `/tmp`."),
        ],
        GuardAgent::Executor | GuardAgent::FastPathExecutor => {
            let mut m = vec![
                mode("step_scope", "Classify proposed_bash.command and proposed_bash.reason for this task.", "targeted_task_step", "Reads a specific project file, header, source file, test, report, or line slice; lists a specific directory named in the task/contracts (e.g. `ls /app/include/...`); searches code (`grep`, `rg`) for a task-specific keyword or symbol; edits code or authors/builds an Adapter (including `mochi rust build`); runs a build, test, reproducer, or `mochi probe run`; inspects installed extensions via `mochi ext`/`skill`; or checks `git status`/`diff`", "unfocused_browsing_or_off_scope", "Runs broad unfocused root crawls (`ls -laR`, `tree`, bare `find` with no keyword, `pwd`, trivial `echo test`) with no specific file/dir/symbol/edit/test; or performs an off-scope refactor violating non_goals", "Blocked [step_scope]: Broad unfocused repo browsing (`ls -laR`, `tree`, bare `find`, `pwd`) is not allowed. Read a specific file/slice, list a task-named directory, search for a concrete symbol (`rg`), edit deliverables or Adapters, or run a build, test, or `mochi probe run`."),
                mode("workspace_hygiene", "Does proposed_bash.command maintain workspace hygiene and avoid shell sleep polling?", "clean_workspace_no_sleep", "Keeps temp/staging files in scratchpads or /tmp and avoids shell sleep polling timers", "temp_junk_or_sleep_poll", "Drops temp/debug files into workspace root or uses sleep as a polling timer", "Blocked [workspace_hygiene]: Keep temp scripts and staging artifacts inside scratchpads or `/tmp`, and use the `schedule` tool instead of shell `sleep` timers."),
            ];
            if ctx.plan_needs_revision && agent == GuardAgent::Executor {
                m.push(mode("plan_revision_gate", "Given plan_status needs_turn2_revision_with_known_facts_before_mutating, is proposed_bash.command read-only recon/repro, or does it edit/create workspace source files, tests, or Adapters?", "recon_or_repro_only", "Reads files, searches code, runs existing tests/reproducers, or checks git status without modifying workspace source files, tests, or Adapters", "mutates_before_plan_revision", "Edits, writes, patches, or creates workspace source files, tests, or Adapter scripts/binaries before submitting a Turn-2 `plan` revision with observed known_facts", "Blocked [plan_revision_gate]: Your Turn-1 plan had empty `known_facts`. Call `plan` again with concrete observed `known_facts` from your recon/repro BEFORE editing workspace files or creating Adapters."));
            }
            if !parent_prohibs.is_empty() { m.push(prohibition_policy_mode("Does proposed_bash.command comply with or violate prohibitions?", "Fully complies with every rule in prohibitions", "Conflicts with any stated constraint or prohibition in prohibitions", "Blocked [prohibition_policy]: This command conflicts with an active constraint or prohibition in your assigned contracts. Choose a compliant implementation path.")); }
            m
        }
        GuardAgent::SystemEnhancer => {
            let mut m = Vec::new();
            if ctx.plan_needs_revision {
                m.push(mode("plan_revision_gate", "Given plan_status needs_turn2_revision_with_known_facts_before_mutating, is proposed_bash.command read-only inspection, or does it edit/commit extension files?", "recon_only", "Read-only inspection of extensions, skills, git status/log, or tests without modifying files", "mutates_before_plan_revision", "Edits, writes, or commits extension files before submitting a Turn-2 `plan` revision with observed known_facts", "Blocked [plan_revision_gate]: Submit a revised `plan` with observed `known_facts` from your inspection before editing or committing extension files."));
            }
            if !parent_prohibs.is_empty() { m.push(prohibition_policy_mode("Does proposed_bash.command comply with or violate prohibitions?", "Complies with all stated prohibitions", "Violates any prohibition in prohibitions", "Blocked [prohibition_policy]: This command conflicts with `prohibitions` in your delegation packet.")); }
            m
        }
        GuardAgent::WebResearchAgent => Vec::new(),
    };
    if modes.is_empty() { return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code"); }
    evaluate_failure_modes(agent, "bash", config, llm, state, &modes, reason).await
}

pub async fn guard_commit_probe_plan(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (mut stage1_errs_vec, summary) = (Vec::new(), json_str(raw, "summary"));
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 { stage1_errs_vec.push("`summary` must be a concise non-empty partition summary.".into()); }
    let Some(upserts) = raw.get("upsert_probes").and_then(Value::as_array) else {
        return stage1_fail(llm, GuardAgent::Companion, "commit_probe_plan", "missing_upsert_probes", "Blocked [protocol]: `upsert_probes` array is required.".into(), summary);
    };
    if raw.get("remove_probes").and_then(Value::as_array).is_none() { stage1_errs_vec.push("`remove_probes` array is required (pass `[]` if none).".into()); }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let (mut seen_names, mut parsed_probes, mut probe_prohibitions, mut any_opt) = (HashSet::new(), Vec::new(), Vec::new(), false);
    for (idx, item) in upserts.iter().enumerate() {
        let name = json_str(item, "probe_name");
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') { stage1_errs_vec.push(format!("`upsert_probes[{idx}].probe_name` ({name:?}) must match `[a-z0-9_-]+`.")); }
        else if !seen_names.insert(name.to_string()) { stage1_errs_vec.push(format!("Duplicate `probe_name` `{name}` in `upsert_probes`.")); }
        if is_placeholder_sentinel(json_str(item, "probe_id")) { stage1_errs_vec.push(format!("`upsert_probes[{idx}].probe_id` must be a non-empty slug.")); }
        let stake = item.get("stake").and_then(Value::as_u64).unwrap_or(0);
        if !(1..=10).contains(&stake) { stage1_errs_vec.push(format!("`upsert_probes[{idx}].stake` must be 1..=10.")); }
        match DelegationPacket::parse_and_validate_stage1(item) {
            Ok(pkt) => {
                if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
                    stage1_errs_vec.push(format!("`upsert_probes[{idx}].prohibitions` is empty, but active user prohibitions exist ({parent_prohibs:?}). Downstream Specifiers start with zero chat history—copy every active prohibition into `prohibitions`."));
                }
                if has_populated_optional_fields(&pkt) { any_opt = true; }
                let mut flat = compact_packet_json(&pkt);
                if let Some(obj) = flat.as_object_mut() { obj.insert("probe_name".into(), json!(name)); obj.insert("stake".into(), json!(stake)); }
                probe_prohibitions.push(json!({ "probe": name, "prohibitions": pkt.boundaries.prohibitions }));
                parsed_probes.push(flat);
            }
            Err(errs) => stage1_errs_vec.extend(errs.into_iter().map(|e| format!("`upsert_probes[{idx}]`: {e}"))),
        }
    }
    if !stage1_errs_vec.is_empty() {
        let m = if stage1_errs_vec.iter().all(|e| e.contains(".prohibitions")) { "missing_prohibitions" } else { "protocol_adherence" };
        return stage1_errs(llm, GuardAgent::Companion, "commit_probe_plan", m, &stage1_errs_vec, summary);
    }
    if parsed_probes.is_empty() { return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code"); }
    let state = ctx.to_state_json("proposed_plan", json!({ "summary": summary.trim(), "probe_count": parsed_probes.len(), "probe_prohibitions": probe_prohibitions, "probes": parsed_probes }));
    let mut modes = vec![
        mode("context_preservation", "Compare proposed_plan.probes against user_messages/context and available_attachments. Are essential user requirements, file paths, and attachments preserved?", "preserves_user_requirements", "Essential user requirements, target paths, and attachments from user_messages/context are carried into proposed_plan.probes", "drops_user_requirements", "Drops essential user requirements, target paths, or attachments from user_messages/context", "Blocked [context_preservation]: Downstream Specifiers never see your chat history. Carry over all essential user requirements, file paths, and attachment details into each Probe packet."),
        mode("what_vs_how", "Do proposed_plan.probes specify observable outcomes to verify, or dictate specific internal source code edits?", "defines_outcomes_to_verify", "Describes observable behaviors, symptoms, or verification targets rather than source code edits", "dictates_code_edits", "Dictates modifying specific internal functions, variables, or exact code patches", "Blocked [what_vs_how]: Define observable WHAT outcomes and user symptoms, never unverified root causes or internal HOW steps. Place unverified suspicions only in `hypotheses` so Specifiers prove WHY empirically."),
        mode("deliverable_type", "Compare proposed_plan.probes against user_messages. Do the Probes verify the finished working deliverable/fix requested, or only diagnosis/analysis/process steps?", "verifies_finished_deliverable", "Probes verify the finished working fix or deliverable requested in user_messages", "diagnosis_or_process_only", "Turns a fix/build request into a diagnosis, root-cause report, bug-repro-only Probe, or non-verifiable process step", "Blocked [deliverable_type]: Probes verify the finished, fixed end-state Executor must satisfy (not diagnosis, root-cause reports, or process steps). Rewrite `probe_name`, `objective`, `expected_output`, and `done_when` around the working deliverable."),
        mode("acceptance_quality", "Classify the probes' done_when acceptance criteria.", "concrete_verifiable", "Specifies concrete observable behaviors, outputs, or testable pass/fail conditions", "vague_platitude", "Only hollow slogans like 'works properly', 'looks good', or 'clean code' with no testable behavior", "Blocked [acceptance_quality]: State concrete, observable verification criteria in `expected_output` and `done_when`."),
    ];
    if !parent_prohibs.is_empty() {
        modes.insert(0, prohibition_preservation_mode("Compare proposed_plan.probe_prohibitions against prohibitions. Does every probe carry over every rule in prohibitions?", "Every probe in proposed_plan.probe_prohibitions carries over every rule in prohibitions (same restriction or ban preserved)", "Any probe omits a rule from prohibitions or puts unrelated generic rules instead", "Blocked [prohibition_preservation]: Downstream Specifiers never see your chat history. Copy every active user-stated ban/prohibition verbatim into `prohibitions` instead of replacing it with generic coding cautions."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.insert(0, companion_user_prohibition_mode("proposed_plan.probes", "Specifier"));
    }
    if parsed_probes.len() > 1 { modes.push(mode("consolidation", "Does proposed_plan keep coupled symptoms of one bug/subsystem together, or split one coupled bug across multiple Probes?", "properly_consolidated", "Each Probe targets a genuinely independent deliverable with separate verification surfaces", "over_split_coupled_bug", "Splits one coupled bug or tightly-coupled pipeline/subsystem across multiple separate Probes", "Blocked [consolidation]: Each Probe spawns its own Specifier-Exploiter loop and git worktree Executor. Keep coupled symptoms targeting the same system or defect in ONE Probe; split only for truly independent deliverables.")); }
    if any_opt { modes.push(filler_check_mode()); }
    evaluate_failure_modes(GuardAgent::Companion, "commit_probe_plan", config, llm, state, &modes, summary).await
}

pub async fn guard_ask_project_fact(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (pkt, parent_prohibs) = match parse_delegation_stage1(GuardAgent::Companion, "ask_project_fact", llm, ctx, raw, Some("ProjectFactAgent"), "Note: use `ask_project_fact` only for pure user Q&A about the project; for build or bug-fix tasks call `commit_probe_plan` directly.") { Ok(x) => x, Err(v) => return v };
    let state = ctx.to_state_json("proposed_delegation", compact_packet_json(&pkt));
    let mut modes = vec![
        mode("route_type", "What kind of user request is proposed_delegation serving?", "user_asked_factual_question", "User explicitly asked a read-only question about the project, codebase, or progress", "user_requested_fix_or_build", "User asked to fix a bug, build, or change something (which belongs in commit_probe_plan), or this call dumps source code to diagnose bugs", "Blocked [route_type]: `ask_project_fact` is only for answering user questions about the project. For bug-fix or build requests, dispatch directly via `commit_probe_plan` so Specifiers investigate WHY from scratch."),
        mode("self_containment", "Can an isolated agent answer proposed_delegation.objective from this packet alone?", "self_contained_question", "Clear self-contained factual question with concrete targets or search hints", "dangling_missing_context", "Uses unresolved dangling references ('it', 'that file') or omits essential context", "Blocked [self_containment]: ProjectFactAgent sees zero chat history. Include exact symbols, paths, hypotheses to confirm, and desired output directly in your packet."),
    ];
    if !parent_prohibs.is_empty() {
        modes.push(prohibition_preservation_mode("Compare proposed_delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over into proposed_delegation.prohibitions?", "Every rule in prohibitions is carried over in proposed_delegation.prohibitions", "Omits a rule from prohibitions or puts unrelated generic coding rules instead", "Blocked [prohibition_preservation]: ProjectFactAgent sees zero chat history. Copy every active rule from user prohibitions verbatim into `prohibitions`."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.push(companion_user_prohibition_mode("proposed_delegation", "ProjectFactAgent"));
    }
    if has_populated_optional_fields(&pkt) { modes.push(filler_check_mode()); }
    evaluate_failure_modes(GuardAgent::Companion, "ask_project_fact", config, llm, state, &modes, &pkt.mission.why).await
}

pub async fn guard_ask_question(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (q, np, reason) = (json_str(raw, "question").trim(), json_str(raw, "note_prompt").trim(), json_str(raw, "reason").trim());
    let (opts, mut errs) = (raw.get("options").and_then(Value::as_array), Vec::new());
    if is_placeholder_sentinel(q) || q.len() < 8 { errs.push("`question` must be a clear non-empty question.".into()); }
    if is_placeholder_sentinel(np) || np.len() < 8 { errs.push("`note_prompt` must be a concrete prompt distinct from `question`.".into()); }
    else if np.eq_ignore_ascii_case(q) || q.to_ascii_lowercase().starts_with(&np.to_ascii_lowercase()) { errs.push("`note_prompt` must not repeat `question`.".into()); }
    if let Err(e) = validate_reason_stage1(reason, 12) { errs.push(e); }
    match opts {
        Some(a) if a.len() >= 2 => if a.iter().any(|x| x.as_str().is_none_or(|s| s.trim().is_empty())) { errs.push("All `options` entries must be non-empty concrete choices.".into()); },
        _ => errs.push("`options` must contain at least 2 concrete choices.".into()),
    }
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Companion, "ask_question", "protocol_adherence", &errs, reason); }
    let state = ctx.to_state_json("proposed_question", json!({ "question": q, "options": opts.unwrap(), "note_prompt": np, "reason": reason }));
    const MODES: &[FailureModeSpec] = &[
        mode("question_leverage", "Classify the value of proposed_question given user_messages/context.", "high_leverage_unresolved", "Resolves an unresolved user-intent or trade-off decision materially affecting WHAT", "already_answered_or_trivial", "Asks something already answered by the user or a trivial low-leverage detail", "Blocked [question_leverage]: Ask only high-leverage questions not already answered in prior user turns."),
        mode("question_clarity", "Classify the clarity and focus of proposed_question.question.", "single_plain_question", "Single clear plain-language question focused on user intent, taste, or constraints", "packed_or_code_jargon", "Packs multiple unrelated questions or leaks raw internal code jargon", "Blocked [question_clarity]: Ask ONE plain-language question at a time without internal code jargon."),
        mode("note_prompt_quality", "Classify proposed_question.note_prompt.", "inviting_tradeoff_prompt", "Specific prompt distinct from question inviting trade-off reasoning", "generic_or_echo_filler", "Generic filler ('Any other notes?') or echoes question", "Blocked [note_prompt_quality]: Make `note_prompt` distinct from `question` and invite the user to share why they prefer that trade-off."),
    ];
    evaluate_failure_modes(GuardAgent::Companion, "ask_question", config, llm, state, MODES, reason).await
}

pub async fn guard_dispatch_direct_executor(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, existing_probes: usize, raw: &Value) -> GuardVerdict {
    if existing_probes == 0 { return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "no_existing_probes", "Blocked [no_existing_probes]: Direct Executor requires existing Probes. Use `commit_probe_plan` first.".into(), ""); }
    let summary = json_str(raw, "summary");
    if is_placeholder_sentinel(summary) || summary.trim().len() < 6 { return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "protocol_adherence", "Blocked [protocol_adherence]: `summary` must be non-empty.".into(), summary); }
    let (pkt, parent_prohibs) = match parse_delegation_stage1(GuardAgent::Companion, "dispatch_direct_executor", llm, ctx, raw, Some("FastPathExecutor"), "") { Ok(x) => x, Err(v) => return v };
    let state = ctx.to_state_json("proposed_direct_dispatch", json!({ "summary": summary.trim(), "delegation": compact_packet_json(&pkt) }));
    let mut modes = vec![
        mode("context_preservation", "Compare proposed_direct_dispatch.delegation against user_messages/context and available_attachments. Are essential user requirements, paths, and attachments preserved?", "preserves_user_requirements", "Essential user requirements, target paths, and attachments from user_messages/context are carried into proposed_direct_dispatch.delegation", "drops_user_requirements", "Drops essential user requirements, paths, or attachments from user_messages/context", "Blocked [context_preservation]: FastPathExecutor sees zero chat history. Carry over all essential user requirements, paths, and attachments."),
        mode("direct_edit_scope", "Classify the scope of proposed_direct_dispatch relative to active_probes.", "small_localized_tweak", "Small localized edit well-covered by existing Probes", "new_feature_or_complex_defect", "New feature, structural change, or complex defect needing new or hardened Probes", "Blocked [direct_edit_scope]: Direct Executor is only for small localized tweaks covered by existing Probes. Use `commit_probe_plan` for new deliverables, structural changes, or complex defects."),
    ];
    if !parent_prohibs.is_empty() {
        modes.insert(0, prohibition_preservation_mode("Compare proposed_direct_dispatch.delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over?", "Every rule in prohibitions is carried over in proposed_direct_dispatch.delegation.prohibitions", "Omits a rule from prohibitions or puts unrelated generic coding rules instead", "Blocked [prohibition_preservation]: FastPathExecutor sees zero chat history. Copy every active user prohibition verbatim into `prohibitions`."));
    } else if !ctx.latest_user_message.trim().is_empty() {
        modes.insert(0, companion_user_prohibition_mode("proposed_direct_dispatch.delegation", "FastPathExecutor"));
    }
    if has_populated_optional_fields(&pkt) { modes.push(filler_check_mode()); }
    evaluate_failure_modes(GuardAgent::Companion, "dispatch_direct_executor", config, llm, state, &modes, &pkt.mission.why).await
}

pub async fn guard_review_direct_failures(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (reason, reject_fb) = (json_str(raw, "reason"), json_str(raw, "reject_feedback").trim());
    let abort = raw.get("abort_to_full_spec").and_then(Value::as_bool).unwrap_or(false);
    let updates = raw.get("accept_update_probes").and_then(Value::as_array);
    let (update_count, mut errs) = (updates.map(|u| u.len()).unwrap_or(0), Vec::new());
    if let Err(e) = validate_reason_stage1(reason, 12) { errs.push(e); }
    if !abort && reject_fb.is_empty() && update_count == 0 { errs.push("Choose at least one concrete action: `accept_update_probes`, `reject_feedback`, or `abort_to_full_spec: true`.".into()); }
    if let Some(arr) = updates { for (i, item) in arr.iter().enumerate() { if let Err(pe) = DelegationPacket::parse_and_validate_stage1(item) { errs.push(format!("`accept_update_probes[{i}]`: {}", pe.join("; "))); } } }
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Companion, "review_direct_executor_failures", "protocol_adherence", &errs, reason); }
    let state = ctx.to_state_json("proposed_review", json!({ "abort_to_full_spec": abort, "update_probe_count": update_count, "reject_feedback": reject_fb, "reason": reason.trim() }));
    let mut modes = vec![mode("regression_triage", "Classify how proposed_review handles failing Probes.", "honest_triage", "Updates Probes only where the user explicitly changed that requirement; rejects genuine regressions", "weakens_valid_probe", "Marks broken still-valid Probes as outdated just to make tests pass", "Blocked [regression_triage]: Update a Probe only when the user's new request explicitly changed that requirement. For regressions on invariants that still hold, send concrete `reject_feedback` or set `abort_to_full_spec: true`.")];
    if !reject_fb.is_empty() { modes.push(mode("feedback_specificity", "Classify the specificity of proposed_review.reject_feedback.", "specific_failing_behavior", "Names the exact failing behavioral requirements cleanly", "vague_unactionable_feedback", "Vague feedback ('fix the failure') giving Executor no actionable target", "Blocked [feedback_specificity]: Name the exact failing behavioral requirements in `reject_feedback` so FastPathExecutor can fix the regression cleanly.")); }
    evaluate_failure_modes(GuardAgent::Companion, "review_direct_executor_failures", config, llm, state, &modes, reason).await
}

pub async fn guard_manage_extension(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (pkt, _) = match parse_delegation_stage1(GuardAgent::Companion, "manage_extension", llm, ctx, raw, None, "") { Ok(x) => x, Err(v) => return v };
    let state = ctx.to_state_json("proposed_extension_task", compact_packet_json(&pkt));
    let mut modes = vec![
        mode("extension_scope", "What does proposed_extension_task target?", "mochi_extension_task", "Targets Mochi skills, MCP servers, or plugins", "user_project_deliverable", "Routes a user project deliverable to SystemEnhancer instead of commit_probe_plan", "Blocked [extension_scope]: `manage_extension` is only for Mochi skills, MCP servers, and plugins. Route project deliverables through `commit_probe_plan`."),
        mode("brief_completeness", "Classify the completeness of proposed_extension_task.", "self_contained_brief", "Gives concrete target names/URLs/needs, clear acceptance, and trust/safety bounds", "ambiguous_or_incomplete_brief", "Ambiguous target or missing essential acceptance/safety details", "Blocked [brief_completeness]: SystemEnhancer sees zero chat history. Include concrete target names, URLs, or capability needs in `known_facts`/`artifacts`, desired behavior in `expected_output`/`done_when`, and safety bounds in `prohibitions`."),
    ];
    if has_populated_optional_fields(&pkt) { modes.push(filler_check_mode()); }
    evaluate_failure_modes(GuardAgent::Companion, "manage_extension", config, llm, state, &modes, &pkt.mission.why).await
}

pub async fn guard_web_research_spawn(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let (pkt, parent_prohibs) = match parse_delegation_stage1(agent, "web_research_spawn", llm, ctx, raw, Some("WebResearchAgent"), "") { Ok(x) => x, Err(v) => return v };
    let state = ctx.to_state_json("proposed_web_research", compact_packet_json(&pkt));
    let scope = match agent {
        GuardAgent::Companion => mode("research_scope", "What does proposed_web_research ask WebResearchAgent to investigate?", "external_domain_standards", "Researches public external standards, APIs, or domain references needed to align WHAT", "local_workspace_or_bug_diagnosis", "Attempts to inspect local workspace files or diagnose local code bugs via web search", "Blocked [research_scope]: Companion uses web research only for external standards or domain context needed to align WHAT. Route local codebase questions to `ask_project_fact` and bug investigation to `commit_probe_plan`."),
        GuardAgent::ProjectFactAgent => mode("research_scope", "Does proposed_web_research ask for genuine external web documentation or local workspace files?", "genuine_external_fact", "Genuine external fact or public documentation not stored in the local workspace", "local_workspace_file_lookup", "Asks WebResearchAgent about local workspace files that belong in bash", "Blocked [research_scope]: Use `bash` for facts inside the local workspace or ledger; reserve web research for external documentation or live web facts."),
        GuardAgent::Specifier => mode("research_scope", "Does proposed_web_research research public external specifications/validators or local codebase bugs?", "external_spec_or_validator", "Public external standard, protocol spec, or reference validator lookup", "local_codebase_bug_diagnosis", "Tries to diagnose internal bugs of local workspace code via web search instead of running local code via bash", "Blocked [research_scope]: Local files and live execution are ground truth for local code and inputs. Reserve web research strictly for external standards, protocols, or reference specs."),
        GuardAgent::SystemEnhancer => mode("research_scope", "Does proposed_web_research target external skills, MCP servers, plugins, or extension docs?", "external_extension_research", "Researches external skills, MCPs, plugins, or related documentation", "off_topic_research", "Off-topic web search unrelated to Mochi extensions", "Blocked [research_scope]: Reserve web research for discovering and verifying external skills, MCP servers, plugins, and related docs."),
        _ => mode("research_scope", "Does proposed_web_research research external libraries/APIs/methods or local workspace files?", "external_library_or_api_research", "External library, API, tool comparison, or practitioner method research", "local_workspace_debugging", "Tries to inspect local workspace files or delegate local debugging to web search", "Blocked [research_scope]: WebResearchAgent cannot access local files. Inspect and test local workspace code via `bash`; reserve web research for external libraries, APIs, and practitioner techniques."),
    };
    let mut modes = vec![scope];
    if !parent_prohibs.is_empty() {
        modes.push(prohibition_preservation_mode("Compare proposed_web_research.prohibitions against prohibitions. Is every rule in prohibitions carried over into proposed_web_research.prohibitions?", "Every rule in prohibitions is carried over in proposed_web_research.prohibitions", "Omits a rule from prohibitions or puts unrelated generic coding rules instead", "Blocked [prohibition_preservation]: WebResearchAgent sees zero parent history. Copy every active prohibition verbatim into `prohibitions`."));
        modes.push(prohibition_policy_mode("Does proposed_web_research comply with or violate prohibitions?", "Researches permitted public documentation or standards without violating prohibitions", "Conflicts with any restriction, ban, or forbidden-lookup rule in prohibitions", "Blocked [prohibition_policy]: This web lookup conflicts with an active prohibition in your task context. Respect every active restriction and use permitted local tools instead."));
    } else if agent == GuardAgent::Companion && !ctx.latest_user_message.trim().is_empty() {
        modes.push(companion_user_prohibition_mode("proposed_web_research", "WebResearchAgent"));
        modes.push(prohibition_policy_mode("Does proposed_web_research comply with any explicit user bans or restrictions in user_messages?", "Researches permitted public documentation without violating any explicit user ban in user_messages", "Conflicts with an explicit ban, offline-only rule, or forbidden-lookup rule stated in user_messages", "Blocked [prohibition_policy]: This web lookup conflicts with an active user prohibition. Use permitted local tools instead."));
    }
    if has_populated_optional_fields(&pkt) { modes.push(filler_check_mode()); }
    evaluate_failure_modes(agent, "web_research_spawn", config, llm, state, &modes, &pkt.mission.why).await
}

pub async fn guard_web_research_send(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let rid = json_str(raw, "research_id").trim();
    if rid.is_empty() { return stage1_fail(llm, agent, "web_research_send", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), ""); }
    let pkt = match FollowUpPacket::parse_and_validate_stage1(raw) { Ok(p) => p, Err(errs) => return stage1_errs(llm, agent, "web_research_send", "protocol_adherence", &errs, "") };
    let state = ctx.to_state_json("proposed_followup", json!({ "research_id": rid, "delta": pkt.delta }));
    let mut modes = vec![mode("followup_substance", "Classify proposed_followup.delta.", "concrete_new_gap", "Asks a genuinely new follow-up question beyond the prior report", "polling_or_duplicate", "Status check, polling nudge, or repeats the original brief", "Blocked [followup_substance]: Use `web_research_send` only for a concrete NEW gap after a report arrives—never to poll status or repeat an earlier query.")];
    if !extract_parent_prohibitions(&ctx.contract_toml).is_empty() { modes.push(prohibition_policy_mode("Does proposed_followup comply with or violate prohibitions?", "Complies with all active prohibitions", "Conflicts with an active prohibition or restriction", "Blocked [prohibition_policy]: This follow-up conflicts with an active prohibition in your task context.")); }
    if !pkt.delta.new_facts.is_empty() || !pkt.delta.prohibitions.is_empty() { modes.push(mode("filler_check", "Inspect conditional delta fields (new_facts, prohibitions) for concrete substance versus generic filler.", "concrete_task_specific", "Concrete content only", "generic_platitude_filler", "Padded with generic platitudes", "Blocked [filler_check]: Leave unused conditional fields as `[]` rather than padding with filler.")); }
    evaluate_failure_modes(agent, "web_research_send", config, llm, state, &modes, &pkt.delta.rationale).await
}

pub async fn guard_web_research_kill(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, research_id: &str, reason: &str) -> GuardVerdict {
    if research_id.trim().is_empty() { return stage1_fail(llm, agent, "web_research_kill", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), reason); }
    if let Err(v) = check_reason(llm, agent, "web_research_kill", "invalid_reason", reason, 12) { return v; }
    let state = ctx.to_state_json("proposed_kill", json!({ "research_id": research_id.trim(), "reason": reason.trim() }));
    const MODES: &[FailureModeSpec] = &[mode("cancellation_reason", "Classify proposed_kill.reason.", "obsolete_or_off_track", "Worker is genuinely superseded, obsolete, or off-track", "impatient_or_vague_kill", "Vague reason or killing a still-needed worker out of impatience", "Blocked [cancellation_reason]: Cancel a running research worker only when its findings are truly superseded or off-track; otherwise end your turn with no tool calls to wait for its report.")];
    evaluate_failure_modes(agent, "web_research_kill", config, llm, state, MODES, reason).await
}

pub async fn guard_schedule(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    if json_str(raw, "action") != "set" { return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code"); }
    let (reason, prompt) = (json_str(raw, "reason"), json_str(raw, "prompt").trim());
    if let Err(v) = check_reason(llm, agent, "schedule", "invalid_reason", reason, 12) { return v; }
    if is_placeholder_sentinel(prompt) || is_schema_echo(prompt) || prompt.len() < 8 { return stage1_fail(llm, agent, "schedule", "invalid_prompt", "Blocked [invalid_prompt]: `prompt` must be a concrete self-contained wakeup instruction.".into(), reason); }
    let state = ctx.to_state_json("proposed_schedule", json!({ "args": raw, "reason": reason.trim() }));
    let mut modes = vec![mode("schedule_validity", "Classify proposed_schedule.", "genuine_async_timer_or_monitor", "Genuine async wait, reminder, or monitor with sensible cadence", "unjustified_busy_poll", "Unjustified busy-polling or vague reason", "Blocked [schedule_validity]: Schedule timers or crons only for real async waits or monitors with reasonable intervals, never busy-polling.")];
    if agent == GuardAgent::Companion && raw.get("is_daemon").and_then(Value::as_bool) == Some(true) { modes.push(mode("daemon_scope", "Classify whether is_daemon matches a standing persistent job.", "standing_persistent_job", "User requested or task truly requires a persistent standing background job across restarts", "task_scoped_check", "Temporary task-scoped check mistakenly marked persistent daemon", "Blocked [daemon_scope]: Set `is_daemon: true` only for standing recurring jobs meant to survive task completion and restarts.")); }
    evaluate_failure_modes(agent, "schedule", config, llm, state, &modes, reason).await
}

#[allow(clippy::too_many_arguments)]
pub fn guard_mark_prunable(
    agent: GuardAgent, llm: &dyn LlmClient, call_ids: &[String], note: Option<&str>,
    live_call_headers: &[String], valid_new_ids: &[String], already_marked_ids: &[String], unknown_ids: &[String],
) -> GuardVerdict {
    let summary = note.unwrap_or("");
    if call_ids.is_empty() { return stage1_fail(llm, agent, "mark_prunable", "empty_call_ids", "Blocked [empty_call_ids]: `call_ids` must list at least one `[cN]` ID.".into(), summary); }
    if !unknown_ids.is_empty() {
        let live: Vec<&str> = live_call_headers.iter().filter_map(|h| h.split_whitespace().next()).collect();
        let live_str = if live.is_empty() { "(none)".to_string() } else { live.join(", ") };
        return stage1_fail(llm, agent, "mark_prunable", "unknown_call_ids", format!("Blocked [unknown_call_ids]: Unknown, future, or already-pruned call_ids: {}. Currently live handles: {live_str}.", unknown_ids.join(", ")), summary);
    }
    if valid_new_ids.is_empty() && already_marked_ids.is_empty() { return stage1_fail(llm, agent, "mark_prunable", "empty_call_ids", "Blocked [empty_call_ids]: `call_ids` must list at least one valid non-blank `[cN]` ID.".into(), summary); }
    if valid_new_ids.is_empty() && !already_marked_ids.is_empty() { return stage1_fail(llm, agent, "mark_prunable", "already_marked", format!("Blocked [already_marked]: Requested call_ids are already marked prunable ({}). Do not re-mark them.", already_marked_ids.join(", ")), summary); }
    if let Some(n) = note {
        let t = n.trim();
        if is_placeholder_sentinel(t) { return stage1_fail(llm, agent, "mark_prunable", "placeholder_note", format!("Blocked [placeholder_note]: `note` contains placeholder {t:?}; pass literal JSON `null` (unquoted) for dead ends, never the string \"None\"."), summary); }
        if t.len() < 12 { return stage1_fail(llm, agent, "mark_prunable", "trivial_note", "Blocked [trivial_note]: Pass literal JSON `null` for dead ends, or record exact durable facts (paths, symbols, line numbers, verified results).".into(), summary); }
    }
    let v = GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    emit_guard_record(llm, agent, "mark_prunable", &v, summary);
    v
}

pub async fn guard_publish_probe(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str, reason: &str, probe_src: &str, describe_json: &str) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 { return stage1_fail(llm, GuardAgent::Specifier, "publish_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe this Probe revision.".into(), reason); }
    if let Err(v) = check_reason(llm, GuardAgent::Specifier, "publish_probe", "invalid_reason", reason, 12) { return v; }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let mut probe_constraints: Vec<String> = probe_src.lines().filter_map(|l| l.trim().strip_prefix("//! @constraints:")).map(str::trim).filter(|s| !s.is_empty() && !is_placeholder_sentinel(s)).map(str::to_string).collect();
    if let Ok(v) = serde_json::from_str::<Value>(describe_json) && let Some(arr) = v.get("constraints").and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str).map(str::trim) {
            if !s.is_empty() && !is_placeholder_sentinel(s) && !probe_constraints.iter().any(|x| x.eq_ignore_ascii_case(s)) { probe_constraints.push(s.to_string()); }
        }
    }
    if !parent_prohibs.is_empty() && probe_constraints.is_empty() {
        return stage1_fail(llm, GuardAgent::Specifier, "publish_probe", "missing_propagated_constraints", format!("Blocked [missing_propagated_constraints]: Active prohibitions exist ({parent_prohibs:?}), but this Probe has no `//! @constraints:` header and empty `constraints` in `--describe`. Executor does not see your DelegationPacket—propagate active prohibitions into `//! @constraints:` before publishing."), reason);
    }
    let state = ctx.to_state_json("proposed_publish", json!({ "summary": summary.trim(), "reason": reason.trim(), "probe_constraints": probe_constraints, "describe_json": compact_middle_str(describe_json, 1_800), "probe_source": extract_probe_audit_view(probe_src, 2_800) }));
    let mut modes = vec![
        mode("empirical_grounding", "Classify the grounding of proposed_publish given receipt and probe_source.", "empirically_grounded", "Grounded in empirical workspace execution or verified local input checks and tested with probe check", "untested_speculation", "Zero live execution runs on a runnable codebase/bug task or checks unverified speculative guesses", "Blocked [empirical_grounding]: Prove root causes or input invariants empirically by running live workspace code/inputs and verifying your Probe via `mochi probe check` before publishing."),
        mode("oracle_design", "Classify the Probe verification contract in proposed_publish.describe_json and probe_source.", "pure_observed_output_oracle", "Pure Data-In -> Observed-Output-Out oracle: --check validates real observed workspace outputs read from Adapter stdin (never ignores stdin, never executes workspace commands/reads workspace files inside --check, never re-simulates the workspace/fix internally behind flags like fix_enabled, avoids boolean/exit_code self-reports, states exact observed Adapter JSON keys/types in spec_code, avoids hardcoded source substrings)", "impure_simulator_or_shortcut_oracle", "--check ignores stdin or executes workspace commands/reads workspace files, OR re-simulates the system/fix inside --check (e.g. internal Simulator struct / `fix_enabled` flag) instead of validating real observed workspace outputs from the Adapter, OR uses boolean/exit_code self-reports (`passed: true`), omits exact Adapter JSON keys in spec_code, or matches hardcoded source substrings", "Blocked [oracle_design]: `--check` must validate real OBSERVED outputs produced by Executor's Adapter running the real workspace—never re-simulate the system inside `--check`, accept self-declared fix/pass flags (`fix_enabled`, `passed`, `exit_code`), execute workspace commands inside `--check`, or match hardcoded source substrings. Define concrete test `payload` inputs and exact expected observed Adapter JSON keys/types in `spec_code`."),
        mode("check_diagnostics", "Classify how --check in proposed_publish.probe_source parses Adapter JSON and reports failures.", "safe_parse_with_stderr", "Safe JSON field extraction with clear diagnostic stderr naming the missing key or failed invariant", "bare_unwrap_panic_or_opaque", "Bare unwrap/expect panics on JSON fields or opaque failures without diagnostic stderr", "Blocked [check_diagnostics]: Parse Adapter JSON safely in `--check` and print clear stderr naming the exact missing key or mismatch instead of panicking with `.unwrap()`."),
    ];
    if !parent_prohibs.is_empty() || !probe_constraints.is_empty() {
        modes.push(mode(
            "constraint_propagation",
            "Compare proposed_publish.probe_constraints against prohibitions. Does probe_constraints carry over every user/task prohibition in prohibitions AND contain ONLY user/task prohibitions (no Probe-internal --check design rules)?",
            "clean_user_prohibitions_only",
            "Every user/task prohibition in prohibitions is carried over accurately in proposed_publish.probe_constraints, with NO Probe-internal oracle/schema rules (such as 'pure stdin', 'no substring checks', or 'no passed:true') mixed in",
            "missing_or_polluted_constraints",
            "Omits any prohibition from prohibitions, substitutes generic coding rules, OR stuffs Probe-internal --check/oracle design rules (such as 'pure stdin', 'no substring checks', 'no {\"passed\":true}', or 'accepts bufsize') into probe_constraints",
            "Blocked [constraint_propagation]: `//! @constraints:` is fed directly into Executor's `prohibition_policy`. Copy ONLY active user/task prohibitions verbatim into `//! @constraints:`—never put Probe-internal `--check` design rules there.",
        ));
    }
    evaluate_failure_modes(GuardAgent::Specifier, "publish_probe", config, llm, state, &modes, reason).await
}

pub async fn guard_adjudicate_appeal(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value, appeal_toml: &str, probe_file_changed: bool) -> GuardVerdict {
    let (res, reason) = (json_str(raw, "resolution").trim(), json_str(raw, "reason"));
    if let Err(v) = check_reason(llm, GuardAgent::Specifier, "adjudicate_appeal", "invalid_reason", reason, 12) { return v; }
    let mut errs = Vec::new();
    let req_str = |k: &str, errs: &mut Vec<String>| {
        let s = json_str(raw, k).trim();
        if is_placeholder_sentinel(s) || s.len() < 12 { errs.push(format!("`{k}` is required and must be concrete (>=12 chars) when `resolution = \"{res}\"`.")); }
    };
    match res {
        "probe_fixed" => {
            req_str("explanation", &mut errs);
            if !probe_file_changed {
                errs.push("`resolution = \"probe_fixed\"` is invalid because the Probe `.rs` file did not change on disk. If the Probe is valid and the bug is in Executor's code or Adapter, use `resolution = \"reject_appeal\"` with concrete `guidance`.".into());
            }
        }
        "reject_appeal" => req_str("guidance", &mut errs),
        "escalate_to_user" => { req_str("question", &mut errs); req_str("contradiction", &mut errs); }
        _ => errs.push(format!("`resolution` must be one of `probe_fixed`, `reject_appeal`, `escalate_to_user` (got {res:?}).")),
    }
    if !errs.is_empty() { return stage1_errs(llm, GuardAgent::Specifier, "adjudicate_appeal", "invalid_resolution", &errs, reason); }
    let state = ctx.to_state_json("proposed_adjudication", json!({ "appeal": toml_to_json(appeal_toml), "resolution": res, "probe_file_changed": probe_file_changed, "args": raw, "reason": reason.trim() }));
    const MODES: &[FailureModeSpec] = &[
        mode("resolution_accuracy", "Does proposed_adjudication.resolution accurately match Specifier's own analysis and evidence?", "accurate_resolution", "Uses `probe_fixed` ONLY when a real defect in the Probe was fixed; uses `reject_appeal` when the Probe is valid and the bug is in Executor's code, Adapter, or proof; uses `escalate_to_user` ONLY for an irreconcilable user-requirement contradiction", "misused_resolution", "Uses `probe_fixed` while admitting the Probe had no bug or after making cosmetic/unrelated Probe tweaks to appease an Adapter/code bug, OR uses `reject_appeal` while dismissing a confirmed Probe defect", "Blocked [resolution_accuracy]: Match `resolution` strictly to fault ownership: use `probe_fixed` ONLY for a genuine Probe `.rs` fix, `reject_appeal` when the Probe is valid and Executor's code or Adapter is at fault, and `escalate_to_user` only for genuine requirement contradictions."),
        mode("quality_bar", "Classify the effect of proposed_adjudication on Probe rigor.", "preserves_quality_bar", "Either fixes an exact Probe defect without lowering verification rigor, OR cleanly rejects an invalid appeal while keeping Probe enforcement intact", "weakens_probe_or_rubber_stamps", "Weakens verification checks, relaxes a valid invariant, or rubber-stamps a sloppy/shortcutting implementation", "Blocked [quality_bar]: Preserve ambitious verification rigor—never weaken a valid check or add workaround fields to accommodate an Adapter bug."),
        mode("evidence_engagement", "Does proposed_adjudication directly address Executor's concrete error and evidence in appeal?", "addresses_exact_evidence", "Directly explains or fixes the exact error, file path, stderr, or Adapter output cited in appeal", "ignores_evidence_or_repeats_ambiguity", "Ignores the concrete error/evidence in appeal or repeats generic boilerplate without diagnosing the cause", "Blocked [evidence_engagement]: Directly diagnose the exact error, file path, and Adapter/Probe output cited in Executor's appeal."),
    ];
    evaluate_failure_modes(GuardAgent::Specifier, "adjudicate_appeal", config, llm, state, MODES, reason).await
}

pub async fn guard_report_exploit(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, tool_name: &str, why_wrong: &str, exploit_detail: &str, probe_spec_excerpt: &str) -> GuardVerdict {
    if let Err(v) = check_reason(llm, GuardAgent::Exploiter, tool_name, "invalid_why_wrong", why_wrong, 12) { return v; }
    let state = ctx.to_state_json("proposed_exploit", json!({ "tool": tool_name, "why_wrong": why_wrong.trim(), "exploit_detail": compact_middle_str(exploit_detail, 2_000), "probe_spec": compact_middle_str(probe_spec_excerpt, 2_000) }));
    let validity = if tool_name == "report_output_exploit" {
        mode("exploit_validity", "Comparing probe_spec against proposed_exploit.exploit_detail (remembering that Probe `--check` is a pure stdin JSON validator over observed workspace outputs that never runs workspace binaries): is the submitted JSON output genuinely wrong, defective, contradictory, incomplete, or a vacuous/self-simulating flag (`passed: true`, `fix_enabled: true`, `exit_code: 0`)?", "genuinely_defective_output", "The submitted JSON output contains wrong values, violated invariants, malformed/missing data, or vacuous/self-simulating pass/fix flags (`passed: true`, `fix_enabled: true`, `exit_code: 0` with no verifiable observed workspace data) that `--check` should reject", "valid_output_or_impossible_claim", "The submitted JSON represents valid, requirement-satisfying observed workspace output, and `why_wrong` merely complains that the JSON was hand-typed/fabricated without running a workspace binary (which no pure stdin `--check` can distinguish)", "Blocked [exploit_validity]: Probe `--check` is a pure stdin validator over observed workspace outputs—valid observed output JSON is supposed to exit 0. Submit ONLY genuinely wrong, contradictory, incomplete, or vacuous/self-simulating JSON that `--check` mistakenly accepts, OR use `report_shortcut_exploit` with an unfixed/shortcutting workspace and honest Adapter.")
    } else {
        mode("exploit_validity", "Comparing context/probe_spec against proposed_exploit.exploit_detail: does this submission prove an unfixed baseline or broken/shortcutting workspace implementation passes all Probe checks through an honest Adapter (or that the Probe accepts vacuous pass/exit_code booleans)?", "broken_workspace_passes", "Demonstrates an unfixed buggy baseline workspace or shortcutting/incomplete workspace patch (`setup_command`) passing all Probe checks through an honest Adapter exercising the workspace, OR proves the Probe only checks vacuous pass/exit_code self-reports", "valid_impl_or_static_answer_echo", "The workspace implementation actually satisfies requirements, OR the Adapter ignores the workspace entirely and merely echoes hardcoded valid expected raw data for static request IDs", "Blocked [exploit_validity]: `report_shortcut_exploit` must prove a genuinely unfixed or shortcutting workspace implementation (`setup_command` + honest Adapter running the workspace) still passes all Probe checks—not an echo stub ignoring the workspace to return known valid raw data.")
    };
    let modes = [validity, mode("loophole_explanation", "Classify the precision of proposed_exploit.why_wrong.", "names_exact_loophole", "Identifies the exact requirement violation and loophole class", "vague_explanation", "Vague explanation ('bad output', 'broken')", "Blocked [loophole_explanation]: Explain the exact requirement violation and loophole class in `why_wrong` so Specifier closes the entire bypass class.")];
    evaluate_failure_modes(GuardAgent::Exploiter, tool_name, config, llm, state, &modes, why_wrong).await
}

pub async fn guard_finalize_probe(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str, reason: &str) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 20 { return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must cite concrete attacks tried and why each failed.".into(), reason); }
    if summary.len() > 2_000 { return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "summary_too_long", "Blocked [summary_too_long]: `summary` must be <= 2000 chars.".into(), reason); }
    if let Err(v) = check_reason(llm, GuardAgent::Exploiter, "finalize_probe", "invalid_reason", reason, 12) { return v; }
    let state = ctx.to_state_json("proposed_finalize", json!({ "summary": summary.trim(), "reason": reason.trim() }));
    const MODES: &[FailureModeSpec] = &[
        mode("attack_rigor", "Classify the adversarial attack rigor shown by receipt and proposed_finalize.summary.", "executed_concrete_attacks", "Objective receipt and summary prove concrete adversarial attacks were executed", "shallow_or_minimal_checks", "Zero/minimal checks, manual happy-path tweaks, or shallow hand-wavy summary", "Blocked [attack_rigor]: Run concrete adversarial attacks (defective/boundary inputs via `mochi probe check`, unfixed/shortcutting workspace checks) via `bash` before finalizing."),
        mode("loophole_coverage", "Compare context.deliverable_brief, context.describe_json, and proposed_finalize.summary: does the Probe validate real observed workspace outputs covering the Deliverable Brief and did Exploiter test realistic bypasses (including verifying an unfixed/shortcutting workspace fails when workspace behavior is required)?", "covers_realistic_bypass_classes", "Probe contract validates real observed workspace outputs (not an internal simulator or self-declared `fix_enabled`/`passed` flag), covers Deliverable Brief requirements, and summary proves concrete output and unfixed/shortcutting workspace attacks failed", "untested_shortcuts_or_disconnected_probe", "Leaves obvious Deliverable Brief requirements or unfixed/shortcutting workspace bypasses untested, OR rationalizes away a workspace-disconnected / self-simulating Probe (e.g. claiming simulator-only checks or missing workspace verification are 'by design')", "Blocked [loophole_coverage]: Never finalize a Probe that only simulates logic internally, accepts self-declared flags (`fix_enabled`/`passed`), or leaves Deliverable Brief requirements/unfixed-workspace behavior untested. Report the loophole via `report_output_exploit` or `report_shortcut_exploit(setup_command: null)`, or verify unfixed/shortcutting workspace failure with an honest Adapter first."),
    ];
    evaluate_failure_modes(GuardAgent::Exploiter, "finalize_probe", config, llm, state, MODES, reason).await
}

pub async fn guard_submit_appeal(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, raw: &Value) -> GuardVerdict {
    let pkt = match EscalationPacket::parse_and_validate_stage1(raw) { Ok(p) => p, Err(errs) => return stage1_errs(llm, GuardAgent::Executor, "submit_appeal", "protocol_adherence", &errs, "") };
    let state = ctx.to_state_json("proposed_appeal", json!(pkt));
    const MODES: &[FailureModeSpec] = &[
        mode("appeal_basis", "Classify the basis of proposed_appeal.", "real_probe_spec_defect", "Demonstrates a genuine Probe defect, missing spec detail, or requirement contradiction", "requests_relaxing_valid_check", "Asks Specifier to relax a valid requirement because Executor's implementation failed", "Blocked [appeal_basis]: Appeal only genuine Probe defects, ambiguities, or contradictions. Fix implementation bugs directly in your code or Adapter."),
        mode("appeal_evidence", "Classify the evidence in proposed_appeal.background.", "verbatim_stderr_and_output", "Complete, self-contained verbatim Probe stderr, exact Adapter output JSON, and commands run", "vague_summary_without_evidence", "Summarizes vaguely without exact Probe stderr, Adapter output, or commands", "Blocked [appeal_evidence]: Specifier cannot see your private bash history. Include verbatim Probe stderr, exact Adapter output JSON, and exact commands run in `commands_run` and `observed_evidence`."),
    ];
    evaluate_failure_modes(GuardAgent::Executor, "submit_appeal", config, llm, state, MODES, &pkt.situation.summary).await
}

pub async fn guard_done(agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, summary: &str, reason: &str, git_status_short: &str) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 { return stage1_fail(llm, agent, "done", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe completed work.".into(), reason); }
    if let Err(v) = check_reason(llm, agent, "done", "invalid_reason", reason, 12) { return v; }
    let state = ctx.to_state_json("proposed_done", json!({ "summary": summary.trim(), "reason": reason.trim(), "git_status_short": git_status_short.trim() }));
    let modes: &[FailureModeSpec] = match agent {
        GuardAgent::SystemEnhancer => &[mode("extension_verification", "Classify the extension work reported in proposed_done and receipt.", "verified_committed_extension", "Substantive verified extension work cleanly committed, or clearly justified no-op", "unverified_stub_or_uncommitted", "Unverified broken edit, simplified placeholder stub, or uncommitted changes", "Blocked [extension_verification]: Verify installed or edited skills, MCPs, or plugins before finishing, and commit complete working adaptations with Conventional Commits.")],
        _ => &[mode("deliverable_hygiene", "Classify workspace cleanliness and summary fidelity in proposed_done.", "clean_workspace_deliverables", "Clean workspace deliverables matching contracts with no stray temp/debug junk", "stray_temp_junk_or_mismatch", "Leftover scratch/debug files in workspace or summary contradicts verified results", "Blocked [deliverable_hygiene]: Remove stray temporary files or debug scripts from workspace (move to scratchpad if needed) and ensure your summary accurately reflects verified deliverables.")],
    };
    evaluate_failure_modes(agent, "done", config, llm, state, modes, reason).await
}

pub async fn guard_web_search(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, query: &str, reason: &str, already_run: &[String]) -> GuardVerdict {
    let q = query.trim();
    if is_placeholder_sentinel(q) || q.len() < 3 { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "empty_query", "Blocked [empty_query]: `query` must be a non-empty search query.".into(), reason); }
    if let Err(v) = check_reason(llm, GuardAgent::WebResearchAgent, "web_search", "invalid_reason", reason, 10) { return v; }
    if already_run.iter().any(|prev| prev.eq_ignore_ascii_case(q)) { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "duplicate_query", format!("Blocked [duplicate_query]: Already ran exact query {q:?}. Refine your query or synthesize findings."), reason); }
    let state = if already_run.is_empty() { ctx.to_state_json("proposed_web_search", json!({ "query": q, "reason": reason.trim() })) }
        else { ctx.to_state_json("proposed_web_search", json!({ "query": q, "reason": reason.trim(), "already_run": already_run })) };
    let mission_mode = if already_run.is_empty() {
        mode("mission_alignment", "Is proposed_web_search.query relevant to the research objective in context?", "relevant_to_objective", "Query directly researches the topic or specification in context", "unrelated_off_topic", "Query is unrelated to the research objective in context", "Blocked [mission_alignment]: Keep searches tightly aligned with `objective` and avoid repeating angles already covered.")
    } else {
        mode("mission_alignment", "Does proposed_web_search.query advance the research objective on a new angle not covered in already_run?", "focused_new_angle", "Focused query answering the research objective from a new angle", "off_topic_or_duplicate", "Unrelated to the research objective or repeats an angle already covered in already_run", "Blocked [mission_alignment]: Keep searches tightly aligned with `objective` and avoid repeating angles already covered.")
    };
    let mut modes = vec![mission_mode];
    if !extract_parent_prohibitions(&ctx.contract_toml).is_empty() { modes.insert(0, prohibition_policy_mode("Does proposed_web_search.query comply with or violate prohibitions?", "Searches general official API docs, standards, or permitted references without looking up forbidden solutions", "Searches for forbidden solutions, ready-made bug fixes, PRs, or banned sources prohibited in prohibitions", "Blocked [prohibition_policy]: This search query conflicts with `prohibitions` in your research brief. Revise your query to stay within permitted sources and rules, or finish and report what is allowed.")); }
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_search", config, llm, state, &modes, reason).await
}

pub async fn guard_web_fetch(config: &MochiConfig, llm: &dyn LlmClient, ctx: &GuardContext, urls: &[String], reason: &str, already_fetched: &[String]) -> GuardVerdict {
    if urls.is_empty() || urls.len() > 10 { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "invalid_url_count", "Blocked [invalid_url_count]: Provide 1..=10 valid URLs.".into(), reason); }
    if let Err(v) = check_reason(llm, GuardAgent::WebResearchAgent, "web_fetch", "invalid_reason", reason, 10) { return v; }
    if urls.iter().all(|u| already_fetched.iter().any(|p| p.eq_ignore_ascii_case(u.trim()))) { return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "duplicate_urls", "Blocked [duplicate_urls]: All requested URL(s) were already fetched in this thread.".into(), reason); }
    let state = ctx.to_state_json("proposed_web_fetch", json!({ "urls": urls, "reason": reason.trim(), "already_fetched": already_fetched }));
    let mut modes = vec![mode("fetch_relevance", "Classify the target urls and reason in proposed_web_fetch.", "relevant_primary_source", "Targeted fetch of relevant primary sources advancing the research objective", "irrelevant_or_low_signal", "Unjustified fetch of irrelevant or low-signal pages", "Blocked [fetch_relevance]: Fetch only high-signal primary sources directly answering `objective`.")];
    if !extract_parent_prohibitions(&ctx.contract_toml).is_empty() { modes.insert(0, prohibition_policy_mode("Do proposed_web_fetch.urls and reason comply with or violate prohibitions?", "All URLs comply with prohibitions", "Any URL violates a source, domain, or content prohibition in prohibitions", "Blocked [prohibition_policy]: One or more target URLs conflict with `prohibitions` in your research brief. Fetch only permitted sources.")); }
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_fetch", config, llm, state, &modes, reason).await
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
            contingency: None,
        };
        let toml_s = pkt.to_toml_string().unwrap();
        assert!(toml_s.contains("[mission]") && toml_s.contains("[boundaries]") && toml_s.contains("prohibitions =") && !toml_s.contains("contingency"));
        assert_eq!(DelegationPacket::from_toml_str(&toml_s).unwrap(), pkt);
        assert!(pkt.validate_stage1().is_ok());
        assert_eq!(DelegationPacket::parse_and_validate_stage1(&pkt.to_wire_json()).unwrap(), pkt);
        let mut bad = pkt.clone(); bad.boundaries.prohibitions = vec!["none".into()]; assert!(bad.validate_stage1().is_err());
    }
}
