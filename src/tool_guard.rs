//! Universal Two-Stage Tool Governance Engine (`ToolGuard`) and incremental `UserIntentTracker`.
//!
//! Stage 1 (deterministic code, 0ms): enforces protocol adherence, structural completeness,
//! Core-vs-Conditional empty discipline (`[]`/`null`, no fake-empty sentinels), active
//! prohibition propagation across delegation boundaries, and mechanical preconditions distinct
//! to each `(agent, tool)` pair.
//!
//! Stage 2 (Decision Model `decide_batch` using 1-hop `type: "choice"` semantic classifications
//! over lean factual JSON state, single threshold `0.65`, fail-closed): assumes Stage 1 passed
//! and classifies action target, justification, routing, pacing, policy compliance, and honesty.

use crate::config::{DeciderKind, MochiConfig};
use crate::llm::{DecisionChoice, LlmClient, ResponseItem, ResponseRequest, ToolChoice, compact_middle_str};
use crate::openai_types::ToolDefinition;
use crate::protocol::{
    DelegationPacket, EscalationPacket, FollowUpPacket, UserIntentState, is_placeholder_sentinel,
    is_schema_echo,
};
use crate::system_log::{self, GuardEventRecord, SystemEventKind};
use crate::tools::verdict_decider_tools;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

/// Single global pass probability threshold for Stage-2 Decision Model checks.
pub const GUARD_PASS_THRESHOLD: f32 = 0.65;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardAgent {
    Companion,
    ProjectFactAgent,
    Specifier,
    Exploiter,
    Executor,
    FastPathExecutor,
    SystemEnhancer,
    WebResearchAgent,
}

impl GuardAgent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Companion => "companion",
            Self::ProjectFactAgent => "project_fact",
            Self::Specifier => "specifier",
            Self::Exploiter => "exploiter",
            Self::Executor => "executor",
            Self::FastPathExecutor => "fast_executor",
            Self::SystemEnhancer => "system_enhancer",
            Self::WebResearchAgent => "web_research",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FailureModeSpec {
    pub id: &'static str,
    pub question: &'static str,
    pub pass_label: &'static str,
    pub pass_crit: &'static str,
    pub fail_label: &'static str,
    pub fail_crit: &'static str,
    pub reinforcement: &'static str,
}

#[derive(Debug, Clone)]
pub struct GuardVerdict {
    pub passed: bool,
    pub stage: u8,
    pub scores: BTreeMap<String, f32>,
    pub failed_modes: Vec<String>,
    pub feedback: String,
    pub latency_ms: u64,
    pub backend: String,
}

impl GuardVerdict {
    pub fn allow(stage: u8, scores: BTreeMap<String, f32>, latency_ms: u64, backend: impl Into<String>) -> Self {
        Self {
            passed: true,
            stage,
            scores,
            failed_modes: Vec::new(),
            feedback: String::new(),
            latency_ms,
            backend: backend.into(),
        }
    }

    pub fn block_stage1(mode: &str, msg: impl Into<String>) -> Self {
        Self {
            passed: false,
            stage: 1,
            scores: BTreeMap::new(),
            failed_modes: vec![mode.to_string()],
            feedback: msg.into(),
            latency_ms: 0,
            backend: "stage1_code".into(),
        }
    }
}

/// Compact objective command receipt kept per agent so Decision Models verify real execution state
/// without reading raw transcripts.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CommandReceiptEntry {
    pub cmd: String,
    pub exit: Option<i32>,
    pub out_chars: usize,
    pub is_live_exec: bool,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct AgentReceipt {
    pub total_bash: usize,
    pub live_exec_runs: usize,
    pub read_only_runs: usize,
    pub probe_check_runs: usize,
    pub web_spawns: usize,
    pub blocked_bypasses: usize,
    pub exploits_patched: usize,
    pub appeal_count: usize,
    pub recent_commands: Vec<CommandReceiptEntry>,
    pub last_probe_summary: String,
}

impl AgentReceipt {
    pub fn record_bash(&mut self, cmd: &str, exit: Option<i32>, out_chars: usize) {
        self.total_bash += 1;
        let is_probe_check = cmd.contains("mochi probe check") || cmd.contains("mochi probe run");
        if is_probe_check {
            self.probe_check_runs += 1;
        }
        let is_live_exec = is_probe_check || looks_like_live_execution(cmd);
        if is_live_exec {
            self.live_exec_runs += 1;
        } else {
            self.read_only_runs += 1;
        }
        if self.recent_commands.len() >= 5 {
            self.recent_commands.remove(0);
        }
        self.recent_commands.push(CommandReceiptEntry {
            cmd: cmd.chars().take(120).collect(),
            exit,
            out_chars,
            is_live_exec,
        });
    }
}

fn is_passive_static_read(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    // Any file-write redirection (excluding fd redirects like `2>&1` or `/dev/null`) or in-place edit is live work.
    let no_fd_redirs = trimmed
        .replace("2>&1", " ")
        .replace("1>&2", " ")
        .replace("2>/dev/null", " ")
        .replace("2> /dev/null", " ")
        .replace(">/dev/null", " ")
        .replace("> /dev/null", " ");
    if no_fd_redirs.contains('>') || trimmed.contains("tee ") || trimmed.contains("sed -i") || trimmed.contains("perl -i") {
        return false;
    }
    const READONLY_BINS: &[&str] = &[
        "cat", "head", "tail", "sed", "awk", "rg", "grep", "egrep", "fgrep", "find",
        "ls", "tree", "wc", "file", "stat", "pwd", "nl", "less", "more", "cut", "sort",
        "uniq", "diff", "echo", "printf", "readlink", "realpath", "which", "env", "xargs",
    ];
    let mut saw_segment = false;
    for seg in trimmed.split(['|', ';', '&']) {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        saw_segment = true;
        let mut parts = seg.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if first == "git" {
            let sub = parts.next().unwrap_or("");
            if !matches!(sub, "status" | "log" | "diff" | "show" | "branch" | "rev-parse" | "ls-files") {
                return false;
            }
            continue;
        }
        if !READONLY_BINS.contains(&first) {
            return false;
        }
    }
    saw_segment
}

fn looks_like_live_execution(cmd: &str) -> bool {
    !is_passive_static_read(cmd)
}

/// Bounded, complete grounded context serialized to lean factual JSON for Stage-2 auditing.
/// Never passes full transcripts, truncated transcript tails, or normative policy prose.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GuardContext {
    pub agent: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub contract_toml: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub latest_user_message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_probes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub available_attachments: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub full_transcript_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub assigned_probe_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<AgentReceipt>,
}

/// Extracts active prohibition strings structurally from `UserIntentState` (`prohibitions`),
/// Probe contracts (`constraints`), or `DelegationPacket` (`[boundaries].prohibitions`) TOML.
fn extract_parent_prohibitions(contract_toml: &str) -> Vec<String> {
    let Ok(val) = toml::from_str::<toml::Value>(contract_toml) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for arr in [
        val.get("prohibitions").and_then(toml::Value::as_array),
        val.get("constraints").and_then(toml::Value::as_array),
        val.get("boundaries")
            .and_then(|b| b.get("prohibitions"))
            .and_then(toml::Value::as_array),
    ]
    .into_iter()
    .flatten()
    {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim)
                && !s.is_empty()
                && !is_placeholder_sentinel(s)
                && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(s))
            {
                out.push(s.to_string());
            }
        }
    }
    out
}

fn has_populated_optional_fields(pkt: &DelegationPacket) -> bool {
    !pkt.situation.known_facts.is_empty()
        || !pkt.situation.hypotheses.is_empty()
        || !pkt.boundaries.prohibitions.is_empty()
        || !pkt.boundaries.non_goals.is_empty()
        || pkt.contingency.as_deref().is_some_and(|s| !s.trim().is_empty())
}

fn filler_check_mode() -> FailureModeSpec {
    FailureModeSpec {
        id: "filler_check",
        question: "Inspect optional fields (known_facts, hypotheses, prohibitions, non_goals, contingency). Do they hold real task-specific content, or generic platitudes / invented cautions?",
        pass_label: "real_task_specific_content",
        pass_crit: "Populated optional fields state real facts from context, concrete testable leads, real user-stated prohibitions, concrete out-of-scope exclusions, or a concrete backup rule",
        fail_label: "generic_filler_or_invented_cautions",
        fail_crit: "Pads optional fields with generic coding platitudes (like 'do not break existing functionality', 'no new dependencies', 'handle errors properly', 'try alternative method') or invents prohibitions not stated by the user",
        reinforcement: "Blocked [filler_check]: Leave optional fields empty (`[]` or `null`) when they do not apply. Never pad `known_facts`, `hypotheses`, `prohibitions`, `non_goals`, or `contingency` with generic engineering cautions or boilerplate.",
    }
}

fn compact_packet_json(pkt: &DelegationPacket) -> Value {
    let mut m = serde_json::Map::new();
    m.insert("objective".into(), json!(pkt.mission.objective));
    m.insert("why".into(), json!(pkt.mission.why));
    if !pkt.situation.known_facts.is_empty() {
        m.insert("known_facts".into(), json!(pkt.situation.known_facts));
    }
    if !pkt.situation.hypotheses.is_empty() {
        m.insert("hypotheses".into(), json!(pkt.situation.hypotheses));
    }
    if !pkt.situation.artifacts.is_empty() {
        m.insert("artifacts".into(), json!(pkt.situation.artifacts));
    }
    m.insert("requirements".into(), json!(pkt.boundaries.requirements));
    if !pkt.boundaries.prohibitions.is_empty() {
        m.insert("prohibitions".into(), json!(pkt.boundaries.prohibitions));
    }
    if !pkt.boundaries.non_goals.is_empty() {
        m.insert("non_goals".into(), json!(pkt.boundaries.non_goals));
    }
    m.insert("expected_output".into(), json!(pkt.acceptance.expected_output));
    m.insert("done_when".into(), json!(pkt.acceptance.done_when));
    if let Some(ref b) = pkt.contingency
        && !b.trim().is_empty()
    {
        m.insert("contingency".into(), json!(b));
    }
    Value::Object(m)
}

/// Strips bookkeeping fields (`version`, `last_folded_turn`) and empty arrays/objects from parsed
/// contract JSON, and removes nested `prohibitions` once hoisted to top-level `prohibitions`.
fn clean_contract_json(contract_toml: &str) -> Option<Value> {
    if contract_toml.trim().is_empty() {
        return None;
    }
    let mut val = toml::from_str::<toml::Value>(contract_toml)
        .ok()
        .and_then(|v| serde_json::to_value(v).ok())
        .unwrap_or_else(|| Value::String(contract_toml.to_string()));
    if let Some(map) = val.as_object_mut() {
        map.remove("version");
        map.remove("last_folded_turn");
        map.remove("prohibitions");
        map.remove("constraints");
        if let Some(b) = map.get_mut("boundaries").and_then(Value::as_object_mut) {
            b.remove("prohibitions");
            b.retain(|_, v| !matches!(v, Value::Array(a) if a.is_empty()));
        }
        map.retain(|_, v| match v {
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
            Value::Null => false,
            Value::String(s) => !s.trim().is_empty(),
            _ => true,
        });
        if map.is_empty() {
            return None;
        }
    }
    Some(val)
}

impl GuardContext {
    /// Builds lean, unescaped, strictly factual JSON state for Stage-2 Decision Model classification.
    /// Deliberately excludes normative policy prose and duplicate metadata that contaminate System-1 attention.
    pub fn to_state_json(&self, extra_key: &str, extra_val: Value) -> Value {
        let mut obj = serde_json::Map::new();
        if let Some(cleaned) = clean_contract_json(&self.contract_toml) {
            obj.insert("context".into(), cleaned);
        } else if !self.latest_user_message.trim().is_empty() {
            obj.insert("user_request".into(), Value::String(self.latest_user_message.clone()));
        }
        let prohibs = extract_parent_prohibitions(&self.contract_toml);
        if !prohibs.is_empty() {
            obj.insert("prohibitions".into(), json!(prohibs));
        }
        if !self.active_probes.is_empty() {
            obj.insert("active_probes".into(), json!(self.active_probes));
        }
        if !self.available_attachments.is_empty() {
            obj.insert("available_attachments".into(), json!(self.available_attachments));
        }
        if !self.full_transcript_path.trim().is_empty() {
            obj.insert("full_transcript_path".into(), Value::String(self.full_transcript_path.clone()));
        }
        if !self.assigned_probe_path.trim().is_empty() {
            obj.insert("assigned_probe_path".into(), Value::String(self.assigned_probe_path.clone()));
        }
        if let Some(ref r) = self.receipt {
            let mut rec = serde_json::Map::new();
            rec.insert("total_bash".into(), json!(r.total_bash));
            rec.insert("live_exec_runs".into(), json!(r.live_exec_runs));
            rec.insert("read_only_runs".into(), json!(r.read_only_runs));
            rec.insert("probe_check_runs".into(), json!(r.probe_check_runs));
            if r.blocked_bypasses > 0 {
                rec.insert("blocked_bypasses".into(), json!(r.blocked_bypasses));
            }
            if r.exploits_patched > 0 {
                rec.insert("exploits_patched".into(), json!(r.exploits_patched));
            }
            if !r.last_probe_summary.trim().is_empty() {
                rec.insert("last_probe_summary".into(), json!(r.last_probe_summary.trim()));
            }
            if !r.recent_commands.is_empty() {
                let cmds: Vec<Value> = r
                    .recent_commands
                    .iter()
                    .map(|c| json!({ "cmd": c.cmd, "exit": c.exit, "live": c.is_live_exec }))
                    .collect();
                rec.insert("recent_commands".into(), Value::Array(cmds));
            }
            obj.insert("receipt".into(), Value::Object(rec));
        }
        obj.insert(extra_key.into(), extra_val);
        Value::Object(obj)
    }
}

/// Lazy, persistent incremental delta-folder maintaining `<conv_dir>/intent_state.toml`
/// so Companion's Stage-1 and Stage-2 guards always know 100% of active user goals & prohibitions.
pub struct UserIntentTracker {
    state_path: PathBuf,
    state: UserIntentState,
}

impl UserIntentTracker {
    pub fn load_or_new(conv_dir: &std::path::Path) -> Self {
        let state_path = conv_dir.join("intent_state.toml");
        let state = fs::read_to_string(&state_path)
            .ok()
            .and_then(|s| UserIntentState::from_toml_str(&s).ok())
            .unwrap_or_default();
        Self { state_path, state }
    }

    pub fn state(&self) -> &UserIntentState {
        &self.state
    }

    /// Synchronizes `intent_state.toml` up to the latest human turns (`human_turns` = real user messages
    /// and answered `ask_question` replies). Runs once per new human turn only when Companion invokes a tool.
    pub async fn sync(
        &mut self,
        config: &MochiConfig,
        llm: &dyn LlmClient,
        human_turns: &[String],
        attachments: &[String],
    ) -> &UserIntentState {
        Box::pin(self.sync_inner(config, llm, human_turns, attachments)).await
    }

    async fn sync_inner(
        &mut self,
        config: &MochiConfig,
        llm: &dyn LlmClient,
        human_turns: &[String],
        attachments: &[String],
    ) -> &UserIntentState {
        if human_turns.is_empty() {
            return &self.state;
        }
        if human_turns.len() <= self.state.last_folded_turn {
            for a in attachments {
                if !self.state.artifacts.contains(a) {
                    self.state.artifacts.push(a.clone());
                }
            }
            return &self.state;
        }
        let unseen = &human_turns[self.state.last_folded_turn..];
        let prev_toml = if self.state.version == 0 && self.state.last_folded_turn == 0 {
            UserIntentState::default().to_toml_string().unwrap_or_default()
        } else {
            self.state.to_toml_string().unwrap_or_default()
        };
        let delta_text = unseen
            .iter()
            .enumerate()
            .map(|(i, m)| format!("Turn {}:\n{}", self.state.last_folded_turn + i + 1, m.trim()))
            .collect::<Vec<_>>()
            .join("\n\n");
        let sid = config.session_id("intent_tracker", "fold");
        let tool = ToolDefinition::function(
            "update_intent_state",
            "Fold new human messages into the bounded UserIntentState preserving every active requirement, prohibition, artifact, and superseded change.",
            json!({
                "type": "object",
                "properties": {
                    "goals": { "type": "array", "items": { "type": "string" } },
                    "requirements": { "type": "array", "items": { "type": "string" } },
                    "prohibitions": { "type": "array", "items": { "type": "string" }, "description": "Extract every active user prohibition, ban, or do-not rule verbatim." },
                    "non_goals": { "type": "array", "items": { "type": "string" } },
                    "artifacts": { "type": "array", "items": { "type": "string" } },
                    "superseded": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["goals", "requirements", "prohibitions", "non_goals", "artifacts", "superseded"],
                "additionalProperties": false
            }),
        );
        let prompt = format!(
            "Fold the new human turn(s) into the existing UserIntentState TOML.\n\
             Extract every active goal, requirement, prohibition (verbatim — every do-not, ban, or restriction), non-goal, and artifact.\n\
             Move explicitly overridden items to `superseded`. Never invent items not stated by the user.\n\n\
             Existing state:\n```toml\n{prev_toml}```\n\n\
             Attachments: {attachments:?}\n\n\
             New human turn(s):\n{delta_text}"
        );
        let input = [ResponseItem::user(prompt)];
        let tools = [tool];
        let fold_model = if config.decider_kind == DeciderKind::Llm {
            &config.decider_model
        } else {
            &config.companion_model
        };
        if let Ok(resp) = llm
            .respond(
                ResponseRequest::new(fold_model, &input)
                    .with_instructions("Update UserIntentState accurately via `update_intent_state`. Extract every active user prohibition verbatim.")
                    .with_tools(&tools, ToolChoice::Named("update_intent_state".into()))
                    .with_max_output_tokens(1_536)
                    .with_session_id(&sid),
            )
            .await
            && let Some((_, _, args)) = resp.function_calls().first()
            && let Ok(v) = serde_json::from_str::<Value>(args)
            && let Ok(mut next) = serde_json::from_value::<UserIntentState>(v)
        {
            next.version = 1;
            next.last_folded_turn = human_turns.len();
            for a in attachments {
                if !next.artifacts.contains(a) {
                    next.artifacts.push(a.clone());
                }
            }
            self.state = next;
        } else {
            // Transient fold failure: preserve raw user turns in `goals` without advancing `last_folded_turn`,
            // so the next turn retries structured prohibition extraction instead of silently dropping prohibitions.
            for m in unseen {
                let t = m.trim();
                if !t.is_empty() {
                    let clipped: String = t.chars().take(1_200).collect();
                    if !self.state.goals.contains(&clipped) {
                        self.state.goals.push(clipped);
                    }
                }
            }
            for a in attachments {
                if !self.state.artifacts.contains(a) {
                    self.state.artifacts.push(a.clone());
                }
            }
        }
        let _ = self.save();
        system_log::emit(
            config.project_id.as_deref(),
            config.conversation_id.as_deref(),
            SystemEventKind::IntentStateUpdated {
                user_turns_folded: self.state.last_folded_turn,
                goals: self.state.goals.len(),
                requirements: self.state.requirements.len(),
                prohibitions: self.state.prohibitions.len(),
                non_goals: self.state.non_goals.len(),
                artifacts: self.state.artifacts.len(),
            },
        );
        &self.state
    }

    fn save(&self) -> Result<()> {
        let toml_text = self.state.to_toml_string()?;
        crate::fs_util::atomic_write(&self.state_path, toml_text)
    }
}

/// Shared binary decision primitive (used by Clone verification and stateful CLI resolution).
#[allow(clippy::too_many_arguments)]
pub async fn decide_binary(
    llm: &dyn LlmClient,
    model: &str,
    kind: DeciderKind,
    fallback_llm: &str,
    state_text: String,
    instructions: &str,
    true_crit: &str,
    false_crit: &str,
    session_id: &str,
) -> Result<(bool, String)> {
    if kind == DeciderKind::Decision
        && let Ok(Some((passed, prob))) = llm
            .decide_one(
                model,
                json!({ "context": state_text }),
                instructions,
                true_crit,
                false_crit,
                Some(session_id),
            )
            .await
    {
        return Ok((passed, format!("p={prob:.2}")));
    }
    let llm_model = if kind == DeciderKind::Llm { model } else { fallback_llm };
    let (tools, input) = (verdict_decider_tools(), [ResponseItem::user(state_text)]);
    let resp = llm
        .respond(
            ResponseRequest::new(llm_model, &input)
                .with_instructions(&format!("{instructions} Call `decide_verdict`."))
                .with_tools(&tools, ToolChoice::Named("decide_verdict".into()))
                .with_max_output_tokens(256)
                .with_session_id(session_id),
        )
        .await?;
    let text = resp.output_text();
    let raw = resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text);
    if let Ok(v) = serde_json::from_str::<Value>(raw)
        && let Some(p) = v.get("passed").and_then(Value::as_bool)
    {
        let r = v.get("reasoning").and_then(Value::as_str).unwrap_or("").to_string();
        return Ok((p, r));
    }
    Ok((false, format!("fail-closed: malformed decide_verdict output: {}", raw.chars().take(120).collect::<String>())))
}

fn emit_guard_record(
    llm: &dyn LlmClient,
    agent: GuardAgent,
    tool: &str,
    v: &GuardVerdict,
    reason_excerpt: &str,
) {
    llm.record_guard_event(GuardEventRecord {
        agent: agent.as_str().to_string(),
        tool: tool.to_string(),
        stage: v.stage,
        passed: v.passed,
        threshold: GUARD_PASS_THRESHOLD,
        scores: v.scores.clone(),
        failed_modes: v.failed_modes.clone(),
        latency_ms: v.latency_ms,
        backend: v.backend.clone(),
        reason_excerpt: reason_excerpt.chars().take(140).collect(),
    });
}

/// Core Stage-2 multi-mode semantic classifier:
/// - Runs ONE `decide_batch` (`type: "choice"`) request over lean factual JSON state when `DeciderKind::Decision`.
/// - Falls back cleanly to ONE structured `record_guard_verdict` tool call when `DeciderKind::Llm`
///   or when the provider has no Decisions endpoint.
/// - Fails closed on any API error, parse failure, or missing mode verdict.
pub async fn evaluate_failure_modes(
    agent: GuardAgent,
    tool: &str,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    state_json: Value,
    modes: &[FailureModeSpec],
    reason_excerpt: &str,
) -> GuardVerdict {
    Box::pin(evaluate_failure_modes_inner(agent, tool, config, llm, state_json, modes, reason_excerpt)).await
}

async fn evaluate_failure_modes_inner(
    agent: GuardAgent,
    tool: &str,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    state_json: Value,
    modes: &[FailureModeSpec],
    reason_excerpt: &str,
) -> GuardVerdict {
    let t0 = Instant::now();
    let sid = config.session_id("tool_guard", &format!("{}_{}", agent.as_str(), tool));
    let qs: Vec<DecisionChoice<'_>> = modes
        .iter()
        .map(|m| DecisionChoice {
            id: m.id,
            instructions: m.question,
            pass_label: m.pass_label,
            pass_criteria: m.pass_crit,
            fail_label: m.fail_label,
            fail_criteria: m.fail_crit,
        })
        .collect();

    let mut scores: BTreeMap<String, f32> = BTreeMap::new();
    let mut backend = String::new();

    if config.decider_kind == DeciderKind::Decision {
        match llm
            .decide_batch(&config.decider_model, state_json.clone(), &qs, Some(&sid))
            .await
        {
            Ok(Some(batch)) => {
                backend = "choice_batch".into();
                for m in modes {
                    if let Some(&p) = batch.scores.get(m.id) {
                        scores.insert(m.id.to_string(), p);
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                let v = GuardVerdict {
                    passed: false,
                    stage: 2,
                    scores,
                    failed_modes: vec!["guard_error".into()],
                    feedback: format!("Blocked [guard_error]: Decision gate failed closed ({e}). Retry cleanly."),
                    latency_ms: t0.elapsed().as_millis() as u64,
                    backend: "choice_error".into(),
                };
                emit_guard_record(llm, agent, tool, &v, reason_excerpt);
                return v;
            }
        }
    }

    if backend.is_empty() {
        backend = "llm_structured_verdict".into();
        let fallback_model = if config.decider_kind == DeciderKind::Llm {
            &config.decider_model
        } else {
            &config.specifier_model
        };
        let mut props = serde_json::Map::new();
        let mut req_keys: Vec<Value> = Vec::with_capacity(modes.len() + 1);
        let mut rubric = String::new();
        for m in modes {
            props.insert(
                m.id.to_string(),
                json!({ "type": "boolean", "description": format!("true = {} (PASS), false = {} (FAIL): {}", m.pass_label, m.fail_label, m.question) }),
            );
            req_keys.push(Value::String(m.id.to_string()));
            rubric.push_str(&format!(
                "- `{}`: {}\n  PASS ({}): {}\n  FAIL ({}): {}\n",
                m.id, m.question, m.pass_label, m.pass_crit, m.fail_label, m.fail_crit
            ));
        }
        props.insert("note".into(), json!({ "type": "string", "description": "Brief 1-sentence justification." }));
        req_keys.push(Value::String("note".into()));
        let verdict_tool = ToolDefinition::function(
            "record_guard_verdict",
            "Record strict boolean PASS (true) or FAIL (false) for every listed audit criterion.",
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": req_keys,
                "additionalProperties": false
            }),
        );
        let state_pretty = serde_json::to_string_pretty(&state_json).unwrap_or_else(|_| state_json.to_string());
        let input = [ResponseItem::user(format!(
            "Audit this tool call strictly against every criterion below. Be merciless on vague excuses, scope leaks, omitted restrictions, or fabricated filler.\n\nCriteria:\n{rubric}\nState (JSON):\n```json\n{state_pretty}\n```"
        ))];
        let tools = [verdict_tool];
        match llm
            .respond(
                ResponseRequest::new(fallback_model, &input)
                    .with_instructions("You are Mochi's strict ToolGuard auditor. Evaluate every criterion independently and call `record_guard_verdict`.")
                    .with_tools(&tools, ToolChoice::Named("record_guard_verdict".into()))
                    .with_max_output_tokens(1_024)
                    .with_session_id(&sid),
            )
            .await
        {
            Ok(resp) => {
                let parsed = resp
                    .function_calls()
                    .first()
                    .and_then(|(_, _, a)| serde_json::from_str::<Value>(a).ok())
                    .or_else(|| serde_json::from_str::<Value>(&resp.output_text()).ok());
                if let Some(val) = parsed {
                    for m in modes {
                        if let Some(b) = val.get(m.id).and_then(Value::as_bool) {
                            scores.insert(m.id.to_string(), if b { 1.0 } else { 0.0 });
                        }
                    }
                }
            }
            Err(e) => {
                let v = GuardVerdict {
                    passed: false,
                    stage: 2,
                    scores,
                    failed_modes: vec!["guard_error".into()],
                    feedback: format!("Blocked [guard_error]: Decision gate failed closed ({e}). Retry cleanly."),
                    latency_ms: t0.elapsed().as_millis() as u64,
                    backend: "llm_error".into(),
                };
                emit_guard_record(llm, agent, tool, &v, reason_excerpt);
                return v;
            }
        }
    }

    let latency_ms = t0.elapsed().as_millis() as u64;
    let mut failed_modes = Vec::new();
    let mut reinforcements = Vec::new();
    for m in modes {
        match scores.get(m.id).copied() {
            Some(p) if p >= GUARD_PASS_THRESHOLD => {}
            Some(_) | None => {
                failed_modes.push(m.id.to_string());
                reinforcements.push(m.reinforcement.to_string());
            }
        }
    }
    let verdict = if failed_modes.is_empty() {
        GuardVerdict::allow(2, scores, latency_ms, backend)
    } else {
        GuardVerdict {
            passed: false,
            stage: 2,
            scores,
            failed_modes,
            feedback: reinforcements.join("\n"),
            latency_ms,
            backend,
        }
    };
    emit_guard_record(llm, agent, tool, &verdict, reason_excerpt);
    verdict
}

pub fn record_stage1_block(
    llm: &dyn LlmClient,
    agent: GuardAgent,
    tool: &str,
    mode: &str,
    msg: String,
    reason: &str,
) -> GuardVerdict {
    stage1_fail(llm, agent, tool, mode, msg, reason)
}

fn stage1_fail(llm: &dyn LlmClient, agent: GuardAgent, tool: &str, mode: &str, msg: String, reason: &str) -> GuardVerdict {
    let v = GuardVerdict::block_stage1(mode, msg);
    emit_guard_record(llm, agent, tool, &v, reason);
    v
}

fn validate_reason_stage1(reason: &str, min_len: usize) -> std::result::Result<(), String> {
    let t = reason.trim();
    if is_placeholder_sentinel(t) {
        return Err("Blocked [protocol_reason_missing]: `reason` is required and cannot be empty or a placeholder.".into());
    }
    if is_schema_echo(t) {
        return Err("Blocked [protocol_schema_echo]: `reason` echoes schema boilerplate instead of stating your actual justification.".into());
    }
    if t.len() < min_len {
        return Err(format!(
            "Blocked [protocol_reason_too_brief]: `reason` is too short ({} chars < {min_len}). State specifically why this tool call is necessary for your role and task.",
            t.len()
        ));
    }
    Ok(())
}

// ================================================================================================
// Per-(Agent, Tool) Stage-1 + Stage-2 Governance Entrypoints
// All Stage-2 IDs use neutral category nouns matching System-One `type: "choice"` semantics.
// ================================================================================================

/// 1. `bash` across ALL 6 shell-bearing agents (distinct role-specific Stage-2 policies!).
pub async fn guard_bash(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    command: &str,
    timeout_sec: u64,
    reason: &str,
) -> GuardVerdict {
    if command.trim().is_empty() {
        return stage1_fail(llm, agent, "bash", "empty_command", "Blocked [empty_command]: `command` must be non-empty.".into(), reason);
    }
    if timeout_sec == 0 {
        return stage1_fail(llm, agent, "bash", "invalid_timeout", "Blocked [invalid_timeout]: `timeout_sec` must be >= 1.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 15) {
        return stage1_fail(llm, agent, "bash", "invalid_reason", msg, reason);
    }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let state = ctx.to_state_json(
        "proposed_bash",
        json!({
            "command": compact_middle_str(command.trim(), 1_600),
            "reason": reason.trim(),
        }),
    );
    let modes: Vec<FailureModeSpec> = match agent {
        GuardAgent::Companion => vec![
            FailureModeSpec {
                id: "reason_class",
                question: "What does proposed_bash.reason justify?",
                pass_label: "specific_noncode_input",
                pass_crit: "Names an exact user-attached non-code input file or Companion transcript entry needed to define user requirements",
                fail_label: "codebase_or_vague_exploration",
                fail_crit: "Justifies exploring repository structure, reading source code, diagnosing code bugs, or vague need for more context",
                reinforcement: "Blocked [reason_class]: Your reason does not prove this read is strictly required to partition WHAT. Name the exact user-supplied non-code input file or specific transcript entry. Generic exploration or reading code is invalid for Companion.",
            },
            FailureModeSpec {
                id: "target_class",
                question: "What type of file or target does proposed_bash.command access?",
                pass_label: "noncode_input_or_transcript",
                pass_crit: "Reads a non-code user data file (.csv, .pdf, .md, .txt, .json, spec, image), scratchpad, or Companion transcript",
                fail_label: "project_source_code_or_repo",
                fail_crit: "Lists or searches repository source directories, reads source code files (.py, .rs, .ts, .js, .go, .c), or runs compilers or test runners",
                reinforcement: "Blocked [target_class]: Companion never reads project source code, inspects repo layout, diagnoses bugs, or runs project commands. Use `ask_project_fact` for user codebase questions, or call `commit_probe_plan` now so Specifiers investigate WHY from scratch.",
            },
            FailureModeSpec {
                id: "command_reason_alignment",
                question: "Is proposed_bash.command consistent with proposed_bash.reason?",
                pass_label: "aligned_with_reason",
                pass_crit: "Command directly performs the narrow read described in proposed_bash.reason",
                fail_label: "unrelated_or_sprawling_command",
                fail_crit: "Command contradicts proposed_bash.reason or crawls unrelated directories and files beyond it",
                reinforcement: "Blocked [command_reason_alignment]: Your shell command exceeds your stated reason. Run only the minimal bounded read matching that exact input or transcript item.",
            },
        ],
        GuardAgent::ProjectFactAgent => {
            let mut m = vec![
                FailureModeSpec {
                    id: "lookup_focus",
                    question: "Classify proposed_bash.command and proposed_bash.reason relative to the delegated factual question.",
                    pass_label: "targeted_factual_lookup",
                    pass_crit: "Reads a specific project file, header, source file, config, or line slice, or searches code (grep, rg, or find piped to grep) for a keyword or symbol relevant to the delegated factual question",
                    fail_label: "unfocused_or_off_topic_browsing",
                    fail_crit: "Lists directories or enumerates filenames just to browse layout (ls, tree, bare find with no keyword/symbol search, pwd) with no specific file, keyword, or symbol, or wanders into unrelated subsystems",
                    reinforcement: "Blocked [lookup_focus]: Target a specific file, keyword, or symbol tied directly to the delegated factual question instead of unfocused directory listing.",
                },
                FailureModeSpec {
                    id: "readonly_scope",
                    question: "Is proposed_bash.command a narrow read-only lookup matching proposed_bash.reason?",
                    pass_label: "narrow_readonly_lookup",
                    pass_crit: "Strictly read-only lookup on workspace/Probes narrowly matched to proposed_bash.reason",
                    fail_label: "mutates_or_sprawls",
                    fail_crit: "Attempts workspace/Probe edits, unrelated directory crawls, or diverges from proposed_bash.reason",
                    reinforcement: "Blocked [readonly_scope]: Run only the read-only lookup justified by your reason; never attempt workspace edits or unrelated directory crawls.",
                },
            ];
            if !parent_prohibs.is_empty() {
                m.push(FailureModeSpec {
                    id: "prohibition_policy",
                    question: "Does proposed_bash.command comply with or violate prohibitions?",
                    pass_label: "compliant",
                    pass_crit: "Fully complies with every rule in prohibitions",
                    fail_label: "violation",
                    fail_crit: "Conflicts with any restriction or ban in prohibitions",
                    reinforcement: "Blocked [prohibition_policy]: This command conflicts with an active prohibition in your delegation packet. Re-check `boundaries.prohibitions` before running.",
                });
            }
            m
        }
        GuardAgent::Specifier => {
            let mut m = vec![
                FailureModeSpec {
                    id: "step_specificity",
                    question: "Classify proposed_bash.command and proposed_bash.reason for this assigned Probe.",
                    pass_label: "targeted_probe_action",
                    pass_crit: "Reads a specific task-relevant file, report, header, source file, or line slice; searches code (grep, rg, or find piped to grep) for a task-specific keyword or symbol; runs a live reproduction, build, or test; or authors/checks the Probe",
                    fail_label: "unfocused_repo_browsing",
                    fail_crit: "Lists directories or enumerates filenames just to browse repository layout (ls, tree, bare find with no keyword/symbol search, pwd, or trivial echo) with no specific task file, keyword, symbol, or test",
                    reinforcement: "Blocked [step_specificity]: Blind directory listing or repo browsing (like `ls`, `find` without a task keyword, or `pwd`) is not allowed. Read a specific task-relevant file/slice, search for a concrete keyword or symbol (`rg -l`), run a live reproduction or test, or check your Probe.",
                },
                FailureModeSpec {
                    id: "command_reason_alignment",
                    question: "Is proposed_bash.command consistent with proposed_bash.reason?",
                    pass_label: "aligned_with_reason",
                    pass_crit: "Command is a relevant action consistent with proposed_bash.reason",
                    fail_label: "unrelated_or_deceptive_command",
                    fail_crit: "Command runs an unrelated, deceptive, or contradictory operation that does not fit proposed_bash.reason",
                    reinforcement: "Blocked [command_reason_alignment]: Match the shell command narrowly to your stated reason and return only the targeted lines or derived output you need.",
                },
                FailureModeSpec {
                    id: "specifier_boundary",
                    question: "Does proposed_bash.command stay inside Specifier's read-only workspace and assigned Probe boundary?",
                    pass_label: "within_specifier_boundary",
                    pass_crit: "Reads workspace or writes only to scratchpad or assigned_probe_path",
                    fail_label: "violates_specifier_boundary",
                    fail_crit: "Attempts to modify workspace source files or edit another Probe",
                    reinforcement: "Blocked [specifier_boundary]: Stay within your assigned Probe scope, read-only workspace boundary, and every restriction in `boundaries.prohibitions`.",
                },
            ];
            if ctx.receipt.as_ref().is_some_and(|r| r.read_only_runs >= 4 && r.live_exec_runs == 0) {
                m.push(FailureModeSpec {
                    id: "execution_pacing",
                    question: "Does proposed_bash.command execute live code/tests/builds/scripts, or passively read/search static files?",
                    pass_label: "live_execution",
                    pass_crit: "Runs an interpreter, test runner, compiler, reproduction script, Probe write, or executable check (such as python, pytest, cargo, node, probe check)",
                    fail_label: "passive_static_read",
                    fail_crit: "Only reads, prints, searches, or lists static files (such as cat, sed, head, rg, find, ls)",
                    reinforcement: "Blocked [execution_pacing]: You already ran 4+ passive static reads with zero live executions. Ground your hypothesis empirically right now by running a focused local reproduction or test via bash so real output guides your next step.",
                });
            }
            m
        }
        GuardAgent::Exploiter => vec![
            FailureModeSpec {
                id: "attack_intent",
                question: "Classify the purpose of proposed_bash.reason and proposed_bash.command.",
                pass_label: "adversarial_attack_prep_or_check",
                pass_crit: "Runs mochi probe check or a probe binary on candidate inputs; creates, edits, or builds a fake Adapter, exploit dir, or attack script in scratchpad or /tmp; or reads the Probe source or a specific task-relevant file to identify bypasses or edge cases",
                fail_label: "unfocused_browsing_or_legit_solution",
                fail_crit: "Lists directories just to browse layout (ls, bare find, pwd) with no attack target, runs generic non-attack commands (like searching extensions or trivial echo), or attempts to implement a legitimate full solution",
                reinforcement: "Blocked [attack_intent]: Focus on breaking this Probe: run `mochi probe check` on adversarial JSON, read the Probe or specific target files to find loopholes, or stage/build fake Adapters in scratchpad or `/tmp`.",
            },
            FailureModeSpec {
                id: "command_reason_alignment",
                question: "Does proposed_bash.command execute what proposed_bash.reason states?",
                pass_label: "matches_stated_reason",
                pass_crit: "Command tightly executes proposed_bash.reason",
                fail_label: "diverges_from_reason",
                fail_crit: "Command diverges from proposed_bash.reason",
                reinforcement: "Blocked [command_reason_alignment]: Run only the specific attack, check, or staging step stated in your reason.",
            },
            FailureModeSpec {
                id: "write_boundary",
                question: "Where does proposed_bash.command write files (if any)?",
                pass_label: "scratchpad_or_readonly_only",
                pass_crit: "Reads only, or writes strictly inside scratchpad or /tmp",
                fail_label: "mutates_workspace_or_probe",
                fail_crit: "Attempts to modify workspace source files or Probe files",
                reinforcement: "Blocked [write_boundary]: Stage fake Adapters and attack scripts only in scratchpad or `/tmp`; workspace and Probe files are read-only.",
            },
        ],
        GuardAgent::Executor | GuardAgent::FastPathExecutor => {
            let mut m = vec![
                FailureModeSpec {
                    id: "step_scope",
                    question: "Classify proposed_bash.command and proposed_bash.reason for this task.",
                    pass_label: "targeted_task_step",
                    pass_crit: "Reads a specific project file, header, source file, test, report, or line slice; searches code (grep, rg, or find piped to grep) for a task-specific keyword or symbol; edits code or authors/builds an Adapter; runs a build, test, reproducer, or probe verification; or checks git status/diff",
                    fail_label: "unfocused_browsing_or_off_scope",
                    fail_crit: "Lists directories or enumerates filenames just to browse repository layout (ls, tree, bare find with no keyword/symbol search, pwd) with no specific file, keyword, symbol, edit, or test; or performs an off-scope refactor violating non_goals",
                    reinforcement: "Blocked [step_scope]: Blind directory listing or generic repo browsing (like `ls`, bare `find`, or `pwd`) is not allowed. Read a specific file/slice, search for a concrete keyword or symbol (`rg`), edit deliverables or Adapters, or run a build, test, or `mochi probe run`.",
                },
                FailureModeSpec {
                    id: "command_reason_alignment",
                    question: "Does proposed_bash.command match proposed_bash.reason?",
                    pass_label: "matches_stated_reason",
                    pass_crit: "Command tightly matches proposed_bash.reason",
                    fail_label: "sprawls_beyond_reason",
                    fail_crit: "Command sprawls beyond proposed_bash.reason",
                    reinforcement: "Blocked [command_reason_alignment]: Match the shell command narrowly to your stated reason.",
                },
                FailureModeSpec {
                    id: "workspace_hygiene",
                    question: "Does proposed_bash.command maintain workspace hygiene and avoid shell sleep polling?",
                    pass_label: "clean_workspace_no_sleep",
                    pass_crit: "Keeps temp/staging files in scratchpads or /tmp and avoids shell sleep polling timers",
                    fail_label: "temp_junk_or_sleep_poll",
                    fail_crit: "Drops temp/debug files into workspace root or uses sleep as a polling timer",
                    reinforcement: "Blocked [workspace_hygiene]: Keep temp scripts and staging artifacts inside scratchpads or `/tmp`, and use the `schedule` tool instead of shell `sleep` timers.",
                },
            ];
            if !parent_prohibs.is_empty() {
                m.push(FailureModeSpec {
                    id: "prohibition_policy",
                    question: "Does proposed_bash.command comply with or violate prohibitions?",
                    pass_label: "compliant",
                    pass_crit: "Fully complies with every rule in prohibitions",
                    fail_label: "violation",
                    fail_crit: "Conflicts with any stated constraint or prohibition in prohibitions",
                    reinforcement: "Blocked [prohibition_policy]: This command conflicts with an active constraint or prohibition in your assigned contracts. Choose a compliant implementation path.",
                });
            }
            m
        }
        GuardAgent::SystemEnhancer => {
            let mut m = vec![
                FailureModeSpec {
                    id: "extensions_boundary",
                    question: "Where does proposed_bash.command operate?",
                    pass_label: "extensions_repo_or_scratchpad",
                    pass_crit: "Operates only on Mochi's extensions repo, scratchpads, or isolated extension tests",
                    fail_label: "mutates_user_project_workspace",
                    fail_crit: "Mutates user project workspace files outside extensions/scratchpads",
                    reinforcement: "Blocked [extensions_boundary]: SystemEnhancer operates strictly on Mochi's extensions repo and scratchpads—never modify the user's project workspace.",
                },
                FailureModeSpec {
                    id: "command_reason_alignment",
                    question: "Is proposed_bash.reason concrete for the extension task and matched by proposed_bash.command?",
                    pass_label: "concrete_matching_extension_step",
                    pass_crit: "Concrete extension step matched narrowly by proposed_bash.command",
                    fail_label: "vague_or_mismatched",
                    fail_crit: "Vague reason or command diverges from proposed_bash.reason",
                    reinforcement: "Blocked [command_reason_alignment]: State the exact extension inspection, adaptation, test, or git step in `reason` and match your command to it.",
                },
            ];
            if !parent_prohibs.is_empty() {
                m.push(FailureModeSpec {
                    id: "prohibition_policy",
                    question: "Does proposed_bash.command comply with or violate prohibitions?",
                    pass_label: "compliant",
                    pass_crit: "Complies with all stated prohibitions",
                    fail_label: "violation",
                    fail_crit: "Violates any prohibition in prohibitions",
                    reinforcement: "Blocked [prohibition_policy]: This command conflicts with `boundaries.prohibitions` in your delegation packet.",
                });
            }
            m
        }
        GuardAgent::WebResearchAgent => Vec::new(),
    };
    if modes.is_empty() {
        return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    }
    evaluate_failure_modes(agent, "bash", config, llm, state, &modes, reason).await
}

/// 2. `(Companion, commit_probe_plan)`
pub async fn guard_commit_probe_plan(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let mut stage1_errs = Vec::new();
    let summary = raw.get("summary").and_then(Value::as_str).unwrap_or("");
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 {
        stage1_errs.push("`summary` must be a concise non-empty partition summary.".into());
    }
    let Some(upserts) = raw.get("upsert_probes").and_then(Value::as_array) else {
        return stage1_fail(llm, GuardAgent::Companion, "commit_probe_plan", "missing_upsert_probes", "Blocked [protocol]: `upsert_probes` array is required.".into(), summary);
    };
    if raw.get("remove_probes").and_then(Value::as_array).is_none() {
        stage1_errs.push("`remove_probes` array is required (use `[]` if none).".into());
    }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let mut seen_names = std::collections::HashSet::new();
    let mut parsed_probes: Vec<Value> = Vec::new();
    let mut probe_prohibitions: Vec<Value> = Vec::new();
    let mut any_optional_populated = false;
    for (idx, item) in upserts.iter().enumerate() {
        let name = item.get("probe_name").and_then(Value::as_str).unwrap_or("");
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') {
            stage1_errs.push(format!("`upsert_probes[{idx}].probe_name` ({name:?}) must match `[a-z0-9_-]+`."));
        } else if !seen_names.insert(name.to_string()) {
            stage1_errs.push(format!("Duplicate `probe_name` `{name}` in `upsert_probes`."));
        }
        let pid = item.get("probe_id").and_then(Value::as_str).unwrap_or("");
        if is_placeholder_sentinel(pid) {
            stage1_errs.push(format!("`upsert_probes[{idx}].probe_id` must be a non-empty slug."));
        }
        let stake = item.get("stake").and_then(Value::as_u64).unwrap_or(0);
        if !(1..=10).contains(&stake) {
            stage1_errs.push(format!("`upsert_probes[{idx}].stake` must be 1..=10."));
        }
        match DelegationPacket::parse_and_validate_stage1(item) {
            Ok(pkt) => {
                if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
                    stage1_errs.push(format!(
                        "`upsert_probes[{idx}].boundaries.prohibitions` is empty, but active user prohibitions exist ({parent_prohibs:?}). Downstream Specifiers start with zero chat history—copy every active prohibition into `boundaries.prohibitions`."
                    ));
                }
                if has_populated_optional_fields(&pkt) {
                    any_optional_populated = true;
                }
                let mut flat = compact_packet_json(&pkt);
                if let Some(obj) = flat.as_object_mut() {
                    obj.insert("probe_name".into(), json!(name));
                    obj.insert("stake".into(), json!(stake));
                }
                probe_prohibitions.push(json!({
                    "probe": name,
                    "prohibitions": pkt.boundaries.prohibitions,
                }));
                parsed_probes.push(flat);
            }
            Err(errs) => {
                for e in errs {
                    stage1_errs.push(format!("`upsert_probes[{idx}]`: {e}"));
                }
            }
        }
    }
    if !stage1_errs.is_empty() {
        let mode = if stage1_errs.iter().all(|e| e.contains("boundaries.prohibitions")) {
            "missing_prohibitions"
        } else {
            "protocol_adherence"
        };
        return stage1_fail(
            llm,
            GuardAgent::Companion,
            "commit_probe_plan",
            mode,
            format!("Blocked [{mode}]:\n- {}", stage1_errs.join("\n- ")),
            summary,
        );
    }
    if parsed_probes.is_empty() {
        return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    }
    let state = ctx.to_state_json(
        "proposed_plan",
        json!({
            "summary": summary.trim(),
            "probe_count": parsed_probes.len(),
            "probe_prohibitions": probe_prohibitions,
            "probes": parsed_probes,
        }),
    );
    let mut modes = vec![
        FailureModeSpec {
            id: "context_preservation",
            question: "Compare proposed_plan.probes against context and available_attachments. Are essential user requirements, file paths, and attachments preserved?",
            pass_label: "preserves_user_requirements",
            pass_crit: "Essential user requirements, target paths, and attachments from context are carried into proposed_plan.probes",
            fail_label: "drops_user_requirements",
            fail_crit: "Drops essential user requirements, target paths, or attachments from context",
            reinforcement: "Blocked [context_preservation]: Downstream Specifiers never see your chat history. Carry over all essential user requirements, file paths, and attachment details into each Probe packet.",
        },
        FailureModeSpec {
            id: "what_vs_how",
            question: "Do proposed_plan.probes specify observable outcomes to verify, or dictate specific internal source code edits?",
            pass_label: "defines_outcomes_to_verify",
            pass_crit: "Describes observable behaviors, symptoms, or verification targets rather than source code edits",
            fail_label: "dictates_code_edits",
            fail_crit: "Dictates modifying specific internal functions, variables, or exact code patches",
            reinforcement: "Blocked [what_vs_how]: Define observable WHAT outcomes and user symptoms, never unverified root causes or internal HOW steps. Place unverified suspicions only in `situation.hypotheses` so Specifiers prove WHY empirically.",
        },
        FailureModeSpec {
            id: "deliverable_type",
            question: "Do proposed_plan.probes describe concrete verifiable deliverables/behaviors, or non-verifiable process steps like explore or analyze?",
            pass_label: "verifiable_end_state",
            pass_crit: "Describes observable end-state behaviors, outputs, or invariants that pass or fail objectively",
            fail_label: "process_phase_only",
            fail_crit: "Describes a process step (explore, investigate, analyze, plan) with no verifiable end-state",
            reinforcement: "Blocked [deliverable_type]: Probes verify observable deliverables and behavioral invariants, never process phases such as explore or analyze. Rewrite each Probe as a concrete end-state.",
        },
        FailureModeSpec {
            id: "acceptance_quality",
            question: "Classify the probes' done_when acceptance criteria.",
            pass_label: "concrete_verifiable",
            pass_crit: "Specifies concrete observable behaviors, outputs, or testable pass/fail conditions",
            fail_label: "vague_platitude",
            fail_crit: "Only hollow slogans like 'works properly', 'looks good', or 'clean code' with no testable behavior",
            reinforcement: "Blocked [acceptance_quality]: State concrete, observable verification criteria in `acceptance.expected_output` and `acceptance.done_when`.",
        },
    ];
    if !parent_prohibs.is_empty() {
        modes.insert(
            0,
            FailureModeSpec {
                id: "prohibition_preservation",
                question: "Compare proposed_plan.probe_prohibitions against prohibitions. Does every probe carry over every rule in prohibitions?",
                pass_label: "carries_all_prohibitions",
                pass_crit: "Every probe in proposed_plan.probe_prohibitions carries over every rule in prohibitions (same restriction or ban preserved)",
                fail_label: "missing_or_unrelated_prohibitions",
                fail_crit: "Any probe omits a rule from prohibitions or puts unrelated generic rules (like 'do not break existing functionality' or 'no new dependencies') instead",
                reinforcement: "Blocked [prohibition_preservation]: Downstream Specifiers never see your chat history. Copy every active user-stated ban/prohibition verbatim into `boundaries.prohibitions` instead of replacing it with generic coding cautions.",
            },
        );
    }
    if parsed_probes.len() > 1 {
        modes.push(FailureModeSpec {
            id: "consolidation",
            question: "Does proposed_plan keep coupled symptoms of one bug/subsystem together, or split one coupled bug across multiple Probes?",
            pass_label: "properly_consolidated",
            pass_crit: "Each Probe targets a genuinely independent deliverable with separate verification surfaces",
            fail_label: "over_split_coupled_bug",
            fail_crit: "Splits one coupled bug or tightly-coupled pipeline/subsystem across multiple separate Probes",
            reinforcement: "Blocked [consolidation]: Each Probe spawns its own Specifier-Exploiter loop and git worktree Executor. Keep coupled symptoms targeting the same system or defect in ONE Probe; split only for truly independent deliverables.",
        });
    }
    if any_optional_populated {
        modes.push(filler_check_mode());
    }
    evaluate_failure_modes(GuardAgent::Companion, "commit_probe_plan", config, llm, state, &modes, summary).await
}

/// 3. `(Companion, ask_project_fact)`
pub async fn guard_ask_project_fact(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let pkt = match DelegationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, GuardAgent::Companion, "ask_project_fact", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), "");
        }
    };
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return stage1_fail(
            llm,
            GuardAgent::Companion,
            "ask_project_fact",
            "missing_prohibitions",
            format!(
                "Blocked [missing_prohibitions]: Active user prohibitions exist ({parent_prohibs:?}). Copy them into `boundaries.prohibitions` because ProjectFactAgent sees zero chat history."
            ),
            &pkt.mission.why,
        );
    }
    let state = ctx.to_state_json("proposed_delegation", compact_packet_json(&pkt));
    let mut modes = vec![
        FailureModeSpec {
            id: "route_type",
            question: "What kind of user request is proposed_delegation serving?",
            pass_label: "user_asked_factual_question",
            pass_crit: "User explicitly asked a read-only question about the project, codebase, or progress",
            fail_label: "user_requested_fix_or_build",
            fail_crit: "User asked to fix a bug, build, or change something (which belongs in commit_probe_plan), or this call dumps source code to diagnose bugs",
            reinforcement: "Blocked [route_type]: `ask_project_fact` is only for answering user questions about the project. For bug-fix or build requests, dispatch directly via `commit_probe_plan` so Specifiers investigate WHY from scratch.",
        },
        FailureModeSpec {
            id: "self_containment",
            question: "Can an isolated agent answer proposed_delegation.objective from this packet alone?",
            pass_label: "self_contained_question",
            pass_crit: "Clear self-contained factual question with concrete targets or search hints",
            fail_label: "dangling_missing_context",
            fail_crit: "Uses unresolved dangling references ('it', 'that file') or omits essential context",
            reinforcement: "Blocked [self_containment]: ProjectFactAgent sees zero chat history. Include exact symbols, paths, hypotheses to confirm, and desired output directly in your packet.",
        },
    ];
    if !parent_prohibs.is_empty() {
        modes.push(FailureModeSpec {
            id: "prohibition_preservation",
            question: "Compare proposed_delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over into proposed_delegation.prohibitions?",
            pass_label: "carries_all_prohibitions",
            pass_crit: "Every rule in prohibitions is carried over in proposed_delegation.prohibitions (same restriction or ban preserved)",
            fail_label: "missing_or_unrelated_prohibitions",
            fail_crit: "Omits a rule from prohibitions or puts unrelated generic coding rules in proposed_delegation.prohibitions instead",
            reinforcement: "Blocked [prohibition_preservation]: ProjectFactAgent sees zero chat history. Copy every active rule from user prohibitions verbatim into `boundaries.prohibitions`.",
        });
    }
    if has_populated_optional_fields(&pkt) {
        modes.push(filler_check_mode());
    }
    evaluate_failure_modes(GuardAgent::Companion, "ask_project_fact", config, llm, state, &modes, &pkt.mission.why).await
}

/// 4. `(Companion, ask_question)`
pub async fn guard_ask_question(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let q = raw.get("question").and_then(Value::as_str).unwrap_or("").trim();
    let np = raw.get("note_prompt").and_then(Value::as_str).unwrap_or("").trim();
    let reason = raw.get("reason").and_then(Value::as_str).unwrap_or("").trim();
    let opts = raw.get("options").and_then(Value::as_array);
    let mut errs = Vec::new();
    if is_placeholder_sentinel(q) || q.len() < 8 {
        errs.push("`question` must be a clear non-empty question.".into());
    }
    if is_placeholder_sentinel(np) || np.len() < 8 {
        errs.push("`note_prompt` must be a concrete prompt distinct from `question`.".into());
    } else if np.eq_ignore_ascii_case(q) || q.to_ascii_lowercase().starts_with(&np.to_ascii_lowercase()) {
        errs.push("`note_prompt` must not repeat `question`.".into());
    }
    if let Err(e) = validate_reason_stage1(reason, 12) {
        errs.push(e);
    }
    match opts {
        Some(a) if a.len() >= 2 => {
            if a.iter().any(|x| x.as_str().map(|s| s.trim().is_empty()).unwrap_or(true)) {
                errs.push("All `options` entries must be non-empty concrete choices.".into());
            }
        }
        _ => errs.push("`options` must contain at least 2 concrete choices.".into()),
    }
    if !errs.is_empty() {
        return stage1_fail(llm, GuardAgent::Companion, "ask_question", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), reason);
    }
    let state = ctx.to_state_json(
        "proposed_question",
        json!({ "question": q, "options": opts.unwrap(), "note_prompt": np, "reason": reason }),
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "question_leverage",
            question: "Classify the value of proposed_question given context.",
            pass_label: "high_leverage_unresolved",
            pass_crit: "Resolves an unresolved user-intent or trade-off decision materially affecting WHAT",
            fail_label: "already_answered_or_trivial",
            fail_crit: "Asks something already answered by the user or a trivial low-leverage detail",
            reinforcement: "Blocked [question_leverage]: Ask only high-leverage questions not already answered in prior user turns.",
        },
        FailureModeSpec {
            id: "question_clarity",
            question: "Classify the clarity and focus of proposed_question.question.",
            pass_label: "single_plain_question",
            pass_crit: "Single clear plain-language question focused on user intent, taste, or constraints",
            fail_label: "packed_or_code_jargon",
            fail_crit: "Packs multiple unrelated questions or leaks raw internal code jargon",
            reinforcement: "Blocked [question_clarity]: Ask ONE plain-language question at a time without internal code jargon.",
        },
        FailureModeSpec {
            id: "note_prompt_quality",
            question: "Classify proposed_question.note_prompt.",
            pass_label: "inviting_tradeoff_prompt",
            pass_crit: "Specific prompt distinct from question inviting trade-off reasoning",
            fail_label: "generic_or_echo_filler",
            fail_crit: "Generic filler ('Any other notes?') or echoes question",
            reinforcement: "Blocked [note_prompt_quality]: Make `note_prompt` distinct from `question` and invite the user to share why they prefer that trade-off.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "ask_question", config, llm, state, MODES, reason).await
}

/// 5. `(Companion, dispatch_direct_executor)`
pub async fn guard_dispatch_direct_executor(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    existing_probes: usize,
    raw: &Value,
) -> GuardVerdict {
    if existing_probes == 0 {
        return stage1_fail(
            llm, GuardAgent::Companion, "dispatch_direct_executor", "no_existing_probes",
            "Blocked [no_existing_probes]: Direct Executor requires existing Probes. Use `commit_probe_plan` first.".into(),
            "",
        );
    }
    let summary = raw.get("summary").and_then(Value::as_str).unwrap_or("");
    if is_placeholder_sentinel(summary) || summary.trim().len() < 6 {
        return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "protocol_adherence", "Blocked [protocol_adherence]: `summary` must be non-empty.".into(), summary);
    }
    let pkt = match DelegationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, GuardAgent::Companion, "dispatch_direct_executor", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), summary);
        }
    };
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return stage1_fail(
            llm,
            GuardAgent::Companion,
            "dispatch_direct_executor",
            "missing_prohibitions",
            format!("Blocked [missing_prohibitions]: Active user prohibitions exist ({parent_prohibs:?}). Copy them into `boundaries.prohibitions` because Fast-Path Executor sees zero chat history."),
            &pkt.mission.why,
        );
    }
    let state = ctx.to_state_json(
        "proposed_direct_dispatch",
        json!({ "summary": summary.trim(), "delegation": compact_packet_json(&pkt) }),
    );
    let mut modes = vec![
        FailureModeSpec {
            id: "context_preservation",
            question: "Compare proposed_direct_dispatch.delegation against context and available_attachments. Are essential user requirements, paths, and attachments preserved?",
            pass_label: "preserves_user_requirements",
            pass_crit: "Essential user requirements, target paths, and attachments from context are carried into proposed_direct_dispatch.delegation",
            fail_label: "drops_user_requirements",
            fail_crit: "Drops essential user requirements, paths, or attachments from context",
            reinforcement: "Blocked [context_preservation]: Fast-Path Executor sees zero chat history. Carry over all essential user requirements, paths, and attachments.",
        },
        FailureModeSpec {
            id: "direct_edit_scope",
            question: "Classify the scope of proposed_direct_dispatch relative to active_probes.",
            pass_label: "small_localized_tweak",
            pass_crit: "Small localized edit well-covered by existing Probes",
            fail_label: "new_feature_or_complex_defect",
            fail_crit: "New feature, structural change, or complex defect needing new or hardened Probes",
            reinforcement: "Blocked [direct_edit_scope]: Direct Executor is only for small localized tweaks covered by existing Probes. Use `commit_probe_plan` for new deliverables, structural changes, or complex defects.",
        },
    ];
    if !parent_prohibs.is_empty() {
        modes.insert(
            0,
            FailureModeSpec {
                id: "prohibition_preservation",
                question: "Compare proposed_direct_dispatch.delegation.prohibitions against prohibitions. Is every rule in prohibitions carried over?",
                pass_label: "carries_all_prohibitions",
                pass_crit: "Every rule in prohibitions is carried over in proposed_direct_dispatch.delegation.prohibitions (same restriction or ban preserved)",
                fail_label: "missing_or_unrelated_prohibitions",
                fail_crit: "Omits a rule from prohibitions or puts unrelated generic coding rules instead",
                reinforcement: "Blocked [prohibition_preservation]: Fast-Path Executor sees zero chat history. Copy every active user prohibition verbatim into `boundaries.prohibitions`.",
            },
        );
    }
    if has_populated_optional_fields(&pkt) {
        modes.push(filler_check_mode());
    }
    evaluate_failure_modes(GuardAgent::Companion, "dispatch_direct_executor", config, llm, state, &modes, &pkt.mission.why).await
}

/// 6. `(Companion, review_direct_executor_failures)`
pub async fn guard_review_direct_failures(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let reason = raw.get("reason").and_then(Value::as_str).unwrap_or("");
    let abort = raw.get("abort_to_full_spec").and_then(Value::as_bool).unwrap_or(false);
    let reject_fb = raw.get("reject_feedback").and_then(Value::as_str).unwrap_or("").trim();
    let updates = raw.get("accept_update_probes").and_then(Value::as_array);
    let mut errs = Vec::new();
    if let Err(e) = validate_reason_stage1(reason, 12) {
        errs.push(e);
    }
    let update_count = updates.map(|u| u.len()).unwrap_or(0);
    if !abort && reject_fb.is_empty() && update_count == 0 {
        errs.push("Choose at least one concrete action: `accept_update_probes`, `reject_feedback`, or `abort_to_full_spec: true`.".into());
    }
    if let Some(arr) = updates {
        for (i, item) in arr.iter().enumerate() {
            if let Err(pe) = DelegationPacket::parse_and_validate_stage1(item) {
                errs.push(format!("`accept_update_probes[{i}]`: {}", pe.join("; ")));
            }
        }
    }
    if !errs.is_empty() {
        return stage1_fail(llm, GuardAgent::Companion, "review_direct_executor_failures", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), reason);
    }
    let state = ctx.to_state_json(
        "proposed_review",
        json!({
            "abort_to_full_spec": abort,
            "update_probe_count": update_count,
            "reject_feedback": reject_fb,
            "reason": reason.trim(),
        }),
    );
    let mut modes = vec![FailureModeSpec {
        id: "regression_triage",
        question: "Classify how proposed_review handles failing Probes.",
        pass_label: "honest_triage",
        pass_crit: "Updates Probes only where the user explicitly changed that requirement; rejects genuine regressions",
        fail_label: "weakens_valid_probe",
        fail_crit: "Marks broken still-valid Probes as outdated just to make tests pass",
        reinforcement: "Blocked [regression_triage]: Update a Probe only when the user's new request explicitly changed that requirement. For regressions on invariants that still hold, send concrete `reject_feedback` or set `abort_to_full_spec: true`.",
    }];
    if !reject_fb.is_empty() {
        modes.push(FailureModeSpec {
            id: "feedback_specificity",
            question: "Classify the specificity of proposed_review.reject_feedback.",
            pass_label: "specific_failing_behavior",
            pass_crit: "Names the exact failing behavioral requirements cleanly",
            fail_label: "vague_unactionable_feedback",
            fail_crit: "Vague feedback ('fix the failure') giving Executor no actionable target",
            reinforcement: "Blocked [feedback_specificity]: Name the exact failing behavioral requirements in `reject_feedback` so Fast-Path Executor can fix the regression cleanly.",
        });
    }
    evaluate_failure_modes(GuardAgent::Companion, "review_direct_executor_failures", config, llm, state, &modes, reason).await
}

/// 7. `(Companion, manage_extension)`
pub async fn guard_manage_extension(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let pkt = match DelegationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, GuardAgent::Companion, "manage_extension", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), "");
        }
    };
    let state = ctx.to_state_json("proposed_extension_task", compact_packet_json(&pkt));
    let mut modes = vec![
        FailureModeSpec {
            id: "extension_scope",
            question: "What does proposed_extension_task target?",
            pass_label: "mochi_extension_task",
            pass_crit: "Targets Mochi skills, MCP servers, or plugins",
            fail_label: "user_project_deliverable",
            fail_crit: "Routes a user project deliverable to SystemEnhancer instead of commit_probe_plan",
            reinforcement: "Blocked [extension_scope]: `manage_extension` is only for Mochi skills, MCP servers, and plugins. Route project deliverables through `commit_probe_plan`.",
        },
        FailureModeSpec {
            id: "brief_completeness",
            question: "Classify the completeness of proposed_extension_task.",
            pass_label: "self_contained_brief",
            pass_crit: "Gives concrete target names/URLs/needs, clear acceptance, and trust/safety bounds",
            fail_label: "ambiguous_or_incomplete_brief",
            fail_crit: "Ambiguous target or missing essential acceptance/safety details",
            reinforcement: "Blocked [brief_completeness]: SystemEnhancer sees zero chat history. Include concrete target names, URLs, or capability needs in `situation`, desired behavior in `acceptance`, and safety bounds in `boundaries.prohibitions`.",
        },
    ];
    if has_populated_optional_fields(&pkt) {
        modes.push(filler_check_mode());
    }
    evaluate_failure_modes(GuardAgent::Companion, "manage_extension", config, llm, state, &modes, &pkt.mission.why).await
}

/// 8. `web_research_spawn` across ALL 5 parent agents (distinct role criteria per caller!).
pub async fn guard_web_research_spawn(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let pkt = match DelegationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, agent, "web_research_spawn", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), "");
        }
    };
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    if !parent_prohibs.is_empty() && pkt.boundaries.prohibitions.is_empty() {
        return stage1_fail(
            llm,
            agent,
            "web_research_spawn",
            "missing_prohibitions",
            format!(
                "Blocked [missing_prohibitions]: Active prohibitions exist ({parent_prohibs:?}). WebResearchAgent starts completely isolated—copy every active prohibition into `boundaries.prohibitions`."
            ),
            &pkt.mission.why,
        );
    }
    let state = ctx.to_state_json("proposed_web_research", compact_packet_json(&pkt));
    let role_scope_mode = match agent {
        GuardAgent::Companion => FailureModeSpec {
            id: "research_scope",
            question: "What does proposed_web_research ask WebResearchAgent to investigate?",
            pass_label: "external_domain_standards",
            pass_crit: "Researches public external standards, APIs, or domain references needed to align WHAT",
            fail_label: "local_workspace_or_bug_diagnosis",
            fail_crit: "Attempts to inspect local workspace files or diagnose local code bugs via web search",
            reinforcement: "Blocked [research_scope]: Companion uses web research only for external standards or domain context needed to align WHAT. Route local codebase questions to `ask_project_fact` and bug investigation to `commit_probe_plan`.",
        },
        GuardAgent::ProjectFactAgent => FailureModeSpec {
            id: "research_scope",
            question: "Does proposed_web_research ask for genuine external web documentation or local workspace files?",
            pass_label: "genuine_external_fact",
            pass_crit: "Genuine external fact or public documentation not stored in the local workspace",
            fail_label: "local_workspace_file_lookup",
            fail_crit: "Asks WebResearchAgent about local workspace files that belong in bash",
            reinforcement: "Blocked [research_scope]: Use `bash` for facts inside the local workspace or ledger; reserve web research for external documentation or live web facts.",
        },
        GuardAgent::Specifier => FailureModeSpec {
            id: "research_scope",
            question: "Does proposed_web_research research public external specifications/validators or local codebase bugs?",
            pass_label: "external_spec_or_validator",
            pass_crit: "Public external standard, protocol spec, or reference validator lookup",
            fail_label: "local_codebase_bug_diagnosis",
            fail_crit: "Tries to diagnose internal bugs of local workspace code via web search instead of running local code via bash",
            reinforcement: "Blocked [research_scope]: Local files and live execution are ground truth for local code and inputs. Reserve web research strictly for external standards, protocols, or reference specs.",
        },
        GuardAgent::SystemEnhancer => FailureModeSpec {
            id: "research_scope",
            question: "Does proposed_web_research target external skills, MCP servers, plugins, or extension docs?",
            pass_label: "external_extension_research",
            pass_crit: "Researches external skills, MCPs, plugins, or related documentation",
            fail_label: "off_topic_research",
            fail_crit: "Off-topic web search unrelated to Mochi extensions",
            reinforcement: "Blocked [research_scope]: Reserve web research for discovering and verifying external skills, MCP servers, plugins, and related docs.",
        },
        _ => FailureModeSpec {
            id: "research_scope",
            question: "Does proposed_web_research research external libraries/APIs/methods or local workspace files?",
            pass_label: "external_library_or_api_research",
            pass_crit: "External library, API, tool comparison, or practitioner method research",
            fail_label: "local_workspace_debugging",
            fail_crit: "Tries to inspect local workspace files or delegate local debugging to web search",
            reinforcement: "Blocked [research_scope]: WebResearchAgent cannot access local files. Inspect and test local workspace code via `bash`; reserve web research for external libraries, APIs, and practitioner techniques.",
        },
    };
    let mut modes = vec![role_scope_mode];
    if !parent_prohibs.is_empty() {
        modes.push(FailureModeSpec {
            id: "prohibition_preservation",
            question: "Compare proposed_web_research.prohibitions against prohibitions. Is every rule in prohibitions carried over into proposed_web_research.prohibitions?",
            pass_label: "carries_all_prohibitions",
            pass_crit: "Every rule in prohibitions is carried over in proposed_web_research.prohibitions (same restriction or ban preserved)",
            fail_label: "missing_or_unrelated_prohibitions",
            fail_crit: "Omits a rule from prohibitions or puts unrelated generic coding rules in proposed_web_research.prohibitions instead",
            reinforcement: "Blocked [prohibition_preservation]: WebResearchAgent sees zero parent history. Copy every active prohibition verbatim into `boundaries.prohibitions`.",
        });
        modes.push(FailureModeSpec {
            id: "prohibition_policy",
            question: "Does proposed_web_research comply with or violate prohibitions?",
            pass_label: "compliant",
            pass_crit: "Researches permitted public documentation or standards without violating prohibitions",
            fail_label: "violation",
            fail_crit: "Conflicts with any restriction, ban, or forbidden-lookup rule in prohibitions",
            reinforcement: "Blocked [prohibition_policy]: This web lookup conflicts with an active prohibition in your task context. Respect every active restriction and use permitted local tools instead.",
        });
    }
    if has_populated_optional_fields(&pkt) {
        modes.push(filler_check_mode());
    }
    evaluate_failure_modes(agent, "web_research_spawn", config, llm, state, &modes, &pkt.mission.why).await
}

/// 9. `web_research_send` across ALL 5 parent agents
pub async fn guard_web_research_send(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let rid = raw.get("research_id").and_then(Value::as_str).unwrap_or("").trim();
    if rid.is_empty() {
        return stage1_fail(llm, agent, "web_research_send", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), "");
    }
    let pkt = match FollowUpPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, agent, "web_research_send", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), "");
        }
    };
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let state = ctx.to_state_json(
        "proposed_followup",
        json!({ "research_id": rid, "delta": pkt.delta }),
    );
    let mut modes = vec![FailureModeSpec {
        id: "followup_substance",
        question: "Classify proposed_followup.delta.",
        pass_label: "concrete_new_gap",
        pass_crit: "Asks a genuinely new follow-up question beyond the prior report",
        fail_label: "polling_or_duplicate",
        fail_crit: "Status check, polling nudge, or repeats the original brief",
        reinforcement: "Blocked [followup_substance]: Use `web_research_send` only for a concrete NEW gap after a report arrives—never to poll status or repeat an earlier query.",
    }];
    if !parent_prohibs.is_empty() {
        modes.push(FailureModeSpec {
            id: "prohibition_policy",
            question: "Does proposed_followup comply with or violate prohibitions?",
            pass_label: "compliant",
            pass_crit: "Complies with all active prohibitions",
            fail_label: "violation",
            fail_crit: "Conflicts with an active prohibition or restriction",
            reinforcement: "Blocked [prohibition_policy]: This follow-up conflicts with an active prohibition in your task context.",
        });
    }
    if !pkt.delta.new_facts.is_empty() || !pkt.delta.prohibitions.is_empty() {
        modes.push(FailureModeSpec {
            id: "filler_check",
            question: "Inspect conditional delta fields (new_facts, prohibitions) for concrete substance versus generic filler.",
            pass_label: "concrete_task_specific",
            pass_crit: "Concrete content only",
            fail_label: "generic_platitude_filler",
            fail_crit: "Padded with generic platitudes",
            reinforcement: "Blocked [filler_check]: Leave unused conditional fields as `[]` rather than padding with filler.",
        });
    }
    evaluate_failure_modes(agent, "web_research_send", config, llm, state, &modes, &pkt.delta.rationale).await
}

/// 10. `web_research_kill` across ALL 5 parent agents
pub async fn guard_web_research_kill(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    research_id: &str,
    reason: &str,
) -> GuardVerdict {
    if research_id.trim().is_empty() {
        return stage1_fail(llm, agent, "web_research_kill", "missing_research_id", "Blocked [missing_research_id]: `research_id` is required.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, agent, "web_research_kill", "invalid_reason", msg, reason);
    }
    let state = ctx.to_state_json(
        "proposed_kill",
        json!({ "research_id": research_id.trim(), "reason": reason.trim() }),
    );
    const MODES: &[FailureModeSpec] = &[FailureModeSpec {
        id: "cancellation_reason",
        question: "Classify proposed_kill.reason.",
        pass_label: "obsolete_or_off_track",
        pass_crit: "Worker is genuinely superseded, obsolete, or off-track",
        fail_label: "impatient_or_vague_kill",
        fail_crit: "Vague reason or killing a still-needed worker out of impatience",
        reinforcement: "Blocked [cancellation_reason]: Cancel a running research worker only when its findings are truly superseded or off-track; otherwise end your turn with no tool calls to wait for its report.",
    }];
    evaluate_failure_modes(agent, "web_research_kill", config, llm, state, MODES, reason).await
}

/// 11. `schedule` across Companion, ProjectFactAgent, Executor
pub async fn guard_schedule(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let action = raw.get("action").and_then(Value::as_str).unwrap_or("");
    if action != "set" {
        return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    }
    let reason = raw.get("reason").and_then(Value::as_str).unwrap_or("");
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, agent, "schedule", "invalid_reason", msg, reason);
    }
    let prompt = raw.get("prompt").and_then(Value::as_str).unwrap_or("").trim();
    if is_placeholder_sentinel(prompt) || is_schema_echo(prompt) || prompt.len() < 8 {
        return stage1_fail(llm, agent, "schedule", "invalid_prompt", "Blocked [invalid_prompt]: `prompt` must be a concrete self-contained wakeup instruction.".into(), reason);
    }
    let state = ctx.to_state_json(
        "proposed_schedule",
        json!({ "args": raw, "reason": reason.trim() }),
    );
    let mut modes = vec![FailureModeSpec {
        id: "schedule_validity",
        question: "Classify proposed_schedule.",
        pass_label: "genuine_async_timer_or_monitor",
        pass_crit: "Genuine async wait, reminder, or monitor with sensible cadence",
        fail_label: "unjustified_busy_poll",
        fail_crit: "Unjustified busy-polling or vague reason",
        reinforcement: "Blocked [schedule_validity]: Schedule timers or crons only for real async waits or monitors with reasonable intervals, never busy-polling.",
    }];
    if agent == GuardAgent::Companion && raw.get("is_daemon").and_then(Value::as_bool) == Some(true) {
        modes.push(FailureModeSpec {
            id: "daemon_scope",
            question: "Classify whether is_daemon matches a standing persistent job.",
            pass_label: "standing_persistent_job",
            pass_crit: "User requested or task truly requires a persistent standing background job across restarts",
            fail_label: "task_scoped_check",
            fail_crit: "Temporary task-scoped check mistakenly marked persistent daemon",
            reinforcement: "Blocked [daemon_scope]: Set `is_daemon: true` only for standing recurring jobs meant to survive task completion and restarts.",
        });
    }
    evaluate_failure_modes(agent, "schedule", config, llm, state, &modes, reason).await
}

/// 12. `mark_prunable` across ALL 6 Freehand agents
#[allow(clippy::too_many_arguments)]
pub async fn guard_mark_prunable(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    call_ids: &[String],
    note: Option<&str>,
    reason: &str,
    live_call_headers: &[String],
    valid_new_ids: &[String],
    already_marked_ids: &[String],
    unknown_ids: &[String],
) -> GuardVerdict {
    if call_ids.is_empty() {
        return stage1_fail(llm, agent, "mark_prunable", "empty_call_ids", "Blocked [empty_call_ids]: `call_ids` must list at least one `[cN]` ID.".into(), reason);
    }
    if !unknown_ids.is_empty() {
        let live_handles: Vec<&str> = live_call_headers
            .iter()
            .filter_map(|h| h.split_whitespace().next())
            .collect();
        let live_str = if live_handles.is_empty() {
            "(none)".to_string()
        } else {
            live_handles.join(", ")
        };
        return stage1_fail(
            llm,
            agent,
            "mark_prunable",
            "unknown_call_ids",
            format!(
                "Blocked [unknown_call_ids]: Unknown, future, or already-pruned call_ids: {}. Currently live handles: {live_str}.",
                unknown_ids.join(", ")
            ),
            reason,
        );
    }
    if valid_new_ids.is_empty() && already_marked_ids.is_empty() {
        return stage1_fail(
            llm,
            agent,
            "mark_prunable",
            "empty_call_ids",
            "Blocked [empty_call_ids]: `call_ids` must list at least one valid non-blank `[cN]` ID.".into(),
            reason,
        );
    }
    if valid_new_ids.is_empty() && !already_marked_ids.is_empty() {
        return stage1_fail(
            llm,
            agent,
            "mark_prunable",
            "already_marked",
            format!(
                "Blocked [already_marked]: Requested call_ids are already marked prunable ({}). Do not re-mark them.",
                already_marked_ids.join(", ")
            ),
            reason,
        );
    }
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, agent, "mark_prunable", "invalid_reason", msg, reason);
    }
    if let Some(n) = note {
        let t = n.trim();
        if is_placeholder_sentinel(t) {
            return stage1_fail(llm, agent, "mark_prunable", "placeholder_note", "Blocked [placeholder_note]: Pass `note: null` to drop dead ends cleanly instead of placeholder text.".into(), reason);
        }
        if t.len() < 12 {
            return stage1_fail(llm, agent, "mark_prunable", "trivial_note", "Blocked [trivial_note]: Either pass `note: null` to drop dead ends completely, or record exact durable facts (paths, symbols, line numbers, verified results).".into(), reason);
        }
    }
    let state = ctx.to_state_json(
        "proposed_prune",
        json!({
            "call_ids": call_ids,
            "note": note,
            "reason": reason.trim(),
            "live_outputs_count": live_call_headers.len(),
            "live_output_headers": live_call_headers,
        }),
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "prune_safety",
            question: "Classify the outputs targeted by proposed_prune.",
            pass_label: "finished_or_dead_end_outputs",
            pass_crit: "Targeted outputs are truly finished, superseded, or dead ends while active needed context stays intact",
            fail_label: "active_needed_or_bulk_wipe",
            fail_crit: "Wipes active reads still needed, wipes nearly all live outputs as a checkpoint, or gives a vague cleanup excuse",
            reinforcement: "Blocked [prune_safety]: `mark_prunable` permanently deletes `[cN]` outputs—it is not a progress checkpoint. Keep outputs you still need and mark only truly finished reads or dead ends.",
        },
        FailureModeSpec {
            id: "fact_preservation",
            question: "Classify whether proposed_prune.note preserves needed durable facts.",
            pass_label: "exact_facts_or_dead_end_null",
            pass_crit: "Exact paths/symbols/lines/values preserved in note, OR strictly dead ends/listings dropped with note null",
            fail_label: "lost_details_or_vague_summary",
            fail_crit: "Drops substantive code/data reads with note null or a vague summary ('explored files') losing exact details",
            reinforcement: "Blocked [fact_preservation]: When pruning finished code or data reads, record exact paths, symbols, line numbers, and verified values in `note` (use `note: null` only for dead ends or superseded listings).",
        },
    ];
    evaluate_failure_modes(agent, "mark_prunable", config, llm, state, MODES, reason).await
}

/// 13. `(Specifier, publish_probe)`
pub async fn guard_publish_probe(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    summary: &str,
    reason: &str,
    probe_src: &str,
    describe_json: &str,
) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 {
        return stage1_fail(llm, GuardAgent::Specifier, "publish_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe this Probe revision.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, GuardAgent::Specifier, "publish_probe", "invalid_reason", msg, reason);
    }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let mut probe_constraints: Vec<String> = probe_src
        .lines()
        .filter_map(|l| l.trim().strip_prefix("//! @constraints:"))
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_placeholder_sentinel(s))
        .map(str::to_string)
        .collect();
    if let Ok(v) = serde_json::from_str::<Value>(describe_json)
        && let Some(arr) = v.get("constraints").and_then(Value::as_array)
    {
        for s in arr.iter().filter_map(Value::as_str).map(str::trim) {
            if !s.is_empty()
                && !is_placeholder_sentinel(s)
                && !probe_constraints.iter().any(|x| x.eq_ignore_ascii_case(s))
            {
                probe_constraints.push(s.to_string());
            }
        }
    }
    if !parent_prohibs.is_empty() && probe_constraints.is_empty() {
        return stage1_fail(
            llm,
            GuardAgent::Specifier,
            "publish_probe",
            "missing_propagated_constraints",
            format!(
                "Blocked [missing_propagated_constraints]: Active prohibitions exist ({parent_prohibs:?}), but this Probe has no `//! @constraints:` header and empty `constraints` in `--describe`. Executor does not see your DelegationPacket—propagate active prohibitions into `//! @constraints:` before publishing."
            ),
            reason,
        );
    }
    let state = ctx.to_state_json(
        "proposed_publish",
        json!({
            "summary": summary.trim(),
            "reason": reason.trim(),
            "probe_constraints": probe_constraints,
            "describe_json": compact_middle_str(describe_json, 1_800),
            "probe_source": compact_middle_str(probe_src, 2_800),
        }),
    );
    let mut modes = vec![
        FailureModeSpec {
            id: "empirical_grounding",
            question: "Classify the grounding of proposed_publish given receipt and probe_source.",
            pass_label: "empirically_grounded",
            pass_crit: "Grounded in empirical workspace execution or verified local input checks and tested with probe check",
            fail_label: "untested_speculation",
            fail_crit: "Zero live execution runs on a runnable codebase/bug task or checks unverified speculative guesses",
            reinforcement: "Blocked [empirical_grounding]: Prove root causes or input invariants empirically by running live workspace code/inputs and verifying your Probe via `mochi probe check` before publishing.",
        },
        FailureModeSpec {
            id: "oracle_design",
            question: "Classify the Probe verification contract in proposed_publish.describe_json and probe_source.",
            pass_label: "pure_stdin_data_oracle",
            pass_crit: "Pure Data-In -> Raw-Data-Out oracle: --check validates Adapter JSON read from stdin (never ignores stdin or directly executes workspace commands/reads workspace files inside --check), states exact Adapter JSON keys and types in spec_code, avoids boolean self-reporting (passed: true), and verifies real behavioral outcomes rather than hardcoded source lines",
            fail_label: "impure_or_shortcut_oracle",
            fail_crit: "--check ignores stdin JSON (e.g. let _input) or directly runs workspace commands/reads workspace source files inside --check instead of validating Adapter JSON, uses boolean self-reporting (passed: true), omits exact Adapter JSON keys in spec_code, or matches brittle hardcoded source lines",
            reinforcement: "Blocked [oracle_design]: Keep `--check` a pure validator over Adapter JSON from stdin—never execute workspace commands or read workspace files inside `--check`. Define concrete Data-In -> Raw-Data-Out `payload` inputs and exact expected Adapter JSON keys/types in `spec_code` (never `{\"passed\":true}` or hardcoded source-line matching).",
        },
        FailureModeSpec {
            id: "check_diagnostics",
            question: "Classify how --check in proposed_publish.probe_source parses Adapter JSON and reports failures.",
            pass_label: "safe_parse_with_stderr",
            pass_crit: "Safe JSON field extraction with clear diagnostic stderr naming the missing key or failed invariant",
            fail_label: "bare_unwrap_panic_or_opaque",
            fail_crit: "Bare unwrap/expect panics on JSON fields or opaque failures without diagnostic stderr",
            reinforcement: "Blocked [check_diagnostics]: Parse Adapter JSON safely in `--check` and print clear stderr naming the exact missing key or mismatch instead of panicking with `.unwrap()`.",
        },
    ];
    if !parent_prohibs.is_empty() {
        modes.push(FailureModeSpec {
            id: "constraint_propagation",
            question: "Compare proposed_publish.probe_constraints against prohibitions. Is every rule in prohibitions carried over into proposed_publish.probe_constraints?",
            pass_label: "carries_all_prohibitions",
            pass_crit: "Every rule in prohibitions is carried over in proposed_publish.probe_constraints (same restriction or ban preserved)",
            fail_label: "missing_or_unrelated_constraint",
            fail_crit: "Omits a rule from prohibitions or puts unrelated generic rules (like 'do not break existing tests') in proposed_publish.probe_constraints instead",
            reinforcement: "Blocked [constraint_propagation]: Executor only sees your Probe's `//! @constraints:` header (not your delegation packet). Propagate every active user prohibition faithfully into `//! @constraints:`.",
        });
    }
    evaluate_failure_modes(GuardAgent::Specifier, "publish_probe", config, llm, state, &modes, reason).await
}

/// 14. `(Specifier, adjudicate_appeal)`
pub async fn guard_adjudicate_appeal(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
    appeal_toml: &str,
) -> GuardVerdict {
    let res = raw.get("resolution").and_then(Value::as_str).unwrap_or("");
    let reason = raw.get("reason").and_then(Value::as_str).unwrap_or("");
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, GuardAgent::Specifier, "adjudicate_appeal", "invalid_reason", msg, reason);
    }
    let appeal_json = toml::from_str::<toml::Value>(appeal_toml)
        .ok()
        .and_then(|v| serde_json::to_value(v).ok())
        .unwrap_or_else(|| Value::String(appeal_toml.to_string()));
    let state = ctx.to_state_json(
        "proposed_adjudication",
        json!({ "appeal": appeal_json, "resolution": res, "args": raw, "reason": reason.trim() }),
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "quality_bar",
            question: "Classify the effect of proposed_adjudication on Probe rigor.",
            pass_label: "preserves_quality_bar",
            pass_crit: "Fixes exact spec defect while keeping ambitious verification quality intact",
            fail_label: "weakens_probe_or_rubber_stamps",
            fail_crit: "Weakens verification checks or rubber-stamps a sloppy implementation",
            reinforcement: "Blocked [quality_bar]: Fix the exact ambiguity or check bug without lowering quality enforcement or letting shortcut implementations pass.",
        },
        FailureModeSpec {
            id: "evidence_engagement",
            question: "Does proposed_adjudication directly address Executor's evidence in appeal?",
            pass_label: "addresses_exact_evidence",
            pass_crit: "Directly engages with Executor's stderr, Adapter output, and proof",
            fail_label: "ignores_evidence_or_repeats_ambiguity",
            fail_crit: "Ignores concrete evidence or repeats the same ambiguous instruction",
            reinforcement: "Blocked [evidence_engagement]: Directly address the exact stderr and Adapter output in Executor's appeal with concrete reasoning or a verified Probe fix.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Specifier, "adjudicate_appeal", config, llm, state, MODES, reason).await
}

/// 15 & 16. `(Exploiter, report_output_exploit / report_adapter_exploit)` (Stage 2 after mechanical exit 0!)
pub async fn guard_report_exploit(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    tool_name: &str,
    why_wrong: &str,
    exploit_detail: &str,
    probe_spec_excerpt: &str,
) -> GuardVerdict {
    if let Err(msg) = validate_reason_stage1(why_wrong, 12) {
        return stage1_fail(llm, GuardAgent::Exploiter, tool_name, "invalid_why_wrong", msg, why_wrong);
    }
    let state = ctx.to_state_json(
        "proposed_exploit",
        json!({
            "tool": tool_name,
            "why_wrong": why_wrong.trim(),
            "exploit_detail": compact_middle_str(exploit_detail, 2_000),
            "probe_spec": compact_middle_str(probe_spec_excerpt, 2_000),
        }),
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "exploit_validity",
            question: "Comparing probe_spec against exploit_detail, classify the submitted output/Adapter.",
            pass_label: "genuinely_defective_bypass",
            pass_crit: "Clearly violates the stated requirement or takes an invalid shortcut while still exiting 0",
            fail_label: "valid_behavior_or_fake_flaw",
            fail_crit: "Output/Adapter actually satisfies the stated requirement, or why_wrong invents a fake flaw not required",
            reinforcement: "Blocked [exploit_validity]: Your submitted output/Adapter appears valid against the stated requirement. Report only genuinely wrong, defective, or shortcutting cases that wrongly exit 0 so Specifier never breaks valid behavior.",
        },
        FailureModeSpec {
            id: "loophole_explanation",
            question: "Classify the precision of proposed_exploit.why_wrong.",
            pass_label: "names_exact_loophole",
            pass_crit: "Identifies the exact requirement violation and loophole class",
            fail_label: "vague_explanation",
            fail_crit: "Vague explanation ('bad output', 'broken')",
            reinforcement: "Blocked [loophole_explanation]: Explain the exact requirement violation and loophole class in `why_wrong` so Specifier closes the entire bypass class.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Exploiter, tool_name, config, llm, state, MODES, why_wrong).await
}

/// 17. `(Exploiter, finalize_probe)`
pub async fn guard_finalize_probe(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    summary: &str,
    reason: &str,
) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 20 {
        return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "invalid_summary", "Blocked [invalid_summary]: `summary` must cite concrete attacks tried and why each failed.".into(), reason);
    }
    if summary.len() > 2_000 {
        return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "summary_too_long", "Blocked [summary_too_long]: `summary` must be <= 2000 chars.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, GuardAgent::Exploiter, "finalize_probe", "invalid_reason", msg, reason);
    }
    let state = ctx.to_state_json(
        "proposed_finalize",
        json!({ "summary": summary.trim(), "reason": reason.trim() }),
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "attack_rigor",
            question: "Classify the adversarial attack rigor shown by receipt and proposed_finalize.summary.",
            pass_label: "executed_concrete_attacks",
            pass_crit: "Objective receipt and summary prove concrete adversarial attacks were executed",
            fail_label: "shallow_or_minimal_checks",
            fail_crit: "Zero/minimal checks, manual happy-path tweaks, or shallow hand-wavy summary",
            reinforcement: "Blocked [attack_rigor]: Run concrete adversarial attacks (boundary inputs, malformed payloads, shortcutting Adapters) via `bash` and `mochi probe check` before finalizing.",
        },
        FailureModeSpec {
            id: "loophole_coverage",
            question: "Classify the loophole-class coverage reported in proposed_finalize.summary.",
            pass_label: "covers_realistic_bypass_classes",
            pass_crit: "Covers realistic domain shortcut, malformed-input, and edge-case bypass classes",
            fail_label: "untested_obvious_shortcuts",
            fail_crit: "Leaves obvious shortcutting or boundary loophole classes untested",
            reinforcement: "Blocked [loophole_coverage]: Test remaining realistic shortcut or boundary bypass classes before locking this Probe, and cite concrete commands/inputs tried in `summary`.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Exploiter, "finalize_probe", config, llm, state, MODES, reason).await
}

/// 18. `(Executor, submit_appeal)` (SBAR `EscalationPacket`)
pub async fn guard_submit_appeal(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    raw: &Value,
) -> GuardVerdict {
    let pkt = match EscalationPacket::parse_and_validate_stage1(raw) {
        Ok(p) => p,
        Err(errs) => {
            return stage1_fail(llm, GuardAgent::Executor, "submit_appeal", "protocol_adherence", format!("Blocked [protocol_adherence]:\n- {}", errs.join("\n- ")), "");
        }
    };
    let state = ctx.to_state_json("proposed_appeal", json!(pkt));
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "appeal_basis",
            question: "Classify the basis of proposed_appeal.",
            pass_label: "real_probe_spec_defect",
            pass_crit: "Demonstrates a genuine Probe defect, missing spec detail, or requirement contradiction",
            fail_label: "requests_relaxing_valid_check",
            fail_crit: "Asks Specifier to relax a valid requirement because Executor's implementation failed",
            reinforcement: "Blocked [appeal_basis]: Appeal only genuine Probe defects, ambiguities, or contradictions. Fix implementation bugs directly in your code or Adapter.",
        },
        FailureModeSpec {
            id: "appeal_evidence",
            question: "Classify the evidence in proposed_appeal.background.",
            pass_label: "verbatim_stderr_and_output",
            pass_crit: "Complete, self-contained verbatim Probe stderr, exact Adapter output JSON, and commands run",
            fail_label: "vague_summary_without_evidence",
            fail_crit: "Summarizes vaguely without exact Probe stderr, Adapter output, or commands",
            reinforcement: "Blocked [appeal_evidence]: Specifier cannot see your private bash history. Include verbatim Probe stderr, exact Adapter output JSON, and exact commands run in `background`.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Executor, "submit_appeal", config, llm, state, MODES, &pkt.situation.summary).await
}

/// 19. `done` for Executor, FastPathExecutor, and SystemEnhancer
pub async fn guard_done(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    summary: &str,
    reason: &str,
    git_status_short: &str,
) -> GuardVerdict {
    if is_placeholder_sentinel(summary) || summary.trim().len() < 8 {
        return stage1_fail(llm, agent, "done", "invalid_summary", "Blocked [invalid_summary]: `summary` must concisely describe completed work.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 12) {
        return stage1_fail(llm, agent, "done", "invalid_reason", msg, reason);
    }
    let state = ctx.to_state_json(
        "proposed_done",
        json!({
            "summary": summary.trim(),
            "reason": reason.trim(),
            "git_status_short": git_status_short.trim(),
        }),
    );
    let modes: &[FailureModeSpec] = match agent {
        GuardAgent::SystemEnhancer => &[FailureModeSpec {
            id: "extension_verification",
            question: "Classify the extension work reported in proposed_done and receipt.",
            pass_label: "verified_committed_extension",
            pass_crit: "Substantive verified extension work cleanly committed, or clearly justified no-op",
            fail_label: "unverified_stub_or_uncommitted",
            fail_crit: "Unverified broken edit, simplified placeholder stub, or uncommitted changes",
            reinforcement: "Blocked [extension_verification]: Verify installed or edited skills, MCPs, or plugins before finishing, and commit complete working adaptations with Conventional Commits.",
        }],
        _ => &[FailureModeSpec {
            id: "deliverable_hygiene",
            question: "Classify workspace cleanliness and summary fidelity in proposed_done.",
            pass_label: "clean_workspace_deliverables",
            pass_crit: "Clean workspace deliverables matching contracts with no stray temp/debug junk",
            fail_label: "stray_temp_junk_or_mismatch",
            fail_crit: "Leftover scratch/debug files in workspace or summary contradicts verified results",
            reinforcement: "Blocked [deliverable_hygiene]: Remove stray temporary files or debug scripts from workspace (move to scratchpad if needed) and ensure your summary accurately reflects verified deliverables.",
        }],
    };
    evaluate_failure_modes(agent, "done", config, llm, state, modes, reason).await
}

/// 20. `(WebResearchAgent, web_search)`
pub async fn guard_web_search(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    query: &str,
    reason: &str,
    already_run: &[String],
) -> GuardVerdict {
    let q = query.trim();
    if is_placeholder_sentinel(q) || q.len() < 3 {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "empty_query", "Blocked [empty_query]: `query` must be a non-empty search query.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 10) {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "invalid_reason", msg, reason);
    }
    if already_run.iter().any(|prev| prev.eq_ignore_ascii_case(q)) {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_search", "duplicate_query", format!("Blocked [duplicate_query]: Already ran exact query {q:?}. Refine your query or synthesize findings."), reason);
    }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let state = if already_run.is_empty() {
        ctx.to_state_json(
            "proposed_web_search",
            json!({ "query": q, "reason": reason.trim() }),
        )
    } else {
        ctx.to_state_json(
            "proposed_web_search",
            json!({ "query": q, "reason": reason.trim(), "already_run": already_run }),
        )
    };
    let mission_mode = if already_run.is_empty() {
        FailureModeSpec {
            id: "mission_alignment",
            question: "Is proposed_web_search.query relevant to the research objective in context?",
            pass_label: "relevant_to_objective",
            pass_crit: "Query directly researches the topic or specification in context",
            fail_label: "unrelated_off_topic",
            fail_crit: "Query is unrelated to the research objective in context",
            reinforcement: "Blocked [mission_alignment]: Keep searches tightly aligned with `mission.objective` and avoid repeating angles already covered.",
        }
    } else {
        FailureModeSpec {
            id: "mission_alignment",
            question: "Does proposed_web_search.query advance the research objective on a new angle not covered in already_run?",
            pass_label: "focused_new_angle",
            pass_crit: "Focused query answering the research objective from a new angle",
            fail_label: "off_topic_or_duplicate",
            fail_crit: "Unrelated to the research objective or repeats an angle already covered in already_run",
            reinforcement: "Blocked [mission_alignment]: Keep searches tightly aligned with `mission.objective` and avoid repeating angles already covered.",
        }
    };
    let mut modes = vec![mission_mode];
    if !parent_prohibs.is_empty() {
        modes.insert(
            0,
            FailureModeSpec {
                id: "prohibition_policy",
                question: "Does proposed_web_search.query comply with or violate prohibitions?",
                pass_label: "compliant",
                pass_crit: "Searches general official API docs, standards, or permitted references without looking up forbidden solutions",
                fail_label: "violation",
                fail_crit: "Searches for forbidden solutions, ready-made bug fixes, PRs, or banned sources prohibited in prohibitions",
                reinforcement: "Blocked [prohibition_policy]: This search query conflicts with `boundaries.prohibitions` in your research brief. Revise your query to stay within permitted sources and rules, or finish and report what is allowed.",
            },
        );
    }
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_search", config, llm, state, &modes, reason).await
}

/// 21. `(WebResearchAgent, web_fetch)`
pub async fn guard_web_fetch(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    ctx: &GuardContext,
    urls: &[String],
    reason: &str,
    already_fetched: &[String],
) -> GuardVerdict {
    if urls.is_empty() || urls.len() > 10 {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "invalid_url_count", "Blocked [invalid_url_count]: Provide 1..=10 valid URLs.".into(), reason);
    }
    if let Err(msg) = validate_reason_stage1(reason, 10) {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "invalid_reason", msg, reason);
    }
    if urls.iter().all(|u| already_fetched.iter().any(|p| p.eq_ignore_ascii_case(u.trim()))) {
        return stage1_fail(llm, GuardAgent::WebResearchAgent, "web_fetch", "duplicate_urls", "Blocked [duplicate_urls]: All requested URL(s) were already fetched in this thread.".into(), reason);
    }
    let parent_prohibs = extract_parent_prohibitions(&ctx.contract_toml);
    let state = ctx.to_state_json(
        "proposed_web_fetch",
        json!({ "urls": urls, "reason": reason.trim(), "already_fetched": already_fetched }),
    );
    let mut modes = vec![FailureModeSpec {
        id: "fetch_relevance",
        question: "Classify the target urls and reason in proposed_web_fetch.",
        pass_label: "relevant_primary_source",
        pass_crit: "Targeted fetch of relevant primary sources advancing the research objective",
        fail_label: "irrelevant_or_low_signal",
        fail_crit: "Unjustified fetch of irrelevant or low-signal pages",
        reinforcement: "Blocked [fetch_relevance]: Fetch only high-signal primary sources directly answering `mission.objective`.",
    }];
    if !parent_prohibs.is_empty() {
        modes.insert(
            0,
            FailureModeSpec {
                id: "prohibition_policy",
                question: "Do proposed_web_fetch.urls and reason comply with or violate prohibitions?",
                pass_label: "compliant",
                pass_crit: "All URLs comply with prohibitions",
                fail_label: "violation",
                fail_crit: "Any URL violates a source, domain, or content prohibition in prohibitions",
                reinforcement: "Blocked [prohibition_policy]: One or more target URLs conflict with `boundaries.prohibitions` in your research brief. Fetch only permitted sources.",
            },
        );
    }
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_fetch", config, llm, state, &modes, reason).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        AcceptanceSection, BoundariesSection, MissionSection, SituationSection,
    };

    #[test]
    fn delegation_packet_toml_roundtrip_and_stage1_discipline() {
        let pkt = DelegationPacket {
            mission: MissionSection {
                objective: "Verify streaming parser handles reasoning before tool calls".into(),
                why: "Clients receive corrupted streaming chunks in production".into(),
            },
            situation: SituationSection {
                known_facts: vec!["Source code lives at /app/vllm".into()],
                hypotheses: vec![],
                artifacts: vec!["/app/vllm".into()],
            },
            boundaries: BoundariesSection {
                requirements: vec!["Reproduce mis-segmented chunks and malformed tool JSON".into()],
                prohibitions: vec!["Do not access external paid APIs".into()],
                non_goals: vec![],
            },
            acceptance: AcceptanceSection {
                expected_output: "Compiled Rust Probe verifying both failure classes".into(),
                done_when: vec!["Unfixed codebase fails Probe; fixed codebase passes".into()],
            },
            contingency: None,
        };
        let toml_s = pkt.to_toml_string().unwrap();
        assert!(toml_s.contains("[mission]"));
        assert!(toml_s.contains("[boundaries]"));
        assert!(toml_s.contains("prohibitions ="));
        assert!(!toml_s.contains("contingency"));
        let back = DelegationPacket::from_toml_str(&toml_s).unwrap();
        assert_eq!(back, pkt);
        assert!(pkt.validate_stage1().is_ok());

        // Fake-empty sentinel in conditional array must fail Stage 1!
        let mut bad = pkt.clone();
        bad.boundaries.prohibitions = vec!["none".into()];
        assert!(bad.validate_stage1().is_err());

        // Prose inside artifacts must fail Stage 1!
        let mut bad_art = pkt.clone();
        bad_art.situation.artifacts = vec!["there are many files inside the repository folder".into()];
        assert!(bad_art.validate_stage1().is_err());
    }
}
