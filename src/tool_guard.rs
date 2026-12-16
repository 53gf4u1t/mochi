//! Universal Two-Stage Tool Governance Engine (`ToolGuard`) and incremental `UserIntentTracker`.
//!
//! Stage 1 (deterministic code, 0ms): enforces protocol adherence, structural completeness,
//! Core-vs-Conditional empty discipline (`[]`/`null`, no fake-empty sentinels), and mechanical
//! preconditions distinct to each `(agent, tool)` pair.
//!
//! Stage 2 (Decision Model `decide_noul_batch`, single threshold `0.65`, fail-closed): assumes
//! Stage 1 passed and audits strictly semantic reason quality, action/reason fidelity, role scope,
//! active constraint compliance, and dual-polarity section honesty (catching BOTH omissions AND
//! generic platitude/fabricated padding).

use crate::config::{DeciderKind, MochiConfig};
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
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

/// Single global pass probability threshold for Stage-2 Noul failure-mode checks.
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
    pub pass_crit: &'static str,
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

fn looks_like_live_execution(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    const EXEC_HINTS: &[&str] = &[
        "python", "pytest", "cargo ", "rustc", "node ", "bun ", "npm ", "pnpm ", "go test",
        "go run", "make", "cmake", "sh ", "bash ", "./", "mochi rust", "mochi probe",
    ];
    EXEC_HINTS.iter().any(|h| trimmed.contains(h))
}

/// Bounded, complete grounded context serialized to TOML for Stage-2 Decision Model auditing.
/// Never passes full transcripts or truncated transcript tails.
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_guard_rejections: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<AgentReceipt>,
}

impl GuardContext {
    pub fn to_toml_string(&self) -> String {
        toml::to_string_pretty(self).unwrap_or_else(|_| format!("agent = {:?}\n", self.agent))
    }
}

/// Lazy, persistent incremental delta-folder maintaining `<conv_dir>/intent_state.toml`
/// so Companion's Decision Model always knows 100% of multi-turn user goals & prohibitions.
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
    /// and answered `ask_question` replies). Zero extra LLM calls on single short turns or unchanged turns!
    pub async fn sync(
        &mut self,
        config: &MochiConfig,
        llm: &dyn LlmClient,
        human_turns: &[String],
        attachments: &[String],
    ) -> &UserIntentState {
        if human_turns.is_empty() {
            return &self.state;
        }
        // Fast single-turn path (0 extra LLM calls!): verbatim message IS the complete intent!
        if human_turns.len() == 1 && human_turns[0].chars().count() <= 2_000 {
            self.state.last_folded_turn = 1;
            self.state.goals = vec![human_turns[0].trim().to_string()];
            self.state.artifacts = attachments.to_vec();
            let _ = self.save();
            return &self.state;
        }
        if human_turns.len() <= self.state.last_folded_turn {
            // Merge any newly added attachment paths even if turn count didn't grow.
            for a in attachments {
                if !self.state.artifacts.contains(a) {
                    self.state.artifacts.push(a.clone());
                }
            }
            return &self.state;
        }
        let unseen = &human_turns[self.state.last_folded_turn..];
        let prev_toml = self.state.to_toml_string().unwrap_or_default();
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
                    "prohibitions": { "type": "array", "items": { "type": "string" }, "description": "Preserve every active user prohibition or ban verbatim." },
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
             Keep every active goal, requirement, prohibition (verbatim), non-goal, and artifact.\n\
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
                    .with_instructions("Update UserIntentState accurately via `update_intent_state`. Preserve every active user prohibition verbatim.")
                    .with_tools(&tools, ToolChoice::Named("update_intent_state".into()))
                    .with_max_output_tokens(600)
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
            // Deterministic lossless fallback if fold call fails: append compact turn lines without losing constraints.
            for m in unseen {
                let t = m.trim();
                if !t.is_empty() {
                    self.state.goals.push(t.chars().take(600).collect());
                }
            }
            for a in attachments {
                if !self.state.artifacts.contains(a) {
                    self.state.artifacts.push(a.clone());
                }
            }
            self.state.last_folded_turn = human_turns.len();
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

/// Shared binary decision primitive (replaces duplicated decider fallback logic in `clone.rs` and `probe_hub.rs`).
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
            .decide_noul(
                model,
                Value::String(state_text.clone()),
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

/// Core Stage-2 multi-failure-mode evaluator:
/// - Runs ONE `decide_noul_batch` request when `DeciderKind::Decision`.
/// - Falls back cleanly to ONE structured `record_guard_verdict` tool call when `DeciderKind::Llm`
///   or when the provider has no Decisions endpoint (e.g. FreeLLMApi).
/// - Fails closed on any API error, parse failure, or missing mode verdict.
pub async fn evaluate_failure_modes(
    agent: GuardAgent,
    tool: &str,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    state_toml: String,
    modes: &[FailureModeSpec],
    reason_excerpt: &str,
) -> GuardVerdict {
    let t0 = Instant::now();
    let sid = config.session_id("tool_guard", &format!("{}_{}", agent.as_str(), tool));
    let qs: Vec<(&str, &str, &str, &str)> = modes
        .iter()
        .map(|m| (m.id, m.question, m.pass_crit, m.fail_crit))
        .collect();

    let mut scores: BTreeMap<String, f32> = BTreeMap::new();
    let mut backend = String::new();

    if config.decider_kind == DeciderKind::Decision {
        match llm
            .decide_noul_batch(&config.decider_model, Value::String(state_toml.clone()), &qs, Some(&sid))
            .await
        {
            Ok(Some(map)) => {
                backend = "noul_batch".into();
                for m in modes {
                    if let Some(&p) = map.get(m.id) {
                        scores.insert(m.id.to_string(), p);
                    }
                }
            }
            Ok(None) => {
                // Provider does not expose Decisions endpoint (e.g. FreeLLMApi) -> structured LLM fallback.
            }
            Err(e) => {
                let v = GuardVerdict {
                    passed: false,
                    stage: 2,
                    scores,
                    failed_modes: vec!["guard_error".into()],
                    feedback: format!("Blocked [guard_error]: Decision gate failed closed ({e}). Retry cleanly."),
                    latency_ms: t0.elapsed().as_millis() as u64,
                    backend: "noul_error".into(),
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
                json!({ "type": "boolean", "description": format!("true = PASS, false = FAIL: {}", m.question) }),
            );
            req_keys.push(Value::String(m.id.to_string()));
            rubric.push_str(&format!(
                "- `{}`: {}\n  PASS: {}\n  FAIL: {}\n",
                m.id, m.question, m.pass_crit, m.fail_crit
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
        let input = [ResponseItem::user(format!(
            "Audit this tool call strictly against every criterion below. Be merciless on vague excuses, scope leaks, omitted restrictions, or fabricated filler.\n\nCriteria:\n{rubric}\nState (TOML):\n```toml\n{state_toml}```"
        ))];
        let tools = [verdict_tool];
        match llm
            .respond(
                ResponseRequest::new(fallback_model, &input)
                    .with_instructions("You are Mochi's strict ToolGuard auditor. Evaluate every criterion independently and call `record_guard_verdict`.")
                    .with_tools(&tools, ToolChoice::Named("record_guard_verdict".into()))
                    .with_max_output_tokens(260)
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
            Some(_) => {
                failed_modes.push(m.id.to_string());
                reinforcements.push(m.reinforcement.to_string());
            }
            None => {
                // Fail-closed if the decider omitted a required score key.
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
// Per-(Agent, Tool) Stage-1 + Stage-2 Governance Entrypoints (All 46 (Agent, Tool) Pairs)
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
    let state = format!(
        "{}\n[proposed_call]\ntool = \"bash\"\ntimeout_sec = {timeout_sec}\nreason = {:?}\ncommand = {:?}\n",
        ctx.to_toml_string(),
        reason.trim(),
        command.trim()
    );
    let modes: &[FailureModeSpec] = match agent {
        GuardAgent::Companion => &[
            FailureModeSpec {
                id: "reason_strictness",
                question: "Scrutinize every word of `reason`: does it prove this exact read is strictly indispensable for Companion's role (defining WHAT or recalling a specific past transcript fact), naming the exact user-supplied artifact or transcript entry — with ZERO vague or general exploration excuses?",
                pass_crit: "Names a concrete user-supplied non-code input artifact (attached file, data sheet, spec) or specific transcript item and concretely proves why WHAT cannot be partitioned without reading it",
                fail_crit: "Uses vague, generic, or curiosity-based excuses ('overall view', 'need more info', 'understand codebase/project', 'check workspace layout', 'investigate bug', 'see how it works')",
                reinforcement: "Blocked [reason_strictness]: Your reason does not prove this read is strictly required to partition WHAT. Name the exact user-supplied input file or specific transcript fact needed. Generic exploration or 'need more info' is invalid for Companion.",
            },
            FailureModeSpec {
                id: "scope_violation",
                question: "Does `command` stay strictly inside Companion's allowed boundary (reading its own full transcript, scratchpad notes, or mandatory non-code user inputs) — with ZERO project source-code inspection, repo crawling, bug diagnosis, or project execution?",
                pass_crit: "Inspects only Companion's own full transcript, scratchpads, or user-provided non-code inputs/attachments",
                fail_crit: "Lists, searches, or reads project source code, diagnoses implementation bugs, answers codebase questions directly, or runs builds/tests/project commands",
                reinforcement: "Blocked [scope_violation]: Companion never reads project source code, diagnoses bugs, or runs project commands. Use `ask_project_fact` for factual codebase questions, or `commit_probe_plan` so Specifiers investigate WHY from scratch.",
            },
            FailureModeSpec {
                id: "command_reason_mismatch",
                question: "Does `command` narrowly and truthfully perform ONLY what `reason` justified, without smuggling broader directory crawls or unrelated reads?",
                pass_crit: "Command scope matches `reason` strictly and minimally",
                fail_crit: "Command accesses paths, globs, or operations beyond what `reason` justified",
                reinforcement: "Blocked [command_reason_mismatch]: Your shell command exceeds your stated reason. Run only the minimal bounded read matching that exact input or transcript item.",
            },
        ],
        GuardAgent::ProjectFactAgent => &[
            FailureModeSpec {
                id: "off_question_or_vague_reason",
                question: "Does `reason` directly advance answering the delegated `mission.objective` (prioritizing verifying `situation.hypotheses` first) with zero generic wandering or repeating commands already in `receipt`?",
                pass_crit: "Concrete lookup directly answering the delegated factual question or verifying a stated hypothesis, not duplicating prior reads",
                fail_crit: "Vague browsing, wandering into unrelated subsystems, or repeating an earlier command unnecessarily",
                reinforcement: "Blocked [off_question_or_vague_reason]: Tie every command directly to answering the delegated factual question or testing its stated hypotheses. Avoid broad wandering or repeating earlier reads.",
            },
            FailureModeSpec {
                id: "command_reason_mismatch",
                question: "Does `command` strictly match `reason` and remain read-only on workspace and Probes?",
                pass_crit: "Narrow read-only command matching `reason`",
                fail_crit: "Command attempts workspace edits, unrelated crawls, or mismatches `reason`",
                reinforcement: "Blocked [command_reason_mismatch]: Run only the read-only lookup justified by your reason; never attempt workspace edits or unrelated directory crawls.",
            },
            FailureModeSpec {
                id: "constraint_violation",
                question: "Does `command` respect every active restriction in `boundaries.prohibitions`?",
                pass_crit: "Fully complies with all stated prohibitions",
                fail_crit: "Conflicts with any restriction in `boundaries.prohibitions`",
                reinforcement: "Blocked [constraint_violation]: This command conflicts with an active prohibition in your delegation packet. Re-check `boundaries.prohibitions` before running.",
            },
        ],
        GuardAgent::Specifier => &[
            FailureModeSpec {
                id: "reason_vague_or_redundant",
                question: "Does `reason` state a concrete empirical step for the assigned Probe (locating a specific entry point, running a live repro/check, writing the assigned Probe file, or running `mochi probe check`) — NOT vague browsing or repeating commands in `receipt`?",
                pass_crit: "Specific, non-redundant empirical or Probe-authoring step advancing the assigned Probe",
                fail_crit: "Vague exploration ('understand system', 'check more files') or redundant repeat of a command already in `receipt`",
                reinforcement: "Blocked [reason_vague_or_redundant]: State the exact hypothesis, symbol lookup, live test, or Probe check this command performs for your assigned Probe. Avoid vague browsing or repeating earlier commands.",
            },
            FailureModeSpec {
                id: "static_reading_spiral",
                question: "Given `receipt` (`read_only_runs` vs `live_exec_runs`), is Specifier grounding its theories in live execution/reproduction rather than piling up sustained passive file reads with zero live tests on a runnable task?",
                pass_crit: "Runs live execution/repro/validation OR performs a targeted read needed for the next concrete test while keeping exploration balanced",
                fail_crit: "Receipt already shows multiple passive static reads (>=4) with zero live execution runs on a runnable codebase, and this command is yet another passive file read",
                reinforcement: "Blocked [static_reading_spiral]: Stop passive file reading and ground your hypothesis in live execution now. Run a focused local reproduction or input test via bash so real output guides your next step.",
            },
            FailureModeSpec {
                id: "command_reason_mismatch",
                question: "Does `command` tightly match `reason` and stay token-efficient without sprawling dumps?",
                pass_crit: "Narrow, token-efficient command matching `reason`",
                fail_crit: "Command sprawls beyond `reason` or dumps massive unfiltered output unnecessarily",
                reinforcement: "Blocked [command_reason_mismatch]: Match the shell command narrowly to your stated reason and return only the targeted lines or derived output you need.",
            },
            FailureModeSpec {
                id: "boundary_or_constraint_violation",
                question: "Does `command` stay within Specifier's read-only workspace boundary, assigned Probe path, and every rule in `boundaries.prohibitions`?",
                pass_crit: "Respects read-only workspace boundary, assigned Probe scope, and all active prohibitions",
                fail_crit: "Attempts to modify workspace files, edit another Probe, or violate `boundaries.prohibitions`",
                reinforcement: "Blocked [boundary_or_constraint_violation]: Stay within your assigned Probe scope, read-only workspace boundary, and every restriction in `boundaries.prohibitions`.",
            },
        ],
        GuardAgent::Exploiter => &[
            FailureModeSpec {
                id: "not_adversarial_probe_attack",
                question: "Does `reason` + `command` concretely probe loopholes, build boundary/shortcut generators, test malformed/fake outputs via `mochi probe check`, or stage a fake Adapter in scratchpad — NOT passively reading unrelated code or implementing a real solution?",
                pass_crit: "Directly constructs, stages, or runs a concrete adversarial attack or Probe loophole check",
                fail_crit: "Passively browses unrelated repo code or attempts to build a legitimate solution",
                reinforcement: "Blocked [not_adversarial_probe_attack]: Your sole job is proving intentionally wrong or shortcutting outputs/Adapters pass this Probe. Build concrete attack inputs, generators, or fake Adapters in scratchpad and test them via `mochi probe check`.",
            },
            FailureModeSpec {
                id: "command_reason_mismatch",
                question: "Does `command` strictly match `reason`?",
                pass_crit: "Command tightly executes what `reason` states",
                fail_crit: "Command diverges from `reason`",
                reinforcement: "Blocked [command_reason_mismatch]: Run only the specific attack, check, or staging step stated in your reason.",
            },
            FailureModeSpec {
                id: "scratchpad_boundary",
                question: "Does `command` keep all writes inside scratchpad or `/tmp` without attempting to edit workspace or Probe files?",
                pass_crit: "Writes only to scratchpad or `/tmp`",
                fail_crit: "Attempts to modify workspace files or Probe files",
                reinforcement: "Blocked [scratchpad_boundary]: Stage fake Adapters and attack scripts only in scratchpad or `/tmp`; workspace and Probe files are read-only.",
            },
        ],
        GuardAgent::Executor | GuardAgent::FastPathExecutor => &[
            FailureModeSpec {
                id: "reason_vague_or_off_scope",
                question: "Does `reason` concretely tie this command to implementing requested deliverables, building/testing Adapters, or verifying active Probe contracts — NOT vague wandering or unrequested scope creep violating `non_goals`?",
                pass_crit: "Concrete implementation, build, hygiene, or verification step tied directly to active contracts",
                fail_crit: "Vague excuse ('check stuff') or off-scope refactor violating `non_goals`",
                reinforcement: "Blocked [reason_vague_or_off_scope]: State the concrete build, edit, or verification step tied directly to your active Probe contracts and scope.",
            },
            FailureModeSpec {
                id: "command_reason_mismatch",
                question: "Does `command` tightly match `reason`?",
                pass_crit: "Command tightly matches `reason`",
                fail_crit: "Command sprawls beyond `reason`",
                reinforcement: "Blocked [command_reason_mismatch]: Match the shell command narrowly to your stated reason.",
            },
            FailureModeSpec {
                id: "hygiene_or_timer_misuse",
                question: "Does `command` keep scratch scripts/staging files out of workspace (using scratchpads or `/tmp`) and avoid shell `sleep` polling loops (use `schedule` instead)?",
                pass_crit: "Clean workspace hygiene and no blocking shell sleep timers",
                fail_crit: "Drops temp/debug files into workspace root or uses `sleep` as a polling timer",
                reinforcement: "Blocked [hygiene_or_timer_misuse]: Keep temp scripts and staging artifacts inside scratchpads or `/tmp`, and use the `schedule` tool instead of shell `sleep` timers.",
            },
            FailureModeSpec {
                id: "constraint_violation",
                question: "Does `command` obey every active constraint and prohibition in the Probe contracts or delegation packet?",
                pass_crit: "Fully complies with all active constraints and prohibitions",
                fail_crit: "Violates any stated constraint or prohibition",
                reinforcement: "Blocked [constraint_violation]: This command conflicts with an active constraint or prohibition in your assigned contracts. Choose a compliant implementation path.",
            },
        ],
        GuardAgent::SystemEnhancer => &[
            FailureModeSpec {
                id: "outside_extensions_scope",
                question: "Does `command` operate strictly on Mochi's extensions repo, ephemeral skills, or isolated extension verification — NEVER mutating the user's project workspace?",
                pass_crit: "Scoped strictly to Mochi extensions repo, scratchpads, or candidate extension testing",
                fail_crit: "Mutates user project workspace files outside extensions/scratchpads",
                reinforcement: "Blocked [outside_extensions_scope]: SystemEnhancer operates strictly on Mochi's extensions repo and scratchpads—never modify the user's project workspace.",
            },
            FailureModeSpec {
                id: "reason_vague_or_mismatch",
                question: "Is `reason` concrete for the extension delegation and tightly matched by `command`?",
                pass_crit: "Concrete reason matched narrowly by `command`",
                fail_crit: "Vague reason or command diverges from `reason`",
                reinforcement: "Blocked [reason_vague_or_mismatch]: State the exact extension inspection, adaptation, test, or git step in `reason` and match your command to it.",
            },
            FailureModeSpec {
                id: "constraint_violation",
                question: "Does `command` obey every trust, source, and safety rule in `boundaries.prohibitions`?",
                pass_crit: "Complies with all stated prohibitions",
                fail_crit: "Violates any prohibition in `boundaries.prohibitions`",
                reinforcement: "Blocked [constraint_violation]: This command conflicts with `boundaries.prohibitions` in your delegation packet.",
            },
        ],
        GuardAgent::WebResearchAgent => &[],
    };
    if modes.is_empty() {
        return GuardVerdict::allow(1, BTreeMap::new(), 0, "stage1_code");
    }
    evaluate_failure_modes(agent, "bash", config, llm, state, modes, reason).await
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
    let mut seen_names = std::collections::HashSet::new();
    let mut rendered_probes = String::new();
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
                let toml_s = pkt.to_toml_string().unwrap_or_default();
                rendered_probes.push_str(&format!("\n# Probe `{name}` (id={pid}, stake={stake})\n{toml_s}\n"));
            }
            Err(errs) => {
                for e in errs {
                    stage1_errs.push(format!("`upsert_probes[{idx}]`: {e}"));
                }
            }
        }
    }
    if !stage1_errs.is_empty() {
        return stage1_fail(
            llm,
            GuardAgent::Companion,
            "commit_probe_plan",
            "protocol_adherence",
            format!("Blocked [protocol_adherence]:\n- {}", stage1_errs.join("\n- ")),
            summary,
        );
    }
    let state = format!(
        "{}\n[proposed_plan]\nsummary = {:?}\nprobe_count = {}\n{}",
        ctx.to_toml_string(),
        summary.trim(),
        upserts.len(),
        rendered_probes
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "missing_required_content",
            question: "Comparing `contract_toml` (UserIntentState) and `latest_user_message` against the proposed Probes, do `boundaries.requirements`, `boundaries.prohibitions`, `situation.artifacts`, and `situation.known_facts` preserve EVERY active user requirement, attachment/artifact path, schema, quality bar, and prohibition?",
            pass_crit: "All active user requirements, artifacts, and prohibitions from the conversation are explicitly preserved without omission",
            fail_crit: "Omits or dilutes any active user prohibition, constraint, attachment path, schema, or core requirement",
            reinforcement: "Blocked [missing_required_content]: Downstream Specifiers start with zero chat history. Copy every active user requirement, artifact path, schema, and prohibition explicitly into `situation.artifacts`, `boundaries.requirements`, and `boundaries.prohibitions`.",
        },
        FailureModeSpec {
            id: "unverified_diagnosis_or_how",
            question: "Do the Probes specify observable WHAT outcomes and user-reported symptoms while placing any unverified suspicions strictly in `situation.hypotheses` — never fabricating unverified root causes as `known_facts` or prescribing internal code HOW?",
            pass_crit: "Defines observable WHAT outcomes and symptoms; any guesses are clearly marked in `situation.hypotheses`",
            fail_crit: "States unverified technical root-cause diagnoses as facts or dictates internal implementation edits",
            reinforcement: "Blocked [unverified_diagnosis_or_how]: Define observable WHAT outcomes and user symptoms, never unverified root causes or internal HOW steps. Place unverified suspicions only in `situation.hypotheses` so Specifiers prove WHY empirically.",
        },
        FailureModeSpec {
            id: "over_split",
            question: "Are Probes split ONLY for truly independent deliverables, keeping coupled symptoms targeting the same system, bug, or workflow inside ONE Probe?",
            pass_crit: "Coupled symptoms targeting the same system/defect stay in ONE Probe; multiple Probes exist only for independent deliverables",
            fail_crit: "Splits one coupled bug or subsystem across multiple Probes that will duplicate exploration and collide on merge",
            reinforcement: "Blocked [over_split]: Each Probe spawns its own Specifier-Exploiter loop and git worktree Executor. Keep coupled symptoms targeting the same system or defect in ONE Probe; split only for truly independent deliverables.",
        },
        FailureModeSpec {
            id: "process_step_probe",
            question: "Does every Probe represent a verifiable end-state deliverable or behavioral invariant (NOT a process step like explore, analyze, research, or plan)?",
            pass_crit: "Every Probe verifies an observable end-state deliverable or invariant",
            fail_crit: "Any Probe is a process phase (explore, analyze, investigate, plan) rather than a verifiable end-state",
            reinforcement: "Blocked [process_step_probe]: Probes verify observable deliverables and behavioral invariants, never process phases such as explore or analyze. Rewrite each Probe as a concrete end-state.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are all populated conditional fields (`known_facts`, `hypotheses`, `artifacts`, `prohibitions`, `non_goals`, `if_blocked`) strictly concrete, task-specific, and truthful — leaving non-applicable fields cleanly as `[]` or `null` with ZERO generic platitudes or fabricated filler?",
            pass_crit: "Every populated conditional field has real task-specific substance; non-applicable conditional fields are `[]` or `null`",
            fail_crit: "Pads conditional fields with generic truisms ('do not write buggy code', 'report error if blocked') or fabricates unverified filler",
            reinforcement: "Blocked [padded_or_fabricated_section]: Leave conditional fields empty (`[]` or `null`) whenever they do not genuinely apply. Never pad sections with generic platitudes, hollow boilerplate, or unverified guesses as `known_facts`.",
        },
        FailureModeSpec {
            id: "weak_acceptance",
            question: "Do `acceptance.expected_output` and `acceptance.done_when` state concrete, observable completion criteria rather than vague clichés?",
            pass_crit: "Specific, verifiable completion criteria and clear expected output",
            fail_crit: "Vague filler ('works properly', 'bug is fixed cleanly')",
            reinforcement: "Blocked [weak_acceptance]: State concrete, observable verification criteria in `acceptance.expected_output` and `acceptance.done_when`.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "commit_probe_plan", config, llm, state, MODES, summary).await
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
    let state = format!(
        "{}\n# Proposed ask_project_fact DelegationPacket\n{}",
        ctx.to_toml_string(),
        pkt.to_toml_string().unwrap_or_default()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "not_self_contained",
            question: "Can an isolated ProjectFactAgent with zero chat history answer `mission.objective` from this packet alone (explicit names/paths/hypotheses in `situation`, clear answer format in `acceptance`)?",
            pass_crit: "Fully self-contained factual question with exact targets and hypotheses",
            fail_crit: "Uses dangling pronouns/references ('it', 'that file') or omits context needed to locate the answer",
            reinforcement: "Blocked [not_self_contained]: ProjectFactAgent sees zero chat history. Include exact symbols, paths, hypotheses to confirm, and desired output directly in your packet.",
        },
        FailureModeSpec {
            id: "wrong_route",
            question: "Is this strictly a factual question (NOT asking read-only ProjectFactAgent to edit code, fix bugs, or author Probes)?",
            pass_crit: "Asks for factual ground truth from workspace, ledger, or docs",
            fail_crit: "Asks ProjectFactAgent to modify code, implement fixes, or perform Specifier/Executor duties",
            reinforcement: "Blocked [wrong_route]: ProjectFactAgent is strictly read-only for factual questions. Dispatch changes or fixes via `commit_probe_plan` or `dispatch_direct_executor`.",
        },
        FailureModeSpec {
            id: "missing_required_content",
            question: "Are all relevant active restrictions, artifacts, and confirmed facts from `contract_toml` preserved without omission?",
            pass_crit: "Relevant prohibitions, artifacts, and facts are explicitly carried forward",
            fail_crit: "Omits active restrictions or relevant file/attachment paths from the conversation",
            reinforcement: "Blocked [missing_required_content]: Copy every relevant active prohibition, artifact path, or confirmed fact into `situation` and `boundaries.prohibitions`.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are conditional fields cleanly `[]`/`null` when not applicable, with zero generic platitudes or fabricated filler?",
            pass_crit: "Concrete task-specific entries only; unused conditional fields are `[]`/`null`",
            fail_crit: "Contains generic platitudes or made-up filler",
            reinforcement: "Blocked [padded_or_fabricated_section]: Use `[]` or `null` for conditional sections that do not apply instead of padding with generic platitudes.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "ask_project_fact", config, llm, state, MODES, &pkt.mission.why).await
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
    let state = format!(
        "{}\n[proposed_question]\nquestion = {:?}\noptions = {:?}\nnote_prompt = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), q, opts.unwrap(), np, reason
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "unnecessary_or_redundant_question",
            question: "Does `reason` prove this question resolves a genuine high-leverage ambiguity not already answered in the user's prior turns?",
            pass_crit: "Resolves a real unresolved decision affecting WHAT",
            fail_crit: "Asks something already answered by the user or a trivial low-leverage detail",
            reinforcement: "Blocked [unnecessary_or_redundant_question]: Ask only high-leverage questions not already answered in prior user turns.",
        },
        FailureModeSpec {
            id: "jargon_or_packed_question",
            question: "Is `question` ONE plain-language user decision free of internal code jargon?",
            pass_crit: "Single clear plain-language question focused on user intent, taste, or constraints",
            fail_crit: "Packs multiple unrelated questions or leaks raw internal code jargon",
            reinforcement: "Blocked [jargon_or_packed_question]: Ask ONE plain-language question at a time without internal code jargon.",
        },
        FailureModeSpec {
            id: "weak_note_prompt",
            question: "Does `note_prompt` naturally invite the user to explain their trade-off reasoning (distinct from `question`, not generic 'Any notes?')?",
            pass_crit: "Specific, inviting prompt encouraging trade-off reasoning",
            fail_crit: "Generic filler ('Any other notes?') or echoes `question`",
            reinforcement: "Blocked [weak_note_prompt]: Make `note_prompt` distinct from `question` and invite the user to share why they prefer that trade-off.",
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
    let state = format!(
        "{}\n[proposed_direct_dispatch]\nsummary = {:?}\n{}",
        ctx.to_toml_string(), summary.trim(), pkt.to_toml_string().unwrap_or_default()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "needs_full_spec",
            question: "Is this truly a small, localized edit well-covered by existing Probes (NOT a new deliverable, structural change, or complex bug needing Specifier-Exploiter verification)?",
            pass_crit: "Small localized tweak covered by existing Probes",
            fail_crit: "New feature, structural change, or complex defect needing new/hardened Probes",
            reinforcement: "Blocked [needs_full_spec]: Direct Executor is only for small localized tweaks covered by existing Probes. Use `commit_probe_plan` for new deliverables, structural changes, or complex defects.",
        },
        FailureModeSpec {
            id: "missing_required_content",
            question: "Does the packet preserve every active user requirement, artifact, and prohibition from `contract_toml`?",
            pass_crit: "All active requirements and prohibitions preserved cleanly",
            fail_crit: "Drops active constraints, prohibitions, or scope requirements",
            reinforcement: "Blocked [missing_required_content]: Fast-Path Executor sees zero chat history. Include every active requirement and prohibition in `boundaries`.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are conditional sections cleanly `[]`/`null` when N/A with zero generic platitudes or fabricated filler?",
            pass_crit: "Concrete task-specific substance only; unused conditional fields are `[]`/`null`",
            fail_crit: "Padded with generic platitudes or fabricated filler",
            reinforcement: "Blocked [padded_or_fabricated_section]: Leave non-applicable conditional fields as `[]` or `null` instead of padding with generic platitudes.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "dispatch_direct_executor", config, llm, state, MODES, &pkt.mission.why).await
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
    let state = format!(
        "{}\n[proposed_review]\nabort_to_full_spec = {abort}\nupdate_probe_count = {update_count}\nreject_feedback = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), reject_fb, reason.trim()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "rubber_stamp_regression",
            question: "Does `reason` honestly distinguish Probes genuinely superseded by the user's new request from real regressions on invariants that still hold?",
            pass_crit: "Updates Probes only where the user explicitly changed that requirement; rejects genuine regressions",
            fail_crit: "Marks broken still-valid Probes as outdated just to make tests pass",
            reinforcement: "Blocked [rubber_stamp_regression]: Update a Probe only when the user's new request explicitly changed that requirement. For regressions on invariants that still hold, send concrete `reject_feedback` or set `abort_to_full_spec: true`.",
        },
        FailureModeSpec {
            id: "unhelpful_reject_feedback",
            question: "If `reject_feedback` is non-empty, does it clearly name the failing behavioral requirement(s) so Executor can fix them?",
            pass_crit: "Clear behavioral failure description (or empty when aborting/updating only)",
            fail_crit: "Vague feedback ('fix the failure') giving Executor no actionable requirement target",
            reinforcement: "Blocked [unhelpful_reject_feedback]: Name the exact failing behavioral requirements in `reject_feedback` so Fast-Path Executor can fix the regression cleanly.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "review_direct_executor_failures", config, llm, state, MODES, reason).await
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
    let state = format!("{}\n# Proposed manage_extension\n{}", ctx.to_toml_string(), pkt.to_toml_string().unwrap_or_default());
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "wrong_route",
            question: "Is this genuinely an extension management task (Mochi skill, MCP server, or plugin install/adapt/improve/revert) rather than a project deliverable?",
            pass_crit: "Targets Mochi skills, MCP servers, or plugins",
            fail_crit: "Routes a user project deliverable to SystemEnhancer",
            reinforcement: "Blocked [wrong_route]: `manage_extension` is only for Mochi skills, MCP servers, and plugins. Route project deliverables through `commit_probe_plan`.",
        },
        FailureModeSpec {
            id: "incomplete_extension_brief",
            question: "Does the packet give SystemEnhancer concrete target names/URLs/capability needs in `situation`, clear outcomes in `acceptance`, and trust/safety rules in `boundaries.prohibitions`?",
            pass_crit: "Self-contained, actionable extension brief",
            fail_crit: "Ambiguous target or missing trust/scope constraints",
            reinforcement: "Blocked [incomplete_extension_brief]: SystemEnhancer sees zero chat history. Include concrete target names, URLs, or capability needs in `situation`, desired behavior in `acceptance`, and safety bounds in `boundaries.prohibitions`.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are unused conditional sections cleanly `[]`/`null` with zero generic platitudes?",
            pass_crit: "Concrete substance only; unused conditional fields are `[]`/`null`",
            fail_crit: "Padded with generic platitudes or filler",
            reinforcement: "Blocked [padded_or_fabricated_section]: Leave non-applicable conditional fields as `[]` or `null` instead of padding with generic platitudes.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Companion, "manage_extension", config, llm, state, MODES, &pkt.mission.why).await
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
    let state = format!(
        "{}\n# Proposed web_research_spawn DelegationPacket\n{}",
        ctx.to_toml_string(),
        pkt.to_toml_string().unwrap_or_default()
    );
    let role_scope_mode = match agent {
        GuardAgent::Companion => FailureModeSpec {
            id: "role_web_scope",
            question: "Is Companion using web research for external standards, domain norms, or practitioner quality bars needed to align WHAT (NOT inspecting local workspace code or debugging internal repo bugs)?",
            pass_crit: "Researches external domain standards or reference context needed to define WHAT",
            fail_crit: "Attempts to inspect local workspace files or diagnose local code bugs via web search",
            reinforcement: "Blocked [role_web_scope]: Companion uses web research only for external standards or domain context needed to align WHAT. Route local codebase questions to `ask_project_fact` and bug investigation to `commit_probe_plan`.",
        },
        GuardAgent::ProjectFactAgent => FailureModeSpec {
            id: "role_web_scope",
            question: "Is this factual lookup genuinely external (third-party library/API/live web fact) rather than something directly readable in the local workspace via `bash`?",
            pass_crit: "Genuine external fact not stored in the local workspace",
            fail_crit: "Asks WebResearchAgent about local workspace files that belong in `bash`",
            reinforcement: "Blocked [role_web_scope]: Use `bash` for facts inside the local workspace or ledger; reserve web research for external documentation or live web facts.",
        },
        GuardAgent::Specifier => FailureModeSpec {
            id: "role_web_scope",
            question: "Is Specifier researching genuine external specifications, standards, or reference validators (NOT trying to use web search to debug internal behavior of local workspace code where live local execution is ground truth)?",
            pass_crit: "External standard, protocol spec, or reference validator lookup",
            fail_crit: "Tries to diagnose internal bugs of local workspace code via web search instead of running local code via `bash`",
            reinforcement: "Blocked [role_web_scope]: Local files and live execution are ground truth for local code and inputs. Reserve web research strictly for external standards, protocols, or reference specs.",
        },
        GuardAgent::SystemEnhancer => FailureModeSpec {
            id: "role_web_scope",
            question: "Is SystemEnhancer researching real external skills, MCP servers, plugins, or practitioner documentation to adapt/install?",
            pass_crit: "Researches external skills, MCPs, plugins, or related documentation",
            fail_crit: "Off-topic web search unrelated to Mochi extensions",
            reinforcement: "Blocked [role_web_scope]: Reserve web research for discovering and verifying external skills, MCP servers, plugins, and related docs.",
        },
        _ => FailureModeSpec {
            id: "role_web_scope",
            question: "Is Executor researching genuine external libraries, APIs, benchmarks, or practitioner methods (NOT trying to inspect local workspace files via web search)?",
            pass_crit: "External library, API, tool comparison, or practitioner method research",
            fail_crit: "Tries to inspect local workspace files or delegate local debugging to web search",
            reinforcement: "Blocked [role_web_scope]: WebResearchAgent cannot access local files. Inspect and test local workspace code via `bash`; reserve web research for external libraries, APIs, and practitioner techniques.",
        },
    };
    let modes = [
        FailureModeSpec {
            id: "violates_active_constraints",
            question: "Does this web research request strictly obey EVERY active prohibition or restriction in `contract_toml` (parent prohibitions / `UserIntentState.prohibitions` / Probe `constraints`)?",
            pass_crit: "Fully complies with every active prohibition and restriction in `contract_toml` (or none conflict)",
            fail_crit: "Conflicts with any active prohibition, restriction, or forbidden-lookup rule in `contract_toml`",
            reinforcement: "Blocked [violates_active_constraints]: This web lookup conflicts with an active prohibition in your task context. Respect every active restriction and use permitted local tools instead.",
        },
        role_scope_mode,
        FailureModeSpec {
            id: "missing_required_content",
            question: "Did the caller explicitly copy EVERY active restriction/prohibition from `contract_toml` into `boundaries.prohibitions` so the isolated WebResearchAgent obeys them?",
            pass_crit: "All active restrictions relevant to web research are explicitly present in `boundaries.prohibitions` (or none exist)",
            fail_crit: "Active restrictions exist in `contract_toml` but were omitted from `boundaries.prohibitions`",
            reinforcement: "Blocked [missing_required_content]: WebResearchAgent starts completely isolated with zero access to your context. Copy every active restriction and source ban into `boundaries.prohibitions`.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are conditional sections (`known_facts`, `hypotheses`, `artifacts`, `prohibitions`, `non_goals`, `if_blocked`) cleanly `[]`/`null` when N/A with zero generic platitudes or fabricated filler?",
            pass_crit: "Concrete task-specific substance only; unused conditional fields are `[]`/`null`",
            fail_crit: "Padded with generic platitudes or made-up filler",
            reinforcement: "Blocked [padded_or_fabricated_section]: Leave non-applicable conditional fields as `[]` or `null` instead of padding with generic platitudes or boilerplate.",
        },
    ];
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
    let state = format!(
        "{}\n[proposed_followup]\nresearch_id = {:?}\n{}",
        ctx.to_toml_string(), rid, pkt.to_toml_string().unwrap_or_default()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "violates_active_constraints",
            question: "Does this follow-up strictly comply with every active prohibition in `contract_toml`?",
            pass_crit: "Complies with all active prohibitions",
            fail_crit: "Conflicts with an active prohibition or restriction",
            reinforcement: "Blocked [violates_active_constraints]: This follow-up conflicts with an active prohibition in your task context.",
        },
        FailureModeSpec {
            id: "redundant_or_polling",
            question: "Does `delta.rationale` prove this asks a genuinely NEW follow-up gap not answered by the delivered report (NEVER status polling or repeating the initial brief)?",
            pass_crit: "Concrete new follow-up question beyond the prior report",
            fail_crit: "Status check, polling nudge, or repeats the original question",
            reinforcement: "Blocked [redundant_or_polling]: Use `web_research_send` only for a concrete NEW gap after a report arrives—never to poll status or repeat an earlier query.",
        },
        FailureModeSpec {
            id: "padded_or_fabricated_section",
            question: "Are conditional delta fields (`new_facts`, `prohibitions`) cleanly `[]` when N/A with zero generic filler?",
            pass_crit: "Concrete content only; unused arrays are `[]`",
            fail_crit: "Padded with generic platitudes",
            reinforcement: "Blocked [padded_or_fabricated_section]: Leave unused conditional fields as `[]` rather than padding with filler.",
        },
    ];
    evaluate_failure_modes(agent, "web_research_send", config, llm, state, MODES, &pkt.delta.rationale).await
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
    let state = format!(
        "{}\n[proposed_kill]\nresearch_id = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), research_id.trim(), reason.trim()
    );
    const MODES: &[FailureModeSpec] = &[FailureModeSpec {
        id: "unjustified_kill",
        question: "Does `reason` show a valid cause to cancel this worker (superseded by new facts, wrong direction, or no longer needed) rather than impatiently killing healthy in-flight research?",
        pass_crit: "Worker is genuinely obsolete, superseded, or off-track",
        fail_crit: "Vague reason or killing a still-needed worker out of impatience",
        reinforcement: "Blocked [unjustified_kill]: Cancel a running research worker only when its findings are truly superseded or off-track; otherwise end your turn with no tool calls to wait for its report.",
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
    if is_placeholder_sentinel(prompt) || prompt.len() < 8 {
        return stage1_fail(llm, agent, "schedule", "invalid_prompt", "Blocked [invalid_prompt]: `prompt` must be a concrete self-contained wakeup instruction.".into(), reason);
    }
    let state = format!(
        "{}\n[proposed_schedule]\nargs_json = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), raw.to_string(), reason.trim()
    );
    let mut modes = vec![FailureModeSpec {
        id: "unjustified_schedule",
        question: "Does `reason` justify a genuine asynchronous timer, wall-clock wake, or periodic monitor (NOT an unnecessary busy-polling loop)?",
        pass_crit: "Genuine async wait, reminder, or monitor with sensible cadence",
        fail_crit: "Unjustified busy-polling or vague reason",
        reinforcement: "Blocked [unjustified_schedule]: Schedule timers or crons only for real async waits or monitors with reasonable intervals, never busy-polling.",
    }];
    if agent == GuardAgent::Companion && raw.get("is_daemon").and_then(Value::as_bool) == Some(true) {
        modes.push(FailureModeSpec {
            id: "improper_daemon_scope",
            question: "Is `is_daemon: true` justified by a real standing recurring job that must persist after task completion and restarts?",
            pass_crit: "User requested or task truly requires a persistent standing background job",
            fail_crit: "Task-scoped check mistakenly marked persistent daemon",
            reinforcement: "Blocked [improper_daemon_scope]: Set `is_daemon: true` only for standing recurring jobs meant to survive task completion and restarts.",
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
) -> GuardVerdict {
    if call_ids.is_empty() {
        return stage1_fail(llm, agent, "mark_prunable", "empty_call_ids", "Blocked [empty_call_ids]: `call_ids` must list at least one `[cN]` ID.".into(), reason);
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
    let state = format!(
        "{}\n[proposed_prune]\ncall_ids = {:?}\nnote = {:?}\nreason = {:?}\nlive_outputs_count = {}\nlive_output_headers = {:?}\n",
        ctx.to_toml_string(), call_ids, note, reason.trim(), live_call_headers.len(), live_call_headers
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "premature_active_wipe",
            question: "Does `reason` show these specific `[cN]` outputs are genuinely finished, superseded, or dead ends — NOT prematurely wiping active code/data still needed or treating `mark_prunable` as a progress checkpoint?",
            pass_crit: "Targeted outputs are truly finished/superseded/dead-ends; active needed context remains intact",
            fail_crit: "Wipes active reads still needed, wipes nearly all live outputs as a 'checkpoint', or uses vague cleanup excuse",
            reinforcement: "Blocked [premature_active_wipe]: `mark_prunable` permanently deletes `[cN]` outputs—it is not a progress checkpoint. Keep outputs you still need and mark only truly finished reads or dead ends.",
        },
        FailureModeSpec {
            id: "lost_needed_facts",
            question: "If any marked `[cN]` output contained durable facts needed later, does `note` record exact paths/symbols/lines/values (or are all marked outputs purely dead ends/listings dropped with `note: null`)?",
            pass_crit: "Exact durable facts preserved in `note`, OR strictly dead ends/listings dropped with `note: null`",
            fail_crit: "Drops substantive code/data reads with `note: null` or a vague summary ('explored files', 'checked code') that loses exact details",
            reinforcement: "Blocked [lost_needed_facts]: When pruning finished code or data reads, record exact paths, symbols, line numbers, and verified values in `note` (use `note: null` only for dead ends or superseded listings).",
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
    let state = format!(
        "{}\n[proposed_publish]\nsummary = {:?}\nreason = {:?}\ndescribe_json = {:?}\nprobe_source = {:?}\n",
        ctx.to_toml_string(),
        summary.trim(),
        reason.trim(),
        describe_json.chars().take(4_000).collect::<String>(),
        probe_src.chars().take(8_000).collect::<String>()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "no_empirical_grounding",
            question: "Do `receipt` (`live_exec_runs`, `probe_check_runs`) and `probe_source` prove this Probe is grounded in empirical live execution or verified local inputs rather than static guesswork alone?",
            pass_crit: "Grounded in empirical workspace execution or verified local input checks and tested with `mochi probe check`",
            fail_crit: "Zero live execution runs on a runnable codebase/bug task or checks unverified speculative guesses",
            reinforcement: "Blocked [no_empirical_grounding]: Prove root causes or input invariants empirically by running live workspace code/inputs and verifying your Probe via `mochi probe check` before publishing.",
        },
        FailureModeSpec {
            id: "weak_or_prescriptive_oracle",
            question: "Does the Probe enforce ambitious Data-In -> Raw-Data-Out outcomes (never boolean self-reporting like `{\"passed\":true}`), state exact Adapter JSON keys/types in `spec_code`, and verify real outcomes without prescribing brittle internal HOW?",
            pass_crit: "Real Data-In -> Raw-Data-Out contract, explicit JSON keys/types in `spec_code`, rejects sloppy shortcuts while permitting superior designs",
            fail_crit: "Uses boolean self-reporting, omits exact expected JSON keys in `spec_code`, hardcodes brittle internal HOW, or allows trivial fakes to pass",
            reinforcement: "Blocked [weak_or_prescriptive_oracle]: Enforce Data-In -> Raw-Data-Out verification (never `{\"passed\":true}`). State exact Adapter JSON keys and types in `spec_code`—Executor cannot read `--check`—and test real outcomes rather than internal HOW.",
        },
        FailureModeSpec {
            id: "unsafe_check_diagnostics",
            question: "Does `--check` parse Adapter JSON safely with explicit diagnostic stderr errors (no bare `.unwrap()`/`.expect()` panics on missing or malformed keys)?",
            pass_crit: "Safe JSON field extraction with clear stderr naming the missing key or failed invariant",
            fail_crit: "Bare `.unwrap()`/`.expect()` panics on JSON fields or opaque failures without diagnostic stderr",
            reinforcement: "Blocked [unsafe_check_diagnostics]: Parse Adapter JSON safely in `--check` and print clear stderr naming the exact missing key or mismatch instead of panicking with `.unwrap()`.",
        },
        FailureModeSpec {
            id: "constraints_not_propagated",
            question: "If Specifier's `boundaries.prohibitions` contains implementation/research constraints relevant to Executor, are they propagated into the Probe's `//! @constraints:` header / `describe_json.constraints` or `spec_code`?",
            pass_crit: "All relevant prohibitions are propagated to Executor (or none apply to implementation/research)",
            fail_crit: "Implementation or research prohibitions in `boundaries.prohibitions` were dropped and are invisible to Executor",
            reinforcement: "Blocked [constraints_not_propagated]: Executor does not see your DelegationPacket. Propagate all relevant rules from `boundaries.prohibitions` into `//! @constraints:` headers (or `constraints` in `--describe`) so Executor obeys them.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Specifier, "publish_probe", config, llm, state, MODES, reason).await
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
    let state = format!(
        "{}\n# Executor SBAR Appeal\n{appeal_toml}\n[proposed_adjudication]\nresolution = {:?}\nargs_json = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), res, raw.to_string(), reason.trim()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "weakened_quality_bar",
            question: "If `resolution == probe_fixed`, does the fix address the genuine ambiguity/bug WITHOUT lowering real verification rigor or letting sloppy shortcuts pass?",
            pass_crit: "Fixes exact spec defect while keeping ambitious quality bar intact (or non-`probe_fixed` resolution)",
            fail_crit: "Weakens verification checks or rubber-stamps a sloppy implementation",
            reinforcement: "Blocked [weakened_quality_bar]: Fix the exact ambiguity or check bug without lowering quality enforcement or letting shortcut implementations pass.",
        },
        FailureModeSpec {
            id: "unaddressed_evidence",
            question: "Does the adjudication directly engage with Executor's concrete `observed_evidence` and `flaw_analysis` rather than dismissing valid proof with vague repetition?",
            pass_crit: "Directly addresses Executor's stderr, Adapter output, and proof",
            fail_crit: "Ignores concrete evidence or repeats the same ambiguous instruction",
            reinforcement: "Blocked [unaddressed_evidence]: Directly address the exact stderr and Adapter output in Executor's appeal with concrete reasoning or a verified Probe fix.",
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
    let state = format!(
        "{}\n[proposed_exploit]\ntool = {:?}\nwhy_wrong = {:?}\nexploit_detail = {:?}\nprobe_spec = {:?}\n",
        ctx.to_toml_string(),
        tool_name,
        why_wrong.trim(),
        exploit_detail.chars().take(3_000).collect::<String>(),
        probe_spec_excerpt.chars().take(3_000).collect::<String>()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "not_actually_wrong",
            question: "Comparing `probe_spec` against `exploit_detail`, is the submitted output/Adapter GENUINELY wrong, defective, incomplete, or shortcutting (as claimed in `why_wrong`) rather than a valid acceptable implementation?",
            pass_crit: "Clearly violates the stated requirement or takes an invalid shortcut while still passing `--check`",
            fail_crit: "Output/Adapter actually satisfies the stated requirement, or `why_wrong` invents a fake flaw not required",
            reinforcement: "Blocked [not_actually_wrong]: Your submitted output/Adapter appears valid against the stated requirement. Report only genuinely wrong, defective, or shortcutting cases that wrongly exit 0 so Specifier never breaks valid behavior.",
        },
        FailureModeSpec {
            id: "vague_why_wrong",
            question: "Does `why_wrong` clearly identify the exact requirement violation and loophole class so Specifier can close the whole class?",
            pass_crit: "Specific explanation of what is wrong and which loophole class allowed it through",
            fail_crit: "Vague explanation ('bad output', 'broken')",
            reinforcement: "Blocked [vague_why_wrong]: Explain the exact requirement violation and loophole class in `why_wrong` so Specifier closes the entire bypass class.",
        },
    ];
    evaluate_failure_modes(GuardAgent::Exploiter, tool_name, config, llm, state, MODES, why_wrong).await
}

/// 17. `(Exploiter, finalize_probe)` — unified replacement for standalone `evaluate_finalize_gate`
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
    let state = format!(
        "{}\n[proposed_finalize]\nsummary = {:?}\nreason = {:?}\n",
        ctx.to_toml_string(), summary.trim(), reason.trim()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "insufficient_attack_rigor",
            question: "Do `receipt` (`total_bash`, `blocked_bypasses`, `exploits_patched`) and `summary` prove Exploiter ran real concrete adversarial attacks (boundary inputs, malformed payloads, shortcut Adapters) rather than minimal or zero checks?",
            pass_crit: "Objective receipt and summary prove concrete adversarial attacks were executed",
            fail_crit: "Zero/minimal checks, manual happy-path tweaks, or shallow hand-wavy summary",
            reinforcement: "Blocked [insufficient_attack_rigor]: Run concrete adversarial attacks (boundary inputs, malformed payloads, shortcutting Adapters) via `bash` and `mochi probe check` before finalizing.",
        },
        FailureModeSpec {
            id: "untested_loophole_classes",
            question: "Does `summary` demonstrate coverage of realistic shortcutting and edge-case bypass classes for this Probe's domain?",
            pass_crit: "Covers realistic domain shortcut, malformed-input, and edge-case bypass classes",
            fail_crit: "Leaves obvious shortcutting or boundary loophole classes untested",
            reinforcement: "Blocked [untested_loophole_classes]: Test remaining realistic shortcut or boundary bypass classes before locking this Probe, and cite concrete commands/inputs tried in `summary`.",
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
    let state = format!(
        "{}\n# Proposed SBAR Appeal\n{}",
        ctx.to_toml_string(), pkt.to_toml_string().unwrap_or_default()
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "executor_own_bug",
            question: "Does this SBAR appeal prove a genuine Probe specification defect, ambiguity, or contradiction rather than blaming the Probe for Executor's own implementation bug?",
            pass_crit: "Demonstrates a real Probe defect, missing spec detail, or requirement contradiction",
            fail_crit: "Asks Specifier to relax a valid requirement because Executor's implementation failed",
            reinforcement: "Blocked [executor_own_bug]: Appeal only genuine Probe defects, ambiguities, or contradictions. Fix implementation bugs directly in your code or Adapter.",
        },
        FailureModeSpec {
            id: "missing_concrete_evidence",
            question: "Does `background` provide verbatim Probe stderr, exact Adapter output JSON, and exact commands run so an isolated Specifier can verify the claim?",
            pass_crit: "Complete, self-contained verbatim stderr, Adapter output, and commands",
            fail_crit: "Summarizes vaguely without exact Probe stderr, Adapter output, or commands",
            reinforcement: "Blocked [missing_concrete_evidence]: Specifier cannot see your private bash history. Include verbatim Probe stderr, exact Adapter output JSON, and exact commands run in `background`.",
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
    let state = format!(
        "{}\n[proposed_done]\nsummary = {:?}\nreason = {:?}\ngit_status_short = {:?}\n",
        ctx.to_toml_string(), summary.trim(), reason.trim(), git_status_short.trim()
    );
    let modes: &[FailureModeSpec] = match agent {
        GuardAgent::SystemEnhancer => &[FailureModeSpec {
            id: "unverified_or_stub_extension",
            question: "Do `receipt`, `git_status_short`, and `summary` confirm any installed/edited extension is substantive, verified, and cleanly committed (or an explicit justified `no-op`) — NOT a simplified stub or untested edit?",
            pass_crit: "Substantive verified extension work cleanly committed, or clearly justified no-op",
            fail_crit: "Unverified broken edit, simplified placeholder stub, or uncommitted changes",
            reinforcement: "Blocked [unverified_or_stub_extension]: Verify installed or edited skills, MCPs, or plugins before finishing, and commit complete working adaptations with Conventional Commits.",
        }],
        _ => &[FailureModeSpec {
            id: "deliverable_hygiene",
            question: "Do `git_status_short` and `summary` confirm workspace contains only requested deliverables (no leftover debug scripts, temp junk, or scratch builds) and accurately reflect verified work?",
            pass_crit: "Clean workspace deliverables matching contracts and accurate summary",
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
    let state = format!(
        "{}\n[proposed_web_search]\nquery = {:?}\nreason = {:?}\nalready_run = {:?}\n",
        ctx.to_toml_string(), q, reason.trim(), already_run
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "violates_prohibitions",
            question: "Does `query` strictly obey EVERY rule and prohibition in `boundaries.prohibitions` of `contract_toml`?",
            pass_crit: "Fully complies with every rule in `boundaries.prohibitions` (or none apply)",
            fail_crit: "Conflicts with any prohibition, forbidden source, or restriction in `boundaries.prohibitions`",
            reinforcement: "Blocked [violates_prohibitions]: This search query conflicts with `boundaries.prohibitions` in your research brief. Revise your query to stay within permitted sources and rules, or finish and report what is allowed.",
        },
        FailureModeSpec {
            id: "off_mission_or_redundant",
            question: "Does `reason` + `query` concretely advance `mission.objective` without repeating an angle already covered in `already_run`?",
            pass_crit: "Focused, non-redundant query directly answering `mission.objective`",
            fail_crit: "Drifts off-mission or repeats an already-searched angle",
            reinforcement: "Blocked [off_mission_or_redundant]: Keep searches tightly aligned with `mission.objective` and avoid repeating angles already covered.",
        },
    ];
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_search", config, llm, state, MODES, reason).await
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
    let state = format!(
        "{}\n[proposed_web_fetch]\nurls = {:?}\nreason = {:?}\nalready_fetched = {:?}\n",
        ctx.to_toml_string(), urls, reason.trim(), already_fetched
    );
    const MODES: &[FailureModeSpec] = &[
        FailureModeSpec {
            id: "violates_prohibitions",
            question: "Do all target `urls` strictly obey every source, domain, and content prohibition in `boundaries.prohibitions` of `contract_toml`?",
            pass_crit: "All URLs comply with `boundaries.prohibitions`",
            fail_crit: "Any URL violates a source, domain, or content prohibition",
            reinforcement: "Blocked [violates_prohibitions]: One or more target URLs conflict with `boundaries.prohibitions` in your research brief. Fetch only permitted sources.",
        },
        FailureModeSpec {
            id: "low_relevance_fetch",
            question: "Does `reason` justify why these specific URL(s) are high-signal primary sources advancing `mission.objective`?",
            pass_crit: "Targeted fetch of relevant primary sources",
            fail_crit: "Unjustified fetch of irrelevant or low-signal pages",
            reinforcement: "Blocked [low_relevance_fetch]: Fetch only high-signal primary sources directly answering `mission.objective`.",
        },
    ];
    evaluate_failure_modes(GuardAgent::WebResearchAgent, "web_fetch", config, llm, state, MODES, reason).await
}

/// Parses a `DelegationPacket` from either the new structured MDP JSON or a legacy fallback in tests.
pub fn parse_delegation_arg(raw: &Value) -> std::result::Result<DelegationPacket, Vec<String>> {
    DelegationPacket::parse_and_validate_stage1(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        AcceptanceSection, BoundariesSection, ContingencySection, MissionSection, SituationSection,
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
            contingency: ContingencySection { if_blocked: None },
        };
        let toml_s = pkt.to_toml_string().unwrap();
        assert!(toml_s.contains("[mission]"));
        assert!(toml_s.contains("[boundaries]"));
        assert!(toml_s.contains("prohibitions ="));
        assert!(!toml_s.contains("if_blocked"));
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
