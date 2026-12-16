//! Mochi Delegation Protocol (MDP): structured, code-parsable inter-agent communication packets.
//!
//! Tool arguments arrive from LLMs as strictly validated JSON Schema objects and are rendered to
//! canonical, round-trip parsable TOML for receiving agents, Decision Model states, and disk logs.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

/// Sentinels that must never masquerade as real entries (conditional fields must use `[]` or `null`).
const PLACEHOLDER_SENTINELS: &[&str] = &[
    "", "none", "n/a", "na", "nil", "null", "nothing", "tbd", "todo", "...", "..", "-", "--",
    "none.", "n/a.", "same", "same as above", "not applicable", "no constraints", "no prohibitions",
    "no non-goals", "no artifacts", "no hypotheses", "no known facts",
];

/// Substrings copied verbatim from JSON schema descriptions (prevents model schema-echo glitches).
const SCHEMA_ECHO_MARKERS: &[&str] = &[
    "self-contained search/fetch plan",
    "exact facts needed and desired report format",
    "concrete end-state or question (what, not how)",
    "higher-level purpose guiding judgment on surprises",
    "verified facts or symptoms already confirmed",
    "unverified candidate leads to test",
    "exact file, attachment, or url references",
    "mandatory requirements, invariants, or facts needed",
    "exact user-stated bans, process rules, or hard limits",
    "additional user-stated bans or source restrictions",
    "concrete out-of-scope exclusions",
    "exact artifact, structure, or report format expected",
    "observable completion criteria",
    "non-obvious fallback if blocked or assumption fails",
    "specific new question or unanswered gap",
    "why the prior report did not resolve this gap",
];

/// Primary cross-agent delegation contract (mission, situation, boundaries, acceptance, optional contingency).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DelegationPacket {
    pub mission: MissionSection,
    pub situation: SituationSection,
    pub boundaries: BoundariesSection,
    pub acceptance: AcceptanceSection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contingency: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MissionSection {
    pub objective: String,
    pub why: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct SituationSection {
    #[serde(default)]
    pub known_facts: Vec<String>,
    #[serde(default)]
    pub hypotheses: Vec<String>,
    #[serde(default)]
    pub artifacts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct BoundariesSection {
    #[serde(default)]
    pub requirements: Vec<String>,
    #[serde(default)]
    pub prohibitions: Vec<String>,
    #[serde(default)]
    pub non_goals: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct AcceptanceSection {
    pub expected_output: String,
    #[serde(default)]
    pub done_when: Vec<String>,
}

/// Warm-thread follow-up delta contract (FIPA query-ref) for `web_research_send`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FollowUpPacket {
    pub delta: FollowUpDelta,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FollowUpDelta {
    pub objective: String,
    pub rationale: String,
    #[serde(default)]
    pub new_facts: Vec<String>,
    #[serde(default)]
    pub requirements: Vec<String>,
    #[serde(default)]
    pub prohibitions: Vec<String>,
}

/// Clinical/engineering SBAR escalation contract for `submit_appeal` (Executor -> Specifier).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationPacket {
    pub situation: EscalationSituation,
    pub background: EscalationBackground,
    pub assessment: EscalationAssessment,
    pub recommendation: EscalationRecommendation,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationSituation {
    pub probe_name: String,
    pub request_id: String,
    pub is_executor_fault: bool,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationBackground {
    #[serde(default)]
    pub commands_run: Vec<String>,
    #[serde(default)]
    pub tried_and_failed: Vec<String>,
    pub observed_evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationAssessment {
    pub flaw_analysis: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationRecommendation {
    pub requested_resolution: String,
}

/// Bounded, incrementally-folded user intent state persisted as `<conv_dir>/intent_state.toml`.
/// Gives Decision Models complete multi-turn ground truth without passing transcripts or lossy cuts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct UserIntentState {
    #[serde(default = "default_intent_version")]
    pub version: u32,
    #[serde(default)]
    pub last_folded_turn: usize,
    #[serde(default)]
    pub goals: Vec<String>,
    #[serde(default)]
    pub requirements: Vec<String>,
    #[serde(default)]
    pub prohibitions: Vec<String>,
    #[serde(default)]
    pub non_goals: Vec<String>,
    #[serde(default)]
    pub artifacts: Vec<String>,
    #[serde(default)]
    pub superseded: Vec<String>,
}

fn default_intent_version() -> u32 { 1 }

impl UserIntentState {
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("serialize UserIntentState to TOML")
    }
    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).context("parse UserIntentState TOML")
    }
}

/// Returns true if a trimmed string is empty or a placeholder sentinel.
pub fn is_placeholder_sentinel(s: &str) -> bool {
    let t = s.trim().to_ascii_lowercase();
    t.is_empty() || PLACEHOLDER_SENTINELS.contains(&t.as_str())
}

/// Returns true if a string copies boilerplate from Mochi's own JSON Schema descriptions.
pub fn is_schema_echo(s: &str) -> bool {
    let lo = s.trim().to_ascii_lowercase();
    SCHEMA_ECHO_MARKERS.iter().any(|m| lo.contains(m))
}

#[derive(Default)]
struct Stage1Errors {
    errs: Vec<String>,
    echoed: Vec<String>,
}

impl Stage1Errors {
    fn push(&mut self, msg: String) {
        self.errs.push(msg);
    }
    fn push_echo(&mut self, field: String) {
        self.echoed.push(field);
    }
    fn finish(mut self) -> Vec<String> {
        if !self.echoed.is_empty() {
            let summary = format!(
                "You copied tool schema descriptions verbatim instead of supplying real values (echoed: {}). Fill concrete values for your actual task, or switch to a different tool (such as `bash`) if this tool is not what you need.",
                self.echoed.join(", ")
            );
            // When 3+ fields copy schema descriptions verbatim, suppress noisy secondary field errors
            // and return one crisp directive so the model recovers immediately instead of looping.
            if self.echoed.len() >= 3 {
                return vec![summary];
            }
            self.errs.insert(0, summary);
        }
        self.errs
    }
}

fn validate_core_text(field: &str, val: &str, min_len: usize, errs: &mut Stage1Errors) {
    let t = val.trim();
    if is_placeholder_sentinel(t) {
        errs.push(format!("`{field}` is required and cannot be empty or a placeholder."));
    } else if is_schema_echo(t) {
        errs.push_echo(field.to_string());
    } else if t.len() < min_len {
        errs.push(format!("`{field}` is too brief ({} chars < {min_len}); state concrete detail.", t.len()));
    }
}

fn validate_string_list(
    field: &str,
    items: &[String],
    require_non_empty: bool,
    errs: &mut Stage1Errors,
) {
    if require_non_empty && items.is_empty() {
        errs.push(format!("`{field}` requires at least one concrete entry."));
        return;
    }
    let mut seen = HashSet::with_capacity(items.len());
    for (idx, raw) in items.iter().enumerate() {
        let t = raw.trim();
        if is_placeholder_sentinel(t) {
            if require_non_empty {
                errs.push(format!("`{field}[{idx}]` cannot be empty or a placeholder."));
            } else {
                errs.push(format!(
                    "`{field}[{idx}]` uses a placeholder ({t:?}); omit filler and pass `[]` when empty."
                ));
            }
            continue;
        }
        if is_schema_echo(t) {
            errs.push_echo(format!("{field}[{idx}]"));
            continue;
        }
        if !seen.insert(t.to_ascii_lowercase()) {
            errs.push(format!("`{field}[{idx}]` duplicates an earlier entry."));
        }
    }
}

fn validate_artifact_entries(items: &[String], errs: &mut Stage1Errors) {
    validate_string_list("situation.artifacts", items, false, errs);
    for (idx, raw) in items.iter().enumerate() {
        let t = raw.trim();
        if is_placeholder_sentinel(t) || is_schema_echo(t) {
            continue;
        }
        let spaces = t.chars().filter(|c| c.is_whitespace()).count();
        let has_path_or_url = t.contains('/') || t.contains('\\') || t.contains("://");
        let has_ext_token = t
            .split_whitespace()
            .any(|w| {
                let w = w.trim_end_matches(['.', ',', ';', ')']);
                w.rsplit_once('.')
                    .is_some_and(|(stem, ext)| !stem.is_empty() && !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()))
            });
        if (spaces > 4 && !has_path_or_url) || (spaces > 2 && !has_path_or_url && !has_ext_token) {
            errs.push(format!(
                "`situation.artifacts[{idx}]` looks like prose rather than an exact file path, attachment, or URL."
            ));
        }
    }
}

fn require_object_keys(obj: &serde_json::Map<String, Value>, prefix: &str, keys: &[&str], errs: &mut Vec<String>) {
    for &k in keys {
        if !obj.contains_key(k) {
            errs.push(format!("Missing required key `{prefix}{k}`."));
        }
    }
}

impl DelegationPacket {
    /// Builds a minimal valid `DelegationPacket` for programmatic callers and tests.
    pub fn simple(
        objective: impl Into<String>,
        why: impl Into<String>,
        expected_output: impl Into<String>,
        done_when: impl Into<String>,
    ) -> Self {
        let obj = objective.into();
        Self {
            mission: MissionSection { objective: obj.clone(), why: why.into() },
            situation: SituationSection::default(),
            boundaries: BoundariesSection { requirements: vec![obj], prohibitions: vec![], non_goals: vec![] },
            acceptance: AcceptanceSection { expected_output: expected_output.into(), done_when: vec![done_when.into()] },
            contingency: None,
        }
    }

    /// Strict Stage-1 parse + structural adherence validation directly from raw tool JSON.
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else {
            return Err(vec!["Delegation packet must be a JSON object.".into()]);
        };
        require_object_keys(obj, "", &["mission", "situation", "boundaries", "acceptance"], &mut errs);
        if let Some(m) = obj.get("mission").and_then(Value::as_object) {
            require_object_keys(m, "mission.", &["objective", "why"], &mut errs);
        } else {
            errs.push("`mission` must be an object.".into());
        }
        if let Some(s) = obj.get("situation").and_then(Value::as_object) {
            require_object_keys(s, "situation.", &["known_facts", "hypotheses", "artifacts"], &mut errs);
        } else {
            errs.push("`situation` must be an object.".into());
        }
        if let Some(b) = obj.get("boundaries").and_then(Value::as_object) {
            require_object_keys(b, "boundaries.", &["requirements", "prohibitions", "non_goals"], &mut errs);
        } else {
            errs.push("`boundaries` must be an object.".into());
        }
        if let Some(a) = obj.get("acceptance").and_then(Value::as_object) {
            require_object_keys(a, "acceptance.", &["expected_output", "done_when"], &mut errs);
        } else {
            errs.push("`acceptance` must be an object.".into());
        }
        if let Some(raw_c) = obj.get("contingency")
            && !raw_c.is_null()
            && !raw_c.is_string()
        {
            errs.push("`contingency` must be a string or null.".into());
        }
        if !errs.is_empty() {
            return Err(errs);
        }
        let packet: Self = match serde_json::from_value(v.clone()) {
            Ok(p) => p,
            Err(e) => return Err(vec![format!("Invalid DelegationPacket field types: {e}")]),
        };
        let mut s1 = Stage1Errors::default();
        packet.validate_stage1_struct(&mut s1);
        let final_errs = s1.finish();
        if final_errs.is_empty() { Ok(packet) } else { Err(final_errs) }
    }

    /// Validates an already-deserialized `DelegationPacket` against Stage-1 rules.
    pub fn validate_stage1(&self) -> std::result::Result<(), Vec<String>> {
        let mut s1 = Stage1Errors::default();
        self.validate_stage1_struct(&mut s1);
        let final_errs = s1.finish();
        if final_errs.is_empty() { Ok(()) } else { Err(final_errs) }
    }

    fn validate_stage1_struct(&self, errs: &mut Stage1Errors) {
        validate_core_text("mission.objective", &self.mission.objective, 8, errs);
        validate_core_text("mission.why", &self.mission.why, 8, errs);
        validate_string_list("situation.known_facts", &self.situation.known_facts, false, errs);
        validate_string_list("situation.hypotheses", &self.situation.hypotheses, false, errs);
        validate_artifact_entries(&self.situation.artifacts, errs);
        validate_string_list("boundaries.requirements", &self.boundaries.requirements, true, errs);
        validate_string_list("boundaries.prohibitions", &self.boundaries.prohibitions, false, errs);
        validate_string_list("boundaries.non_goals", &self.boundaries.non_goals, false, errs);
        validate_core_text("acceptance.expected_output", &self.acceptance.expected_output, 8, errs);
        validate_string_list("acceptance.done_when", &self.acceptance.done_when, true, errs);
        if let Some(fb) = &self.contingency {
            let t = fb.trim();
            if is_placeholder_sentinel(t) {
                errs.push("`contingency` uses a placeholder; pass `null` when no special fallback applies.".into());
            } else if is_schema_echo(t) {
                errs.push_echo("contingency".into());
            } else if t.len() < 8 {
                errs.push("`contingency` is too brief; pass `null` or state a concrete fallback.".into());
            }
        }
    }

    /// Canonical, round-trip parsable TOML rendering for receiving agents and Decision Model states.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("serialize DelegationPacket to TOML")
    }

    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).context("parse DelegationPacket TOML")
    }

    /// Convenience helper for compact 1-line display in logs and progress UI.
    pub fn one_line_summary(&self) -> String {
        self.mission.objective.lines().next().unwrap_or("").trim().chars().take(160).collect()
    }
}

impl FollowUpPacket {
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else {
            return Err(vec!["FollowUpPacket must be a JSON object.".into()]);
        };
        let delta_val = obj.get("delta").unwrap_or(v);
        let Some(d) = delta_val.as_object() else {
            return Err(vec!["`delta` must be an object.".into()]);
        };
        require_object_keys(d, "delta.", &["objective", "rationale", "new_facts", "requirements", "prohibitions"], &mut errs);
        if !errs.is_empty() {
            return Err(errs);
        }
        let delta: FollowUpDelta = match serde_json::from_value(Value::Object(d.clone())) {
            Ok(p) => p,
            Err(e) => return Err(vec![format!("Invalid FollowUpPacket field types: {e}")]),
        };
        let mut s1 = Stage1Errors::default();
        validate_core_text("delta.objective", &delta.objective, 8, &mut s1);
        validate_core_text("delta.rationale", &delta.rationale, 8, &mut s1);
        validate_string_list("delta.new_facts", &delta.new_facts, false, &mut s1);
        validate_string_list("delta.requirements", &delta.requirements, true, &mut s1);
        validate_string_list("delta.prohibitions", &delta.prohibitions, false, &mut s1);
        let final_errs = s1.finish();
        if final_errs.is_empty() { Ok(Self { delta }) } else { Err(final_errs) }
    }

    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("serialize FollowUpPacket to TOML")
    }

    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).context("parse FollowUpPacket TOML")
    }
}

impl EscalationPacket {
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else {
            return Err(vec!["EscalationPacket must be a JSON object.".into()]);
        };
        require_object_keys(obj, "", &["situation", "background", "assessment", "recommendation"], &mut errs);
        if let Some(s) = obj.get("situation").and_then(Value::as_object) {
            require_object_keys(s, "situation.", &["probe_name", "request_id", "is_executor_fault", "summary"], &mut errs);
        }
        if let Some(b) = obj.get("background").and_then(Value::as_object) {
            require_object_keys(b, "background.", &["commands_run", "tried_and_failed", "observed_evidence"], &mut errs);
        }
        if let Some(a) = obj.get("assessment").and_then(Value::as_object) {
            require_object_keys(a, "assessment.", &["flaw_analysis"], &mut errs);
        }
        if let Some(r) = obj.get("recommendation").and_then(Value::as_object) {
            require_object_keys(r, "recommendation.", &["requested_resolution"], &mut errs);
        }
        if !errs.is_empty() {
            return Err(errs);
        }
        let packet: Self = match serde_json::from_value(v.clone()) {
            Ok(p) => p,
            Err(e) => return Err(vec![format!("Invalid EscalationPacket field types: {e}")]),
        };
        let mut s1 = Stage1Errors::default();
        if packet.situation.is_executor_fault {
            s1.push("`situation.is_executor_fault` must be false; fix implementation bugs instead of appealing.".into());
        }
        validate_core_text("situation.probe_name", &packet.situation.probe_name, 1, &mut s1);
        validate_core_text("situation.request_id", &packet.situation.request_id, 1, &mut s1);
        validate_core_text("situation.summary", &packet.situation.summary, 10, &mut s1);
        validate_string_list("background.commands_run", &packet.background.commands_run, true, &mut s1);
        validate_string_list("background.tried_and_failed", &packet.background.tried_and_failed, true, &mut s1);
        validate_core_text("background.observed_evidence", &packet.background.observed_evidence, 20, &mut s1);
        validate_core_text("assessment.flaw_analysis", &packet.assessment.flaw_analysis, 20, &mut s1);
        validate_core_text("recommendation.requested_resolution", &packet.recommendation.requested_resolution, 10, &mut s1);
        let final_errs = s1.finish();
        if final_errs.is_empty() { Ok(packet) } else { Err(final_errs) }
    }

    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("serialize EscalationPacket to TOML")
    }

    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).context("parse EscalationPacket TOML")
    }
}

/// Shared JSON Schema properties map for `DelegationPacket` (crisp noun phrases; explicit `[]`/`null` permission).
pub fn delegation_schema_properties() -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("mission".into(), json!({
        "type": "object",
        "description": "Concrete objective and higher-level purpose (WHAT and WHY, not HOW).",
        "properties": {
            "objective": { "type": "string", "description": "Concrete end-state or question (WHAT, not HOW)." },
            "why": { "type": "string", "description": "Higher-level purpose guiding judgment on surprises." }
        },
        "required": ["objective", "why"],
        "additionalProperties": false
    }));
    m.insert("situation".into(), json!({
        "type": "object",
        "description": "Verified facts, optional candidate hypotheses, and exact artifact paths or URLs.",
        "properties": {
            "known_facts": { "type": "array", "items": { "type": "string" }, "description": "Verified facts or symptoms already confirmed ([] if none)." },
            "hypotheses": { "type": "array", "items": { "type": "string" }, "description": "Unverified candidate leads to test ([] if none; never invent)." },
            "artifacts": { "type": "array", "items": { "type": "string" }, "description": "Exact file, attachment, or URL references ([] if none)." }
        },
        "required": ["known_facts", "hypotheses", "artifacts"],
        "additionalProperties": false
    }));
    m.insert("boundaries".into(), json!({
        "type": "object",
        "description": "Mandatory requirements, active prohibitions/bans, and explicit non-goals.",
        "properties": {
            "requirements": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Mandatory requirements, invariants, or facts needed." },
            "prohibitions": { "type": "array", "items": { "type": "string" }, "description": "Exact user-stated bans, process rules, or hard limits (for example offline-only, no online solutions, forbidden sources). Downstream agents do not see chat history, so copy every user ban verbatim. Pass [] if the user stated none; never invent generic coding cautions." },
            "non_goals": { "type": "array", "items": { "type": "string" }, "description": "Concrete out-of-scope exclusions ([] if none)." }
        },
        "required": ["requirements", "prohibitions", "non_goals"],
        "additionalProperties": false
    }));
    m.insert("acceptance".into(), json!({
        "type": "object",
        "description": "Expected output artifact/format and observable completion criteria.",
        "properties": {
            "expected_output": { "type": "string", "description": "Exact artifact, structure, or report format expected." },
            "done_when": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Observable completion criteria." }
        },
        "required": ["expected_output", "done_when"],
        "additionalProperties": false
    }));
    m.insert("contingency".into(), json!({
        "type": ["string", "null"],
        "description": "Default null. Only write a specific backup rule if blocked; otherwise pass null."
    }));
    m
}

pub const DELEGATION_REQUIRED_KEYS: &[&str] = &["mission", "situation", "boundaries", "acceptance", "contingency"];

pub fn delegation_packet_schema() -> Value {
    json!({
        "type": "object",
        "properties": Value::Object(delegation_schema_properties()),
        "required": DELEGATION_REQUIRED_KEYS,
        "additionalProperties": false
    })
}

pub fn followup_delta_schema() -> Value {
    json!({
        "type": "object",
        "description": "Incremental follow-up gap, rationale, new facts, requirements, and prohibitions.",
        "properties": {
            "objective": { "type": "string", "description": "Specific new question or unanswered gap." },
            "rationale": { "type": "string", "description": "Why the prior report did not resolve this gap." },
            "new_facts": { "type": "array", "items": { "type": "string" }, "description": "New verified facts learned since the prior exchange ([] if none)." },
            "requirements": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Exact additional facts or format needed." },
            "prohibitions": { "type": "array", "items": { "type": "string" }, "description": "Additional user-stated bans or source restrictions ([] if none; never invent generic cautions)." }
        },
        "required": ["objective", "rationale", "new_facts", "requirements", "prohibitions"],
        "additionalProperties": false
    })
}

pub fn escalation_packet_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "situation": {
                "type": "object",
                "description": "Failing Probe, request ID, fault assertion, and one-line defect statement.",
                "properties": {
                    "probe_name": { "type": "string", "description": "Stem of the Probe with the defect." },
                    "request_id": { "type": "string", "description": "Failing request ID inside that Probe." },
                    "is_executor_fault": { "type": "boolean", "description": "Must be false; fix own implementation bugs directly." },
                    "summary": { "type": "string", "description": "One-line statement of the Probe defect or contradiction." }
                },
                "required": ["probe_name", "request_id", "is_executor_fault", "summary"],
                "additionalProperties": false
            },
            "background": {
                "type": "object",
                "description": "Commands run, attempted fixes, and verbatim Probe stderr / Adapter output.",
                "properties": {
                    "commands_run": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Exact verification commands executed." },
                    "tried_and_failed": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "Concrete fixes attempted before appealing." },
                    "observed_evidence": { "type": "string", "description": "Verbatim Probe stderr and Adapter output JSON." }
                },
                "required": ["commands_run", "tried_and_failed", "observed_evidence"],
                "additionalProperties": false
            },
            "assessment": {
                "type": "object",
                "description": "Logical contradiction proof showing why valid behavior fails.",
                "properties": {
                    "flaw_analysis": { "type": "string", "description": "Logical proof showing why valid behavior fails or requirements conflict." }
                },
                "required": ["flaw_analysis"],
                "additionalProperties": false
            },
            "recommendation": {
                "type": "object",
                "description": "Exact requested Probe fix, spec clarification, or user escalation.",
                "properties": {
                    "requested_resolution": { "type": "string", "description": "Exact spec clarification, check fix, or user escalation needed." }
                },
                "required": ["requested_resolution"],
                "additionalProperties": false
            }
        },
        "required": ["situation", "background", "assessment", "recommendation"],
        "additionalProperties": false
    })
}
