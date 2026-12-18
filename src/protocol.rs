//! Mochi Delegation Protocol (MDP): structured, code-parsable inter-agent communication packets.
//! Wire tool arguments arrive as flat OpenAI `strict: true` JSON objects and render to canonical
//! sectioned TOML (`[mission]`, `[situation]`, `[boundaries]`, `[acceptance]`, `[delta]`, SBAR).

use crate::envelope::Entity;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

const PLACEHOLDER_SENTINELS: &[&str] = &[
    "", "none", "n/a", "na", "nil", "null", "nothing", "tbd", "todo", "...", "..", "-", "--",
    "none.", "n/a.", "same", "same as above", "not applicable", "no constraints", "no prohibitions",
    "no non-goals", "no artifacts", "no hypotheses", "no known facts",
];
const SCHEMA_ECHO_MARKERS: &[&str] = &[
    "exact facts needed and desired report format",
    "finished, working deliverable or fixed system end-state for specifier",
    "working artifact, fixed runtime behavior, or verified deliverable state executor must produce",
    "exact localized behavior change for fastpathexecutor", "self-contained read-only factual question for projectfactagent",
    "self-contained public-web research question for webresearchagent",
    "higher-level purpose guiding judgment on surprises", "verified facts or symptoms already confirmed",
    "unverified candidate leads to test", "exact file, attachment, or url references",
    "mandatory requirements, invariants, or facts needed", "exact user-stated bans, process rules, or hard limits",
    "additional user-stated bans or source restrictions", "concrete out-of-scope exclusions",
    "specific new question or unanswered gap",
    "why the prior report did not resolve this gap", "falsifiable hypothesis to test empirically",
    "exact command or check that proves or falsifies this claim", "specific failure vector, shortcut, or edge case",
    "concrete step or check preventing that failure", "observable check proving the entire objective is complete",
];
fn default_plan_version() -> u32 { 1 }

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DelegationPacket { pub mission: MissionSection, pub situation: SituationSection, pub boundaries: BoundariesSection, pub acceptance: AcceptanceSection }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MissionSection { pub objective: String, pub why: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct SituationSection { #[serde(default)] pub known_facts: Vec<String>, #[serde(default)] pub hypotheses: Vec<String>, #[serde(default)] pub artifacts: Vec<String> }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct BoundariesSection { #[serde(default)] pub requirements: Vec<String>, #[serde(default)] pub prohibitions: Vec<String>, #[serde(default)] pub non_goals: Vec<String> }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct AcceptanceSection { pub expected_output: String, #[serde(default)] pub done_when: Vec<String> }

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FollowUpPacket { pub delta: FollowUpDelta }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FollowUpDelta { pub objective: String, #[serde(default)] pub new_facts: Vec<String> }

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationPacket { pub situation: EscalationSituation, pub background: EscalationBackground, pub assessment: EscalationAssessment, pub recommendation: EscalationRecommendation }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationSituation { pub probe_name: String, pub request_id: String, pub is_executor_fault: bool, pub summary: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationBackground { #[serde(default)] pub commands_run: Vec<String>, #[serde(default)] pub tried_and_failed: Vec<String>, pub observed_evidence: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationAssessment { pub flaw_analysis: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EscalationRecommendation { pub requested_resolution: String }

/// Structured internal cognition plan (`plan` tool), persisted as TOML in `<conv>/scratchpad/plans/`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentPlan {
    #[serde(default = "default_plan_version")] pub version: u32, pub objective: String,
    #[serde(default)] pub known_facts: Vec<String>, #[serde(default)] pub hypotheses: Vec<PlanHypothesis>,
    #[serde(default)] pub rejected_hypotheses: Vec<String>, pub steps: Vec<PlanStep>,
    pub pre_mortem: Vec<PreMortemItem>, pub verification_gate: Vec<String>, #[serde(default)] pub prohibitions: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanHypothesis { pub claim: String, pub test: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanStep { pub id: String, pub batch: u32, #[serde(default)] pub depends_on: Vec<String>, pub action: String, pub targets: Vec<String>, pub verify_by: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreMortemItem { pub failure_mode: String, pub mitigation: String }

#[derive(Deserialize)]
struct FlatDelegationWire {
    objective: String, why: String, known_facts: Vec<String>, hypotheses: Vec<String>, artifacts: Vec<String>,
    requirements: Vec<String>, #[serde(default)] prohibitions: Vec<String>, non_goals: Vec<String>,
    expected_output: String, done_when: Vec<String>,
}
#[derive(Deserialize)]
struct FlatLookupWire {
    objective: String, known_facts: Vec<String>, expected_output: String, #[serde(default)] prohibitions: Vec<String>,
}
#[derive(Deserialize)]
struct FlatEscalationWire {
    probe_name: String, request_id: String, is_executor_fault: bool, summary: String,
    commands_run: Vec<String>, tried_and_failed: Vec<String>, observed_evidence: String,
    flaw_analysis: String, requested_resolution: String,
}

macro_rules! impl_toml_io {
    ($($ty:ty => $name:literal),* $(,)?) => {$(
        impl $ty {
            pub fn to_toml_string(&self) -> Result<String> { toml::to_string_pretty(self).context(concat!("serialize ", $name, " to TOML")) }
            pub fn from_toml_str(s: &str) -> Result<Self> { toml::from_str(s).context(concat!("parse ", $name, " TOML")) }
        }
    )*};
}
impl_toml_io!(AgentPlan => "AgentPlan", DelegationPacket => "DelegationPacket", FollowUpPacket => "FollowUpPacket", EscalationPacket => "EscalationPacket");

pub fn is_placeholder_sentinel(s: &str) -> bool { let t = s.trim().to_ascii_lowercase(); t.is_empty() || PLACEHOLDER_SENTINELS.contains(&t.as_str()) }
pub fn is_schema_echo(s: &str) -> bool { let lo = s.trim().to_ascii_lowercase(); SCHEMA_ECHO_MARKERS.iter().any(|m| lo.contains(m)) }

#[derive(Default)]
struct Stage1Errors { errs: Vec<String>, echoed: Vec<String> }
impl Stage1Errors {
    fn push(&mut self, msg: String) { self.errs.push(msg); }
    fn push_echo(&mut self, field: String) { self.echoed.push(field); }
    fn finish<T>(mut self, ok: T) -> std::result::Result<T, Vec<String>> {
        if !self.echoed.is_empty() {
            let summary = format!("You copied tool schema descriptions verbatim instead of supplying real values (echoed: {}). Fill concrete values for your actual task, or switch to a different tool (such as `bash`) if this tool is not what you need.", self.echoed.join(", "));
            if self.echoed.len() >= 3 { return Err(vec![summary]); }
            self.errs.insert(0, summary);
        }
        if self.errs.is_empty() { Ok(ok) } else { Err(self.errs) }
    }
}

fn validate_core_text(field: &str, val: &str, min_len: usize, errs: &mut Stage1Errors) {
    let t = val.trim();
    if is_placeholder_sentinel(t) { errs.push(format!("`{field}` is required and cannot be empty or a placeholder.")); }
    else if is_schema_echo(t) { errs.push_echo(field.to_string()); }
    else if t.chars().count() < min_len { errs.push(format!("`{field}` is too brief ({} chars < {min_len}); state concrete detail.", t.chars().count())); }
}
fn validate_string_list(field: &str, items: &[String], require_non_empty: bool, errs: &mut Stage1Errors) {
    if require_non_empty && items.is_empty() { errs.push(format!("`{field}` requires at least one concrete entry.")); return; }
    let mut seen = HashSet::with_capacity(items.len());
    for (idx, raw) in items.iter().enumerate() {
        let t = raw.trim();
        if is_placeholder_sentinel(t) {
            errs.push(if require_non_empty { format!("`{field}[{idx}]` cannot be empty or a placeholder.") } else { format!("`{field}[{idx}]` uses a placeholder ({t:?}); pass `[]` when empty.") });
        } else if is_schema_echo(t) { errs.push_echo(format!("{field}[{idx}]")); }
        else if !seen.insert(t.to_ascii_lowercase()) { errs.push(format!("`{field}[{idx}]` duplicates an earlier entry.")); }
    }
}
fn validate_artifact_entries(items: &[String], errs: &mut Stage1Errors) {
    validate_string_list("artifacts", items, false, errs);
    for (idx, raw) in items.iter().enumerate() {
        let t = raw.trim();
        if is_placeholder_sentinel(t) || is_schema_echo(t) { continue; }
        let spaces = t.chars().filter(|c| c.is_whitespace()).count();
        let has_path = t.contains('/') || t.contains('\\') || t.contains("://");
        let has_ext = t.split_whitespace().any(|w| w.trim_end_matches(['.', ',', ';', ')']).rsplit_once('.').is_some_and(|(s, e)| !s.is_empty() && !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric())));
        if (spaces > 4 && !has_path) || (spaces > 2 && !has_path && !has_ext) { errs.push(format!("`artifacts[{idx}]` looks like prose rather than an exact file path, attachment, or URL.")); }
    }
}
fn require_object_keys(obj: &Map<String, Value>, keys: &[&str], errs: &mut Vec<String>) {
    for &k in keys { if !obj.contains_key(k) { errs.push(format!("Missing required key `{k}`.")); } }
}

impl AgentPlan {
    pub fn parse_and_validate_stage1(v: &Value, require_known_facts: bool) -> std::result::Result<Self, Vec<String>> {
        Self::parse_and_validate_stage1_with_prior(v, require_known_facts, &HashSet::new())
    }
    pub fn parse_and_validate_stage1_with_prior(v: &Value, require_known_facts: bool, prior_step_ids: &HashSet<String>) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else { return Err(vec!["Plan must be a JSON object.".into()]); };
        require_object_keys(obj, &["objective", "known_facts", "hypotheses", "rejected_hypotheses", "steps", "pre_mortem", "verification_gate"], &mut errs);
        if !errs.is_empty() { return Err(errs); }
        let plan: Self = serde_json::from_value(v.clone()).map_err(|e| vec![format!("Invalid AgentPlan field types: {e}")])?;
        let mut s1 = Stage1Errors::default();
        validate_core_text("objective", &plan.objective, 12, &mut s1);
        validate_string_list("known_facts", &plan.known_facts, require_known_facts, &mut s1);
        validate_string_list("rejected_hypotheses", &plan.rejected_hypotheses, false, &mut s1);
        validate_string_list("verification_gate", &plan.verification_gate, true, &mut s1);
        if !require_known_facts && plan.known_facts.is_empty() && plan.hypotheses.is_empty() { s1.push("`hypotheses` requires at least one falsifiable claim + test when `known_facts` is empty.".into()); }
        for (i, h) in plan.hypotheses.iter().enumerate() { validate_core_text(&format!("hypotheses[{i}].claim"), &h.claim, 8, &mut s1); validate_core_text(&format!("hypotheses[{i}].test"), &h.test, 8, &mut s1); }
        if plan.steps.len() < 2 { s1.push("`steps` must break work into at least 2 concrete steps (group independent steps under the same `batch` to run in parallel).".into()); }
        let mut id_batch: HashMap<String, u32> = HashMap::new();
        for (i, st) in plan.steps.iter().enumerate() {
            let sid = st.id.trim();
            if is_placeholder_sentinel(sid) { s1.push(format!("`steps[{i}].id` cannot be empty.")); }
            else if id_batch.insert(sid.to_string(), st.batch).is_some() { s1.push(format!("Duplicate step id `{sid}` in `steps`.")); }
            if st.batch == 0 { s1.push(format!("`steps[{i}].batch` must be >= 1.")); }
            validate_core_text(&format!("steps[{i}].action"), &st.action, 10, &mut s1);
            validate_string_list(&format!("steps[{i}].targets"), &st.targets, true, &mut s1);
            validate_core_text(&format!("steps[{i}].verify_by"), &st.verify_by, 8, &mut s1);
        }
        for (i, st) in plan.steps.iter().enumerate() {
            for dep in &st.depends_on {
                let d = dep.trim();
                match id_batch.get(d) {
                    None if prior_step_ids.contains(d) => {}
                    None => s1.push(format!("`steps[{i}].depends_on` references unknown step id `{dep}` (only cite earlier-batch IDs from this plan or completed Turn-1 step IDs).")),
                    Some(&db) if db >= st.batch => s1.push(format!("`steps[{i}]` (batch {}) depends on `{dep}` (batch {db}); dependencies must sit in an earlier batch.", st.batch)),
                    Some(_) => {}
                }
            }
        }
        if plan.pre_mortem.is_empty() { s1.push("`pre_mortem` requires at least 1 concrete failure mode + mitigation.".into()); }
        for (i, pm) in plan.pre_mortem.iter().enumerate() { validate_core_text(&format!("pre_mortem[{i}].failure_mode"), &pm.failure_mode, 10, &mut s1); validate_core_text(&format!("pre_mortem[{i}].mitigation"), &pm.mitigation, 10, &mut s1); }
        s1.finish(plan)
    }
    pub fn batch_summary(&self) -> String {
        let mut by_batch: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
        for s in &self.steps { by_batch.entry(s.batch).or_default().push(s.id.as_str()); }
        by_batch.into_iter().map(|(b, ids)| format!("batch {b}: [{}]", ids.join(", "))).collect::<Vec<_>>().join(" -> ")
    }
}

impl DelegationPacket {
    #[cfg(any(test, feature = "test-support"))]
    pub fn simple(objective: impl Into<String>, why: impl Into<String>, expected_output: impl Into<String>, done_when: impl Into<String>) -> Self {
        let obj = objective.into();
        Self { mission: MissionSection { objective: obj.clone(), why: why.into() }, situation: SituationSection::default(), boundaries: BoundariesSection { requirements: vec![obj], prohibitions: vec![], non_goals: vec![] }, acceptance: AcceptanceSection { expected_output: expected_output.into(), done_when: vec![done_when.into()] } }
    }
    /// Parses a flat wire JSON object into a canonical sectioned `DelegationPacket`.
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        Self::parse_and_validate_stage1_with_keys(v, DELEGATION_REQUIRED_KEYS)
    }
    /// Parses a Probe plan item where `prohibitions` is hoisted to the top-level plan object.
    pub fn parse_and_validate_stage1_probe_item(v: &Value) -> std::result::Result<Self, Vec<String>> {
        Self::parse_and_validate_stage1_with_keys(v, DELEGATION_PROBE_REQUIRED_KEYS)
    }
    fn parse_and_validate_stage1_with_keys(v: &Value, required_keys: &[&str]) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else { return Err(vec!["Delegation packet must be a JSON object.".into()]); };
        require_object_keys(obj, required_keys, &mut errs);
        if !errs.is_empty() { return Err(errs); }
        let w: FlatDelegationWire = serde_json::from_value(v.clone()).map_err(|e| vec![format!("Invalid DelegationPacket field types: {e}")])?;
        let packet = Self {
            mission: MissionSection { objective: w.objective, why: w.why },
            situation: SituationSection { known_facts: w.known_facts, hypotheses: w.hypotheses, artifacts: w.artifacts },
            boundaries: BoundariesSection { requirements: w.requirements, prohibitions: w.prohibitions, non_goals: w.non_goals },
            acceptance: AcceptanceSection { expected_output: w.expected_output, done_when: w.done_when },
        };
        let mut s1 = Stage1Errors::default(); packet.validate_stage1_struct(&mut s1); s1.finish(packet)
    }
    /// Parses a lean lookup wire JSON object (`ask_project_fact`, `web_research_spawn`, `manage_extension`)
    /// into a canonical `DelegationPacket` without forcing redundant fields.
    pub fn parse_and_validate_stage1_lookup(v: &Value, include_prohibitions: bool) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else { return Err(vec!["Delegation packet must be a JSON object.".into()]); };
        let req_keys = if include_prohibitions { DELEGATION_LOOKUP_KEYS } else { DELEGATION_LOOKUP_NO_PROHIB_KEYS };
        require_object_keys(obj, req_keys, &mut errs);
        if !errs.is_empty() { return Err(errs); }
        let w: FlatLookupWire = serde_json::from_value(v.clone()).map_err(|e| vec![format!("Invalid lookup packet field types: {e}")])?;
        let mut s1 = Stage1Errors::default();
        validate_core_text("objective", &w.objective, 8, &mut s1);
        validate_string_list("known_facts", &w.known_facts, false, &mut s1);
        validate_core_text("expected_output", &w.expected_output, 6, &mut s1);
        if include_prohibitions { validate_string_list("prohibitions", &w.prohibitions, false, &mut s1); }
        let packet = Self {
            mission: MissionSection { objective: w.objective, why: String::new() },
            situation: SituationSection { known_facts: w.known_facts, hypotheses: Vec::new(), artifacts: Vec::new() },
            boundaries: BoundariesSection { requirements: Vec::new(), prohibitions: w.prohibitions, non_goals: Vec::new() },
            acceptance: AcceptanceSection { expected_output: w.expected_output, done_when: Vec::new() },
        };
        s1.finish(packet)
    }
    pub fn validate_stage1(&self) -> std::result::Result<(), Vec<String>> { let mut s1 = Stage1Errors::default(); self.validate_stage1_struct(&mut s1); s1.finish(()) }
    fn validate_stage1_struct(&self, errs: &mut Stage1Errors) {
        validate_core_text("objective", &self.mission.objective, 8, errs);
        validate_core_text("why", &self.mission.why, 8, errs);
        validate_string_list("known_facts", &self.situation.known_facts, false, errs);
        validate_string_list("hypotheses", &self.situation.hypotheses, false, errs);
        validate_artifact_entries(&self.situation.artifacts, errs);
        validate_string_list("requirements", &self.boundaries.requirements, true, errs);
        validate_string_list("prohibitions", &self.boundaries.prohibitions, false, errs);
        validate_string_list("non_goals", &self.boundaries.non_goals, false, errs);
        validate_core_text("expected_output", &self.acceptance.expected_output, 8, errs);
        validate_string_list("done_when", &self.acceptance.done_when, true, errs);
    }
    pub fn to_wire_json(&self) -> Value {
        json!({
            "objective": self.mission.objective, "why": self.mission.why,
            "known_facts": self.situation.known_facts, "hypotheses": self.situation.hypotheses, "artifacts": self.situation.artifacts,
            "requirements": self.boundaries.requirements, "prohibitions": self.boundaries.prohibitions, "non_goals": self.boundaries.non_goals,
            "expected_output": self.acceptance.expected_output, "done_when": self.acceptance.done_when,
        })
    }
}

impl FollowUpPacket {
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else { return Err(vec!["FollowUpPacket must be a JSON object.".into()]); };
        require_object_keys(obj, FOLLOWUP_REQUIRED_KEYS, &mut errs);
        if !errs.is_empty() { return Err(errs); }
        let delta: FollowUpDelta = serde_json::from_value(v.clone()).map_err(|e| vec![format!("Invalid FollowUpPacket field types: {e}")])?;
        let mut s1 = Stage1Errors::default();
        validate_core_text("objective", &delta.objective, 8, &mut s1);
        validate_string_list("new_facts", &delta.new_facts, false, &mut s1);
        s1.finish(Self { delta })
    }
}

impl EscalationPacket {
    pub fn parse_and_validate_stage1(v: &Value) -> std::result::Result<Self, Vec<String>> {
        let mut errs = Vec::new();
        let Some(obj) = v.as_object() else { return Err(vec!["EscalationPacket must be a JSON object.".into()]); };
        require_object_keys(obj, ESCALATION_REQUIRED_KEYS, &mut errs);
        if !errs.is_empty() { return Err(errs); }
        let w: FlatEscalationWire = serde_json::from_value(v.clone()).map_err(|e| vec![format!("Invalid EscalationPacket field types: {e}")])?;
        let packet = Self {
            situation: EscalationSituation { probe_name: w.probe_name, request_id: w.request_id, is_executor_fault: w.is_executor_fault, summary: w.summary },
            background: EscalationBackground { commands_run: w.commands_run, tried_and_failed: w.tried_and_failed, observed_evidence: w.observed_evidence },
            assessment: EscalationAssessment { flaw_analysis: w.flaw_analysis },
            recommendation: EscalationRecommendation { requested_resolution: w.requested_resolution },
        };
        let mut s1 = Stage1Errors::default();
        if packet.situation.is_executor_fault { s1.push("`is_executor_fault` must be false; fix implementation bugs instead of appealing.".into()); }
        validate_core_text("probe_name", &packet.situation.probe_name, 1, &mut s1);
        validate_core_text("request_id", &packet.situation.request_id, 1, &mut s1);
        validate_core_text("summary", &packet.situation.summary, 10, &mut s1);
        validate_string_list("commands_run", &packet.background.commands_run, true, &mut s1);
        validate_string_list("tried_and_failed", &packet.background.tried_and_failed, true, &mut s1);
        validate_core_text("observed_evidence", &packet.background.observed_evidence, 20, &mut s1);
        validate_core_text("flaw_analysis", &packet.assessment.flaw_analysis, 20, &mut s1);
        validate_core_text("requested_resolution", &packet.recommendation.requested_resolution, 10, &mut s1);
        s1.finish(packet)
    }
}

fn str_prop(desc: &str) -> Value { json!({ "type": "string", "description": desc }) }
fn bool_prop(desc: &str) -> Value { json!({ "type": "boolean", "description": desc }) }
fn int_prop(min: u64, desc: &str) -> Value { json!({ "type": "integer", "minimum": min, "description": desc }) }
fn arr_prop(items: Value, min_items: Option<u64>, desc: &str) -> Value {
    let mut m: Map<String, Value> = [("type".into(), json!("array")), ("items".into(), items), ("description".into(), json!(desc))].into_iter().collect();
    if let Some(n) = min_items { m.insert("minItems".into(), json!(n)); }
    Value::Object(m)
}
fn str_arr_prop(min_items: Option<u64>, desc: &str) -> Value { arr_prop(json!({ "type": "string" }), min_items, desc) }
fn obj_schema<const N: usize>(desc: Option<&str>, props: [(&str, Value); N], required: &[&str]) -> Value {
    let mut m = Map::new();
    m.insert("type".into(), json!("object")); if let Some(d) = desc { m.insert("description".into(), json!(d)); }
    m.insert("properties".into(), Value::Object(props.into_iter().map(|(k, v)| (k.into(), v)).collect()));
    m.insert("required".into(), json!(required)); m.insert("additionalProperties".into(), json!(false));
    Value::Object(m)
}

pub fn agent_plan_schema() -> Value {
    obj_schema(None, [
        ("objective", str_prop("Role-scoped goal.")),
        ("known_facts", str_arr_prop(None, "Observed tool facts ([] Turn 1; populated Turn 2).")),
        ("hypotheses", arr_prop(obj_schema(None, [("claim", str_prop("Claim.")), ("test", str_prop("Test."))], &["claim", "test"]), None, "Hypotheses ([] if confirmed).")),
        ("rejected_hypotheses", str_arr_prop(None, "Disproved leads ([] Turn 1).")),
        ("steps", arr_prop(obj_schema(None, [
            ("id", str_prop("ID (s1, s2).")), ("batch", int_prop(1, "Parallel wave >=1.")),
            ("depends_on", str_arr_prop(None, "Prior-batch/Turn-1 IDs.")),
            ("action", str_prop("Role-allowed step.")),
            ("targets", str_arr_prop(Some(1), "Files/symbols/cmds.")),
            ("verify_by", str_prop("Success check.")),
        ], &["id", "batch", "depends_on", "action", "targets", "verify_by"]), Some(2), "DAG steps (min 2; share `batch` for parallel calls).")),
        ("pre_mortem", arr_prop(obj_schema(None, [("failure_mode", str_prop("Failure/edge case.")), ("mitigation", str_prop("Prevention."))], &["failure_mode", "mitigation"]), Some(1), "Pre-mortem (min 1).")),
        ("verification_gate", str_arr_prop(Some(1), "Completion checks.")),
    ], &["objective", "known_facts", "hypotheses", "rejected_hypotheses", "steps", "pre_mortem", "verification_gate"])
}

#[cfg(any(test, feature = "test-support"))]
pub fn sample_plan_json(with_facts: bool, _prohibs: &[&str]) -> String {
    let facts: Vec<&str> = if with_facts { vec!["Observed workspace target files and runtime behavior via initial recon batch"] } else { vec![] };
    json!({
        "objective": "Execute assigned verification and implementation workflow cleanly", "known_facts": facts,
        "hypotheses": [{"claim": "Target behavior reproduces locally", "test": "Run targeted local check in batch 1"}], "rejected_hypotheses": [],
        "steps": [
            {"id": "s1", "batch": 1, "depends_on": [], "action": "Run targeted recon and reproduction check", "targets": ["workspace"], "verify_by": "Observed command output"},
            {"id": "s2", "batch": 2, "depends_on": ["s1"], "action": "Execute verified deliverable or probe authoring step", "targets": ["target"], "verify_by": "Exit 0 from verification"}
        ],
        "pre_mortem": [{"failure_mode": "Missing edge case or contract key mismatch", "mitigation": "Verify exact schema and failure paths via local run"}],
        "verification_gate": ["All checks pass with exit 0"]
    }).to_string()
}

pub const DELEGATION_REQUIRED_KEYS: &[&str] = &["objective", "why", "known_facts", "hypotheses", "artifacts", "requirements", "prohibitions", "non_goals", "expected_output", "done_when"];
pub const DELEGATION_PROBE_REQUIRED_KEYS: &[&str] = &["objective", "why", "known_facts", "hypotheses", "artifacts", "requirements", "non_goals", "expected_output", "done_when"];
pub fn delegation_schema_properties_for(recipient: Entity) -> Map<String, Value> {
    let (obj_d, out_d, done_d, prohib_d) = match recipient {
        Entity::Specifier => ("Finished working deliverable end-state for Specifier to verify (WHAT, not diagnosis or HOW).", "Working deliverable or fixed behavior Executor must produce.", "Pass criteria satisfied ONLY after Executor builds/fixes deliverable.", "Explicit user bans only ([] if none)."),
        Entity::FastPathExecutor => ("Localized behavior change for FastPathExecutor.", "Updated files and behavior expected.", "Checks proving localized edit works cleanly.", "Explicit user bans only ([] if none)."),
        Entity::ProjectFactAgent => ("Read-only factual codebase question for ProjectFactAgent.", "Facts, citations, or report format for Companion.", "Evidence-backed answers to every part.", "Explicit user bans only ([] if none)."),
        Entity::SystemEnhancer => ("Mochi skill, MCP, or plugin task for SystemEnhancer.", "Installed/updated extension files and git commit.", "Checks confirming extension is valid and committed.", "Explicit user bans only ([] if none)."),
        _ => ("Public-web research question (never local files).", "External facts, docs, and source URLs.", "Source-cited answers to every part.", "Explicit user/source bans ([] inherits active task bans for workers)."),
    };
    [
        ("objective", str_prop(obj_d)), ("why", str_prop("Purpose guiding judgment.")),
        ("known_facts", str_arr_prop(None, "Verified facts ([] if none).")),
        ("hypotheses", str_arr_prop(None, "Unverified leads ([] if none).")),
        ("artifacts", str_arr_prop(None, "Exact file/URL refs ([] if none).")),
        ("requirements", str_arr_prop(Some(1), "Mandatory invariants or facts.")),
        ("prohibitions", str_arr_prop(None, prohib_d)),
        ("non_goals", str_arr_prop(None, "Out-of-scope exclusions ([] if none).")),
        ("expected_output", str_prop(out_d)), ("done_when", str_arr_prop(Some(1), done_d)),
    ].into_iter().map(|(k, v)| (k.into(), v)).collect()
}
pub fn delegation_probe_schema_properties() -> Map<String, Value> {
    let mut m = delegation_schema_properties_for(Entity::Specifier);
    m.remove("prohibitions");
    m
}
pub fn delegation_packet_schema_for(recipient: Entity) -> Value { json!({ "type": "object", "properties": Value::Object(delegation_schema_properties_for(recipient)), "required": DELEGATION_REQUIRED_KEYS, "additionalProperties": false }) }

pub const DELEGATION_LOOKUP_KEYS: &[&str] = &["objective", "known_facts", "expected_output", "prohibitions"];
pub const DELEGATION_LOOKUP_NO_PROHIB_KEYS: &[&str] = &["objective", "known_facts", "expected_output"];
pub fn delegation_lookup_schema_for(recipient: Entity, include_prohibitions: bool) -> Value {
    let (obj_d, out_d) = match recipient {
        Entity::ProjectFactAgent => ("Read-only factual codebase question.", "Facts, citations, or report format."),
        Entity::SystemEnhancer => ("Mochi skill, MCP, or plugin task.", "Installed/updated extension files and commit."),
        _ => ("Public-web research question (never local files).", "External facts, docs, and source URLs."),
    };
    let mut props = Map::new();
    props.insert("objective".into(), str_prop(obj_d));
    props.insert("known_facts".into(), str_arr_prop(None, "Context facts, paths, or URLs ([] if none)."));
    props.insert("expected_output".into(), str_prop(out_d));
    if include_prohibitions {
        props.insert("prohibitions".into(), str_arr_prop(None, "Explicit user bans only ([] if none)."));
    }
    let req = if include_prohibitions { DELEGATION_LOOKUP_KEYS } else { DELEGATION_LOOKUP_NO_PROHIB_KEYS };
    json!({ "type": "object", "properties": Value::Object(props), "required": req, "additionalProperties": false })
}

pub const FOLLOWUP_REQUIRED_KEYS: &[&str] = &["objective", "new_facts"];
pub fn followup_schema_properties() -> Map<String, Value> {
    [
        ("objective", str_prop("New question or unanswered gap.")),
        ("new_facts", str_arr_prop(None, "New context facts ([] if none).")),
    ].into_iter().map(|(k, v)| (k.into(), v)).collect()
}

pub const ESCALATION_REQUIRED_KEYS: &[&str] = &["probe_name", "request_id", "is_executor_fault", "summary", "commands_run", "tried_and_failed", "observed_evidence", "flaw_analysis", "requested_resolution"];
pub fn escalation_packet_schema() -> Value {
    obj_schema(None, [
        ("probe_name", str_prop("Probe stem.")),
        ("request_id", str_prop("Failing case ID.")),
        ("is_executor_fault", bool_prop("Must be false.")),
        ("summary", str_prop("One-line Probe defect.")),
        ("commands_run", str_arr_prop(Some(1), "Commands run.")),
        ("tried_and_failed", str_arr_prop(Some(1), "Fixes tried.")),
        ("observed_evidence", str_prop("Probe stderr + Adapter JSON.")),
        ("flaw_analysis", str_prop("Proof why valid behavior fails.")),
        ("requested_resolution", str_prop("Needed spec/check fix.")),
    ], ESCALATION_REQUIRED_KEYS)
}
