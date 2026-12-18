use crate::{config::{DeciderKind, UserSettings}, fs_util::{load_json_or_default, save_json_atomic}, llm::{DecisionChoice, LlmClient, ResponseItem, ResponseRequest}, provider_chain::ProviderChainClient};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::{Path, PathBuf}};

pub const DECIDER_ROUTE_THRESHOLD: f32 = 0.55;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole { Companion, Specifier, Exploiter, Executor, FactAgent }
impl AgentRole {
    pub const ALL: [AgentRole; 5] = [Self::Companion, Self::Specifier, Self::Exploiter, Self::Executor, Self::FactAgent];
    pub fn key(self) -> &'static str { match self { Self::Companion => "companion", Self::Specifier => "specifier", Self::Exploiter => "exploiter", Self::Executor => "executor", Self::FactAgent => "fact_agent" } }
    pub fn badge(self) -> &'static str { match self { Self::Companion => "Comp", Self::Specifier => "Spec", Self::Exploiter => "Expl", Self::Executor => "Exec", Self::FactAgent => "Fact" } }
    pub fn parse_one(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "companion" | "comp" => Some(Self::Companion), "specifier" | "spec" => Some(Self::Specifier),
            "exploiter" | "expl" => Some(Self::Exploiter), "executor" | "exec" => Some(Self::Executor), "fact_agent" | "fact" | "project_fact" | "qa" => Some(Self::FactAgent), _ => None,
        }
    }
    pub fn parse_csv(raw: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let role = Self::parse_one(tok).ok_or_else(|| anyhow::anyhow!("unknown agent role '{tok}' (use companion,specifier,exploiter,executor,fact_agent)"))?;
            if !out.contains(&role) { out.push(role); }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionKind { Skill, Mcp }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionRoute { #[serde(default = "default_true")] pub enabled: bool, #[serde(default)] pub agents: Vec<AgentRole>, #[serde(default)] pub rationale: String, #[serde(default)] pub locked: bool, #[serde(default = "default_user_source")] pub source: String }
fn default_true() -> bool { true }
fn default_user_source() -> String { "user".into() }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplaceEntry { pub name: String, pub source: String }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginRecord { pub name: String, #[serde(default)] pub version: String, #[serde(default)] pub description: String, #[serde(default = "default_true")] pub enabled: bool, pub source: String, #[serde(default)] pub skills: Vec<String>, #[serde(default)] pub mcps: Vec<String> }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtensionTelemetry { #[serde(default)] pub uses: u64, #[serde(default)] pub probe_passes: u64, #[serde(default)] pub probe_fails: u64, #[serde(default)] pub last_used_ms: u64 }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtensionsStore {
    #[serde(default)] pub skills: BTreeMap<String, ExtensionRoute>, #[serde(default)] pub mcps: BTreeMap<String, ExtensionRoute>,
    #[serde(default)] pub plugins: BTreeMap<String, PluginRecord>, #[serde(default)] pub marketplaces: Vec<MarketplaceEntry>,
    #[serde(default)] pub telemetry: BTreeMap<String, ExtensionTelemetry>, #[serde(default)] pub approved_mcp_hashes: BTreeMap<String, String>,
}

impl ExtensionsStore {
    pub fn approve_mcp_hash(&mut self, name: &str, fingerprint: String) { self.approved_mcp_hashes.insert(name.to_string(), fingerprint); }
    pub fn is_mcp_hash_approved(&self, name: &str, fingerprint: &str) -> bool { self.approved_mcp_hashes.get(name).is_some_and(|h| h == fingerprint) }
    pub fn record_outcome(&mut self, kind: ExtensionKind, name: &str, passed: bool) {
        let e = self.telemetry.entry(format!("{}:{name}", match kind { ExtensionKind::Skill => "skill", ExtensionKind::Mcp => "mcp" })).or_default();
        e.uses += 1; if passed { e.probe_passes += 1; } else { e.probe_fails += 1; }
        e.last_used_ms = crate::llm::now_unix_ms();
    }
    pub fn path_in(config_dir: &Path) -> PathBuf { config_dir.join("extensions.json") }
    pub fn load_from(path: &Path) -> Self { load_json_or_default(path) }
    pub fn save_to(&self, path: &Path) -> Result<()> {
        let _lock = crate::fs_util::lock_file(&path.with_extension("lock"))?;
        save_json_atomic(path, self)
    }
    pub fn is_enabled_for(&self, kind: ExtensionKind, name: &str, role: AgentRole) -> bool {
        let map = match kind { ExtensionKind::Skill => &self.skills, ExtensionKind::Mcp => &self.mcps };
        map.get(name).map_or(matches!(role, AgentRole::Specifier | AgentRole::Exploiter | AgentRole::Executor), |r| r.enabled && r.agents.contains(&role))
    }
}

#[derive(Debug, Clone)]
pub struct RouteSubject { pub name: String, pub description: String, pub kind: ExtensionKind, pub manifest_agents: Option<Vec<AgentRole>>, pub allows_write: bool, pub has_code_or_shell: bool, pub is_read_only_mcp: Option<bool>, pub tool_summary: String }

pub fn permitted_roles(s: &RouteSubject) -> Vec<AgentRole> {
    let (mut roles, mcp_ro) = (Vec::new(), s.is_read_only_mcp.unwrap_or(!s.allows_write));
    if s.kind == ExtensionKind::Skill && !s.has_code_or_shell && !s.allows_write { roles.push(AgentRole::Companion); }
    if (s.kind == ExtensionKind::Skill && !s.allows_write) || (s.kind == ExtensionKind::Mcp && mcp_ro) { roles.push(AgentRole::FactAgent); }
    roles.push(AgentRole::Specifier); if s.kind == ExtensionKind::Skill { roles.push(AgentRole::Exploiter); } roles.push(AgentRole::Executor); roles
}

pub async fn auto_route(subject: &RouteSubject, existing: Option<&ExtensionRoute>, source: &str, settings: &UserSettings, decisions_endpoint: Option<&str>) -> ExtensionRoute {
    if let Some(prev) = existing.filter(|r| r.locked) { return prev.clone(); }
    let (allowed, enabled) = (permitted_roles(subject), existing.is_none_or(|r| r.enabled));
    if let Some(hint) = &subject.manifest_agents {
        let picked: Vec<AgentRole> = hint.iter().copied().filter(|r| allowed.contains(r)).collect();
        if !picked.is_empty() { return ExtensionRoute { enabled, agents: picked, rationale: "manifest mochi_agents hint".into(), locked: false, source: source.into() }; }
    }
    let remote = match ProviderChainClient::from_settings_with_decisions(settings, None, decisions_endpoint) {
        Some(chain) => classify_remote(subject, &allowed, settings, &chain).await, None => None,
    };
    let (agents, rationale) = remote.unwrap_or_else(|| classify_heuristic(subject, &allowed));
    ExtensionRoute { enabled, agents: if agents.is_empty() { vec![AgentRole::Executor] } else { agents }, rationale, locked: false, source: source.into() }
}

async fn classify_remote(s: &RouteSubject, allowed: &[AgentRole], settings: &UserSettings, chain: &ProviderChainClient) -> Option<(Vec<AgentRole>, String)> {
    let slug: String = s.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '-' }).take(48).collect();
    let sid = format!("mochi:global:ext:ext_router:{}", if slug.is_empty() { "ext" } else { &slug });
    let state = format!("Extension: {} ({:?})\nDescription: {}\nTools/Notes: {}", s.name, s.kind, s.description, s.tool_summary);
    if settings.decider_kind == DeciderKind::Decision {
        let state_json = json!({ "extension": s.name, "kind": format!("{:?}", s.kind), "description": s.description, "tools_or_notes": s.tool_summary });
        let qs: Vec<DecisionChoice<'_>> = allowed.iter().map(|&r| DecisionChoice { id: r.key(), instructions: role_prompt(r), pass_label: "useful_for_role", pass_criteria: "Clearly useful for this agent's role", fail_label: "not_relevant", fail_criteria: "Not relevant or inappropriate for this agent" }).collect();
        if let Ok(Some(batch)) = chain.decide_batch(&settings.decider_model, state_json, &qs, Some(&sid)).await {
            let (mut picked, mut scores) = (Vec::new(), Vec::new());
            for &r in allowed { let p = batch.scores.get(r.key()).copied().unwrap_or(0.0); scores.push(format!("{}={p:.2}", r.badge())); if p >= DECIDER_ROUTE_THRESHOLD { picked.push(r); } }
            if !picked.is_empty() { return Some((picked, format!("decider({})", scores.join(", ")))); }
        }
    }
    let role_list = allowed.iter().map(|r| r.key()).collect::<Vec<_>>().join(", ");
    let input = [ResponseItem::user(format!("Pick Mochi agent roles for this extension. Allowed: [{role_list}]. Return ONLY JSON {{\"agents\":[...],\"rationale\":\"...\"}}.\n{state}"))];
    let llm_model = if settings.decider_kind == DeciderKind::Llm { &settings.decider_model } else { &settings.specifier_model };
    let txt = chain.respond(ResponseRequest::new(llm_model, &input).with_session_id(&sid)).await.ok()?.output_text();
    let (s_idx, e_idx) = (txt.find('{')?, txt.rfind('}')?);
    if s_idx >= e_idx { return None; }
    let parsed: Value = serde_json::from_str(&txt[s_idx..=e_idx]).ok()?;
    let picked: Vec<AgentRole> = parsed.get("agents")?.as_array()?.iter().filter_map(|x| x.as_str().and_then(AgentRole::parse_one)).filter(|r| allowed.contains(r)).collect();
    (!picked.is_empty()).then(|| (picked, parsed.get("rationale").and_then(Value::as_str).unwrap_or("llm-router").into()))
}

fn role_prompt(r: AgentRole) -> &'static str {
    match r {
        AgentRole::Companion => "Should the code-blind Companion (user alignment and requirements) use this skill?",
        AgentRole::FactAgent => "Should ProjectFactAgent (read-only workspace analyst with scratchpad bash and web research) use this extension?",
        AgentRole::Specifier => "Should Specifier (verification Probes and requirement specs) use this extension?",
        AgentRole::Exploiter => "Should Exploiter (adversarial bypass attacks on verification Probes) use this skill?",
        AgentRole::Executor => "Should Executor (building deliverables and running tools) use this extension?",
    }
}

pub fn classify_heuristic(s: &RouteSubject, allowed: &[AgentRole]) -> (Vec<AgentRole>, String) {
    let (text, mut picked) = (format!("{} {} {}", s.name, s.description, s.tool_summary).to_ascii_lowercase(), Vec::new());
    let has = |ks: &[&str]| ks.iter().any(|k| has_word_boundary(&text, k));
    if allowed.contains(&AgentRole::Companion) && has(&["ux", "design", "interview", "product", "brainstorm", "writing", "copy", "align", "spec", "prompt"]) { picked.push(AgentRole::Companion); }
    if allowed.contains(&AgentRole::FactAgent) && (s.kind == ExtensionKind::Mcp || has(&["doc", "docs", "read", "search", "query", "lookup", "inspect", "status", "schema", "api", "issue", "repo"])) { picked.push(AgentRole::FactAgent); }
    if allowed.contains(&AgentRole::Specifier) && has(&["test", "probe", "verify", "spec", "lint", "audit", "review", "issue", "linear", "jira", "github", "design", "schema", "doc", "api", "sql", "db"]) { picked.push(AgentRole::Specifier); }
    if allowed.contains(&AgentRole::Executor) && (!picked.contains(&AgentRole::Companion) || s.allows_write || s.has_code_or_shell || has(&["code", "build", "deploy", "git", "rust", "python", "ts", "js", "react", "sql", "db", "cli", "tool", "edit", "write", "refactor", "fix"])) { picked.push(AgentRole::Executor); }
    if picked.is_empty() { if allowed.contains(&AgentRole::Executor) { picked.push(AgentRole::Executor); } else if let Some(&first) = allowed.first() { picked.push(first); } }
    (picked, "heuristic-router".into())
}

fn has_word_boundary(haystack: &str, needle: &str) -> bool {
    let (bytes, mut start) = (haystack.as_bytes(), 0);
    while let Some(pos) = haystack[start..].find(needle) {
        let (abs, end) = (start + pos, start + pos + needle.len());
        if (abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric()) && (end == bytes.len() || !bytes[end].is_ascii_alphanumeric()) { return true; }
        start = abs + 1;
    }
    false
}
