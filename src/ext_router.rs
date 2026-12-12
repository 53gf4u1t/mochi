use std::{collections::BTreeMap, fs, path::{Path, PathBuf}};
use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use crate::config::{DeciderKind, UserSettings};

pub const DECIDER_ROUTE_THRESHOLD: f32 = 0.55;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole { Orchestrator, Specifier, Executor, FactAgent }

impl AgentRole {
    pub const ALL: [AgentRole; 4] = [Self::Orchestrator, Self::Specifier, Self::Executor, Self::FactAgent];
    pub fn key(self) -> &'static str {
        match self { Self::Orchestrator => "orchestrator", Self::Specifier => "specifier", Self::Executor => "executor", Self::FactAgent => "fact_agent" }
    }
    pub fn badge(self) -> &'static str {
        match self { Self::Orchestrator => "Orch", Self::Specifier => "Spec", Self::Executor => "Exec", Self::FactAgent => "Fact" }
    }
    pub fn parse_one(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "orchestrator" | "orch" => Some(Self::Orchestrator),
            "specifier" | "spec" => Some(Self::Specifier),
            "executor" | "exec" => Some(Self::Executor),
            "fact_agent" | "fact" | "project_fact" | "qa" => Some(Self::FactAgent),
            _ => None,
        }
    }
    pub fn parse_csv(raw: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let role = Self::parse_one(tok)
                .ok_or_else(|| anyhow::anyhow!("unknown agent role '{tok}' (use orchestrator,specifier,executor,fact_agent)"))?;
            if !out.contains(&role) { out.push(role); }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionKind { Skill, Mcp }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionRoute {
    #[serde(default = "default_true")] pub enabled: bool,
    #[serde(default)] pub agents: Vec<AgentRole>,
    #[serde(default)] pub rationale: String,
    #[serde(default)] pub locked: bool,
    #[serde(default = "default_user_source")] pub source: String,
}
fn default_true() -> bool { true }
fn default_user_source() -> String { "user".into() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplaceEntry { pub name: String, pub source: String }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginRecord {
    pub name: String,
    #[serde(default)] pub version: String,
    #[serde(default)] pub description: String,
    #[serde(default = "default_true")] pub enabled: bool,
    pub source: String,
    #[serde(default)] pub skills: Vec<String>,
    #[serde(default)] pub mcps: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtensionsStore {
    #[serde(default)] pub skills: BTreeMap<String, ExtensionRoute>,
    #[serde(default)] pub mcps: BTreeMap<String, ExtensionRoute>,
    #[serde(default)] pub plugins: BTreeMap<String, PluginRecord>,
    #[serde(default)] pub marketplaces: Vec<MarketplaceEntry>,
}

impl ExtensionsStore {
    pub fn path_in(config_dir: &Path) -> PathBuf { config_dir.join("extensions.json") }
    pub fn load_from(path: &Path) -> Self {
        fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path).with_context(|| format!("saving {}", path.display()))
    }
    pub fn is_enabled_for(&self, kind: ExtensionKind, name: &str, role: AgentRole) -> bool {
        let map = match kind { ExtensionKind::Skill => &self.skills, ExtensionKind::Mcp => &self.mcps };
        match map.get(name) {
            Some(r) => r.enabled && r.agents.contains(&role),
            None => matches!(role, AgentRole::Specifier | AgentRole::Executor),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RouteSubject {
    pub name: String,
    pub description: String,
    pub kind: ExtensionKind,
    pub manifest_agents: Option<Vec<AgentRole>>,
    pub allows_write: bool,
    pub has_code_or_shell: bool,
    pub is_read_only_mcp: Option<bool>,
    pub tool_summary: String,
}

/// Hard capability matrix (Tier 2): Orchestrator is strictly code-blind; FactAgent is strictly read-only.
pub fn permitted_roles(s: &RouteSubject) -> Vec<AgentRole> {
    let mut roles = Vec::new();
    let mcp_ro = s.is_read_only_mcp.unwrap_or(!s.allows_write);
    if s.kind == ExtensionKind::Skill && !s.has_code_or_shell && !s.allows_write {
        roles.push(AgentRole::Orchestrator);
    }
    if (s.kind == ExtensionKind::Skill && !s.allows_write) || (s.kind == ExtensionKind::Mcp && mcp_ro) {
        roles.push(AgentRole::FactAgent);
    }
    roles.push(AgentRole::Specifier);
    roles.push(AgentRole::Executor);
    roles
}

/// 3-tier automatic multi-agent router: (1) manifest/locked hint -> (2) safety matrix -> (3) Decider/LLM/heuristic.
pub async fn auto_route(
    subject: &RouteSubject, existing: Option<&ExtensionRoute>, source: &str,
    settings: &UserSettings, decisions_endpoint: Option<&str>,
) -> ExtensionRoute {
    if let Some(prev) = existing.filter(|r| r.locked) { return prev.clone(); }
    let allowed = permitted_roles(subject);
    if let Some(hint) = &subject.manifest_agents {
        let picked: Vec<AgentRole> = hint.iter().copied().filter(|r| allowed.contains(r)).collect();
        if !picked.is_empty() {
            return ExtensionRoute {
                enabled: existing.map(|r| r.enabled).unwrap_or(true),
                agents: picked, rationale: "manifest mochi_agents hint".into(),
                locked: false, source: source.into(),
            };
        }
    }
    let mut remote = None;
    for (prov, key) in settings.active_providers() {
        let ep = decisions_endpoint.or_else(|| Some(UserSettings::decisions_endpoint_for(&prov)));
        if let Some(res) = classify_remote(subject, &allowed, settings, &prov, &key, ep).await { remote = Some(res); break; }
    }
    let (agents, rationale) = remote.unwrap_or_else(|| classify_heuristic(subject, &allowed));
    ExtensionRoute {
        enabled: existing.map(|r| r.enabled).unwrap_or(true),
        agents: if agents.is_empty() { vec![AgentRole::Executor] } else { agents },
        rationale, locked: false, source: source.into(),
    }
}

async fn classify_remote(
    s: &RouteSubject, allowed: &[AgentRole], settings: &UserSettings, prov: &str, api_key: &str, endpoint: Option<&str>,
) -> Option<(Vec<AgentRole>, String)> {
    let http = Client::new();
    let slug: String = s.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '-' }).take(48).collect();
    let sid = format!("mochi:global:ext:ext_router:{}", if slug.is_empty() { "ext" } else { &slug });
    let ck = crate::llm::compact_cache_key(&sid);
    let model = crate::provider_chain::map_model_for_provider(&settings.decider_model, prov);
    let state = format!("Extension: {} ({:?})\nDescription: {}\nTools/Notes: {}", s.name, s.kind, s.description, s.tool_summary);
    if settings.decider_kind == DeciderKind::Decision {
        let mut questions = Map::new();
        for &r in allowed {
            questions.insert(r.key().into(), json!({
                "type": "noul", "instructions": role_prompt(r),
                "criteria": { "true": "Clearly useful for this agent's role", "false": "Not relevant or inappropriate for this agent" }
            }));
        }
        let resp = http.post(endpoint.unwrap_or_else(|| UserSettings::decisions_endpoint_for(prov))).bearer_auth(api_key)
            .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi").header("X-Title", "Mochi").header("x-session-id", &sid)
            .json(&json!({ "model": model, "state": state, "questions": questions }))
            .send().await.ok()?;
        if resp.status().is_success() {
            let v: Value = resp.json().await.ok()?;
            let (mut picked, mut scores) = (Vec::new(), Vec::new());
            for &r in allowed {
                let p = v.pointer(&format!("/answers/{}/noul", r.key()))
                    .or_else(|| v.pointer(&format!("/results/{}/probabilities/true", r.key())))
                    .or_else(|| v.pointer(&format!("/answers/{}/probabilities/true", r.key())))
                    .or_else(|| v.pointer(&format!("/questions/{}/true", r.key())))
                    .and_then(Value::as_f64).map(|x| x as f32).unwrap_or(0.0);
                scores.push(format!("{}={:.2}", r.badge(), p));
                if p >= DECIDER_ROUTE_THRESHOLD { picked.push(r); }
            }
            if !picked.is_empty() { return Some((picked, format!("decider({})", scores.join(", ")))); }
        }
    }
    let role_list = allowed.iter().map(|r| r.key()).collect::<Vec<_>>().join(", ");
    let prompt = format!("Pick Mochi agent roles for this extension. Allowed: [{role_list}]. Return ONLY JSON {{\"agents\":[...],\"rationale\":\"...\"}}.\n{state}");
    let resp = http.post(UserSettings::responses_endpoint_for(prov)).bearer_auth(api_key)
        .header("HTTP-Referer", "https://github.com/53gf4u1t/mochi").header("X-Title", "Mochi").header("x-session-id", &sid)
        .json(&json!({ "model": model, "input": prompt, "max_output_tokens": 180, "prompt_cache_key": ck })).send().await.ok()?;
    if !resp.status().is_success() { return None; }
    let v: Value = resp.json().await.ok()?;
    let txt = v.pointer("/output/0/content/0/text").and_then(Value::as_str).unwrap_or("");
    let parsed: Value = serde_json::from_str(&txt[txt.find('{')?..=txt.rfind('}')?]).ok()?;
    let picked: Vec<AgentRole> = parsed.get("agents")?.as_array()?.iter()
        .filter_map(|x| x.as_str().and_then(AgentRole::parse_one)).filter(|r| allowed.contains(r)).collect();
    if picked.is_empty() { return None; }
    Some((picked, parsed.get("rationale").and_then(Value::as_str).unwrap_or("llm-router").into()))
}

fn role_prompt(r: AgentRole) -> &'static str {
    match r {
        AgentRole::Orchestrator => "Should the code-blind user-facing Orchestrator (requirements, UX, design alignment) use this skill?",
        AgentRole::FactAgent => "Should ProjectFactAgent (read-only workspace/probes analyst with scratchpad-only bash and web research) use this extension?",
        AgentRole::Specifier => "Should the Specifier (writing verification Probes, inspecting code/specs/issues) use this extension?",
        AgentRole::Executor => "Should the Executor (implementing code/deliverables, running builds/tools) use this extension?",
    }
}

pub fn classify_heuristic(s: &RouteSubject, allowed: &[AgentRole]) -> (Vec<AgentRole>, String) {
    let text = format!("{} {} {}", s.name, s.description, s.tool_summary).to_ascii_lowercase();
    let mut picked = Vec::new();
    let has = |ks: &[&str]| ks.iter().any(|k| text.contains(k));
    if allowed.contains(&AgentRole::Orchestrator) && has(&["ux", "design", "interview", "product", "brainstorm", "writing", "copy", "align", "spec", "prompt"]) {
        picked.push(AgentRole::Orchestrator);
    }
    if allowed.contains(&AgentRole::FactAgent) && (s.kind == ExtensionKind::Mcp || has(&["doc", "docs", "read", "search", "query", "lookup", "inspect", "status", "schema", "api", "issue", "repo"])) {
        picked.push(AgentRole::FactAgent);
    }
    if allowed.contains(&AgentRole::Specifier) && has(&["test", "probe", "verify", "spec", "lint", "audit", "review", "issue", "linear", "jira", "github", "design", "schema", "doc", "api", "sql", "db"]) {
        picked.push(AgentRole::Specifier);
    }
    if allowed.contains(&AgentRole::Executor) && (!picked.contains(&AgentRole::Orchestrator) || s.allows_write || s.has_code_or_shell || has(&["code", "build", "deploy", "git", "rust", "python", "ts", "js", "react", "sql", "db", "cli", "tool", "edit", "write", "refactor", "fix"])) {
        picked.push(AgentRole::Executor);
    }
    if picked.is_empty() {
        if allowed.contains(&AgentRole::Executor) { picked.push(AgentRole::Executor); }
        else if let Some(&first) = allowed.first() { picked.push(first); }
    }
    (picked, "heuristic-router".into())
}
