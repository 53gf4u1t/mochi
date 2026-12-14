use std::{path::Path, sync::Arc};
use serde_json::Value;
use crate::{
    config::{MochiConfig, UserSettings},
    ext_router::{AgentRole, ExtensionKind, ExtensionsStore},
    mcp_client::McpManager,
    mcp_config::mcp_tool_defs,
    openai_types::ToolDefinition,
    session::SessionStore,
    skills::{SkillEntry, discover_skills, exec_read_skill, format_skills_index_for, read_skill_tool_def},
};

/// Unified per-agent runtime view over Skills + MCP (shared across Companion, FactAgent, Specifier, Executor).
#[derive(Clone)]
pub struct AgentExtensions {
    pub role: AgentRole,
    skills: Vec<SkillEntry>,
    store: ExtensionsStore,
    mcp: Arc<McpManager>,
}

impl AgentExtensions {
    pub fn load_for_config(cfg: &MochiConfig, role: AgentRole) -> Self {
        let config_dir = UserSettings::config_dir();
        let data_dir = SessionStore::from_project_data_dir(&cfg.project_data_dir)
            .map(|s| s.data_dir)
            .unwrap_or_else(UserSettings::data_dir);
        let trusted = SessionStore::from_project_data_dir(&cfg.project_data_dir)
            .and_then(|s| cfg.project_id.as_deref().and_then(|pid| s.load_project(pid).ok()))
            .map(|p| p.trusted_mcp_servers)
            .unwrap_or_default();
        Self::load(&cfg.workspace_dir, &config_dir, &data_dir, &trusted, role)
    }

    pub fn load(workspace: &Path, config_dir: &Path, data_dir: &Path, trusted: &[String], role: AgentRole) -> Self {
        let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(config_dir));
        let skills = discover_skills(workspace, data_dir, &store);
        let mcp = Arc::new(McpManager::new(
            workspace.to_path_buf(), config_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), trusted,
        ));
        Self { role, skills, store, mcp }
    }

    pub fn has_skills(&self) -> bool {
        self.skills.iter().any(|s| self.store.is_enabled_for(ExtensionKind::Skill, &s.name, self.role))
    }

    /// Augments shell-free agents (Companion, Phase-1 Specifier) with native `read_skill`/`mcp_*` tools.
    pub async fn augment(&self, mut instructions: String, mut tools: Vec<ToolDefinition>) -> (String, Vec<ToolDefinition>) {
        instructions.push_str(&format_skills_index_for(&self.skills, &self.store, self.role, false));
        instructions.push_str(&self.mcp.format_index_for(self.role, false).await);
        if self.has_skills() { tools.push(read_skill_tool_def()); }
        if self.mcp.has_servers_for(self.role).await { tools.extend(mcp_tool_defs()); }
        (instructions, tools)
    }

    /// Augments `bash`-equipped agents via Mochi CLI (`mochi skill read`, `mochi mcp call/read`),
    /// adding zero extra LLM tool schemas while routing calls through the authenticated session bridge.
    pub async fn augment_for_bash(&self, mut instructions: String) -> String {
        instructions.push_str(&format_skills_index_for(&self.skills, &self.store, self.role, true));
        instructions.push_str(&self.mcp.format_index_for(self.role, true).await);
        instructions
    }

    pub async fn try_handle_call(&self, name: &str, args_str: &str) -> Option<String> {
        let args: Value = serde_json::from_str(args_str).unwrap_or(Value::Null);
        match name {
            "read_skill" => {
                let sname = args.get("name").and_then(Value::as_str).unwrap_or("");
                if !self.store.is_enabled_for(ExtensionKind::Skill, sname, self.role) {
                    return Some(format!("Error: skill '{sname}' is not enabled for {}.", self.role.key()));
                }
                Some(exec_read_skill(&self.skills, sname, args.get("file").and_then(Value::as_str)))
            }
            "mcp_call" => {
                let server = args.get("server").and_then(Value::as_str).unwrap_or("");
                let tool = args.get("tool").and_then(Value::as_str).unwrap_or("");
                let raw = args.get("arguments_json").and_then(Value::as_str).unwrap_or("{}");
                let parsed: Value = serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Default::default()));
                Some(self.mcp.call_tool(server, tool, parsed, self.role).await)
            }
            "mcp_read_resource" => {
                let server = args.get("server").and_then(Value::as_str).unwrap_or("");
                let uri = args.get("uri").and_then(Value::as_str).unwrap_or("");
                Some(self.mcp.read_resource(server, uri, self.role).await)
            }
            _ => None,
        }
    }
}
