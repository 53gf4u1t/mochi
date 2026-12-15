use std::{path::{Path, PathBuf}, sync::Arc};
use serde_json::Value;
use crate::{
    config::{MochiConfig, UserSettings},
    ext_router::{AgentRole, ExtensionKind, ExtensionsStore},
    ext_store::{format_task_extension_hints, search_extensions_fts},
    mcp_client::McpManager,
    mcp_config::mcp_tool_defs,
    openai_types::ToolDefinition,
    sandbox::PermissionApprover,
    session::SessionStore,
    skills::{
        SkillEntry, discover_skills_in, exec_read_skill_for_role, format_skills_index_for,
        read_skill_tool_def, search_extensions_tool_def,
    },
};

/// Unified per-agent runtime view over Skills + MCP + Plugins (single universal FTS5 discovery path).
#[derive(Clone)]
pub struct AgentExtensions {
    pub role: AgentRole,
    workspace: PathBuf,
    data_dir: PathBuf,
    conv_ephemeral: Option<PathBuf>,
    skills: Vec<SkillEntry>,
    store: ExtensionsStore,
    mcp: Arc<McpManager>,
}

impl AgentExtensions {
    pub fn load_for_config(cfg: &MochiConfig, role: AgentRole) -> Self {
        Self::load_for_config_with_approver(cfg, role, None)
    }

    pub fn load_for_config_with_approver(
        cfg: &MochiConfig,
        role: AgentRole,
        approver: Option<Arc<dyn PermissionApprover>>,
    ) -> Self {
        let config_dir = UserSettings::config_dir();
        let data_dir = cfg.resolved_data_dir();
        let es = &cfg.extensions_settings;
        let has_shared_sync = es.sync_user_agents_skills
            || es.sync_project_shared_skills
            || es.sync_project_mcp
            || es.sync_external_plugins
            || !es.custom_discovery_dirs.is_empty()
            || crate::ext_store::extensions_root(&data_dir).join(".sync_manifest.json").is_file();
        if has_shared_sync {
            let _ = crate::ext_store::sync_shared_extensions(
                &cfg.workspace_dir,
                &data_dir,
                Some(&config_dir),
                es,
            );
        }
        let trusted = SessionStore::from_project_data_dir(&cfg.project_data_dir)
            .and_then(|s| cfg.project_id.as_deref().and_then(|pid| s.load_project(pid).ok()))
            .map(|p| p.trusted_mcp_servers)
            .unwrap_or_default();
        let conv_eph = Some(cfg.ephemeral_extensions_dir());
        Self::load_with_options(
            &cfg.workspace_dir,
            &config_dir,
            &data_dir,
            conv_eph.as_deref(),
            &trusted,
            role,
            cfg.extensions_settings.confirm_new_mcps,
            approver,
        )
    }

    pub fn load(workspace: &Path, config_dir: &Path, data_dir: &Path, trusted: &[String], role: AgentRole) -> Self {
        Self::load_with_options(workspace, config_dir, data_dir, None, trusted, role, false, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        workspace: &Path,
        config_dir: &Path,
        data_dir: &Path,
        conv_ephemeral: Option<&Path>,
        trusted: &[String],
        role: AgentRole,
        confirm_new_mcps: bool,
        approver: Option<Arc<dyn PermissionApprover>>,
    ) -> Self {
        let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(config_dir));
        let skills = discover_skills_in(workspace, data_dir, conv_ephemeral, &store);
        let mcp = Arc::new(
            McpManager::new(
                workspace.to_path_buf(), config_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), trusted,
            )
            .with_confirm_new_mcps(confirm_new_mcps, approver),
        );
        Self {
            role,
            workspace: workspace.to_path_buf(),
            data_dir: data_dir.to_path_buf(),
            conv_ephemeral: conv_ephemeral.map(Path::to_path_buf),
            skills,
            store,
            mcp,
        }
    }

    pub fn has_skills(&self) -> bool {
        self.skills.iter().any(|s| self.store.is_enabled_for(ExtensionKind::Skill, &s.name, self.role))
    }

    /// Chronological, KV-cache-safe FTS5 extension hint block for an opening task/message.
    pub fn task_hints(&self, task_text: &str) -> String {
        format_task_extension_hints(
            &self.workspace,
            &self.data_dir,
            self.conv_ephemeral.as_deref(),
            &self.store,
            self.role,
            task_text,
            5,
        )
    }

    /// Augments shell-free agents (Companion, Phase-1 Specifier) with static FTS5 search instructions
    /// and native `search_extensions`/`read_skill`/`mcp_*` tools (zero fluctuating skill dumps).
    /// For Phase-1 Specifier, omits `search_extensions`/`read_skill` when zero extensions are installed
    /// so fresh/empty workspaces never trigger pointless Turn-1 extension-search bursts.
    pub async fn augment(&self, mut instructions: String, mut tools: Vec<ToolDefinition>) -> (String, Vec<ToolDefinition>) {
        let has_mcp = self.mcp.has_servers_for(self.role).await;
        let expose_ext = self.role == AgentRole::Companion || self.has_skills() || has_mcp;
        if expose_ext {
            instructions.push_str(&format_skills_index_for(&self.skills, &self.store, self.role, false));
            tools.push(search_extensions_tool_def());
            tools.push(read_skill_tool_def());
        }
        instructions.push_str(&self.mcp.format_index_for(self.role, false).await);
        if has_mcp { tools.extend(mcp_tool_defs()); }
        (instructions, tools)
    }

    /// Augments `bash`-equipped agents via Mochi CLI (`mochi ext search`, `mochi skill read`, `mochi mcp call/read`),
    /// adding zero extra LLM tool schemas while routing calls through the authenticated session bridge.
    pub async fn augment_for_bash(&self, mut instructions: String) -> String {
        instructions.push_str(&format_skills_index_for(&self.skills, &self.store, self.role, true));
        instructions.push_str(&self.mcp.format_index_for(self.role, true).await);
        instructions
    }

    pub async fn try_handle_call(&self, name: &str, args_str: &str) -> Option<String> {
        let args: Value = serde_json::from_str(args_str).unwrap_or(Value::Null);
        match name {
            "search_extensions" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let hits = search_extensions_fts(
                    &self.workspace,
                    &self.data_dir,
                    self.conv_ephemeral.as_deref(),
                    &self.store,
                    Some(self.role),
                    q,
                    10,
                )
                .unwrap_or_default();
                if hits.is_empty() {
                    let live_skills = discover_skills_in(
                        &self.workspace,
                        &self.data_dir,
                        self.conv_ephemeral.as_deref(),
                        &self.store,
                    );
                    let skill_count = live_skills
                        .iter()
                        .filter(|s| self.store.is_enabled_for(ExtensionKind::Skill, &s.name, self.role))
                        .count();
                    let has_mcp = self.mcp.has_servers_for(self.role).await;
                    if skill_count == 0 && !has_mcp {
                        return Some("0 extensions are installed for your role. Proceed without calling search_extensions or read_skill.".into());
                    }
                    return Some(format!("0 of {skill_count} installed skills matched '{q}'."));
                }
                let lines: Vec<String> = hits
                    .into_iter()
                    .map(|h| format!("- [{} · {}] `{}`: {}", h.kind, h.scope, h.name, h.description))
                    .collect();
                Some(lines.join("\n"))
            }
            "read_skill" => {
                let sname = args.get("name").and_then(Value::as_str).unwrap_or("");
                let live_skills = discover_skills_in(&self.workspace, &self.data_dir, self.conv_ephemeral.as_deref(), &self.store);
                let enabled_count = live_skills
                    .iter()
                    .filter(|s| self.store.is_enabled_for(ExtensionKind::Skill, &s.name, self.role))
                    .count();
                if enabled_count == 0 {
                    return Some(format!("Error: 0 skills are installed for {}. Proceed without calling read_skill.", self.role.key()));
                }
                if !self.store.is_enabled_for(ExtensionKind::Skill, sname, self.role) {
                    return Some(format!("Error: skill '{sname}' is not enabled for {}.", self.role.key()));
                }
                Some(exec_read_skill_for_role(&live_skills, Some(self.role), sname, args.get("file").and_then(Value::as_str)))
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
