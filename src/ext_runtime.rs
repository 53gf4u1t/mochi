use crate::{
    config::{MochiConfig, UserSettings}, ext_router::{AgentRole, ExtensionKind, ExtensionsStore},
    ext_store::{format_task_extension_hints, search_extensions_fts_batch}, mcp_client::McpManager,
    sandbox::PermissionApprover, session::SessionStore,
    skills::{discover_skills_in, exec_read_skill_for_role_typed, format_skills_index_cli},
};
use serde_json::Value;
use std::{path::{Path, PathBuf}, sync::Arc};

#[derive(Clone)]
pub struct AgentExtensions {
    pub role: AgentRole, workspace: PathBuf, data_dir: PathBuf, conv_ephemeral: Option<PathBuf>,
    store: ExtensionsStore, mcp: Arc<McpManager>,
}

impl AgentExtensions {
    pub fn load_for_config(cfg: &MochiConfig, role: AgentRole) -> Self { Self::load_for_config_with_approver(cfg, role, None) }
    pub fn load_for_config_with_approver(cfg: &MochiConfig, role: AgentRole, approver: Option<Arc<dyn PermissionApprover>>) -> Self {
        let (config_dir, data_dir, es) = (UserSettings::config_dir(), cfg.resolved_data_dir(), &cfg.extensions_settings);
        let has_sync = es.sync_user_agents_skills || es.sync_project_shared_skills || es.sync_project_mcp || es.sync_external_plugins
            || !es.custom_discovery_dirs.is_empty() || crate::ext_store::extensions_root(&data_dir).join(".mochi-sync.json").is_file();
        if has_sync { let _ = crate::ext_store::sync_shared_extensions(&cfg.workspace_dir, &data_dir, es); }
        let trusted = SessionStore::from_project_data_dir(&cfg.project_data_dir)
            .and_then(|s| cfg.project_id.as_deref().and_then(|pid| s.load_project(pid).ok())).map(|p| p.trusted_mcp_servers).unwrap_or_default();
        Self::load_inner(&cfg.workspace_dir, &config_dir, &data_dir, Some(&cfg.ephemeral_extensions_dir()), &trusted, role, es.confirm_new_mcps, approver, Some(&cfg.tool_outputs_dir()))
    }
    pub fn load(workspace: &Path, config_dir: &Path, data_dir: &Path, trusted: &[String], role: AgentRole) -> Self {
        Self::load_with_options(workspace, config_dir, data_dir, None, trusted, role, false, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        workspace: &Path, config_dir: &Path, data_dir: &Path, conv_ephemeral: Option<&Path>,
        trusted: &[String], role: AgentRole, confirm_new_mcps: bool, approver: Option<Arc<dyn PermissionApprover>>,
    ) -> Self {
        Self::load_inner(workspace, config_dir, data_dir, conv_ephemeral, trusted, role, confirm_new_mcps, approver, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn load_inner(
        workspace: &Path, config_dir: &Path, data_dir: &Path, conv_ephemeral: Option<&Path>,
        trusted: &[String], role: AgentRole, confirm_new_mcps: bool, approver: Option<Arc<dyn PermissionApprover>>,
        spill_dir: Option<&Path>,
    ) -> Self {
        let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(config_dir));
        let mut mgr = McpManager::new(workspace.to_path_buf(), config_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), trusted).with_confirm_new_mcps(confirm_new_mcps, approver);
        if let Some(sd) = spill_dir { mgr = mgr.with_tool_outputs_dir(sd); }
        Self { role, workspace: workspace.to_path_buf(), data_dir: data_dir.to_path_buf(), conv_ephemeral: conv_ephemeral.map(Path::to_path_buf), store, mcp: Arc::new(mgr) }
    }
    pub fn task_hints(&self, task_text: &str) -> String { format_task_extension_hints(&self.workspace, &self.data_dir, self.conv_ephemeral.as_deref(), &self.store, self.role, task_text, 5) }
    pub async fn augment_for_bash(&self, mut instructions: String) -> String {
        if !instructions.contains("mochi ext search") { instructions.push_str(format_skills_index_cli()); }
        instructions.push_str(&self.mcp.format_index_for(self.role).await);
        instructions
    }
    #[cfg(any(test, feature = "test-support"))]
    pub async fn try_handle_call(&self, name: &str, args_str: &str) -> Option<String> {
        self.try_handle_call_typed(name, args_str).await.map(|(_, s)| s)
    }
    pub async fn try_handle_call_typed(&self, name: &str, args_str: &str) -> Option<(bool, String)> {
        let args: Value = serde_json::from_str(args_str).unwrap_or(Value::Null);
        let s = |k| args.get(k).and_then(Value::as_str).unwrap_or("");
        match name {
            "search_extensions" => {
                let queries: Vec<String> = args.get("queries").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default();
                let (hits, total) = search_extensions_fts_batch(&self.workspace, &self.data_dir, self.conv_ephemeral.as_deref(), &self.store, Some(self.role), &queries, 15).unwrap_or_default();
                if hits.is_empty() { return Some((true, if total == 0 && !self.mcp.has_servers_for(self.role).await { "0 extensions installed.".into() } else { format!("0/{total} matched.") })); }
                Some((true, hits.into_iter().map(|h| format!("- [{} · {}] `{}`: {}", h.kind, h.scope, h.name, h.description)).collect::<Vec<_>>().join("\n")))
            }
            "read_skill" => {
                let (sname, live) = (s("name"), discover_skills_in(&self.workspace, &self.data_dir, self.conv_ephemeral.as_deref(), &self.store));
                if !live.iter().any(|sk| self.store.is_enabled_for(ExtensionKind::Skill, &sk.name, self.role)) { return Some((true, "0 skills installed.".into())); }
                if !self.store.is_enabled_for(ExtensionKind::Skill, sname, self.role) { return Some((false, format!("Error: skill '{sname}' is not enabled for {}.", self.role.key()))); }
                Some(exec_read_skill_for_role_typed(&live, Some(self.role), sname, args.get("file").and_then(Value::as_str)))
            }
            "mcp_call" => {
                let parsed = serde_json::from_str(args.get("arguments_json").and_then(Value::as_str).unwrap_or("{}")).unwrap_or_else(|_| Value::Object(Default::default()));
                Some(self.mcp.call_tool_typed(s("server"), s("tool"), parsed, self.role).await)
            }
            "mcp_read_resource" => Some(self.mcp.read_resource_typed(s("server"), s("uri"), self.role).await),
            _ => None,
        }
    }
}
