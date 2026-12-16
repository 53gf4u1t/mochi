use crate::{ext_router::{ExtensionKind, ExtensionsStore, RouteSubject}, fs_util::{load_json_or_default, save_json_atomic}};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, path::{Path, PathBuf}};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerSpec {
    #[serde(default)] pub command: Option<String>, #[serde(default)] pub args: Vec<String>,
    #[serde(default)] pub env: BTreeMap<String, String>, #[serde(default)] pub url: Option<String>, #[serde(default)] pub headers: BTreeMap<String, String>,
}
impl McpServerSpec {
    pub fn fingerprint(&self) -> String { blake3::hash(serde_json::to_string(self).unwrap_or_default().as_bytes()).to_hex().to_string() }
    pub fn display_target(&self) -> String {
        if let Some(cmd) = &self.command { if self.args.is_empty() { cmd.clone() } else { format!("{cmd} {}", self.args.join(" ")) } }
        else { self.url.clone().unwrap_or_else(|| "<unconfigured>".into()) }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpConfigFile { #[serde(default, rename = "mcpServers")] pub mcp_servers: BTreeMap<String, McpServerSpec> }
#[derive(Debug, Clone)]
pub struct DiscoveredMcp { pub name: String, pub spec: McpServerSpec, pub source: String, pub trusted: bool }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMcpTool { pub name: String, pub description: String, pub input_schema: Value, pub read_only_hint: Option<bool>, pub destructive_hint: Option<bool> }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMcpResource { pub uri: String, pub name: String, pub description: String, pub mime_type: Option<String> }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CachedMcpServer { #[serde(default)] pub tools: Vec<CachedMcpTool>, #[serde(default)] pub resources: Vec<CachedMcpResource>, #[serde(default)] pub cached_at: u64 }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpSchemaCache { #[serde(default)] pub servers: BTreeMap<String, CachedMcpServer> }

impl McpSchemaCache {
    pub fn path_in(data_dir: &Path) -> PathBuf { data_dir.join("cache").join("mcp_schemas.json") }
    pub fn load(data_dir: &Path) -> Self { load_json_or_default(&Self::path_in(data_dir)) }
    pub fn save(&self, data_dir: &Path) -> Result<()> { save_json_atomic(&Self::path_in(data_dir), self) }
}

pub fn load_mcp_file(path: &Path) -> McpConfigFile { load_json_or_default(path) }
pub fn save_mcp_file(path: &Path, cfg: &McpConfigFile) -> Result<()> { save_json_atomic(path, cfg) }

pub fn discover_mcp_servers(workspace: &Path, config_dir: &Path, data_dir: &Path, store: &ExtensionsStore, trusted_project: &[String]) -> Vec<DiscoveredMcp> {
    let (mut map, sync_manifest) = (BTreeMap::new(), crate::ext_store::load_sync_manifest(data_dir));
    for p in store.plugins.values().filter(|p| p.enabled) {
        for base in [crate::ext_store::extensions_plugins_dir(data_dir).join(&p.name), data_dir.join("plugins").join(&p.name)] {
            for (k, spec) in load_mcp_file(&base.join(".mcp.json")).mcp_servers {
                map.entry(k.clone()).or_insert(DiscoveredMcp { name: k, spec, source: format!("plugin:{}", p.name), trusted: true });
            }
        }
    }
    for (k, spec) in load_mcp_file(&config_dir.join("mcp.json")).mcp_servers { map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: "user".into(), trusted: true }); }
    for (k, spec) in load_mcp_file(&crate::ext_store::extensions_mcp_path(data_dir)).mcp_servers {
        let src = match sync_manifest.entries.get(&format!("mcp:{k}")) { Some(r) if r.customized => "adapted", Some(_) => "synced", None => "mochi" };
        map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: src.into(), trusted: true });
    }
    for (k, spec) in load_mcp_file(&workspace.join(".mcp.json")).mcp_servers {
        let trusted = trusted_project.contains(&k);
        map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: "project".into(), trusted });
    }
    map.into_values().collect()
}

pub fn expand_env(raw: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(raw.len()), raw);
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let Some(j) = after.find('}') else { out.push_str(&rest[i..]); return out; };
        let (var, def) = after[..j].split_once(":-").unwrap_or((&after[..j], ""));
        out.push_str(&std::env::var(var).unwrap_or_else(|_| def.to_string()));
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    out
}

pub fn is_tool_read_only(t: &CachedMcpTool) -> bool { t.read_only_hint == Some(true) && t.destructive_hint != Some(true) }

pub fn mcp_route_subject(name: &str, cached: Option<&CachedMcpServer>) -> RouteSubject {
    let tools = cached.map(|c| c.tools.as_slice()).unwrap_or(&[]);
    let (all_ro, any_ro) = (!tools.is_empty() && tools.iter().all(is_tool_read_only), tools.iter().any(is_tool_read_only));
    let summary = if tools.is_empty() { format!("MCP server '{name}' (unprobed)") } else {
        tools.iter().take(12).map(|t| format!("{} ({})", t.name, t.description.chars().take(60).collect::<String>())).collect::<Vec<_>>().join("; ")
    };
    RouteSubject { name: name.into(), description: summary.clone(), kind: ExtensionKind::Mcp, manifest_agents: None, allows_write: !all_ro, has_code_or_shell: true, is_read_only_mcp: Some(any_ro), tool_summary: summary }
}
