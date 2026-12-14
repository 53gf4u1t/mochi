use std::{collections::BTreeMap, fs, path::{Path, PathBuf}};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use crate::{
    ext_router::{ExtensionKind, ExtensionsStore, RouteSubject},
    openai_types::ToolDefinition,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerSpec {
    #[serde(default)] pub command: Option<String>,
    #[serde(default)] pub args: Vec<String>,
    #[serde(default)] pub env: BTreeMap<String, String>,
    #[serde(default)] pub url: Option<String>,
    #[serde(default)] pub headers: BTreeMap<String, String>,
}

impl McpServerSpec {
    /// Deterministic blake3 fingerprint of command/args/env/url/headers for `confirm_new_mcps`.
    pub fn fingerprint(&self) -> String {
        let canonical = serde_json::to_string(self).unwrap_or_default();
        blake3::hash(canonical.as_bytes()).to_hex().to_string()
    }

    pub fn display_target(&self) -> String {
        if let Some(cmd) = &self.command {
            if self.args.is_empty() {
                cmd.clone()
            } else {
                format!("{cmd} {}", self.args.join(" "))
            }
        } else if let Some(url) = &self.url {
            url.clone()
        } else {
            "<unconfigured>".into()
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpConfigFile {
    #[serde(default, rename = "mcpServers")]
    pub mcp_servers: BTreeMap<String, McpServerSpec>,
}

#[derive(Debug, Clone)]
pub struct DiscoveredMcp {
    pub name: String,
    pub spec: McpServerSpec,
    pub source: String,
    pub trusted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMcpTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    pub read_only_hint: Option<bool>,
    pub destructive_hint: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMcpResource {
    pub uri: String,
    pub name: String,
    pub description: String,
    pub mime_type: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CachedMcpServer {
    #[serde(default)] pub tools: Vec<CachedMcpTool>,
    #[serde(default)] pub resources: Vec<CachedMcpResource>,
    #[serde(default)] pub cached_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpSchemaCache {
    #[serde(default)] pub servers: BTreeMap<String, CachedMcpServer>,
}

impl McpSchemaCache {
    pub fn path_in(data_dir: &Path) -> PathBuf { data_dir.join("cache").join("mcp_schemas.json") }
    pub fn load(data_dir: &Path) -> Self {
        fs::read_to_string(Self::path_in(data_dir)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }
    pub fn save(&self, data_dir: &Path) -> Result<()> {
        crate::fs_util::atomic_write(Self::path_in(data_dir), serde_json::to_string_pretty(self)?)
    }
}

pub fn load_mcp_file(path: &Path) -> McpConfigFile {
    fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

pub fn save_mcp_file(path: &Path, cfg: &McpConfigFile) -> Result<()> {
    crate::fs_util::atomic_write(path, serde_json::to_string_pretty(cfg)?)
}

pub fn discover_mcp_servers(
    workspace: &Path, config_dir: &Path, data_dir: &Path, store: &ExtensionsStore, trusted_project: &[String],
) -> Vec<DiscoveredMcp> {
    let mut map: BTreeMap<String, DiscoveredMcp> = BTreeMap::new();
    let sync_manifest = crate::ext_store::load_sync_manifest(data_dir);
    for p in store.plugins.values().filter(|p| p.enabled) {
        for base in [
            crate::ext_store::extensions_plugins_dir(data_dir).join(&p.name),
            data_dir.join("plugins").join(&p.name),
        ] {
            for (k, spec) in load_mcp_file(&base.join(".mcp.json")).mcp_servers {
                map.entry(k.clone()).or_insert(DiscoveredMcp {
                    name: k,
                    spec,
                    source: format!("plugin:{}", p.name),
                    trusted: true,
                });
            }
        }
    }
    for (k, spec) in load_mcp_file(&config_dir.join("mcp.json")).mcp_servers {
        map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: "user".into(), trusted: true });
    }
    for (k, spec) in load_mcp_file(&crate::ext_store::extensions_mcp_path(data_dir)).mcp_servers {
        let src = match sync_manifest.entries.get(&format!("mcp:{k}")) {
            Some(r) if r.customized => "adapted".into(),
            Some(_) => "synced".into(),
            None => "mochi".into(),
        };
        map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: src, trusted: true });
    }
    for (k, spec) in load_mcp_file(&workspace.join(".mcp.json")).mcp_servers {
        let trusted = trusted_project.contains(&k);
        map.insert(k.clone(), DiscoveredMcp { name: k, spec, source: "project".into(), trusted });
    }
    map.into_values().collect()
}

pub fn expand_env(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        if let Some(j) = after.find('}') {
            let (var, def) = after[..j].split_once(":-").unwrap_or((&after[..j], ""));
            out.push_str(&std::env::var(var).unwrap_or_else(|_| def.to_string()));
            rest = &after[j + 1..];
        } else { out.push_str(&rest[i..]); return out; }
    }
    out.push_str(rest);
    out
}

/// Fail-closed read-only check for `FactAgent`: an MCP tool is considered read-only ONLY when
/// explicitly annotated `readOnlyHint: true` (and not `destructiveHint: true`). Unannotated tools
/// default to potentially mutating so tools like `bash`, `sql`, or `send_email` cannot bypass the guard.
pub fn is_tool_read_only(t: &CachedMcpTool) -> bool {
    t.read_only_hint == Some(true) && t.destructive_hint != Some(true)
}

pub fn mcp_route_subject(name: &str, cached: Option<&CachedMcpServer>) -> RouteSubject {
    let tools = cached.map(|c| c.tools.as_slice()).unwrap_or(&[]);
    let all_ro = !tools.is_empty() && tools.iter().all(is_tool_read_only);
    let any_ro = tools.iter().any(is_tool_read_only);
    let summary = if tools.is_empty() { format!("MCP server '{name}' (unprobed)") } else {
        tools.iter().take(12).map(|t| format!("{} ({})", t.name, t.description.chars().take(60).collect::<String>())).collect::<Vec<_>>().join("; ")
    };
    RouteSubject {
        name: name.into(), description: summary.clone(), kind: ExtensionKind::Mcp,
        manifest_agents: None, allows_write: !all_ro, has_code_or_shell: true,
        is_read_only_mcp: Some(any_ro), tool_summary: summary,
    }
}

pub fn mcp_tool_defs() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "mcp_call", "Invoke a tool exposed by an available MCP server.",
            json!({
                "type": "object",
                "properties": {
                    "server": { "type": "string", "description": "MCP server name" },
                    "tool": { "type": "string", "description": "Tool name on that server" },
                    "arguments_json": { "type": "string", "description": "JSON object string of tool arguments" }
                },
                "required": ["server", "tool", "arguments_json"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "mcp_read_resource", "Read a resource URI exposed by an available MCP server.",
            json!({
                "type": "object",
                "properties": {
                    "server": { "type": "string", "description": "MCP server name" },
                    "uri": { "type": "string", "description": "Resource URI from the MCP index" }
                },
                "required": ["server", "uri"],
                "additionalProperties": false
            }),
        ),
    ]
}
