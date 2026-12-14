use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::{SystemTime, UNIX_EPOCH}};
use anyhow::{Context, Result, bail};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use rmcp::{
    ClientHandler, ErrorData as McpError, RoleClient, ServiceExt,
    model::{
        CallToolRequestParams, ClientCapabilities, ClientConfig, Implementation,
        ReadResourceRequestParams, ResourceContents,
    },
    service::{RequestContext, RunningService},
    transport::{TokioChildProcess, StreamableHttpClientTransport, streamable_http_client::StreamableHttpClientTransportConfig},
};
use serde_json::{Map, Value};
use tokio::sync::Mutex;
use crate::{
    ext_router::{AgentRole, ExtensionKind, ExtensionsStore},
    mcp_config::{
        CachedMcpResource, CachedMcpServer, CachedMcpTool, DiscoveredMcp, McpSchemaCache,
        discover_mcp_servers, expand_env, is_tool_read_only,
    },
    sandbox::{PermissionApprover, PermissionDecision, PermissionRequest},
};

const MAX_MCP_OUT_CHARS: usize = 12_000;
const MCP_RPC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Clone)]
struct MochiMcpHandler { workspace_dir: PathBuf }

#[allow(deprecated)]
impl ClientHandler for MochiMcpHandler {
    fn get_info(&self) -> ClientConfig {
        let mut caps = ClientCapabilities::default();
        caps.roots = Some(Default::default());
        ClientConfig::new(caps, Implementation::new("mochi", env!("CARGO_PKG_VERSION")))
    }

    async fn list_roots(&self, _ctx: RequestContext<RoleClient>) -> Result<rmcp::model::ListRootsResult, McpError> {
        let uri = url::Url::from_file_path(&self.workspace_dir)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| format!("file://{}", self.workspace_dir.display()));
        let mut root = rmcp::model::Root::new(uri);
        root.name = self.workspace_dir.file_name().and_then(|s| s.to_str()).map(String::from);
        let mut res = rmcp::model::ListRootsResult::default();
        res.roots = vec![root];
        Ok(res)
    }
}

pub struct McpManager {
    workspace: PathBuf,
    config_dir: PathBuf,
    data_dir: PathBuf,
    servers: BTreeMap<String, DiscoveredMcp>,
    store: ExtensionsStore,
    confirm_new_mcps: bool,
    approver: Option<Arc<dyn PermissionApprover>>,
    approved_hashes: Mutex<BTreeMap<String, String>>,
    cache: Mutex<McpSchemaCache>,
    sessions: Mutex<BTreeMap<String, RunningService<RoleClient, MochiMcpHandler>>>,
}

impl McpManager {
    pub fn new(workspace: PathBuf, config_dir: PathBuf, data_dir: PathBuf, store: ExtensionsStore, trusted: &[String]) -> Self {
        let servers = discover_mcp_servers(&workspace, &config_dir, &data_dir, &store, trusted)
            .into_iter().map(|s| (s.name.clone(), s)).collect();
        let cache = McpSchemaCache::load(&data_dir);
        let approved_hashes = store.approved_mcp_hashes.clone();
        Self {
            workspace,
            config_dir,
            data_dir,
            servers,
            store,
            confirm_new_mcps: false,
            approver: None,
            approved_hashes: Mutex::new(approved_hashes),
            cache: Mutex::new(cache),
            sessions: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn with_confirm_new_mcps(
        mut self,
        confirm_new_mcps: bool,
        approver: Option<Arc<dyn PermissionApprover>>,
    ) -> Self {
        self.confirm_new_mcps = confirm_new_mcps;
        self.approver = approver;
        self
    }

    async fn check_host_mcp_approval(&self, name: &str, srv: &DiscoveredMcp) -> Result<()> {
        if !self.confirm_new_mcps {
            return Ok(());
        }
        let fp = srv.spec.fingerprint();
        if self.approved_hashes.lock().await.get(name).is_some_and(|h| h == &fp) {
            return Ok(());
        }
        // Re-read store from disk in case user approved via CLI/TUI concurrently.
        let disk_store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&self.config_dir));
        if disk_store.is_mcp_hash_approved(name, &fp) {
            self.approved_hashes.lock().await.insert(name.to_string(), fp);
            return Ok(());
        }
        let Some(approver) = &self.approver else {
            bail!(
                "Host MCP server '{name}' ({}) is new or modified and requires approval (`confirm_new_mcps` is on). Run `mochi mcp trust {name}` or approve in the TUI.",
                srv.spec.display_target()
            );
        };
        let decision = approver
            .approve(&PermissionRequest {
                command: format!("Launch MCP server `{name}`: {}", srv.spec.display_target()),
                outside_paths: Vec::new(),
                reason: format!("New or modified host MCP server `{name}` (from {})", srv.source),
            })
            .await;
        match decision {
            PermissionDecision::Deny => {
                bail!("User denied launching host MCP server '{name}'.")
            }
            PermissionDecision::AllowOnce => Ok(()),
            PermissionDecision::AllowForConversation | PermissionDecision::AllowForProject => {
                self.approved_hashes.lock().await.insert(name.to_string(), fp.clone());
                let store_path = ExtensionsStore::path_in(&self.config_dir);
                let mut updated = ExtensionsStore::load_from(&store_path);
                updated.approve_mcp_hash(name, fp);
                let _ = updated.save_to(&store_path);
                Ok(())
            }
        }
    }

    async fn connect(&self, name: &str) -> Result<RunningService<RoleClient, MochiMcpHandler>> {
        let srv = self.servers.get(name).ok_or_else(|| anyhow::anyhow!("MCP server '{name}' not found"))?;
        if !srv.trusted { bail!("MCP server '{name}' from project .mcp.json is untrusted (run `mochi mcp trust`)"); }
        self.check_host_mcp_approval(name, srv).await?;
        let handler = MochiMcpHandler { workspace_dir: self.workspace.clone() };
        if let Some(cmd_bin) = &srv.spec.command {
            let mut cmd = tokio::process::Command::new(expand_env(cmd_bin));
            cmd.args(srv.spec.args.iter().map(|a| expand_env(a))).current_dir(&self.workspace);
            for (k, v) in &srv.spec.env { cmd.env(k, expand_env(v)); }
            let transport = TokioChildProcess::new(cmd).with_context(|| format!("spawning MCP '{name}'"))?;
            handler.serve(transport).await.map_err(|e| anyhow::anyhow!("MCP handshake failed for '{name}': {e}"))
        } else if let Some(url) = &srv.spec.url {
            let mut hm = HeaderMap::new();
            for (k, v) in &srv.spec.headers {
                if let (Ok(hn), Ok(hv)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(&expand_env(v))) {
                    hm.insert(hn, hv);
                }
            }
            let client = reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(15))
                .timeout(MCP_RPC_TIMEOUT)
                .default_headers(hm)
                .build()?;
            let cfg = StreamableHttpClientTransportConfig::with_uri(expand_env(url));
            handler.serve(StreamableHttpClientTransport::with_client(client, cfg)).await
                .map_err(|e| anyhow::anyhow!("MCP HTTP handshake failed for '{name}': {e}"))
        } else {
            bail!("MCP server '{name}' must define either 'command' (stdio) or 'url' (HTTP)")
        }
    }

    pub async fn probe_server(&self, name: &str) -> Result<CachedMcpServer> {
        let svc = self.connect(name).await?;
        let tools = svc.peer().list_all_tools().await.map_err(|e| anyhow::anyhow!("list_tools failed: {e}"))?;
        let resources = svc.peer().list_all_resources().await.unwrap_or_default();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let cached = CachedMcpServer {
            tools: tools.into_iter().map(|t| CachedMcpTool {
                name: t.name.into_owned(),
                description: t.description.map(|d| d.into_owned()).unwrap_or_default(),
                input_schema: Value::Object((*t.input_schema).clone()),
                read_only_hint: t.annotations.as_ref().and_then(|a| a.read_only_hint),
                destructive_hint: t.annotations.as_ref().and_then(|a| a.destructive_hint),
            }).collect(),
            resources: resources.into_iter().map(|r| CachedMcpResource {
                uri: r.uri.clone(), name: r.name.clone(),
                description: r.description.clone().unwrap_or_default(), mime_type: r.mime_type.clone(),
            }).collect(),
            cached_at: now,
        };
        self.sessions.lock().await.insert(name.into(), svc);
        let mut c = self.cache.lock().await;
        c.servers.insert(name.into(), cached.clone());
        let _ = c.save(&self.data_dir);
        Ok(cached)
    }

    async fn get_or_connect_peer(&self, server: &str) -> Result<rmcp::Peer<RoleClient>> {
        if let Some(peer) = self.sessions.lock().await.get(server).map(|s| s.peer().clone()) {
            return Ok(peer);
        }
        let svc = self.connect(server).await?;
        let peer = svc.peer().clone();
        self.sessions.lock().await.insert(server.into(), svc);
        Ok(peer)
    }

    pub async fn call_tool(&self, server: &str, tool: &str, args: Value, role: AgentRole) -> String {
        if !self.store.is_enabled_for(ExtensionKind::Mcp, server, role) {
            return format!("Error: MCP server '{server}' is not enabled for agent role {}.", role.key());
        }
        if role == AgentRole::FactAgent {
            let cached = { self.cache.lock().await.servers.get(server).cloned() };
            let entry = match cached { Some(c) => Some(c), None => self.probe_server(server).await.ok() };
            if !entry.as_ref().and_then(|c| c.tools.iter().find(|t| t.name == tool)).is_some_and(is_tool_read_only) {
                return format!("Error: FactAgent is read-only and cannot invoke mutating MCP tool '{server}/{tool}'.");
            }
        }
        let peer = match self.get_or_connect_peer(server).await {
            Ok(p) => p,
            Err(e) => return format!("Error connecting to MCP '{server}': {e}"),
        };
        let mut params = CallToolRequestParams::new(tool.to_string());
        if let Value::Object(map) = args { params.arguments = Some(map); } else if !args.is_null() {
            let mut m = Map::new(); m.insert("value".into(), args); params.arguments = Some(m);
        }
        match tokio::time::timeout(MCP_RPC_TIMEOUT, peer.call_tool(params)).await {
            Ok(Ok(res)) => clip_out(format_tool_result(&res)),
            Ok(Err(e)) => {
                self.sessions.lock().await.remove(server);
                format!("Error calling MCP tool '{server}/{tool}': {e}")
            }
            Err(_) => {
                self.sessions.lock().await.remove(server);
                format!("Error calling MCP tool '{server}/{tool}': timed out after {}s", MCP_RPC_TIMEOUT.as_secs())
            }
        }
    }

    pub async fn read_resource(&self, server: &str, uri: &str, role: AgentRole) -> String {
        if !self.store.is_enabled_for(ExtensionKind::Mcp, server, role) {
            return format!("Error: MCP server '{server}' is not enabled for agent role {}.", role.key());
        }
        let peer = match self.get_or_connect_peer(server).await {
            Ok(p) => p,
            Err(e) => return format!("Error connecting to MCP '{server}': {e}"),
        };
        match tokio::time::timeout(MCP_RPC_TIMEOUT, peer.read_resource(ReadResourceRequestParams::new(uri))).await {
            Ok(Ok(res)) => clip_out(res.contents.into_iter().map(|c| match c {
                ResourceContents::TextResourceContents { text, .. } => text,
                ResourceContents::BlobResourceContents { uri, mime_type, blob, .. } =>
                    format!("[binary resource {uri} ({}) {} bytes]", mime_type.unwrap_or_default(), blob.len()),
                _ => String::new(),
            }).collect::<Vec<_>>().join("\n")),
            Ok(Err(e)) => {
                self.sessions.lock().await.remove(server);
                format!("Error reading MCP resource '{uri}' on '{server}': {e}")
            }
            Err(_) => {
                self.sessions.lock().await.remove(server);
                format!("Error reading MCP resource '{uri}' on '{server}': timed out after {}s", MCP_RPC_TIMEOUT.as_secs())
            }
        }
    }

    pub async fn has_servers_for(&self, role: AgentRole) -> bool {
        self.servers.values().any(|s| s.trusted && self.store.is_enabled_for(ExtensionKind::Mcp, &s.name, role))
    }

    pub async fn format_index(&self, role: AgentRole) -> String {
        self.format_index_for(role, false).await
    }

    pub async fn format_index_for(&self, role: AgentRole, via_cli: bool) -> String {
        let cache = self.cache.lock().await;
        let mut lines = Vec::new();
        for s in self.servers.values().filter(|s| s.trusted && self.store.is_enabled_for(ExtensionKind::Mcp, &s.name, role)) {
            if let Some(c) = cache.servers.get(&s.name) {
                let tools: Vec<String> = c.tools.iter().filter(|t| role != AgentRole::FactAgent || is_tool_read_only(t))
                    .take(12).map(|t| format!("{} ({})", t.name, t.description.chars().take(60).collect::<String>())).collect();
                let res = if c.resources.is_empty() { String::new() } else {
                    format!(" | resources: {}", c.resources.iter().take(6).map(|r| r.uri.as_str()).collect::<Vec<_>>().join(", "))
                };
                if !tools.is_empty() || !res.is_empty() { lines.push(format!("- `{}`: tools [{}]{res}", s.name, tools.join(", "))); }
            } else {
                let hint = if via_cli { "run `mochi mcp call`" } else { "call `mcp_call`" };
                lines.push(format!("- `{}`: (schema uncached; {hint} directly)", s.name));
            }
        }
        if lines.is_empty() { String::new() } else if via_cli {
            format!("\n\nAvailable MCP Servers (run `mochi mcp call <server> <tool> '<json>'` / `mochi mcp read <server> <uri>` in `bash`):\n{}\n", lines.join("\n"))
        } else {
            format!("\n\nAvailable MCP Servers (use `mcp_call` / `mcp_read_resource`):\n{}\n", lines.join("\n"))
        }
    }
}

fn format_tool_result(res: &rmcp::model::CallToolResult) -> String {
    let mut parts: Vec<String> = res.content.iter().map(|b| {
        b.as_text().map(|t| t.text.clone()).unwrap_or_else(|| serde_json::to_string(b).unwrap_or_default())
    }).collect();
    if let Some(s) = &res.structured_content { parts.push(s.to_string()); }
    let joined = parts.join("\n");
    if res.is_error == Some(true) { format!("MCP Tool Error: {joined}") } else { joined }
}

fn clip_out(s: String) -> String {
    match s.char_indices().nth(MAX_MCP_OUT_CHARS) {
        Some((idx, _)) => format!("{}\n...[truncated at {MAX_MCP_OUT_CHARS} chars]", &s[..idx]),
        None => s,
    }
}
