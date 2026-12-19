use crate::{
    ext_router::{AgentRole, ExtensionKind, ExtensionsStore}, fs_util::now_unix_secs,
    mcp_config::{CachedMcpResource, CachedMcpServer, CachedMcpTool, DiscoveredMcp, McpSchemaCache, discover_mcp_servers, expand_env, is_tool_read_only},
    sandbox::{PermissionApprover, PermissionDecision, PermissionRequest},
};
use anyhow::{Context, Result, bail};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use rmcp::{ClientHandler, RoleClient, ServiceExt, model::{CallToolRequestParams, ClientCapabilities, ClientConfig, Implementation, ReadResourceRequestParams, ResourceContents}, service::RunningService, transport::{StreamableHttpClientTransport, TokioChildProcess, streamable_http_client::StreamableHttpClientTransportConfig}};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::PathBuf, process::Stdio, sync::Arc, time::Duration};
use tokio::sync::Mutex;

const MCP_RPC_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone)]
struct MochiMcpHandler;
impl ClientHandler for MochiMcpHandler {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::new(ClientCapabilities::default(), Implementation::new("mochi", env!("CARGO_PKG_VERSION")))
    }
}

pub struct McpManager {
    workspace: PathBuf, config_dir: PathBuf, data_dir: PathBuf, servers: BTreeMap<String, DiscoveredMcp>,
    store: ExtensionsStore, confirm_new_mcps: bool, approver: Option<Arc<dyn PermissionApprover>>,
    spill_dir: Option<PathBuf>, approved_hashes: Mutex<BTreeMap<String, String>>, cache: Mutex<McpSchemaCache>,
    sessions: Mutex<BTreeMap<String, RunningService<RoleClient, MochiMcpHandler>>>,
}

impl McpManager {
    pub fn new(workspace: PathBuf, config_dir: PathBuf, data_dir: PathBuf, store: ExtensionsStore, trusted: &[String]) -> Self {
        let servers = discover_mcp_servers(&workspace, &data_dir, &store, trusted).into_iter().map(|s| (s.name.clone(), s)).collect();
        let (cache, approved_hashes) = (McpSchemaCache::load(&data_dir), store.approved_mcp_hashes.clone());
        Self { workspace, config_dir, data_dir, servers, store, confirm_new_mcps: false, approver: None, spill_dir: None, approved_hashes: Mutex::new(approved_hashes), cache: Mutex::new(cache), sessions: Mutex::new(BTreeMap::new()) }
    }
    pub fn with_confirm_new_mcps(mut self, confirm_new_mcps: bool, approver: Option<Arc<dyn PermissionApprover>>) -> Self { self.confirm_new_mcps = confirm_new_mcps; self.approver = approver; self }
    pub fn with_tool_outputs_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.spill_dir = Some(dir.into()); self }
    async fn check_host_mcp_approval(&self, name: &str, srv: &DiscoveredMcp) -> Result<()> {
        if !self.confirm_new_mcps { return Ok(()); }
        let fp = srv.spec.fingerprint();
        if self.approved_hashes.lock().await.get(name).is_some_and(|h| h == &fp) { return Ok(()); }
        let store_path = ExtensionsStore::path_in(&self.config_dir);
        if ExtensionsStore::load_from(&store_path).is_mcp_hash_approved(name, &fp) { self.approved_hashes.lock().await.insert(name.to_string(), fp); return Ok(()); }
        let Some(approver) = &self.approver else { bail!("Host MCP server '{name}' ({}) is new or modified and requires approval (`confirm_new_mcps` is on). Run `mochi mcp trust {name}` or approve in the TUI.", srv.spec.display_target()); };
        let dec = approver.approve(&PermissionRequest { command: format!("Launch MCP server `{name}`: {}", srv.spec.display_target()), outside_paths: Vec::new(), reason: format!("New or modified host MCP server `{name}` (from {})", srv.source) }).await;
        match dec {
            PermissionDecision::Deny => bail!("User denied launching host MCP server '{name}'."),
            PermissionDecision::AllowOnce => Ok(()),
            PermissionDecision::AllowForConversation | PermissionDecision::AllowForProject => {
                self.approved_hashes.lock().await.insert(name.to_string(), fp.clone());
                let mut updated = ExtensionsStore::load_from(&store_path); updated.approve_mcp_hash(name, fp); let _ = updated.save_to(&store_path); Ok(())
            }
        }
    }
    async fn connect(&self, name: &str) -> Result<RunningService<RoleClient, MochiMcpHandler>> {
        let srv = self.servers.get(name).ok_or_else(|| anyhow::anyhow!("MCP server '{name}' not found"))?;
        if !srv.trusted { bail!("MCP server '{name}' from project .mcp.json is untrusted (run `mochi mcp trust`)"); }
        self.check_host_mcp_approval(name, srv).await?;
        let handler = MochiMcpHandler;
        if let Some(cmd_bin) = &srv.spec.command {
            let mut cmd = tokio::process::Command::new(expand_env(cmd_bin));
            cmd.args(srv.spec.args.iter().map(|a| expand_env(a))).current_dir(&self.workspace);
            for (k, v) in &srv.spec.env { cmd.env(k, expand_env(v)); }
            let (transport, stderr_pipe) = TokioChildProcess::builder(cmd).stderr(Stdio::piped()).spawn()
                .with_context(|| format!("spawning MCP '{name}'"))?;
            let stderr_buf = Arc::new(parking_lot::Mutex::new(Vec::<u8>::new()));
            if let Some(mut err_r) = stderr_pipe {
                let buf = Arc::clone(&stderr_buf);
                tokio::spawn(async move {
                    use tokio::io::AsyncReadExt as _;
                    let mut tmp = [0u8; 1024];
                    while let Ok(n) = err_r.read(&mut tmp).await {
                        if n == 0 { break; }
                        let mut b = buf.lock();
                        let rem = 4096usize.saturating_sub(b.len());
                        if rem > 0 { b.extend_from_slice(&tmp[..n.min(rem)]); }
                    }
                });
            }
            let fmt_stderr = || {
                let b = stderr_buf.lock();
                if b.is_empty() { String::new() } else { format!(" (stderr: {})", String::from_utf8_lossy(&b).trim()) }
            };
            tokio::time::timeout(MCP_RPC_TIMEOUT, handler.serve(transport))
                .await.map_err(|_| anyhow::anyhow!("MCP handshake timed out after {}s for '{name}'{}", MCP_RPC_TIMEOUT.as_secs(), fmt_stderr()))?
                .map_err(|e| anyhow::anyhow!("MCP handshake failed for '{name}': {e}{}", fmt_stderr()))
        } else if let Some(url) = &srv.spec.url {
            let expanded = expand_env(url);
            crate::web_fetch::validate_safe_url(&expanded, false).await.with_context(|| format!("validate MCP HTTP URL for '{name}'"))?;
            let mut hm = HeaderMap::new();
            for (k, v) in &srv.spec.headers { if let (Ok(hn), Ok(hv)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(&expand_env(v))) { hm.insert(hn, hv); } }
            let client = crate::fs_util::build_http_client(|b| {
                b.connect_timeout(Duration::from_secs(15)).timeout(MCP_RPC_TIMEOUT).default_headers(hm.clone())
            })?;
            tokio::time::timeout(MCP_RPC_TIMEOUT, handler.serve(StreamableHttpClientTransport::with_client(client, StreamableHttpClientTransportConfig::with_uri(expanded))))
                .await.map_err(|_| anyhow::anyhow!("MCP HTTP handshake timed out after {}s for '{name}'", MCP_RPC_TIMEOUT.as_secs()))?
                .map_err(|e| anyhow::anyhow!("MCP HTTP handshake failed for '{name}': {e}"))
        } else { bail!("MCP server '{name}' must define either 'command' (stdio) or 'url' (HTTP)") }
    }
    pub async fn probe_server(&self, name: &str) -> Result<CachedMcpServer> {
        let svc = self.connect(name).await?;
        let tools = tokio::time::timeout(MCP_RPC_TIMEOUT, svc.peer().list_all_tools())
            .await.map_err(|_| anyhow::anyhow!("list_tools timed out after {}s", MCP_RPC_TIMEOUT.as_secs()))?
            .map_err(|e| anyhow::anyhow!("list_tools failed: {e}"))?;
        let resources = tokio::time::timeout(MCP_RPC_TIMEOUT, svc.peer().list_all_resources())
            .await.ok().and_then(Result::ok).unwrap_or_default();
        let cached = CachedMcpServer {
            tools: tools.into_iter().map(|t| CachedMcpTool { name: t.name.into_owned(), description: t.description.map(|d| d.into_owned()).unwrap_or_default(), input_schema: Value::Object((*t.input_schema).clone()), read_only_hint: t.annotations.as_ref().and_then(|a| a.read_only_hint), destructive_hint: t.annotations.as_ref().and_then(|a| a.destructive_hint) }).collect(),
            resources: resources.into_iter().map(|r| CachedMcpResource { uri: r.uri.clone(), name: r.name.clone(), description: r.description.clone().unwrap_or_default(), mime_type: r.mime_type.clone() }).collect(),
            cached_at: now_unix_secs(),
        };
        self.sessions.lock().await.insert(name.into(), svc);
        let mut c = self.cache.lock().await; c.servers.insert(name.into(), cached.clone()); let _ = c.save(&self.data_dir);
        Ok(cached)
    }
    fn check_enabled(&self, server: &str, role: AgentRole) -> std::result::Result<(), String> {
        if self.store.is_enabled_for(ExtensionKind::Mcp, server, role) { Ok(()) } else { Err(format!("Error: MCP server '{server}' is not enabled for agent role {}.", role.key())) }
    }
    async fn get_or_connect_peer(&self, server: &str) -> std::result::Result<rmcp::Peer<RoleClient>, String> {
        if let Some(peer) = self.sessions.lock().await.get(server).map(|s| s.peer().clone()) { return Ok(peer); }
        let svc = self.connect(server).await.map_err(|e| format!("Error connecting to MCP '{server}': {e}"))?;
        let peer = svc.peer().clone(); self.sessions.lock().await.insert(server.into(), svc); Ok(peer)
    }
    async fn finish_rpc<T, E: std::fmt::Display>(&self, server: &str, label: &str, res: std::result::Result<std::result::Result<T, E>, tokio::time::error::Elapsed>, fmt: impl FnOnce(T) -> (bool, String)) -> (bool, String) {
        match res {
            Ok(Ok(v)) => {
                let (ok, text) = fmt(v);
                (ok, crate::tool_output::format_bounded_output(&text, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, self.spill_dir.as_deref(), "mcp", 0))
            }
            Ok(Err(e)) => { self.sessions.lock().await.remove(server); (false, format!("Error {label}: {e}")) }
            Err(_) => { self.sessions.lock().await.remove(server); (false, format!("Error {label}: timed out after {}s", MCP_RPC_TIMEOUT.as_secs())) }
        }
    }
    pub async fn call_tool(&self, server: &str, tool: &str, args: Value, role: AgentRole) -> String {
        self.call_tool_typed(server, tool, args, role).await.1
    }
    pub async fn call_tool_typed(&self, server: &str, tool: &str, args: Value, role: AgentRole) -> (bool, String) {
        if let Err(e) = self.check_enabled(server, role) { return (false, e); }
        if role == AgentRole::FactAgent {
            let cached = self.cache.lock().await.servers.get(server).cloned();
            let entry = match cached { Some(c) => Some(c), None => self.probe_server(server).await.ok() };
            if !entry.as_ref().and_then(|c| c.tools.iter().find(|t| t.name == tool)).is_some_and(is_tool_read_only) { return (false, format!("Error: FactAgent is read-only and cannot invoke mutating MCP tool '{server}/{tool}'.")); }
        }
        let peer = match self.get_or_connect_peer(server).await { Ok(p) => p, Err(e) => return (false, e) };
        let mut params = CallToolRequestParams::new(tool.to_string());
        if let Value::Object(map) = args { params.arguments = Some(map); } else if !args.is_null() { let mut m = Map::new(); m.insert("value".into(), args); params.arguments = Some(m); }
        let res = tokio::time::timeout(MCP_RPC_TIMEOUT, peer.call_tool(params)).await;
        self.finish_rpc(server, &format!("calling MCP tool '{server}/{tool}'"), res, format_tool_result).await
    }
    pub async fn read_resource(&self, server: &str, uri: &str, role: AgentRole) -> String {
        self.read_resource_typed(server, uri, role).await.1
    }
    pub async fn read_resource_typed(&self, server: &str, uri: &str, role: AgentRole) -> (bool, String) {
        if let Err(e) = self.check_enabled(server, role) { return (false, e); }
        let peer = match self.get_or_connect_peer(server).await { Ok(p) => p, Err(e) => return (false, e) };
        let res = tokio::time::timeout(MCP_RPC_TIMEOUT, peer.read_resource(ReadResourceRequestParams::new(uri))).await;
        self.finish_rpc(server, &format!("reading MCP resource '{uri}' on '{server}'"), res, |r| {
            let body = r.contents.into_iter().map(|c| match c {
                ResourceContents::TextResourceContents { text, .. } => text,
                ResourceContents::BlobResourceContents { uri, mime_type, blob, .. } => format!("[binary resource {uri} ({}) {} bytes]", mime_type.unwrap_or_default(), blob.len()),
                _ => String::new(),
            }).collect::<Vec<_>>().join("\n");
            (true, body)
        }).await
    }
    pub async fn has_servers_for(&self, role: AgentRole) -> bool { self.servers.values().any(|s| s.trusted && self.store.is_enabled_for(ExtensionKind::Mcp, &s.name, role)) }
    pub async fn format_index_for(&self, role: AgentRole) -> String {
        let (cache, mut lines) = (self.cache.lock().await, Vec::new());
        for s in self.servers.values().filter(|s| s.trusted && self.store.is_enabled_for(ExtensionKind::Mcp, &s.name, role)) {
            if let Some(c) = cache.servers.get(&s.name) {
                let tools: Vec<String> = c.tools.iter().filter(|t| role != AgentRole::FactAgent || is_tool_read_only(t)).take(12).map(|t| format!("{} ({})", t.name, t.description.chars().take(60).collect::<String>())).collect();
                let res = if c.resources.is_empty() { String::new() } else { format!(" | resources: {}", c.resources.iter().take(6).map(|r| r.uri.as_str()).collect::<Vec<_>>().join(", ")) };
                if !tools.is_empty() || !res.is_empty() { lines.push(format!("- `{}`: tools [{}]{res}", s.name, tools.join(", "))); }
            } else { lines.push(format!("- `{}`: (schema uncached; run `mochi mcp call` directly)", s.name)); }
        }
        if lines.is_empty() { String::new() } else { format!("\n\nAvailable MCP Servers (run `mochi mcp call <server> <tool> '<json>'` / `mochi mcp read <server> <uri>` in `bash`):\n{}\n", lines.join("\n")) }
    }
}

fn format_tool_result(res: rmcp::model::CallToolResult) -> (bool, String) {
    let mut parts: Vec<String> = res.content.iter().map(|b| b.as_text().map(|t| t.text.clone()).unwrap_or_else(|| serde_json::to_string(b).unwrap_or_default())).collect();
    if let Some(s) = &res.structured_content { parts.push(s.to_string()); }
    let joined = parts.join("\n");
    if res.is_error == Some(true) { (false, format!("MCP Tool Error: {joined}")) } else { (true, joined) }
}
