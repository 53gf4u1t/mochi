use anyhow::Result;
use mochi::config::{DeciderKind, UserSettings};
use mochi::ext_router::{AgentRole, ExtensionKind, ExtensionsStore, auto_route, permitted_roles};
use mochi::mcp_client::McpManager;
use mochi::mcp_config::{McpConfigFile, McpServerSpec, discover_mcp_servers, is_tool_read_only, mcp_route_subject, save_mcp_file};
use mochi::plugins::{add_marketplace, install_plugin, remove_plugin, set_plugin_enabled};
use mochi::session::SessionStore;
use mochi::skills::{exec_read_skill, install_skill, parse_skill_md};
use std::{collections::BTreeMap, fs, path::Path};
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const MOCK_STDIO_MCP_PY: &str = r#"
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-03-26"),
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "mock-mcp", "version": "0.1.0"}
            }
        })
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        send({
            "jsonrpc": "2.0", "id": mid,
            "result": {"tools": [
                {
                    "name": "read_docs",
                    "description": "Read documentation snippet",
                    "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}},
                    "annotations": {"readOnlyHint": True, "destructiveHint": False}
                },
                {
                    "name": "delete_item",
                    "description": "Delete a record permanently",
                    "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
                    "annotations": {"readOnlyHint": False, "destructiveHint": True}
                }
            ]}
        })
    elif method == "resources/list":
        send({
            "jsonrpc": "2.0", "id": mid,
            "result": {"resources": [
                {"uri": "doc://architecture", "name": "architecture", "description": "System notes", "mimeType": "text/plain"}
            ]}
        })
    elif method == "resources/read":
        uri = msg.get("params", {}).get("uri", "")
        send({
            "jsonrpc": "2.0", "id": mid,
            "result": {"contents": [{"uri": uri, "mimeType": "text/plain", "text": "Mochi clean architecture notes."}]}
        })
    elif method == "tools/call":
        p = msg.get("params", {})
        tname = p.get("name", "")
        args = p.get("arguments", {})
        send({
            "jsonrpc": "2.0", "id": mid,
            "result": {"content": [{"type": "text", "text": f"called {tname} with {json.dumps(args, sort_keys=True)}"}], "isError": False}
        })
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
"#;

fn write_skill(root: &Path, name: &str, frontmatter_extra: &str, body: &str) -> Result<std::path::PathBuf> {
    let dir = root.join(name);
    fs::create_dir_all(dir.join("references"))?;
    fs::write(
        dir.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: Test skill {name}\n{frontmatter_extra}---\n{body}\n"),
    )?;
    fs::write(dir.join("references/guide.md"), "Reference guide content.")?;
    Ok(dir)
}

#[tokio::test]
async fn skills_parse_validation_install_and_jailed_read() -> Result<()> {
    let tmp = tempdir()?;
    let src_dir = write_skill(
        tmp.path(),
        "ux-interview",
        "license: MIT\nmetadata:\n  mochi_agents: companion, specifier\n",
        "# UX Interview Guide\nAsk concrete questions.",
    )?;
    let parsed = parse_skill_md(&src_dir, "user")?;
    assert_eq!(parsed.name, "ux-interview");
    assert_eq!(parsed.license.as_deref(), Some("MIT"));
    assert_eq!(parsed.mochi_agents, Some(vec![AgentRole::Companion, AgentRole::Specifier]));

    // Folder mismatch must fail strict agentskills.io validation
    let bad = tmp.path().join("wrong-folder");
    fs::create_dir_all(&bad)?;
    fs::write(bad.join("SKILL.md"), "---\nname: other-name\ndescription: mismatch\n---\n")?;
    assert!(parse_skill_md(&bad, "user").is_err());

    let data_dir = tmp.path().join("data");
    let installed = install_skill(src_dir.to_str().unwrap(), &data_dir)?;
    assert_eq!(installed.len(), 1);
    assert!(exec_read_skill(&installed, "ux-interview", None).contains("UX Interview Guide"));
    assert!(exec_read_skill(&installed, "ux-interview", Some("references/guide.md")).contains("Reference guide"));
    assert!(exec_read_skill(&installed, "ux-interview", Some("../../etc/passwd")).contains("Error: path must stay"));
    Ok(())
}

#[tokio::test]
async fn rmcp_stdio_client_annotations_resources_trust_and_fact_readonly_guard() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let cfg_dir = tmp.path().join("cfg");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;
    let py_srv = tmp.path().join("mock_mcp.py");
    fs::write(&py_srv, MOCK_STDIO_MCP_PY)?;

    // Put server in project .mcp.json — must be UNTRUSTED until trust_project_mcp is called!
    let mut mcp_cfg = McpConfigFile::default();
    mcp_cfg.mcp_servers.insert("docs".into(), McpServerSpec {
        command: Some("python3".into()),
        args: vec![py_srv.to_string_lossy().into()],
        env: BTreeMap::new(), url: None, headers: BTreeMap::new(),
    });
    save_mcp_file(&ws.join(".mcp.json"), &mcp_cfg)?;

    let mut store = ExtensionsStore::default();
    store.mcps.insert("docs".into(), mochi::ext_router::ExtensionRoute {
        enabled: true,
        agents: vec![AgentRole::FactAgent, AgentRole::Specifier, AgentRole::Executor],
        rationale: "test".into(), locked: false, source: "project".into(),
    });
    let untrusted = discover_mcp_servers(&ws, &cfg_dir, &data_dir, &store, &[]);
    assert_eq!(untrusted.len(), 1);
    assert!(!untrusted[0].trusted);
    let mgr_untrusted = McpManager::new(ws.clone(), cfg_dir.clone(), data_dir.clone(), store.clone(), &[]);
    assert!(mgr_untrusted.probe_server("docs").await.is_err(), "untrusted project MCP must be blocked");

    // Trust project MCP server via SessionStore
    let sess = SessionStore::new(data_dir.clone());
    let proj = sess.ensure_project(&ws)?;
    let proj = sess.trust_project_mcp(&proj.id, &["docs".into()])?;

    let mgr = McpManager::new(ws.clone(), cfg_dir.clone(), data_dir.clone(), store, &proj.trusted_mcp_servers);
    let cached = mgr.probe_server("docs").await?;
    assert_eq!(cached.tools.len(), 2);
    assert_eq!(cached.resources.len(), 1);
    let ro_tool = cached.tools.iter().find(|t| t.name == "read_docs").unwrap();
    let rw_tool = cached.tools.iter().find(|t| t.name == "delete_item").unwrap();
    assert!(is_tool_read_only(ro_tool));
    assert!(!is_tool_read_only(rw_tool));

    // FactAgent CAN call read_docs, CANNOT call delete_item!
    let ok_ro = mgr.call_tool("docs", "read_docs", serde_json::json!({"topic": "probes"}), AgentRole::FactAgent).await;
    assert!(ok_ro.contains("called read_docs"), "got: {ok_ro}");
    let blocked_rw = mgr.call_tool("docs", "delete_item", serde_json::json!({"id": "1"}), AgentRole::FactAgent).await;
    assert!(blocked_rw.contains("read-only"), "FactAgent must be blocked from mutating MCP tool: {blocked_rw}");

    // Executor CAN call delete_item, and MCP resources/read works!
    let ok_rw = mgr.call_tool("docs", "delete_item", serde_json::json!({"id": "1"}), AgentRole::Executor).await;
    assert!(ok_rw.contains("called delete_item"));
    let res = mgr.read_resource("docs", "doc://architecture", AgentRole::FactAgent).await;
    assert!(res.contains("Mochi clean architecture notes"));

    // Index omits mutating tool for FactAgent
    let fact_idx = mgr.format_index_for(AgentRole::FactAgent).await;
    assert!(fact_idx.contains("read_docs") && !fact_idx.contains("delete_item") && fact_idx.contains("doc://architecture"));
    Ok(())
}

#[tokio::test]
async fn three_tier_multi_agent_router_safety_and_mock_decider() -> Result<()> {
    let tmp = tempdir()?;
    // Code/write skill -> Companion & FactAgent blocked by Tier 2 safety matrix
    let code_skill_dir = write_skill(tmp.path(), "rust-refactor", "allowed-tools: Bash Write\n", "Write Rust code")?;
    let code_subj = parse_skill_md(&code_skill_dir, "user")?.to_route_subject();
    let allowed = permitted_roles(&code_subj);
    assert!(!allowed.contains(&AgentRole::Companion));
    assert!(!allowed.contains(&AgentRole::FactAgent));
    assert!(allowed.contains(&AgentRole::Specifier) && allowed.contains(&AgentRole::Executor));

    // Mock Decisions API returning calibrated choice scores across <=4-question chunked requests
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let req_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let req_count_srv = std::sync::Arc::clone(&req_count);
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            req_count_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut buf = [0u8; 8192];
            let _ = sock.read(&mut buf).await;
            let body = serde_json::json!({
                "results": {
                    "companion":  { "probabilities": { "useful_for_role": 0.89, "not_relevant": 0.11 } },
                    "fact_agent": { "probabilities": { "useful_for_role": 0.15, "not_relevant": 0.85 } },
                    "specifier":  { "probabilities": { "useful_for_role": 0.72, "not_relevant": 0.28 } },
                    "exploiter":  { "probabilities": { "useful_for_role": 0.12, "not_relevant": 0.88 } },
                    "executor":   { "probabilities": { "useful_for_role": 0.20, "not_relevant": 0.80 } }
                }
            }).to_string();
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let ux_dir = write_skill(tmp.path(), "product-clarity", "", "Clarify user taste and acceptance criteria.")?;
    let ux_subj = parse_skill_md(&ux_dir, "user")?.to_route_subject();
    let settings = UserSettings {
        openrouter_api_key: Some("sk-or-v1-mock".into()),
        decider_kind: DeciderKind::Decision,
        ..Default::default()
    };
    let route = auto_route(&ux_subj, None, "user", &settings, Some(&format!("http://{addr}/decisions"))).await;
    assert_eq!(route.agents, vec![AgentRole::Companion, AgentRole::Specifier]);
    assert!(route.rationale.contains("decider("));
    assert!(req_count.load(std::sync::atomic::Ordering::SeqCst) >= 2, "5-role decision batch must chunk <=4 questions per request");

    // Read-only MCP subject permits FactAgent + Specifier + Executor, NEVER Companion
    let mcp_subj = mcp_route_subject("docs", None);
    assert!(!permitted_roles(&mcp_subj).contains(&AgentRole::Companion));
    Ok(())
}

#[tokio::test]
async fn plugin_marketplace_install_enable_disable_and_remove_atomic() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let cfg_dir = tmp.path().join("cfg");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;

    // Create a local Claude-compatible marketplace containing a plugin bundle (1 skill + 1 MCP)
    let mkt_dir = tmp.path().join("my-marketplace");
    let plug_dir = mkt_dir.join("plugins/acme-kit");
    fs::create_dir_all(mkt_dir.join(".claude-plugin"))?;
    fs::create_dir_all(plug_dir.join(".claude-plugin"))?;
    fs::write(
        mkt_dir.join(".claude-plugin/marketplace.json"),
        serde_json::json!({ "name": "local-mkt", "plugins": [{ "name": "acme-kit", "source": "plugins/acme-kit", "description": "Demo kit" }] }).to_string(),
    )?;
    fs::write(
        plug_dir.join(".claude-plugin/plugin.json"),
        serde_json::json!({ "name": "acme-kit", "version": "1.2.0", "description": "UX & docs bundle" }).to_string(),
    )?;
    write_skill(&plug_dir.join("skills"), "clean-copy", "metadata:\n  mochi_agents: companion\n", "Write concise copy.")?;
    let py_srv = tmp.path().join("plug_mcp.py");
    fs::write(&py_srv, MOCK_STDIO_MCP_PY)?;
    let mut mcp = McpConfigFile::default();
    mcp.mcp_servers.insert("acme-docs".into(), McpServerSpec {
        command: Some("python3".into()), args: vec![py_srv.to_string_lossy().into()],
        env: BTreeMap::new(), url: None, headers: BTreeMap::new(),
    });
    save_mcp_file(&plug_dir.join(".mcp.json"), &mcp)?;

    add_marketplace(mkt_dir.to_str().unwrap(), &cfg_dir)?;
    let settings = UserSettings::default(); // offline heuristic routing
    let rec = install_plugin("acme-kit@local-mkt", &ws, &cfg_dir, &data_dir, &settings, None).await?;
    assert_eq!(rec.name, "acme-kit");
    assert_eq!(rec.skills, vec!["clean-copy"]);
    assert_eq!(rec.mcps, vec!["acme-docs"]);

    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&cfg_dir));
    assert!(store.is_enabled_for(ExtensionKind::Skill, "clean-copy", AgentRole::Companion));
    assert!(store.is_enabled_for(ExtensionKind::Mcp, "acme-docs", AgentRole::FactAgent));

    // Disable plugin -> atomically disables both bundled skill and MCP!
    set_plugin_enabled("acme-kit", false, &cfg_dir)?;
    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&cfg_dir));
    assert!(!store.is_enabled_for(ExtensionKind::Skill, "clean-copy", AgentRole::Companion));
    assert!(!store.is_enabled_for(ExtensionKind::Mcp, "acme-docs", AgentRole::FactAgent));

    // Remove plugin -> atomically removes files + routes
    assert!(remove_plugin("acme-kit", &cfg_dir, &data_dir)?);
    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(&cfg_dir));
    assert!(!store.plugins.contains_key("acme-kit"));
    assert!(!store.skills.contains_key("clean-copy"));
    assert!(!store.mcps.contains_key("acme-docs"));
    Ok(())
}
