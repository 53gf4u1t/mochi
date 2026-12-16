use std::{collections::BTreeMap, path::Path};
use anyhow::{Result, bail};
use clap::Subcommand;
use crate::{
    banner::CliFmt,
    config::{MochiConfig, UserSettings},
    ext_router::{AgentRole, ExtensionRoute, ExtensionsStore, auto_route},
    ext_store::{
        ensure_extensions_repo, extensions_mcp_path, git_commit_if_dirty, git_commit_count,
        git_history, search_extensions_fts_batch, sync_from_settings,
    },
    mcp_client::McpManager,
    mcp_config::{McpSchemaCache, McpServerSpec, discover_mcp_servers, is_tool_read_only, load_mcp_file, mcp_route_subject, save_mcp_file},
    plugins::{add_marketplace, install_plugin, remove_marketplace, remove_plugin, set_plugin_enabled},
    provider_chain::ProviderChainClient,
    session::SessionStore,
    skills::{discover_skills, exec_read_skill, install_skill, remove_skill},
    web_fetch::{DEFAULT_MAX_CHARS, WebFetcher},
    web_search::RustXngClient,
};
use std::sync::Arc;

#[derive(Subcommand)]
pub enum ExtSourceCommands {
    /// List all shared discovery folders and whether each is enabled
    #[command(visible_alias = "ls")]
    List,
    /// Enable a shared discovery folder (user-agents | project-skills | project-mcp | external-plugins | all) and sync
    Enable { source: String },
    /// Disable a shared discovery folder (user-agents | project-skills | project-mcp | external-plugins | all) and clean unmodified synced copies
    Disable { source: String },
    /// Add a custom read-only shared skills folder and sync
    AddDir { path: String },
    /// Remove a custom shared skills folder and clean unmodified synced copies
    RmDir { path: String },
}

#[derive(Subcommand)]
pub enum ExtCommands {
    /// Show Mochi's git-versioned extensions repo, discovery sources, policy, and installed counts
    Status,
    /// Manage opt-in shared discovery folders (default: none)
    Sources {
        #[command(subcommand)]
        action: Option<ExtSourceCommands>,
    },
    /// Sync enabled shared discovery folders into Mochi's git-versioned extensions repo
    Sync,
    /// Show git commit history of Mochi's extensions evolution
    History {
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Search enabled Skills, MCPs, and Plugins via Mochi's FTS5 index
    Search {
        /// One or more keyword/topic queries (empty lists top installed extensions)
        queries: Vec<String>,
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Clone/fetch and adapt external skills, MCPs, or plugins for Mochi's multi-agent roles via SystemEnhancer
    Adapt {
        #[arg(required = true)]
        sources: Vec<String>,
        #[arg(long)]
        goal: Option<String>,
    },
    /// Toggle autonomous extension policies (`--auto-evolve`, `--confirm-new-mcps`)
    Policy {
        #[arg(long)]
        auto_evolve: Option<bool>,
        #[arg(long)]
        confirm_new_mcps: Option<bool>,
    },
}

#[derive(Subcommand)]
pub enum SkillCommands {
    #[command(visible_alias = "ls")]
    List,
    #[command(visible_alias = "install")]
    Add { source: String },
    #[command(visible_alias = "rm")]
    Remove { name: String },
    Enable { name: String },
    Disable { name: String },
    Route {
        name: String,
        #[arg(long, default_value = "auto")]
        agents: String,
    },
    /// Read a skill's SKILL.md (or relative file inside the skill directory)
    Read {
        name: String,
        #[arg(long)]
        file: Option<String>,
    },
}

#[derive(Subcommand)]
pub enum McpCommands {
    #[command(visible_alias = "ls")]
    List,
    Add {
        name: String,
        #[arg(long)] cmd: Option<String>,
        #[arg(long = "arg")] args: Vec<String>,
        #[arg(long)] url: Option<String>,
        #[arg(long = "env")] envs: Vec<String>,
        #[arg(long = "header")] headers: Vec<String>,
    },
    #[command(visible_alias = "rm")]
    Remove { name: String },
    Enable { name: String },
    Disable { name: String },
    Trust {
        /// Optional MCP server name to approve (omit to trust all servers in workspace `.mcp.json`)
        name: Option<String>,
    },
    Test { name: String },
    Route {
        name: String,
        #[arg(long, default_value = "auto")]
        agents: String,
    },
    /// Call a tool on a configured MCP server
    Call {
        server: String,
        tool: String,
        #[arg(default_value = "{}")]
        args: String,
    },
    /// Read a resource URI from a configured MCP server
    Read {
        server: String,
        uri: String,
    },
}

#[derive(Subcommand)]
pub enum MarketplaceCommands {
    #[command(visible_alias = "ls")]
    List,
    Add { source: String },
    #[command(visible_alias = "rm")]
    Remove { name: String },
}

#[derive(Subcommand)]
pub enum PluginCommands {
    #[command(visible_alias = "ls")]
    List,
    #[command(visible_alias = "add")]
    Install { source: String },
    Enable { name: String },
    Disable { name: String },
    #[command(visible_alias = "rm")]
    Remove { name: String },
    Marketplace { #[command(subcommand)] action: Option<MarketplaceCommands> },
}

#[derive(Subcommand)]
pub enum WebCommands {
    Search {
        query: String,
        #[arg(long)] category: Option<String>,
        #[arg(long)] location: Option<String>,
        #[arg(long)] language: Option<String>,
        #[arg(long)] page: Option<usize>,
        #[arg(long)] fresh: bool,
        #[arg(long, default_value_t = 6)] limit: usize,
    },
    Fetch {
        #[arg(required = true)] urls: Vec<String>,
        #[arg(long)] format: Option<String>,
        #[arg(long)] render: bool,
    },
}

pub fn format_badges(agents: &[AgentRole]) -> String {
    if agents.is_empty() { return "(none)".into(); }
    agents.iter().map(|a| format!("[{}]", a.badge())).collect::<Vec<_>>().join("")
}

pub async fn run_skill_cli(action: Option<SkillCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let store_path = ExtensionsStore::path_in(cfg_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    let f = CliFmt::auto();
    match action.unwrap_or(SkillCommands::List) {
        SkillCommands::List => {
            let skills = discover_skills(ws, data_dir, &store);
            if skills.is_empty() { f.info("No skills installed. Use `mochi skill add <path|git-url>`."); return Ok(()); }
            f.heading("Skills");
            for s in skills {
                let r = store.skills.get(&s.name);
                let on = r.map(|x| x.enabled).unwrap_or(true);
                let ag = r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into());
                println!("  {}  {:<22} {:<20} {}{} · {}{}", f.state_dot(on), s.name, ag, f.dim, s.source, s.description.chars().take(54).collect::<String>(), f.reset);
            }
            println!();
        }
        SkillCommands::Add { source } => {
            for s in install_skill(&source, data_dir)? {
                let route = auto_route(&s.to_route_subject(), store.skills.get(&s.name), "user", &settings, None).await;
                f.ok(format!("Installed skill '{}' -> {} ({})", s.name, format_badges(&route.agents), route.rationale));
                store.skills.insert(s.name, route);
            }
            store.save_to(&store_path)?;
            f.info("Tip: Mochi manages and evolves its own multi-agent skills. For external links or repos, prefer `mochi ext adapt <url>` or paste the link in Chat so Mochi adapts it for its roles.");
        }
        SkillCommands::Remove { name } => {
            let ok = remove_skill(&name, data_dir)?;
            store.skills.remove(&name);
            store.save_to(&store_path)?;
            if ok { f.ok(format!("Removed skill '{name}'.")); } else { f.warn(format!("Skill '{name}' not found.")); }
        }
        SkillCommands::Enable { name } => set_skill_enabled(&mut store, &store_path, ws, data_dir, &settings, &name, true).await?,
        SkillCommands::Disable { name } => set_skill_enabled(&mut store, &store_path, ws, data_dir, &settings, &name, false).await?,
        SkillCommands::Route { name, agents } => {
            let skills = discover_skills(ws, data_dir, &store);
            let s = skills.iter().find(|x| x.name == name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
            let route = if agents == "auto" { auto_route(&s.to_route_subject(), None, &s.source, &settings, None).await } else {
                ExtensionRoute { enabled: store.skills.get(&name).map(|p| p.enabled).unwrap_or(true), agents: AgentRole::parse_csv(&agents)?, rationale: "user override".into(), locked: true, source: s.source.clone() }
            };
            f.ok(format!("Routed skill '{name}' -> {} ({})", format_badges(&route.agents), route.rationale));
            store.skills.insert(name, route);
            store.save_to(&store_path)?;
        }
        SkillCommands::Read { name, file } => {
            if let Some((addr, token)) = crate::agent_bridge::bridge_env() {
                let resp = crate::agent_bridge::call_bridge(&addr, &token, crate::agent_bridge::BridgeOp::SkillRead { name, file }).await?;
                println!("{}", resp.output);
                if !resp.ok { bail!("skill read failed"); }
                return Ok(());
            }
            let skills = discover_skills(ws, data_dir, &store);
            let out = exec_read_skill(&skills, &name, file.as_deref());
            println!("{out}");
            if out.starts_with("Error:") { bail!("skill read failed"); }
        }
    }
    Ok(())
}

async fn set_skill_enabled(store: &mut ExtensionsStore, store_path: &Path, ws: &Path, data_dir: &Path, settings: &UserSettings, name: &str, en: bool) -> Result<()> {
    if let Some(r) = store.skills.get_mut(name) {
        r.enabled = en;
    } else {
        let skills = discover_skills(ws, data_dir, store);
        let s = skills.iter().find(|x| x.name == name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
        let mut r = auto_route(&s.to_route_subject(), None, &s.source, settings, None).await;
        r.enabled = en;
        store.skills.insert(name.to_string(), r);
    }
    store.save_to(store_path)?;
    CliFmt::auto().ok(format!("Skill '{name}' {}.", if en { "enabled" } else { "disabled" }));
    Ok(())
}

pub async fn run_mcp_cli(action: Option<McpCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let store_path = ExtensionsStore::path_in(cfg_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    let sess = SessionStore::new(data_dir.to_path_buf());
    let proj = sess.ensure_project(ws)?;
    let f = CliFmt::auto();
    match action.unwrap_or(McpCommands::List) {
        McpCommands::List => {
            let list = discover_mcp_servers(ws, cfg_dir, data_dir, &store, &proj.trusted_mcp_servers);
            if list.is_empty() { f.info("No MCP servers configured. Use `mochi mcp add <name> --cmd <bin> | --url <url>`."); return Ok(()); }
            f.heading("MCP Servers");
            for m in list {
                let r = store.mcps.get(&m.name);
                let st = if !m.trusted { format!("{}! Untrust {}", f.yellow, f.reset) } else { f.state_dot(r.map(|x| x.enabled).unwrap_or(true)) };
                let ag = r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into());
                println!("  {st}  {:<20} {:<20} {}{} · {}{}", m.name, ag, f.dim, m.source, m.spec.url.as_deref().or(m.spec.command.as_deref()).unwrap_or("-"), f.reset);
            }
            println!();
        }
        McpCommands::Add { name, cmd, args, url, envs, headers } => {
            if cmd.is_none() && url.is_none() { bail!("provide --cmd <bin> or --url <url>"); }
            let mut env_map = BTreeMap::new();
            for kv in envs {
                if let Some((k, v)) = kv.split_once('=') { env_map.insert(k.to_string(), v.to_string()); }
            }
            let mut header_map = BTreeMap::new();
            for kv in headers {
                if let Some((k, v)) = kv.split_once(':') { header_map.insert(k.trim().to_string(), v.trim().to_string()); }
            }
            let spec = McpServerSpec { command: cmd, args, env: env_map, url, headers: header_map };
            let fp = spec.fingerprint();
            let ext_dir = ensure_extensions_repo(data_dir, Some(cfg_dir))?;
            let mcp_path = extensions_mcp_path(data_dir);
            let mut cfg = load_mcp_file(&mcp_path);
            cfg.mcp_servers.insert(name.clone(), spec);
            save_mcp_file(&mcp_path, &cfg)?;
            let _ = git_commit_if_dirty(&ext_dir, &format!("feat(mcp/{name}): add MCP server"));
            store.approve_mcp_hash(&name, fp);
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let cached = mgr.probe_server(&name).await.ok();
            let route = auto_route(&mcp_route_subject(&name, cached.as_ref()), store.mcps.get(&name), "user", &settings, None).await;
            f.ok(format!("Added MCP '{name}' ({} tools) -> {} ({})", cached.as_ref().map(|c| c.tools.len()).unwrap_or(0), format_badges(&route.agents), route.rationale));
            store.mcps.insert(name, route);
            store.save_to(&store_path)?;
        }
        McpCommands::Remove { name } => {
            let ext_dir = ensure_extensions_repo(data_dir, Some(cfg_dir))?;
            let mcp_path = extensions_mcp_path(data_dir);
            let mut cfg = load_mcp_file(&mcp_path);
            cfg.mcp_servers.remove(&name);
            save_mcp_file(&mcp_path, &cfg)?;
            let legacy_path = cfg_dir.join("mcp.json");
            if legacy_path.is_file() {
                let mut lcfg = load_mcp_file(&legacy_path);
                if lcfg.mcp_servers.remove(&name).is_some() {
                    let _ = save_mcp_file(&legacy_path, &lcfg);
                }
            }
            let _ = git_commit_if_dirty(&ext_dir, &format!("chore(mcp/{name}): remove MCP server"));
            store.mcps.remove(&name);
            store.approved_mcp_hashes.remove(&name);
            store.save_to(&store_path)?;
            f.ok(format!("Removed MCP server '{name}'."));
        }
        McpCommands::Enable { name } => {
            let r = store.mcps.get_mut(&name).ok_or_else(|| anyhow::anyhow!("MCP '{name}' has no route entry; run `mochi mcp test {name}` first"))?;
            r.enabled = true;
            store.save_to(&store_path)?;
            f.ok(format!("MCP '{name}' enabled."));
        }
        McpCommands::Disable { name } => {
            let r = store.mcps.get_mut(&name).ok_or_else(|| anyhow::anyhow!("MCP '{name}' has no route entry; run `mochi mcp test {name}` first"))?;
            r.enabled = false;
            store.save_to(&store_path)?;
            f.ok(format!("MCP '{name}' disabled."));
        }
        McpCommands::Trust { name } => {
            if let Some(target) = name {
                let all = discover_mcp_servers(ws, cfg_dir, data_dir, &store, &proj.trusted_mcp_servers);
                let srv = all.iter().find(|s| s.name == target)
                    .ok_or_else(|| anyhow::anyhow!("MCP server '{target}' not found"))?;
                if !srv.trusted {
                    sess.trust_project_mcp(&proj.id, std::slice::from_ref(&target))?;
                }
                store.approve_mcp_hash(&target, srv.spec.fingerprint());
                store.save_to(&store_path)?;
                f.ok(format!("Approved host MCP server '{target}' ({}).", srv.spec.display_target()));
                return Ok(());
            }
            let names: Vec<String> = load_mcp_file(&ws.join(".mcp.json")).mcp_servers.keys().cloned().collect();
            if names.is_empty() { f.info("No project .mcp.json servers to trust."); return Ok(()); }
            sess.trust_project_mcp(&proj.id, &names)?;
            for (n, sp) in load_mcp_file(&ws.join(".mcp.json")).mcp_servers {
                store.approve_mcp_hash(&n, sp.fingerprint());
            }
            store.save_to(&store_path)?;
            f.ok(format!("Trusted project MCP servers: {}", names.join(", ")));
        }
        McpCommands::Test { name } => {
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let cached = mgr.probe_server(&name).await?;
            f.ok(format!("MCP '{name}' OK: {} tool(s), {} resource(s)", cached.tools.len(), cached.resources.len()));
            for t in &cached.tools { println!("  [{}] {}: {}", if is_tool_read_only(t) { "RO" } else { "RW" }, t.name, t.description); }
            if let std::collections::btree_map::Entry::Vacant(e) = store.mcps.entry(name) {
                let route = auto_route(&mcp_route_subject(e.key(), Some(&cached)), None, "user", &settings, None).await;
                e.insert(route);
                store.save_to(&store_path)?;
            }
        }
        McpCommands::Route { name, agents } => {
            let cache = McpSchemaCache::load(data_dir);
            let route = if agents == "auto" { auto_route(&mcp_route_subject(&name, cache.servers.get(&name)), None, "user", &settings, None).await } else {
                ExtensionRoute { enabled: store.mcps.get(&name).map(|p| p.enabled).unwrap_or(true), agents: AgentRole::parse_csv(&agents)?, rationale: "user override".into(), locked: true, source: "user".into() }
            };
            f.ok(format!("Routed MCP '{name}' -> {} ({})", format_badges(&route.agents), route.rationale));
            store.mcps.insert(name, route);
            store.save_to(&store_path)?;
        }
        McpCommands::Call { server, tool, args } => {
            let parsed: serde_json::Value = serde_json::from_str(&args).unwrap_or_else(|_| serde_json::json!({}));
            if let Some((addr, token)) = crate::agent_bridge::bridge_env() {
                let resp = crate::agent_bridge::call_bridge(&addr, &token, crate::agent_bridge::BridgeOp::McpCall { server, tool, arguments: parsed }).await?;
                println!("{}", resp.output);
                if !resp.ok { bail!("mcp call failed"); }
                return Ok(());
            }
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let out = mgr.call_tool(&server, &tool, parsed, AgentRole::Executor).await;
            println!("{out}");
            if out.starts_with("Error") { bail!("mcp call failed"); }
        }
        McpCommands::Read { server, uri } => {
            if let Some((addr, token)) = crate::agent_bridge::bridge_env() {
                let resp = crate::agent_bridge::call_bridge(&addr, &token, crate::agent_bridge::BridgeOp::McpReadResource { server, uri }).await?;
                println!("{}", resp.output);
                if !resp.ok { bail!("mcp read failed"); }
                return Ok(());
            }
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let out = mgr.read_resource(&server, &uri, AgentRole::Executor).await;
            println!("{out}");
            if out.starts_with("Error") { bail!("mcp read failed"); }
        }
    }
    Ok(())
}

pub async fn run_plugin_cli(action: Option<PluginCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(cfg_dir));
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    let f = CliFmt::auto();
    match action.unwrap_or(PluginCommands::List) {
        PluginCommands::List => {
            if store.plugins.is_empty() { f.info("No plugins installed. Use `mochi plugin install <path|git-url|name@marketplace>`."); return Ok(()); }
            f.heading("Plugins");
            for p in store.plugins.values() {
                println!("  {}  {:<20} v{:<8} {}skills:{} mcps:{} · {}{}", f.state_dot(p.enabled), p.name, p.version, f.dim, p.skills.len(), p.mcps.len(), p.description, f.reset);
            }
            println!();
        }
        PluginCommands::Install { source } => {
            let rec = install_plugin(&source, ws, cfg_dir, data_dir, &settings, None).await?;
            f.ok(format!("Installed plugin '{}' ({} skill(s), {} MCP server(s)).", rec.name, rec.skills.len(), rec.mcps.len()));
        }
        PluginCommands::Enable { name } => {
            set_plugin_enabled(&name, true, cfg_dir)?;
            f.ok(format!("Plugin '{name}' enabled (along with bundled skills & MCPs)."));
        }
        PluginCommands::Disable { name } => {
            set_plugin_enabled(&name, false, cfg_dir)?;
            f.ok(format!("Plugin '{name}' disabled (along with bundled skills & MCPs)."));
        }
        PluginCommands::Remove { name } => {
            let ok = remove_plugin(&name, cfg_dir, data_dir)?;
            if ok { f.ok(format!("Removed plugin '{name}'.")); } else { f.warn(format!("Plugin '{name}' not installed.")); }
        }
        PluginCommands::Marketplace { action } => match action.unwrap_or(MarketplaceCommands::List) {
            MarketplaceCommands::List => {
                if store.marketplaces.is_empty() { f.info("No marketplaces configured."); }
                for m in &store.marketplaces { println!("  {:<20} {}", m.name, m.source); }
            }
            MarketplaceCommands::Add { source } => {
                let e = add_marketplace(&source, cfg_dir)?;
                f.ok(format!("Added marketplace '{}' ({}).", e.name, e.source));
            }
            MarketplaceCommands::Remove { name } => {
                if remove_marketplace(&name, cfg_dir)? { f.ok(format!("Removed marketplace '{name}'.")); }
                else { f.warn(format!("Marketplace '{name}' not found.")); }
            }
        },
    }
    Ok(())
}

pub async fn run_web_cli(action: WebCommands, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    match action {
        WebCommands::Search { query, category, location, language, page, fresh, limit } => {
            let opts = crate::web_search::SearchOptions {
                category: category.as_deref(),
                limit,
                fresh,
                location: location.as_deref(),
                language: language.as_deref(),
                page,
            };
            let client = RustXngClient::new(data_dir.to_path_buf(), settings.web_search_port, settings.web_search_url.clone())
                .with_exa(settings.is_exa_active().then(|| settings.resolve_exa_api_key()).flatten(), None)
                .with_tinyfish(settings.is_tinyfish_active().then(|| settings.resolve_tinyfish_api_key()).flatten(), None)
                .with_firecrawl(settings.is_firecrawl_active(), settings.resolve_firecrawl_api_key(), None)
                .with_freellmapi(
                    settings.is_freellmapi_search_active().then(|| settings.api_key_for("freellmapi")).flatten(),
                    Some(settings.freellmapi_search_endpoint()),
                )
                .with_rustxng_enabled(settings.rustxng_enabled);
            let resp = client.search_full(&query, opts).await?;
            println!("{}", resp.format_compact());
        }
        WebCommands::Fetch { urls, format, render } => {
            let format = crate::tinyfish::TinyFetchFormat::parse(format.as_deref());
            let tf_key = settings.is_tinyfish_active().then(|| settings.resolve_tinyfish_api_key()).flatten();
            let fetcher = WebFetcher::new(DEFAULT_MAX_CHARS, false)
                .with_tinyfish(tf_key, None)
                .with_firecrawl(settings.is_firecrawl_active(), settings.resolve_firecrawl_api_key(), None);
            let opts = crate::web_fetch::FetchOptions { format, render };
            for (idx, res) in fetcher.fetch_batch(&urls, opts).await.into_iter().enumerate() {
                if idx > 0 { println!("\n---\n"); }
                match res {
                    Ok(page) => println!("{}", page.format_compact()),
                    Err(e) => CliFmt::stderr().err(format!("Error fetching {}: {e}", urls[idx])),
                }
            }
        }
    }
    Ok(())
}

pub async fn run_ext_cli(
    action: Option<ExtCommands>,
    ws: &Path,
    cfg_dir: &Path,
    data_dir: &Path,
) -> Result<()> {
    let cfg_path = cfg_dir.join("config.json");
    let mut settings = UserSettings::load_from(&cfg_path).unwrap_or_default();
    let store_path = ExtensionsStore::path_in(cfg_dir);
    let store = ExtensionsStore::load_from(&store_path);
    let sess = SessionStore::new(data_dir.to_path_buf());
    let proj = sess.ensure_project(ws).ok();
    let trusted: Vec<String> = proj.as_ref().map(|p| p.trusted_mcp_servers.clone()).unwrap_or_default();
    let f = CliFmt::auto();

    match action.unwrap_or(ExtCommands::Status) {
        ExtCommands::Status => {
            let ext_dir = ensure_extensions_repo(data_dir, Some(cfg_dir))?;
            let skills = discover_skills(ws, data_dir, &store);
            let mcps = discover_mcp_servers(ws, cfg_dir, data_dir, &store, &trusted);
            let commits = git_commit_count(data_dir);
            let ext = &settings.extensions;
            f.heading("Mochi Extensions");
            f.kv("Repo", ext_dir.display().to_string());
            f.kv("Git commits", commits.to_string());
            f.kv(
                "Installed",
                format!(
                    "{} skill(s) · {} MCP(s) · {} plugin(s)",
                    skills.len(),
                    mcps.len(),
                    store.plugins.len()
                ),
            );
            f.kv("Shared sources", ext.enabled_sources_summary());
            f.kv(
                "Self-evolve",
                if ext.auto_evolve { "Auto (after verified runs)" } else { "Manual" },
            );
            f.kv(
                "Confirm MCPs",
                if ext.confirm_new_mcps { "Ask before new/changed host MCPs" } else { "Auto-trust" },
            );
            println!();
        }
        ExtCommands::Sources { action } => match action.unwrap_or(ExtSourceCommands::List) {
            ExtSourceCommands::List => {
                let ext = &settings.extensions;
                f.heading("Shared Discovery Sources (Read-Only)");
                println!("  {}  {:<18} ~/.agents/skills", f.state_dot(ext.sync_user_agents_skills), "user-agents");
                println!("  {}  {:<18} <ws>/.agents/skills, <ws>/.claude/skills", f.state_dot(ext.sync_project_shared_skills), "project-skills");
                println!("  {}  {:<18} <ws>/.mcp.json", f.state_dot(ext.sync_project_mcp), "project-mcp");
                println!("  {}  {:<18} ~/.claude/plugins, ~/.codex/skills", f.state_dot(ext.sync_external_plugins), "external-plugins");
                for d in &ext.custom_discovery_dirs {
                    println!("  {}  {:<18} {}", f.state_dot(true), "custom-dir", d);
                }
                println!();
                f.info("Shared folders stay strictly read-only. Enable with `mochi ext sources enable <source>`.");
            }
            ExtSourceCommands::Enable { source } => {
                apply_source_toggle(&mut settings, &source, true)?;
                settings.save_to(&cfg_path)?;
                let rep = sync_from_settings(ws, data_dir, cfg_dir, &settings)?;
                f.ok(format!("Enabled '{source}' and synced ({}).", rep.summary()));
            }
            ExtSourceCommands::Disable { source } => {
                apply_source_toggle(&mut settings, &source, false)?;
                settings.save_to(&cfg_path)?;
                let rep = sync_from_settings(ws, data_dir, cfg_dir, &settings)?;
                f.ok(format!("Disabled '{source}' and synced ({}).", rep.summary()));
            }
            ExtSourceCommands::AddDir { path } => {
                if !settings.extensions.custom_discovery_dirs.contains(&path) {
                    settings.extensions.custom_discovery_dirs.push(path.clone());
                }
                settings.save_to(&cfg_path)?;
                let rep = sync_from_settings(ws, data_dir, cfg_dir, &settings)?;
                f.ok(format!("Added custom discovery dir '{path}' ({}).", rep.summary()));
            }
            ExtSourceCommands::RmDir { path } => {
                settings.extensions.custom_discovery_dirs.retain(|p| p != &path);
                settings.save_to(&cfg_path)?;
                let rep = sync_from_settings(ws, data_dir, cfg_dir, &settings)?;
                f.ok(format!("Removed custom discovery dir '{path}' ({}).", rep.summary()));
            }
        },
        ExtCommands::Sync => {
            let rep = sync_from_settings(ws, data_dir, cfg_dir, &settings)?;
            f.ok(format!("Sync complete: {}", rep.summary()));
        }
        ExtCommands::History { limit } => {
            let commits = git_history(data_dir, limit);
            if commits.is_empty() {
                f.info("No extension commits yet.");
                return Ok(());
            }
            f.heading("Extensions Git History");
            for c in commits {
                println!("  {}{}{}  {:<56} {}{}{}", f.accent, c.sha, f.reset, c.subject, f.dim, c.date, f.reset);
            }
            println!();
        }
        ExtCommands::Search { queries, limit } => {
            if let Some((addr, token)) = crate::agent_bridge::bridge_env() {
                let resp = crate::agent_bridge::call_bridge(
                    &addr,
                    &token,
                    crate::agent_bridge::BridgeOp::ExtSearch { queries },
                )
                .await?;
                println!("{}", resp.output);
                if !resp.ok {
                    bail!("extension search failed");
                }
                return Ok(());
            }
            let (hits, total) = search_extensions_fts_batch(ws, data_dir, None, &store, None, &queries, limit)?;
            if total == 0 {
                f.info("0 extensions installed.");
                return Ok(());
            }
            if hits.is_empty() {
                f.info(format!("0/{total} extensions matched."));
                return Ok(());
            }
            for h in hits {
                println!("  [{} · {}] {:<24} {}", h.kind, h.scope, h.name, h.description);
            }
        }
        ExtCommands::Adapt { sources, goal } => {
            let chain = ProviderChainClient::from_settings(&settings, None)
                .ok_or_else(|| anyhow::anyhow!("No LLM provider configured. Run `mochi setup` first."))?;
            let llm: Arc<dyn crate::llm::LlmClient> = Arc::new(chain);
            let cfg = MochiConfig::for_workspace(ws).with_settings(&settings);
            let req = match goal {
                Some(g) => format!("Adapt the following external extension source(s) for Mochi's multi-agent roles:\nSources: {}\nGoal: {g}", sources.join(", ")),
                None => format!("Adapt the following external extension source(s) for Mochi's multi-agent roles:\nSources: {}", sources.join(", ")),
            };
            f.info(format!("Running SystemEnhancer ({}) to adapt extension(s)...", cfg.enhancer_model));
            let summary = crate::ext_maintainer::run_extension_request(&cfg, llm, &req).await?;
            f.ok(summary);
        }
        ExtCommands::Policy { auto_evolve, confirm_new_mcps } => {
            if let Some(v) = auto_evolve {
                settings.extensions.auto_evolve = v;
            }
            if let Some(v) = confirm_new_mcps {
                settings.extensions.confirm_new_mcps = v;
            }
            settings.save_to(&cfg_path)?;
            f.ok(format!(
                "Policy saved: auto_evolve={}, confirm_new_mcps={}",
                settings.extensions.auto_evolve, settings.extensions.confirm_new_mcps
            ));
        }
    }
    Ok(())
}

fn apply_source_toggle(settings: &mut UserSettings, source: &str, enable: bool) -> Result<()> {
    let ext = &mut settings.extensions;
    match source.to_ascii_lowercase().as_str() {
        "user-agents" | "agents" | "~/.agents/skills" => ext.sync_user_agents_skills = enable,
        "project-skills" | "project" => ext.sync_project_shared_skills = enable,
        "project-mcp" | "mcp" => ext.sync_project_mcp = enable,
        "external-plugins" | "plugins" => ext.sync_external_plugins = enable,
        "all" => {
            ext.sync_user_agents_skills = enable;
            ext.sync_project_shared_skills = enable;
            ext.sync_project_mcp = enable;
            ext.sync_external_plugins = enable;
        }
        "none" if !enable => {
            ext.sync_user_agents_skills = false;
            ext.sync_project_shared_skills = false;
            ext.sync_project_mcp = false;
            ext.sync_external_plugins = false;
        }
        other => bail!(
            "Unknown discovery source '{other}'. Valid values: user-agents, project-skills, project-mcp, external-plugins, all."
        ),
    }
    Ok(())
}
