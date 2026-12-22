use crate::{
    banner::CliFmt, config::{MochiConfig, UserSettings},
    ext_router::{AgentRole, ExtensionRoute, ExtensionsStore, RouteSubject, auto_route},
    ext_store::{ensure_extensions_repo, extensions_mcp_path, git_commit_count, git_commit_if_dirty, git_history, search_extensions_fts_batch, sync_from_settings},
    mcp_client::McpManager,
    mcp_config::{McpSchemaCache, McpServerSpec, discover_mcp_servers, is_tool_read_only, load_mcp_file, mcp_route_subject, save_mcp_file},
    plugins::{add_marketplace, install_plugin, remove_marketplace, remove_plugin, set_plugin_enabled},
    provider_chain::ProviderChainClient, session::SessionStore, skills::{discover_skills, exec_read_skill_for_role_typed, install_skill, remove_skill},
    web_fetch::{DEFAULT_MAX_CHARS, WebFetcher}, web_search::RustXngClient,
};
use anyhow::{Context, Result, bail};
use clap::Subcommand;
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Subcommand)]
pub enum ExtSourceCommands {
    #[command(visible_alias = "ls", about = "List all shared discovery folders and whether each is enabled")] List,
    #[command(about = "Enable a shared discovery folder (user-agents | project-skills | project-mcp | external-plugins | all) and sync")] Enable { source: String },
    #[command(about = "Disable a shared discovery folder (user-agents | project-skills | project-mcp | external-plugins | all) and clean unmodified synced copies")] Disable { source: String },
    #[command(about = "Add a custom read-only shared skills folder and sync")] AddDir { path: String },
    #[command(about = "Remove a custom shared skills folder and clean unmodified synced copies")] RmDir { path: String },
}
#[derive(Subcommand)]
pub enum ExtCommands {
    #[command(about = "Show Mochi's git-versioned extensions repo, discovery sources, policy, and installed counts")] Status,
    #[command(about = "Manage opt-in shared discovery folders (default: none)")] Sources { #[command(subcommand)] action: Option<ExtSourceCommands> },
    #[command(about = "Sync enabled shared discovery folders into Mochi's git-versioned extensions repo")] Sync,
    #[command(about = "Show git commit history of Mochi's extensions evolution")] History { #[arg(long, default_value_t = 15)] limit: usize },
    #[command(about = "Search enabled Skills, MCPs, and Plugins via Mochi's FTS5 index")] Search { #[arg(help = "One or more keyword/topic queries (empty lists top installed extensions)")] queries: Vec<String>, #[arg(long, default_value_t = 15)] limit: usize },
    #[command(about = "Clone/fetch and adapt external skills, MCPs, or plugins for Mochi's multi-agent roles via SystemEnhancer")] Adapt { #[arg(required = true)] sources: Vec<String>, #[arg(long)] goal: Option<String> },
    #[command(about = "Toggle autonomous extension policies (`--auto-evolve`, `--confirm-new-mcps`)")] Policy { #[arg(long)] auto_evolve: Option<bool>, #[arg(long)] confirm_new_mcps: Option<bool> },
}
#[derive(Subcommand)]
pub enum SkillCommands {
    #[command(visible_alias = "ls")] List, #[command(visible_alias = "install")] Add { source: String }, #[command(visible_alias = "rm")] Remove { name: String },
    Enable { name: String }, Disable { name: String }, Route { name: String, #[arg(long, default_value = "auto")] agents: String },
    #[command(about = "Read a skill's SKILL.md (or relative file inside the skill directory)")] Read { name: String, #[arg(long)] file: Option<String> },
}
#[derive(Subcommand)]
pub enum McpCommands {
    #[command(visible_alias = "ls")] List,
    Add { name: String, #[arg(long)] cmd: Option<String>, #[arg(long = "arg")] args: Vec<String>, #[arg(long)] url: Option<String>, #[arg(long = "env")] envs: Vec<String>, #[arg(long = "header")] headers: Vec<String> },
    #[command(visible_alias = "rm")] Remove { name: String }, Enable { name: String }, Disable { name: String },
    Trust { #[arg(help = "Optional MCP server name to approve (omit to trust all servers in workspace `.mcp.json`)")] name: Option<String> },
    Test { name: String }, Route { name: String, #[arg(long, default_value = "auto")] agents: String },
    #[command(about = "Call a tool on a configured MCP server")] Call { server: String, tool: String, #[arg(default_value = "{}")] args: String },
    #[command(about = "Read a resource URI from a configured MCP server")] Read { server: String, uri: String },
}
#[derive(Subcommand)]
pub enum MarketplaceCommands { #[command(visible_alias = "ls")] List, Add { source: String }, #[command(visible_alias = "rm")] Remove { name: String } }
#[derive(Subcommand)]
pub enum PluginCommands {
    #[command(visible_alias = "ls")] List, #[command(visible_alias = "add")] Install { source: String }, Enable { name: String }, Disable { name: String },
    #[command(visible_alias = "rm")] Remove { name: String }, Marketplace { #[command(subcommand)] action: Option<MarketplaceCommands> },
}
#[derive(Subcommand)]
pub enum WebCommands {
    Search { query: String, #[arg(long)] category: Option<String>, #[arg(long)] location: Option<String>, #[arg(long)] language: Option<String>, #[arg(long)] page: Option<usize>, #[arg(long)] fresh: bool, #[arg(long, default_value_t = 6)] limit: usize },
    Fetch { #[arg(required = true)] urls: Vec<String>, #[arg(long)] format: Option<String>, #[arg(long)] render: bool },
}

pub fn format_badges(agents: &[AgentRole]) -> String {
    if agents.is_empty() { "(none)".into() } else { agents.iter().map(|a| format!("[{}]", a.badge())).collect::<Vec<_>>().join("") }
}
fn load_settings(cfg_dir: &Path) -> Result<UserSettings> {
    let p = cfg_dir.join("config.json");
    if p.exists() { UserSettings::load_from(&p) } else { Ok(UserSettings::default()) }
}
async fn resolve_route(agents: &str, existing: Option<&ExtensionRoute>, source: &str, subj: &RouteSubject, settings: &UserSettings) -> Result<ExtensionRoute> {
    if agents == "auto" { Ok(auto_route(subj, None, source, settings, None).await) }
    else { Ok(ExtensionRoute { enabled: existing.map(|p| p.enabled).unwrap_or(true), agents: AgentRole::parse_csv(agents)?, rationale: "user override".into(), locked: true, source: source.into() }) }
}
fn edit_ext_mcp(data_dir: &Path, commit_msg: &str, edit: impl FnOnce(&mut BTreeMap<String, McpServerSpec>)) -> Result<()> {
    let (ext_dir, mcp_path) = (ensure_extensions_repo(data_dir)?, extensions_mcp_path(data_dir));
    let mut cfg = load_mcp_file(&mcp_path); edit(&mut cfg.mcp_servers); save_mcp_file(&mcp_path, &cfg)?;
    let _ = git_commit_if_dirty(&ext_dir, commit_msg); Ok(())
}

pub async fn run_skill_cli(action: Option<SkillCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let (store_path, settings, f) = (ExtensionsStore::path_in(cfg_dir), load_settings(cfg_dir)?, CliFmt::auto());
    let mut store = ExtensionsStore::load_from(&store_path);
    match action.unwrap_or(SkillCommands::List) {
        SkillCommands::List => {
            let skills = discover_skills(ws, data_dir, &store);
            if skills.is_empty() { f.info("No skills installed. Use `mochi skill add <path|git-url>`."); return Ok(()); }
            f.heading("Skills");
            for s in skills {
                let r = store.skills.get(&s.name);
                println!("  {}  {:<22} {:<20} {}{} · {}{}", f.state_dot(r.map(|x| x.enabled).unwrap_or(true)), s.name, r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()), f.dim, s.source, s.description.chars().take(54).collect::<String>(), f.reset);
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
            let ok = remove_skill(&name, data_dir)?; store.skills.remove(&name); store.save_to(&store_path)?;
            if ok { f.ok(format!("Removed skill '{name}'.")); } else { f.warn(format!("Skill '{name}' not found.")); }
        }
        SkillCommands::Enable { name } => set_skill_enabled(&mut store, &store_path, ws, data_dir, &settings, &name, true).await?,
        SkillCommands::Disable { name } => set_skill_enabled(&mut store, &store_path, ws, data_dir, &settings, &name, false).await?,
        SkillCommands::Route { name, agents } => {
            let skills = discover_skills(ws, data_dir, &store);
            let s = skills.iter().find(|x| x.name == name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
            let route = resolve_route(&agents, store.skills.get(&name), &s.source, &s.to_route_subject(), &settings).await?;
            f.ok(format!("Routed skill '{name}' -> {} ({})", format_badges(&route.agents), route.rationale));
            store.skills.insert(name, route); store.save_to(&store_path)?;
        }
        SkillCommands::Read { name, file } => {
            let (ok, out) = exec_read_skill_for_role_typed(&discover_skills(ws, data_dir, &store), None, &name, file.as_deref());
            println!("{out}");
            if !ok { bail!("skill read failed"); }
        }
    }
    Ok(())
}

async fn set_skill_enabled(store: &mut ExtensionsStore, store_path: &Path, ws: &Path, data_dir: &Path, settings: &UserSettings, name: &str, en: bool) -> Result<()> {
    if let Some(r) = store.skills.get_mut(name) { r.enabled = en; } else {
        let skills = discover_skills(ws, data_dir, store);
        let s = skills.iter().find(|x| x.name == name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
        let mut r = auto_route(&s.to_route_subject(), None, &s.source, settings, None).await;
        r.enabled = en; store.skills.insert(name.to_string(), r);
    }
    store.save_to(store_path)?; CliFmt::auto().ok(format!("Skill '{name}' {}.", if en { "enabled" } else { "disabled" })); Ok(())
}

pub async fn run_mcp_cli(action: Option<McpCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let (store_path, settings, sess, f) = (ExtensionsStore::path_in(cfg_dir), load_settings(cfg_dir)?, SessionStore::new(data_dir.to_path_buf()), CliFmt::auto());
    let (mut store, proj) = (ExtensionsStore::load_from(&store_path), sess.ensure_project(ws)?);
    let make_mgr = |st: &ExtensionsStore| McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), st.clone(), &proj.trusted_mcp_servers);
    let set_en = |st: &mut ExtensionsStore, name: &str, en: bool| -> Result<()> {
        st.mcps.get_mut(name).ok_or_else(|| anyhow::anyhow!("MCP '{name}' has no route entry; run `mochi mcp test {name}` first"))?.enabled = en;
        st.save_to(&store_path)?; f.ok(format!("MCP '{name}' {}.", if en { "enabled" } else { "disabled" })); Ok(())
    };
    match action.unwrap_or(McpCommands::List) {
        McpCommands::List => {
            let list = discover_mcp_servers(ws, data_dir, &store, &proj.trusted_mcp_servers);
            if list.is_empty() { f.info("No MCP servers configured. Use `mochi mcp add <name> --cmd <bin> | --url <url>`."); return Ok(()); }
            f.heading("MCP Servers");
            for m in list {
                let r = store.mcps.get(&m.name);
                let st = if !m.trusted { format!("{}! Untrust {}", f.yellow, f.reset) } else { f.state_dot(r.map(|x| x.enabled).unwrap_or(true)) };
                println!("  {st}  {:<20} {:<20} {}{} · {}{}", m.name, r.map(|x| format_badges(&x.agents)).unwrap_or_else(|| "[Spec][Exec]".into()), f.dim, m.source, m.spec.url.as_deref().or(m.spec.command.as_deref()).unwrap_or("-"), f.reset);
            }
            println!();
        }
        McpCommands::Add { name, cmd, args, url, envs, headers } => {
            if cmd.is_none() && url.is_none() { bail!("provide --cmd <bin> or --url <url>"); }
            let mut env_map = BTreeMap::new();
            for kv in envs {
                let Some((k, v)) = kv.split_once('=') else { bail!("invalid --env '{kv}' (expected KEY=VALUE)"); };
                if k.trim().is_empty() { bail!("invalid --env '{kv}' (empty variable name)"); }
                env_map.insert(k.to_string(), v.to_string());
            }
            let mut header_map = BTreeMap::new();
            for kv in headers {
                let Some((k, v)) = kv.split_once(':') else { bail!("invalid --header '{kv}' (expected Name: Value)"); };
                if k.trim().is_empty() { bail!("invalid --header '{kv}' (empty header name)"); }
                header_map.insert(k.trim().to_string(), v.trim().to_string());
            }
            let spec = McpServerSpec { command: cmd, args, env: env_map, url, headers: header_map };
            let fp = spec.fingerprint();
            edit_ext_mcp(data_dir, &format!("feat(mcp/{name}): add MCP server"), |m| { m.insert(name.clone(), spec); })?;
            store.approve_mcp_hash(&name, fp);
            let cached = match make_mgr(&store).probe_server(&name).await {
                Ok(c) => c,
                Err(e) => {
                    let _ = edit_ext_mcp(data_dir, &format!("chore(mcp/{name}): rollback failed MCP server"), |m| { m.remove(&name); });
                    store.approved_mcp_hashes.remove(&name);
                    return Err(e).with_context(|| format!("probe MCP server '{name}' failed (changes rolled back)"));
                }
            };
            let route = auto_route(&mcp_route_subject(&name, Some(&cached)), store.mcps.get(&name), "user", &settings, None).await;
            f.ok(format!("Added MCP '{name}' ({} tools) -> {} ({})", cached.tools.len(), format_badges(&route.agents), route.rationale));
            store.mcps.insert(name, route); store.save_to(&store_path)?;
        }
        McpCommands::Remove { name } => {
            edit_ext_mcp(data_dir, &format!("chore(mcp/{name}): remove MCP server"), |m| { m.remove(&name); })?;
            store.mcps.remove(&name); store.approved_mcp_hashes.remove(&name); store.save_to(&store_path)?;
            f.ok(format!("Removed MCP server '{name}'."));
        }
        McpCommands::Enable { name } => set_en(&mut store, &name, true)?,
        McpCommands::Disable { name } => set_en(&mut store, &name, false)?,
        McpCommands::Trust { name: Some(target) } => {
            let all = discover_mcp_servers(ws, data_dir, &store, &proj.trusted_mcp_servers);
            let srv = all.iter().find(|s| s.name == target).ok_or_else(|| anyhow::anyhow!("MCP server '{target}' not found"))?;
            if !srv.trusted { sess.trust_project_mcp(&proj.id, std::slice::from_ref(&target))?; }
            store.approve_mcp_hash(&target, srv.spec.fingerprint()); store.save_to(&store_path)?;
            f.ok(format!("Approved host MCP server '{target}' ({}).", srv.spec.display_target()));
        }
        McpCommands::Trust { name: None } => {
            let servers = load_mcp_file(&ws.join(".mcp.json")).mcp_servers;
            let names: Vec<_> = servers.keys().cloned().collect();
            if names.is_empty() { f.info("No project .mcp.json servers to trust."); return Ok(()); }
            sess.trust_project_mcp(&proj.id, &names)?;
            for (n, sp) in servers { store.approve_mcp_hash(&n, sp.fingerprint()); }
            store.save_to(&store_path)?; f.ok(format!("Trusted project MCP servers: {}", names.join(", ")));
        }
        McpCommands::Test { name } => {
            let cached = make_mgr(&store).probe_server(&name).await?;
            f.ok(format!("MCP '{name}' OK: {} tool(s), {} resource(s)", cached.tools.len(), cached.resources.len()));
            for t in &cached.tools { println!("  [{}] {}: {}", if is_tool_read_only(t) { "RO" } else { "RW" }, t.name, t.description); }
            let subj = mcp_route_subject(&name, Some(&cached));
            if let std::collections::btree_map::Entry::Vacant(e) = store.mcps.entry(name) { e.insert(auto_route(&subj, None, "user", &settings, None).await); store.save_to(&store_path)?; }
        }
        McpCommands::Route { name, agents } => {
            let route = resolve_route(&agents, store.mcps.get(&name), "user", &mcp_route_subject(&name, McpSchemaCache::load(data_dir).servers.get(&name)), &settings).await?;
            f.ok(format!("Routed MCP '{name}' -> {} ({})", format_badges(&route.agents), route.rationale));
            store.mcps.insert(name, route); store.save_to(&store_path)?;
        }
        McpCommands::Call { server, tool, args } => {
            let parsed: serde_json::Value = serde_json::from_str(&args).with_context(|| format!("invalid JSON for `mochi mcp call --args`: {args}"))?;
            let (ok, out) = make_mgr(&store).call_tool_typed(&server, &tool, parsed, AgentRole::Executor).await;
            println!("{out}");
            if !ok { bail!("mcp call failed"); }
        }
        McpCommands::Read { server, uri } => {
            let (ok, out) = make_mgr(&store).read_resource_typed(&server, &uri, AgentRole::Executor).await;
            println!("{out}");
            if !ok { bail!("mcp read failed"); }
        }
    }
    Ok(())
}

pub async fn run_plugin_cli(action: Option<PluginCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let (store, settings, f) = (ExtensionsStore::load_from(&ExtensionsStore::path_in(cfg_dir)), load_settings(cfg_dir)?, CliFmt::auto());
    let set_en = |name: &str, en: bool| -> Result<()> { set_plugin_enabled(name, en, cfg_dir)?; f.ok(format!("Plugin '{name}' {} (along with bundled skills & MCPs).", if en { "enabled" } else { "disabled" })); Ok(()) };
    match action.unwrap_or(PluginCommands::List) {
        PluginCommands::List => {
            if store.plugins.is_empty() { f.info("No plugins installed. Use `mochi plugin install <path|git-url|name@marketplace>`."); return Ok(()); }
            f.heading("Plugins");
            for p in store.plugins.values() { println!("  {}  {:<20} v{:<8} {}skills:{} mcps:{} · {}{}", f.state_dot(p.enabled), p.name, p.version, f.dim, p.skills.len(), p.mcps.len(), p.description, f.reset); }
            println!();
        }
        PluginCommands::Install { source } => { let r = install_plugin(&source, ws, cfg_dir, data_dir, &settings, None).await?; f.ok(format!("Installed plugin '{}' ({} skill(s), {} MCP server(s)).", r.name, r.skills.len(), r.mcps.len())); }
        PluginCommands::Enable { name } => set_en(&name, true)?,
        PluginCommands::Disable { name } => set_en(&name, false)?,
        PluginCommands::Remove { name } => if remove_plugin(&name, cfg_dir, data_dir)? { f.ok(format!("Removed plugin '{name}'.")); } else { f.warn(format!("Plugin '{name}' not installed.")); },
        PluginCommands::Marketplace { action } => match action.unwrap_or(MarketplaceCommands::List) {
            MarketplaceCommands::List => { if store.marketplaces.is_empty() { f.info("No marketplaces configured."); } for m in &store.marketplaces { println!("  {:<20} {}", m.name, m.source); } }
            MarketplaceCommands::Add { source } => { let e = add_marketplace(&source, cfg_dir)?; f.ok(format!("Added marketplace '{}' ({}).", e.name, e.source)); }
            MarketplaceCommands::Remove { name } => if remove_marketplace(&name, cfg_dir)? { f.ok(format!("Removed marketplace '{name}'.")); } else { f.warn(format!("Marketplace '{name}' not found.")); },
        },
    }
    Ok(())
}

pub async fn run_web_cli(action: WebCommands, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let s = load_settings(cfg_dir)?;
    match action {
        WebCommands::Search { query, category, location, language, page, fresh, limit } => {
            let opts = crate::web_search::SearchOptions { category: category.as_deref(), limit, fresh, location: location.as_deref(), language: language.as_deref(), page };
            let client = RustXngClient::new(data_dir.to_path_buf(), s.web_search_port, s.web_search_url.clone())
                .with_exa(s.is_exa_active().then(|| s.resolve_exa_api_key()).flatten(), None)
                .with_tinyfish(s.is_tinyfish_active().then(|| s.resolve_tinyfish_api_key()).flatten(), None)
                .with_firecrawl(s.is_firecrawl_active(), s.resolve_firecrawl_api_key(), None)
                .with_freellmapi(s.is_freellmapi_search_active().then(|| s.api_key_for("freellmapi")).flatten(), Some(s.freellmapi_search_endpoint()))
                .with_rustxng_enabled(s.rustxng_enabled);
            println!("{}", client.search_full(&query, opts).await?.format_compact());
        }
        WebCommands::Fetch { urls, format, render } => {
            let fetcher = WebFetcher::new(DEFAULT_MAX_CHARS, false).with_tinyfish(s.is_tinyfish_active().then(|| s.resolve_tinyfish_api_key()).flatten(), None).with_firecrawl(s.is_firecrawl_active(), s.resolve_firecrawl_api_key(), None);
            let opts = crate::web_fetch::FetchOptions { format: crate::tinyfish::TinyFetchFormat::parse(format.as_deref()), render };
            let mut ok_count = 0usize;
            for (i, res) in fetcher.fetch_batch(&urls, opts).await.into_iter().enumerate() {
                if i > 0 { println!("\n---\n"); }
                match res {
                    Ok(p) => { ok_count += 1; println!("{}", p.format_compact()); }
                    Err(e) => CliFmt::stderr().err(format!("Error fetching {}: {e}", urls[i])),
                }
            }
            if ok_count == 0 { bail!("all {} URL fetch(es) failed", urls.len()); }
        }
    }
    Ok(())
}

pub async fn run_ext_cli(action: Option<ExtCommands>, ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let (cfg_path, store, f) = (cfg_dir.join("config.json"), ExtensionsStore::load_from(&ExtensionsStore::path_in(cfg_dir)), CliFmt::auto());
    let mut settings = load_settings(cfg_dir)?;
    let trusted: Vec<String> = SessionStore::new(data_dir.to_path_buf()).ensure_project(ws).ok().map(|p| p.trusted_mcp_servers).unwrap_or_default();
    match action.unwrap_or(ExtCommands::Status) {
        ExtCommands::Status => {
            let (ext_dir, skills, mcps, ext) = (ensure_extensions_repo(data_dir)?, discover_skills(ws, data_dir, &store), discover_mcp_servers(ws, data_dir, &store, &trusted), &settings.extensions);
            f.heading("Mochi Extensions"); f.kv("Repo", ext_dir.display().to_string()); f.kv("Git commits", git_commit_count(data_dir).to_string());
            f.kv("Installed", format!("{} skill(s) · {} MCP(s) · {} plugin(s)", skills.len(), mcps.len(), store.plugins.len())); f.kv("Shared sources", ext.enabled_sources_summary());
            f.kv("Self-evolve", if ext.auto_evolve { "Auto (after verified runs)" } else { "Manual" });
            f.kv("Confirm MCPs", if ext.confirm_new_mcps { "Ask before new/changed host MCPs" } else { "Auto-trust" }); println!();
        }
        ExtCommands::Sources { action } => match action.unwrap_or(ExtSourceCommands::List) {
            ExtSourceCommands::List => {
                let ext = &settings.extensions; f.heading("Shared Discovery Sources (Read-Only)");
                for (on, name, desc) in [(ext.sync_user_agents_skills, "user-agents", "~/.agents/skills"), (ext.sync_project_shared_skills, "project-skills", "<ws>/.agents/skills, <ws>/.claude/skills"), (ext.sync_project_mcp, "project-mcp", "<ws>/.mcp.json"), (ext.sync_external_plugins, "external-plugins", "~/.claude/plugins, ~/.codex/skills")] { println!("  {}  {:<18} {desc}", f.state_dot(on), name); }
                for d in &ext.custom_discovery_dirs { println!("  {}  {:<18} {d}", f.state_dot(true), "custom-dir"); }
                println!(); f.info("Shared folders stay strictly read-only. Enable with `mochi ext sources enable <source>`.");
            }
            act => {
                let verb = match act {
                    ExtSourceCommands::Enable { source } => { apply_source_toggle(&mut settings, &source, true)?; format!("Enabled '{source}' and synced") }
                    ExtSourceCommands::Disable { source } => { apply_source_toggle(&mut settings, &source, false)?; format!("Disabled '{source}' and synced") }
                    ExtSourceCommands::AddDir { path } => { if !settings.extensions.custom_discovery_dirs.contains(&path) { settings.extensions.custom_discovery_dirs.push(path.clone()); } format!("Added custom discovery dir '{path}'") }
                    ExtSourceCommands::RmDir { path } => { settings.extensions.custom_discovery_dirs.retain(|p| p != &path); format!("Removed custom discovery dir '{path}'") }
                    ExtSourceCommands::List => unreachable!(),
                };
                settings.save_to(&cfg_path)?; f.ok(format!("{verb} ({}).", sync_from_settings(ws, data_dir, &settings)?.summary()));
            }
        },
        ExtCommands::Sync => f.ok(format!("Sync complete: {}", sync_from_settings(ws, data_dir, &settings)?.summary())),
        ExtCommands::History { limit } => {
            let commits = git_history(data_dir, limit);
            if commits.is_empty() { f.info("No extension commits yet."); return Ok(()); }
            f.heading("Extensions Git History");
            for c in commits { println!("  {}{}{}  {:<56} {}{}{}", f.accent, c.sha, f.reset, c.subject, f.dim, c.date, f.reset); } println!();
        }
        ExtCommands::Search { queries, limit } => {
            let (hits, total) = search_extensions_fts_batch(ws, data_dir, None, &store, None, &queries, limit)?;
            if total == 0 { f.info("0 extensions installed."); } else if hits.is_empty() { f.info(format!("0/{total} extensions matched.")); } else { for h in hits { println!("  [{} · {}] {:<24} {}", h.kind, h.scope, h.name, h.description); } }
        }
        ExtCommands::Adapt { sources, goal } => {
            let chain = ProviderChainClient::from_settings(&settings, None).ok_or_else(|| anyhow::anyhow!("No LLM provider configured. Run `mochi setup` first."))?;
            let (llm, cfg) = (Arc::new(chain) as Arc<dyn crate::llm::LlmClient>, MochiConfig::for_workspace(ws).with_settings(&settings));
            let req = match goal { Some(g) => format!("Adapt the following external extension source(s) for Mochi's multi-agent roles:\nSources: {}\nGoal: {g}", sources.join(", ")), None => format!("Adapt the following external extension source(s) for Mochi's multi-agent roles:\nSources: {}", sources.join(", ")) };
            f.info(format!("Running SystemEnhancer ({}) to adapt extension(s)...", cfg.specifier_model));
            f.ok(crate::ext_maintainer::run_extension_request(&cfg, llm, &req).await?);
        }
        ExtCommands::Policy { auto_evolve, confirm_new_mcps } => {
            if let Some(v) = auto_evolve { settings.extensions.auto_evolve = v; }
            if let Some(v) = confirm_new_mcps { settings.extensions.confirm_new_mcps = v; }
            settings.save_to(&cfg_path)?; f.ok(format!("Policy saved: auto_evolve={}, confirm_new_mcps={}", settings.extensions.auto_evolve, settings.extensions.confirm_new_mcps));
        }
    }
    Ok(())
}

fn apply_source_toggle(settings: &mut UserSettings, source: &str, enable: bool) -> Result<()> {
    let e = &mut settings.extensions;
    match source.to_ascii_lowercase().as_str() {
        "user-agents" | "agents" | "~/.agents/skills" => e.sync_user_agents_skills = enable,
        "project-skills" | "project" => e.sync_project_shared_skills = enable,
        "project-mcp" | "mcp" => e.sync_project_mcp = enable,
        "external-plugins" | "plugins" => e.sync_external_plugins = enable,
        "all" => (e.sync_user_agents_skills, e.sync_project_shared_skills, e.sync_project_mcp, e.sync_external_plugins) = (enable, enable, enable, enable),
        "none" if !enable => (e.sync_user_agents_skills, e.sync_project_shared_skills, e.sync_project_mcp, e.sync_external_plugins) = (false, false, false, false),
        other => bail!("Unknown discovery source '{other}'. Valid values: user-agents, project-skills, project-mcp, external-plugins, all."),
    }
    Ok(())
}
