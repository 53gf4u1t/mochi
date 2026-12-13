use std::{collections::BTreeMap, path::Path};
use anyhow::{Result, bail};
use crate::{
    banner::CliFmt,
    config::UserSettings,
    ext_router::{AgentRole, ExtensionRoute, ExtensionsStore, auto_route},
    mcp_client::McpManager,
    mcp_config::{McpSchemaCache, McpServerSpec, discover_mcp_servers, is_tool_read_only, load_mcp_file, mcp_route_subject, save_mcp_file},
    plugins::{add_marketplace, install_plugin, remove_marketplace, remove_plugin, set_plugin_enabled},
    session::SessionStore,
    skills::{discover_skills, install_skill, remove_skill},
    web_fetch::{DEFAULT_MAX_CHARS, WebFetcher},
    web_search::RustXngClient,
};

pub fn format_badges(agents: &[AgentRole]) -> String {
    if agents.is_empty() { return "(none)".into(); }
    agents.iter().map(|a| format!("[{}]", a.badge())).collect::<Vec<_>>().join("")
}

pub async fn run_skill_cli(args: &[String], ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let store_path = ExtensionsStore::path_in(cfg_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    match sub {
        "list" | "ls" => {
            let f = CliFmt::auto();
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
        "add" | "install" => {
            let src = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi skill add <path|git-url>"))?;
            for s in install_skill(src, data_dir)? {
                let route = auto_route(&s.to_route_subject(), store.skills.get(&s.name), "user", &settings, None).await;
                println!("Installed skill '{}' -> {} ({})", s.name, format_badges(&route.agents), route.rationale);
                store.skills.insert(s.name, route);
            }
            store.save_to(&store_path)?;
        }
        "remove" | "rm" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi skill remove <name>"))?;
            let ok = remove_skill(name, data_dir)?;
            store.skills.remove(name);
            store.save_to(&store_path)?;
            println!("{}", if ok { format!("Removed skill '{name}'.") } else { format!("Skill '{name}' not found.") });
        }
        "enable" | "disable" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi skill {sub} <name>"))?;
            let en = sub == "enable";
            if let Some(r) = store.skills.get_mut(name) { r.enabled = en; } else {
                let skills = discover_skills(ws, data_dir, &store);
                let s = skills.iter().find(|x| x.name == *name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
                let mut r = auto_route(&s.to_route_subject(), None, &s.source, &settings, None).await;
                r.enabled = en;
                store.skills.insert(name.clone(), r);
            }
            store.save_to(&store_path)?;
            println!("Skill '{name}' {}.", if en { "enabled" } else { "disabled" });
        }
        "route" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi skill route <name> --agents <csv|auto>"))?;
            let spec = flag_val(args, "--agents").unwrap_or("auto");
            let skills = discover_skills(ws, data_dir, &store);
            let s = skills.iter().find(|x| x.name == *name).ok_or_else(|| anyhow::anyhow!("skill '{name}' not found"))?;
            let route = if spec == "auto" { auto_route(&s.to_route_subject(), None, &s.source, &settings, None).await } else {
                ExtensionRoute { enabled: store.skills.get(name).map(|p| p.enabled).unwrap_or(true), agents: AgentRole::parse_csv(spec)?, rationale: "user override".into(), locked: true, source: s.source.clone() }
            };
            println!("Routed skill '{name}' -> {} ({})", format_badges(&route.agents), route.rationale);
            store.skills.insert(name.clone(), route);
            store.save_to(&store_path)?;
        }
        _ => bail!("unknown skill subcommand '{sub}' (use list|add|remove|enable|disable|route)"),
    }
    Ok(())
}

pub async fn run_mcp_cli(args: &[String], ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let store_path = ExtensionsStore::path_in(cfg_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    let sess = SessionStore::new(data_dir.to_path_buf());
    let proj = sess.ensure_project(ws)?;
    match sub {
        "list" | "ls" => {
            let f = CliFmt::auto();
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
        "add" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi mcp add <name> (--cmd <bin> [--arg <a>]... | --url <url>)"))?;
            let mut spec = McpServerSpec { command: None, args: Vec::new(), env: BTreeMap::new(), url: None, headers: BTreeMap::new() };
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--cmd" => { spec.command = args.get(i + 1).cloned(); i += 2; }
                    "--arg" => { if let Some(a) = args.get(i + 1) { spec.args.push(a.clone()); } i += 2; }
                    "--url" => { spec.url = args.get(i + 1).cloned(); i += 2; }
                    "--env" => { if let Some((k, v)) = args.get(i + 1).and_then(|s| s.split_once('=')) { spec.env.insert(k.into(), v.into()); } i += 2; }
                    "--header" => { if let Some((k, v)) = args.get(i + 1).and_then(|s| s.split_once(':')) { spec.headers.insert(k.trim().into(), v.trim().into()); } i += 2; }
                    _ => { if spec.command.is_some() { spec.args.push(args[i].clone()); } i += 1; }
                }
            }
            if spec.command.is_none() && spec.url.is_none() { bail!("provide --cmd <bin> or --url <url>"); }
            let mcp_path = cfg_dir.join("mcp.json");
            let mut cfg = load_mcp_file(&mcp_path);
            cfg.mcp_servers.insert(name.clone(), spec);
            save_mcp_file(&mcp_path, &cfg)?;
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let cached = mgr.probe_server(name).await.ok();
            let route = auto_route(&mcp_route_subject(name, cached.as_ref()), store.mcps.get(name), "user", &settings, None).await;
            println!("Added MCP '{name}' ({} tools) -> {} ({})", cached.as_ref().map(|c| c.tools.len()).unwrap_or(0), format_badges(&route.agents), route.rationale);
            store.mcps.insert(name.clone(), route);
            store.save_to(&store_path)?;
        }
        "remove" | "rm" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi mcp remove <name>"))?;
            let mcp_path = cfg_dir.join("mcp.json");
            let mut cfg = load_mcp_file(&mcp_path);
            cfg.mcp_servers.remove(name);
            save_mcp_file(&mcp_path, &cfg)?;
            store.mcps.remove(name);
            store.save_to(&store_path)?;
            println!("Removed MCP server '{name}'.");
        }
        "enable" | "disable" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi mcp {sub} <name>"))?;
            let r = store.mcps.get_mut(name).ok_or_else(|| anyhow::anyhow!("MCP '{name}' has no route entry; run `mochi mcp test {name}` first"))?;
            r.enabled = sub == "enable";
            store.save_to(&store_path)?;
            println!("MCP '{name}' {}.", if sub == "enable" { "enabled" } else { "disabled" });
        }
        "trust" => {
            let names: Vec<String> = load_mcp_file(&ws.join(".mcp.json")).mcp_servers.keys().cloned().collect();
            if names.is_empty() { println!("No project .mcp.json servers to trust."); return Ok(()); }
            sess.trust_project_mcp(&proj.id, &names)?;
            println!("Trusted project MCP servers: {}", names.join(", "));
        }
        "test" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi mcp test <name>"))?;
            let mgr = McpManager::new(ws.to_path_buf(), cfg_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &proj.trusted_mcp_servers);
            let cached = mgr.probe_server(name).await?;
            println!("MCP '{name}' OK: {} tool(s), {} resource(s)", cached.tools.len(), cached.resources.len());
            for t in &cached.tools { println!("  [{}] {}: {}", if is_tool_read_only(t) { "RO" } else { "RW" }, t.name, t.description); }
            if !store.mcps.contains_key(name) {
                let route = auto_route(&mcp_route_subject(name, Some(&cached)), None, "user", &settings, None).await;
                store.mcps.insert(name.clone(), route);
                store.save_to(&store_path)?;
            }
        }
        "route" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi mcp route <name> --agents <csv|auto>"))?;
            let spec = flag_val(args, "--agents").unwrap_or("auto");
            let cache = McpSchemaCache::load(data_dir);
            let route = if spec == "auto" { auto_route(&mcp_route_subject(name, cache.servers.get(name)), None, "user", &settings, None).await } else {
                ExtensionRoute { enabled: store.mcps.get(name).map(|p| p.enabled).unwrap_or(true), agents: AgentRole::parse_csv(spec)?, rationale: "user override".into(), locked: true, source: "user".into() }
            };
            println!("Routed MCP '{name}' -> {} ({})", format_badges(&route.agents), route.rationale);
            store.mcps.insert(name.clone(), route);
            store.save_to(&store_path)?;
        }
        _ => bail!("unknown mcp subcommand '{sub}' (use list|add|remove|enable|disable|trust|test|route)"),
    }
    Ok(())
}

pub async fn run_plugin_cli(args: &[String], ws: &Path, cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let store = ExtensionsStore::load_from(&ExtensionsStore::path_in(cfg_dir));
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    match sub {
        "list" | "ls" => {
            let f = CliFmt::auto();
            if store.plugins.is_empty() { f.info("No plugins installed. Use `mochi plugin install <path|git-url|name@marketplace>`."); return Ok(()); }
            f.heading("Plugins");
            for p in store.plugins.values() {
                println!("  {}  {:<20} v{:<8} {}skills:{} mcps:{} · {}{}", f.state_dot(p.enabled), p.name, p.version, f.dim, p.skills.len(), p.mcps.len(), p.description, f.reset);
            }
            println!();
        }
        "install" | "add" => {
            let src = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi plugin install <path|git-url|name@marketplace>"))?;
            let rec = install_plugin(src, ws, cfg_dir, data_dir, &settings, None).await?;
            println!("Installed plugin '{}' ({} skill(s), {} MCP server(s)).", rec.name, rec.skills.len(), rec.mcps.len());
        }
        "enable" | "disable" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi plugin {sub} <name>"))?;
            set_plugin_enabled(name, sub == "enable", cfg_dir)?;
            println!("Plugin '{name}' {} (along with bundled skills & MCPs).", if sub == "enable" { "enabled" } else { "disabled" });
        }
        "remove" | "rm" => {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi plugin remove <name>"))?;
            let ok = remove_plugin(name, cfg_dir, data_dir)?;
            println!("{}", if ok { format!("Removed plugin '{name}'.") } else { format!("Plugin '{name}' not installed.") });
        }
        "marketplace" => match args.get(1).map(String::as_str).unwrap_or("list") {
            "list" | "ls" => { if store.marketplaces.is_empty() { println!("No marketplaces configured."); } for m in &store.marketplaces { println!("  {:<20} {}", m.name, m.source); } }
            "add" => { let src = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: mochi plugin marketplace add <path|git-url>"))?; let e = add_marketplace(src, cfg_dir)?; println!("Added marketplace '{}' ({}).", e.name, e.source); }
            "remove" | "rm" => { let name = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: mochi plugin marketplace remove <name>"))?; println!("{}", if remove_marketplace(name, cfg_dir)? { format!("Removed marketplace '{name}'.") } else { format!("Marketplace '{name}' not found.") }); }
            other => bail!("unknown marketplace subcommand '{other}'"),
        },
        _ => bail!("unknown plugin subcommand '{sub}' (use list|install|enable|disable|remove|marketplace)"),
    }
    Ok(())
}

pub async fn run_web_cli(args: &[String], cfg_dir: &Path, data_dir: &Path) -> Result<()> {
    let sub = args.first().map(String::as_str).unwrap_or("");
    let settings = UserSettings::load_from(cfg_dir.join("config.json")).unwrap_or_default();
    match sub {
        "search" => {
            let query = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: mochi web search <query> [--category <cat>] [--location <US>] [--language <en>] [--page <0-10>] [--fresh] [--limit <n>]"))?;
            let opts = crate::web_search::SearchOptions {
                category: flag_val(args, "--category"),
                limit: flag_val(args, "--limit").and_then(|s| s.parse().ok()).unwrap_or(6),
                fresh: args.iter().any(|a| a == "--fresh"),
                location: flag_val(args, "--location"),
                language: flag_val(args, "--language"),
                page: flag_val(args, "--page").and_then(|s| s.parse().ok()),
            };
            let client = RustXngClient::new(data_dir.to_path_buf(), settings.web_search_port, settings.web_search_url.clone())
                .with_exa(settings.is_exa_active().then(|| settings.resolve_exa_api_key()).flatten(), None)
                .with_tinyfish(settings.is_tinyfish_active().then(|| settings.resolve_tinyfish_api_key()).flatten(), None)
                .with_rustxng_enabled(settings.rustxng_enabled);
            let resp = client.search_full(query, opts).await?;
            println!("{}", resp.format_compact());
        }
        "fetch" => {
            let format = crate::tinyfish::TinyFetchFormat::parse(flag_val(args, "--format"));
            let render = args.iter().any(|a| a == "--render");
            let mut urls = Vec::new();
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--format" { i += 2; continue; }
                if args[i] == "--render" { i += 1; continue; }
                urls.push(args[i].clone());
                i += 1;
            }
            if urls.is_empty() { bail!("usage: mochi web fetch <url>... [--format markdown|html|json] [--render]"); }
            let tf_key = settings.is_tinyfish_active().then(|| settings.resolve_tinyfish_api_key()).flatten();
            let fetcher = WebFetcher::new(DEFAULT_MAX_CHARS, false).with_tinyfish(tf_key, None);
            let opts = crate::web_fetch::FetchOptions { format, render };
            for (idx, res) in fetcher.fetch_batch(&urls, opts).await.into_iter().enumerate() {
                if idx > 0 { println!("\n---\n"); }
                match res {
                    Ok(page) => println!("{}", page.format_compact()),
                    Err(e) => eprintln!("Error fetching {}: {e}", urls[idx]),
                }
            }
        }
        _ => bail!("usage: mochi web <search <query> [opts] | fetch <url>... [--format markdown|html|json] [--render]>"),
    }
    Ok(())
}

fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> { args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str()) }
