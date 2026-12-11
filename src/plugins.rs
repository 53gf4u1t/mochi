use std::{collections::BTreeMap, fs, path::{Path, PathBuf}, process::Command};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use crate::{
    config::UserSettings,
    ext_router::{ExtensionsStore, MarketplaceEntry, PluginRecord, auto_route},
    mcp_client::McpManager,
    mcp_config::{McpConfigFile, McpServerSpec, load_mcp_file, mcp_route_subject, save_mcp_file},
    skills::{copy_dir_all, parse_skill_md},
};

#[derive(Debug, Clone, Deserialize)]
pub struct PluginManifest {
    pub name: String,
    #[serde(default)] pub version: String,
    #[serde(default)] pub description: String,
    #[serde(default)] pub skills: Option<String>,
    #[serde(default, rename = "mcpServers")] pub mcp_servers: Option<BTreeMap<String, McpServerSpec>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplaceManifest {
    pub name: String,
    #[serde(default)] pub plugins: Vec<MarketplacePlugin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplacePlugin {
    pub name: String,
    pub source: String,
    #[serde(default)] pub description: String,
}

fn find_manifest(root: &Path) -> Result<(PluginManifest, PathBuf)> {
    for rel in [".mochi-plugin/plugin.json", ".claude-plugin/plugin.json", "plugin.json"] {
        let p = root.join(rel);
        if p.is_file() {
            let m: PluginManifest = serde_json::from_str(&fs::read_to_string(&p)?)
                .with_context(|| format!("parsing {}", p.display()))?;
            return Ok((m, p));
        }
    }
    bail!("no .mochi-plugin/plugin.json or .claude-plugin/plugin.json found in {}", root.display())
}

fn load_marketplace_manifest(src: &str) -> Result<(MarketplaceManifest, PathBuf, Option<PathBuf>)> {
    let p = PathBuf::from(src);
    let (root, tmp) = if p.exists() {
        (p, None)
    } else if src.starts_with("http://") || src.starts_with("https://") || src.starts_with("git@") {
        let tmp = std::env::temp_dir().join(format!("mochi-mkt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = Command::new("git").args(["clone", "--depth", "1", src]).arg(&tmp).status()?;
        if !st.success() { bail!("git clone failed for marketplace {src}"); }
        (tmp.clone(), Some(tmp))
    } else {
        bail!("marketplace source not found: {src}");
    };
    for rel in [".mochi-plugin/marketplace.json", ".claude-plugin/marketplace.json", "marketplace.json"] {
        let mp = root.join(rel);
        if mp.is_file() {
            let m: MarketplaceManifest = serde_json::from_str(&fs::read_to_string(&mp)?)?;
            return Ok((m, root, tmp));
        }
    }
    if let Some(t) = tmp { let _ = fs::remove_dir_all(t); }
    bail!("no marketplace.json found in {src}")
}

pub fn add_marketplace(source: &str, config_dir: &Path) -> Result<MarketplaceEntry> {
    let (manifest, _, tmp) = load_marketplace_manifest(source)?;
    if let Some(t) = tmp { let _ = fs::remove_dir_all(t); }
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    store.marketplaces.retain(|m| m.name != manifest.name);
    let entry = MarketplaceEntry { name: manifest.name, source: source.into() };
    store.marketplaces.push(entry.clone());
    store.save_to(&store_path)?;
    Ok(entry)
}

pub fn remove_marketplace(name: &str, config_dir: &Path) -> Result<bool> {
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let before = store.marketplaces.len();
    store.marketplaces.retain(|m| m.name != name);
    store.save_to(&store_path)?;
    Ok(store.marketplaces.len() < before)
}

/// Installs a plugin from a local directory, git URL, or `<name>@<marketplace>` slug.
/// Atomically registers all bundled skills + MCP servers and runs 3-tier auto-routing.
pub async fn install_plugin(
    source_or_slug: &str,
    workspace: &Path,
    config_dir: &Path,
    data_dir: &Path,
    settings: &UserSettings,
    decisions_endpoint: Option<&str>,
) -> Result<PluginRecord> {
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let (src_dir, mut cleanup_tmps, source_label) = resolve_plugin_source(source_or_slug, &store)?;
    let (manifest, _) = find_manifest(&src_dir)?;
    let dest = data_dir.join("plugins").join(&manifest.name);
    if dest.exists() { fs::remove_dir_all(&dest)?; }
    copy_dir_all(&src_dir, &dest)?;
    for t in cleanup_tmps.drain(..) { let _ = fs::remove_dir_all(t); }

    // Normalize inline mcpServers in plugin.json into plugin's .mcp.json so McpManager uses one path.
    let mcp_path = dest.join(".mcp.json");
    if let Some(inline) = manifest.mcp_servers {
        let mut merged = load_mcp_file(&mcp_path);
        for (k, v) in inline { merged.mcp_servers.entry(k).or_insert(v); }
        save_mcp_file(&mcp_path, &merged)?;
    }

    let plugin_source = format!("plugin:{}", manifest.name);
    let mut skill_names = Vec::new();
    let skills_root = dest.join(manifest.skills.as_deref().unwrap_or("skills"));
    if skills_root.is_dir() {
        for ent in fs::read_dir(&skills_root)?.flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("SKILL.md").is_file() && let Ok(skill) = parse_skill_md(&p, &plugin_source) {
                let subj = skill.to_route_subject();
                let route = auto_route(&subj, store.skills.get(&skill.name), &plugin_source, settings, decisions_endpoint).await;
                skill_names.push(skill.name.clone());
                store.skills.insert(skill.name, route);
            }
        }
    }

    let mut mcp_names = Vec::new();
    let mcp_file: McpConfigFile = load_mcp_file(&mcp_path);
    let provisional = PluginRecord {
        name: manifest.name.clone(), version: manifest.version.clone(),
        description: manifest.description.clone(), enabled: true,
        source: source_label.clone(), skills: skill_names.clone(), mcps: Vec::new(),
    };
    store.plugins.insert(manifest.name.clone(), provisional);
    let mgr = McpManager::new(workspace.to_path_buf(), config_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &[]);
    for srv_name in mcp_file.mcp_servers.keys() {
        let cached = mgr.probe_server(srv_name).await.ok();
        let subj = mcp_route_subject(srv_name, cached.as_ref());
        let route = auto_route(&subj, store.mcps.get(srv_name), &plugin_source, settings, decisions_endpoint).await;
        mcp_names.push(srv_name.clone());
        store.mcps.insert(srv_name.clone(), route);
    }

    let record = PluginRecord {
        name: manifest.name.clone(), version: manifest.version, description: manifest.description,
        enabled: true, source: source_label, skills: skill_names, mcps: mcp_names,
    };
    store.plugins.insert(record.name.clone(), record.clone());
    store.save_to(&store_path)?;
    Ok(record)
}

fn resolve_plugin_source(spec: &str, store: &ExtensionsStore) -> Result<(PathBuf, Vec<PathBuf>, String)> {
    if let Some((plugin_name, mkt_name)) = spec.split_once('@').filter(|(a, b)| !a.is_empty() && !b.is_empty() && !spec.starts_with("git@")) {
        let mkt = store.marketplaces.iter().find(|m| m.name == mkt_name)
            .ok_or_else(|| anyhow::anyhow!("marketplace '{mkt_name}' not found (add with `mochi plugin marketplace add`)"))?;
        let (manifest, root, tmp) = load_marketplace_manifest(&mkt.source)?;
        let mut tmps = tmp.into_iter().collect::<Vec<_>>();
        let item = manifest.plugins.iter().find(|p| p.name == plugin_name)
            .ok_or_else(|| anyhow::anyhow!("plugin '{plugin_name}' not found in marketplace '{mkt_name}'"))?;
        let candidate = root.join(&item.source);
        if candidate.is_dir() { return Ok((candidate, tmps, spec.into())); }
        let (cloned, more, _) = resolve_plugin_source(&item.source, store)?;
        tmps.extend(more);
        return Ok((cloned, tmps, spec.into()));
    }
    let p = PathBuf::from(spec);
    if p.is_dir() { return Ok((p, Vec::new(), spec.into())); }
    if spec.starts_with("http://") || spec.starts_with("https://") || spec.starts_with("git@") {
        let tmp = std::env::temp_dir().join(format!("mochi-plugin-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = Command::new("git").args(["clone", "--depth", "1", spec]).arg(&tmp).status()?;
        if !st.success() { bail!("git clone failed for plugin {spec}"); }
        return Ok((tmp.clone(), vec![tmp], spec.into()));
    }
    bail!("plugin source not found: {spec}")
}

pub fn set_plugin_enabled(name: &str, enabled: bool, config_dir: &Path) -> Result<()> {
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let plugin = store.plugins.get_mut(name).ok_or_else(|| anyhow::anyhow!("plugin '{name}' not installed"))?;
    plugin.enabled = enabled;
    let tag = format!("plugin:{name}");
    for r in store.skills.values_mut().filter(|r| r.source == tag) { r.enabled = enabled; }
    for r in store.mcps.values_mut().filter(|r| r.source == tag) { r.enabled = enabled; }
    store.save_to(&store_path)
}

pub fn remove_plugin(name: &str, config_dir: &Path, data_dir: &Path) -> Result<bool> {
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let removed = store.plugins.remove(name).is_some();
    let tag = format!("plugin:{name}");
    store.skills.retain(|_, r| r.source != tag);
    store.mcps.retain(|_, r| r.source != tag);
    let dir = data_dir.join("plugins").join(name);
    if dir.exists() { fs::remove_dir_all(&dir)?; }
    store.save_to(&store_path)?;
    Ok(removed)
}
