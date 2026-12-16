use crate::{config::UserSettings, ext_router::{ExtensionsStore, MarketplaceEntry, PluginRecord, auto_route}, mcp_client::McpManager, mcp_config::{McpConfigFile, McpServerSpec, load_mcp_file, mcp_route_subject, save_mcp_file}, skills::{copy_dir_all, parse_skill_md}};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::{Component, Path, PathBuf}, process::Command};

#[derive(Debug, Clone, Deserialize)]
pub struct PluginManifest { pub name: String, #[serde(default)] pub version: String, #[serde(default)] pub description: String, #[serde(default)] pub skills: Option<String>, #[serde(default, rename = "mcpServers")] pub mcp_servers: Option<BTreeMap<String, McpServerSpec>> }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplaceManifest { pub name: String, #[serde(default)] pub plugins: Vec<MarketplacePlugin> }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplacePlugin { pub name: String, pub source: String, #[serde(default)] pub description: String }

fn is_git_url(s: &str) -> bool { s.starts_with("http://") || s.starts_with("https://") || s.starts_with("git@") }
fn is_safe_rel_path(p: &Path) -> bool { !p.is_absolute() && !p.components().any(|c| matches!(c, Component::ParentDir)) }
fn edit_store<T>(config_dir: &Path, f: impl FnOnce(&mut ExtensionsStore) -> Result<T>) -> Result<T> {
    let path = ExtensionsStore::path_in(config_dir); let mut store = ExtensionsStore::load_from(&path);
    let out = f(&mut store)?; store.save_to(&path)?; Ok(out)
}
fn git_clone_temp(src: &str, kind: &str) -> Result<(PathBuf, tempfile::TempDir)> {
    let tmp = tempfile::tempdir().with_context(|| format!("create temp dir for {kind}"))?;
    if !Command::new("git").args(["clone", "--depth", "1", src]).arg(tmp.path()).status()?.success() { bail!("git clone failed for {kind} {src}"); }
    Ok((tmp.path().to_path_buf(), tmp))
}
fn find_json_manifest<T: serde::de::DeserializeOwned>(root: &Path, rels: &[&str]) -> Result<Option<(T, PathBuf)>> {
    for rel in rels { let p = root.join(rel); if p.is_file() { return Ok(Some((serde_json::from_str(&fs::read_to_string(&p)?).with_context(|| format!("parsing {}", p.display()))?, p))); } }
    Ok(None)
}
fn validate_plugin_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 || name.starts_with('-') || name.ends_with('-') || name.contains("..") || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        bail!("invalid plugin name '{name}' (must be 1..=64 ASCII [a-zA-Z0-9_-])");
    }
    Ok(())
}
fn load_marketplace_manifest(src: &str) -> Result<(MarketplaceManifest, PathBuf, Option<tempfile::TempDir>)> {
    let p = PathBuf::from(src);
    let (root, tmp) = if p.exists() { (p, None) } else if is_git_url(src) { let (path, tmp) = git_clone_temp(src, "marketplace")?; (path, Some(tmp)) } else { bail!("marketplace source not found: {src}"); };
    let (m, _) = find_json_manifest(&root, &[".mochi-plugin/marketplace.json", ".claude-plugin/marketplace.json", "marketplace.json"])?.ok_or_else(|| anyhow::anyhow!("no marketplace.json found in {src}"))?;
    Ok((m, root, tmp))
}

pub fn add_marketplace(source: &str, config_dir: &Path) -> Result<MarketplaceEntry> {
    let (manifest, _, _tmp) = load_marketplace_manifest(source)?;
    edit_store(config_dir, |s| { s.marketplaces.retain(|m| m.name != manifest.name); let e = MarketplaceEntry { name: manifest.name, source: source.into() }; s.marketplaces.push(e.clone()); Ok(e) })
}
pub fn remove_marketplace(name: &str, config_dir: &Path) -> Result<bool> {
    edit_store(config_dir, |s| { let before = s.marketplaces.len(); s.marketplaces.retain(|m| m.name != name); Ok(s.marketplaces.len() < before) })
}

pub async fn install_plugin(source_or_slug: &str, workspace: &Path, config_dir: &Path, data_dir: &Path, settings: &UserSettings, decisions_endpoint: Option<&str>) -> Result<PluginRecord> {
    let store_path = ExtensionsStore::path_in(config_dir);
    let mut store = ExtensionsStore::load_from(&store_path);
    let (spec_owned, store_clone) = (source_or_slug.to_string(), store.clone());
    let (src_dir, _cleanup_tmps, source_label) = tokio::task::spawn_blocking(move || resolve_plugin_source(&spec_owned, &store_clone, &mut std::collections::HashSet::new())).await.context("plugin source task panicked")??;
    let (manifest, _) = find_json_manifest::<PluginManifest>(&src_dir, &[".mochi-plugin/plugin.json", ".claude-plugin/plugin.json", "plugin.json"])?
        .ok_or_else(|| anyhow::anyhow!("no .mochi-plugin/plugin.json or .claude-plugin/plugin.json found in {}", src_dir.display()))?;
    validate_plugin_name(&manifest.name)?;
    let ext_dir = crate::ext_store::ensure_extensions_repo(data_dir, Some(config_dir))?;
    let plugins_root = ext_dir.join("plugins"); fs::create_dir_all(&plugins_root)?;
    let dest = fs::canonicalize(&plugins_root)?.join(&manifest.name);
    if dest.exists() { fs::remove_dir_all(&dest)?; }
    copy_dir_all(&src_dir, &dest)?; drop(_cleanup_tmps);
    let mcp_path = dest.join(".mcp.json");
    if let Some(inline) = manifest.mcp_servers {
        let mut merged = load_mcp_file(&mcp_path);
        for (k, v) in inline { merged.mcp_servers.entry(k).or_insert(v); }
        save_mcp_file(&mcp_path, &merged)?;
    }
    let (plugin_source, mut skill_names) = (format!("plugin:{}", manifest.name), Vec::new());
    let skills_rel = Path::new(manifest.skills.as_deref().unwrap_or("skills"));
    if !is_safe_rel_path(skills_rel) { bail!("plugin '{}' has invalid skills path '{}'", manifest.name, skills_rel.display()); }
    let skills_root = dest.join(skills_rel);
    if skills_root.is_dir() && let Ok(canon_sk) = fs::canonicalize(&skills_root) && canon_sk.starts_with(&dest) {
        for ent in fs::read_dir(&skills_root)?.flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("SKILL.md").is_file() && let Ok(skill) = parse_skill_md(&p, &plugin_source) {
                let route = auto_route(&skill.to_route_subject(), store.skills.get(&skill.name), &plugin_source, settings, decisions_endpoint).await;
                skill_names.push(skill.name.clone()); store.skills.insert(skill.name, route);
            }
        }
    }
    let (mut mcp_names, mcp_file): (Vec<String>, McpConfigFile) = (Vec::new(), load_mcp_file(&mcp_path));
    store.plugins.insert(manifest.name.clone(), PluginRecord { name: manifest.name.clone(), version: manifest.version.clone(), description: manifest.description.clone(), enabled: true, source: source_label.clone(), skills: skill_names.clone(), mcps: Vec::new() });
    let mgr = McpManager::new(workspace.to_path_buf(), config_dir.to_path_buf(), data_dir.to_path_buf(), store.clone(), &[]);
    for srv_name in mcp_file.mcp_servers.keys() {
        let cached = mgr.probe_server(srv_name).await.ok();
        let route = auto_route(&mcp_route_subject(srv_name, cached.as_ref()), store.mcps.get(srv_name), &plugin_source, settings, decisions_endpoint).await;
        mcp_names.push(srv_name.clone()); store.mcps.insert(srv_name.clone(), route);
    }
    let record = PluginRecord { name: manifest.name, version: manifest.version, description: manifest.description, enabled: true, source: source_label, skills: skill_names, mcps: mcp_names };
    store.plugins.insert(record.name.clone(), record.clone()); store.save_to(&store_path)?;
    let _ = crate::ext_store::git_commit_if_dirty(&ext_dir, &format!("feat(plugin/{}): install plugin", record.name));
    Ok(record)
}

fn resolve_plugin_source(spec: &str, store: &ExtensionsStore, visited: &mut std::collections::HashSet<String>) -> Result<(PathBuf, Vec<tempfile::TempDir>, String)> {
    if !visited.insert(spec.to_string()) { bail!("cyclic marketplace plugin reference detected: '{spec}'"); }
    if let Some((plugin_name, mkt_name)) = spec.split_once('@').filter(|(a, b)| !a.is_empty() && !b.is_empty() && !spec.starts_with("git@")) {
        let mkt = store.marketplaces.iter().find(|m| m.name == mkt_name).ok_or_else(|| anyhow::anyhow!("marketplace '{mkt_name}' not found (add with `mochi plugin marketplace add`)"))?;
        let (manifest, root, tmp) = load_marketplace_manifest(&mkt.source)?;
        let mut tmps: Vec<_> = tmp.into_iter().collect();
        let item = manifest.plugins.iter().find(|p| p.name == plugin_name).ok_or_else(|| anyhow::anyhow!("plugin '{plugin_name}' not found in marketplace '{mkt_name}'"))?;
        let item_path = Path::new(&item.source);
        if !is_git_url(&item.source) && !item.source.contains('@') {
            if !is_safe_rel_path(item_path) { bail!("marketplace plugin '{plugin_name}' has invalid relative source '{}'", item.source); }
            let candidate = root.join(item_path);
            if candidate.is_dir() {
                let (canon_root, canon_cand) = (fs::canonicalize(&root)?, fs::canonicalize(&candidate)?);
                if !canon_cand.starts_with(&canon_root) { bail!("marketplace plugin '{plugin_name}' source escapes marketplace directory"); }
                return Ok((canon_cand, tmps, spec.into()));
            }
        }
        let (cloned, more, _) = resolve_plugin_source(&item.source, store, visited)?;
        tmps.extend(more); return Ok((cloned, tmps, spec.into()));
    }
    let p = PathBuf::from(spec);
    if p.is_dir() { return Ok((p, Vec::new(), spec.into())); }
    if is_git_url(spec) { let (path, tmp) = git_clone_temp(spec, "plugin")?; return Ok((path, vec![tmp], spec.into())); }
    bail!("plugin source not found: {spec}")
}

pub fn set_plugin_enabled(name: &str, enabled: bool, config_dir: &Path) -> Result<()> {
    edit_store(config_dir, |s| {
        s.plugins.get_mut(name).ok_or_else(|| anyhow::anyhow!("plugin '{name}' not installed"))?.enabled = enabled;
        let tag = format!("plugin:{name}");
        for r in s.skills.values_mut().chain(s.mcps.values_mut()).filter(|r| r.source == tag) { r.enabled = enabled; }
        Ok(())
    })
}
pub fn remove_plugin(name: &str, config_dir: &Path, data_dir: &Path) -> Result<bool> {
    validate_plugin_name(name)?;
    edit_store(config_dir, |s| {
        let (removed, tag) = (s.plugins.remove(name).is_some(), format!("plugin:{name}"));
        s.skills.retain(|_, r| r.source != tag); s.mcps.retain(|_, r| r.source != tag);
        let ext_dir = crate::ext_store::extensions_root(data_dir);
        for plugins_root in [ext_dir.join("plugins"), data_dir.join("plugins")] {
            let dir = plugins_root.join(name);
            if dir.exists() && let Ok(cr) = fs::canonicalize(&plugins_root) && let Ok(cd) = fs::canonicalize(&dir) && cd.starts_with(&cr) { fs::remove_dir_all(&cd)?; }
        }
        let _ = crate::ext_store::git_commit_if_dirty(&ext_dir, &format!("chore(plugin/{name}): remove plugin"));
        Ok(removed)
    })
}
