//! Git-versioned Mochi Extensions store (`<data_dir>/extensions/`), read-only shared-folder sync
//! with copy-on-edit semantics, and single universal SQLite FTS5 discovery index across Skills,
//! MCPs, and Plugins.

use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use walkdir::WalkDir;

use crate::{
    config::{ExtensionsSettings, UserSettings},
    ext_router::{AgentRole, ExtensionKind, ExtensionsStore},
    fs_util::atomic_write,
    mcp_config::{McpServerSpec, load_mcp_file, save_mcp_file},
    skills::{SkillEntry, copy_dir_all, discover_skills_in, parse_skill_md, validate_skill_name},
};

const MAX_INDEX_BODY_BYTES: usize = 32 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncRecord {
    pub kind: String, // "skill" | "mcp" | "plugin"
    pub name: String,
    pub origin_dir: String,
    pub origin_blake3: String,
    #[serde(default)]
    pub customized: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncManifest {
    #[serde(default)]
    pub entries: BTreeMap<String, SyncRecord>,
}

#[derive(Debug, Clone, Default)]
pub struct SyncReport {
    pub imported: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
    pub detached: Vec<String>,
}

impl SyncReport {
    pub fn has_changes(&self) -> bool {
        !self.imported.is_empty()
            || !self.updated.is_empty()
            || !self.removed.is_empty()
            || !self.detached.is_empty()
    }
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if !self.imported.is_empty() { parts.push(format!("+{} imported", self.imported.len())); }
        if !self.updated.is_empty() { parts.push(format!("~{} updated", self.updated.len())); }
        if !self.removed.is_empty() { parts.push(format!("-{} removed", self.removed.len())); }
        if !self.detached.is_empty() { parts.push(format!("{} detached (customized)", self.detached.len())); }
        if parts.is_empty() { "up to date".into() } else { parts.join(", ") }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtSearchHit {
    pub kind: String,        // "skill" | "mcp" | "plugin"
    pub name: String,
    pub scope: String,       // "ephemeral" | "project" | "mochi" | "plugin:<p>"
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitCommitInfo {
    pub sha: String,
    pub date: String,
    pub subject: String,
}

pub fn extensions_root(data_dir: &Path) -> PathBuf {
    data_dir.join("extensions")
}

pub fn extensions_skills_dir(data_dir: &Path) -> PathBuf {
    extensions_root(data_dir).join("skills")
}

pub fn extensions_plugins_dir(data_dir: &Path) -> PathBuf {
    extensions_root(data_dir).join("plugins")
}

pub fn extensions_mcp_path(data_dir: &Path) -> PathBuf {
    extensions_root(data_dir).join("mcp.json")
}

fn sync_manifest_path(ext_dir: &Path) -> PathBuf {
    ext_dir.join(".mochi-sync.json")
}

pub fn load_sync_manifest(data_dir: &Path) -> SyncManifest {
    let p = sync_manifest_path(&extensions_root(data_dir));
    fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_sync_manifest(ext_dir: &Path, m: &SyncManifest) -> Result<()> {
    atomic_write(sync_manifest_path(ext_dir), serde_json::to_string_pretty(m)?)
}

fn lock_extensions_repo(data_dir: &Path) -> Result<fs::File> {
    fs::create_dir_all(data_dir)?;
    let lock_path = data_dir.join(".extensions.lock");
    let f = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("open {}", lock_path.display()))?;
    f.lock()
        .with_context(|| format!("lock {}", lock_path.display()))?;
    Ok(f)
}

/// Ensures `<data_dir>/extensions/` exists as an initialized git repository with clean layout
/// (`skills/`, `plugins/`, `mcp.json`, `.mochi-sync.json`), migrating any legacy `<data_dir>/skills`
/// or `<data_dir>/plugins` once on first run without touching shared external agent folders.
pub fn ensure_extensions_repo(data_dir: &Path, config_dir: Option<&Path>) -> Result<PathBuf> {
    let _guard = lock_extensions_repo(data_dir)?;
    ensure_extensions_repo_unlocked(data_dir, config_dir)
}

fn ensure_extensions_repo_unlocked(data_dir: &Path, config_dir: Option<&Path>) -> Result<PathBuf> {
    let ext_dir = extensions_root(data_dir);
    let skills_dir = ext_dir.join("skills");
    let plugins_dir = ext_dir.join("plugins");
    fs::create_dir_all(&skills_dir)?;
    fs::create_dir_all(&plugins_dir)?;

    let mut migrated = false;
    // One-time non-destructive migration of legacy Mochi-only dirs into `<data_dir>/extensions/`.
    let legacy_skills = data_dir.join("skills");
    if legacy_skills.is_dir() && dir_is_empty(&skills_dir) && !dir_is_empty(&legacy_skills) {
        let _ = copy_dir_all(&legacy_skills, &skills_dir);
        migrated = true;
    }
    let legacy_plugins = data_dir.join("plugins");
    if legacy_plugins.is_dir() && dir_is_empty(&plugins_dir) && !dir_is_empty(&legacy_plugins) {
        let _ = copy_dir_all(&legacy_plugins, &plugins_dir);
        migrated = true;
    }
    let mcp_path = ext_dir.join("mcp.json");
    if !mcp_path.exists() {
        let mut seeded = false;
        if let Some(cdir) = config_dir {
            let legacy_mcp = cdir.join("mcp.json");
            if legacy_mcp.is_file() {
                let _ = fs::copy(&legacy_mcp, &mcp_path);
                seeded = true;
                migrated = true;
            }
        }
        if !seeded {
            let _ = atomic_write(&mcp_path, "{\n  \"mcpServers\": {}\n}\n");
        }
    }
    let gi = ext_dir.join(".gitignore");
    if !gi.exists() {
        let _ = atomic_write(&gi, "*.tmp\n.DS_Store\n");
    }

    if !ext_dir.join(".git").exists() {
        let _ = Command::new("git")
            .args(["init", "-q", "-b", "main"])
            .current_dir(&ext_dir)
            .status()
            .or_else(|_| Command::new("git").args(["init", "-q"]).current_dir(&ext_dir).status());
        let _ = Command::new("git")
            .args(["config", "user.name", "Mochi"])
            .current_dir(&ext_dir)
            .status();
        let _ = Command::new("git")
            .args(["config", "user.email", "mochi@local"])
            .current_dir(&ext_dir)
            .status();
        let msg = if migrated {
            "chore(ext): initialize Mochi extensions repo with migrated entries"
        } else {
            "chore(ext): initialize Mochi extensions repository"
        };
        let _ = git_commit_if_dirty_unlocked(&ext_dir, msg);
    } else if migrated {
        let _ = git_commit_if_dirty_unlocked(&ext_dir, "chore(ext): migrate legacy Mochi extensions");
    }
    Ok(ext_dir)
}

fn dir_is_empty(p: &Path) -> bool {
    fs::read_dir(p).ok().is_none_or(|mut rd| rd.next().is_none())
}

/// Stages all changes in `ext_dir` and creates a conventional git commit when anything changed.
pub fn git_commit_if_dirty(ext_dir: &Path, message: &str) -> Result<bool> {
    let data_dir = ext_dir.parent().unwrap_or(ext_dir);
    let _guard = lock_extensions_repo(data_dir)?;
    git_commit_if_dirty_unlocked(ext_dir, message)
}

fn git_commit_if_dirty_unlocked(ext_dir: &Path, message: &str) -> Result<bool> {
    if !ext_dir.join(".git").exists() {
        return Ok(false);
    }
    let st = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(ext_dir)
        .output()
        .context("git status extensions")?;
    if !st.status.success() || String::from_utf8_lossy(&st.stdout).trim().is_empty() {
        return Ok(false);
    }
    let add = Command::new("git")
        .args(["add", "-A"])
        .current_dir(ext_dir)
        .status()
        .context("git add extensions")?;
    if !add.success() {
        return Ok(false);
    }
    let commit = Command::new("git")
        .args([
            "-c",
            "user.name=Mochi",
            "-c",
            "user.email=mochi@local",
            "commit",
            "-q",
            "-m",
            message,
        ])
        .current_dir(ext_dir)
        .status()
        .context("git commit extensions")?;
    Ok(commit.success())
}

pub fn git_history(data_dir: &Path, limit: usize) -> Vec<GitCommitInfo> {
    let ext_dir = extensions_root(data_dir);
    if !ext_dir.join(".git").exists() {
        return Vec::new();
    }
    let n = limit.clamp(1, 200).to_string();
    let Ok(out) = Command::new("git")
        .args(["log", "-n", &n, "--format=%h\t%cs\t%s"])
        .current_dir(&ext_dir)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let mut p = line.splitn(3, '\t');
            Some(GitCommitInfo {
                sha: p.next()?.to_string(),
                date: p.next()?.to_string(),
                subject: p.next()?.to_string(),
            })
        })
        .collect()
}

pub fn git_commit_count(data_dir: &Path) -> usize {
    let ext_dir = extensions_root(data_dir);
    if !ext_dir.join(".git").exists() {
        return 0;
    }
    Command::new("git")
        .args(["rev-list", "--count", "HEAD"])
        .current_dir(&ext_dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok())
        .unwrap_or(0)
}

/// Deterministic `blake3` hash over regular files inside `dir` (never follows symlinks, skips `.git`).
pub fn hash_dir_blake3(dir: &Path) -> Result<String> {
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in WalkDir::new(dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || e.file_name() != ".git")
        .flatten()
    {
        if entry.file_type().is_file() {
            files.push(entry.into_path());
        }
    }
    files.sort();
    let mut hasher = blake3::Hasher::new();
    for f in files {
        if let Ok(rel) = f.strip_prefix(dir) {
            hasher.update(rel.to_string_lossy().as_bytes());
            hasher.update(b"\0");
        }
        if let Ok(bytes) = fs::read(&f) {
            hasher.update(&bytes);
            hasher.update(b"\0");
        }
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn hash_mcp_spec(spec: &McpServerSpec) -> String {
    let raw = serde_json::to_string(spec).unwrap_or_default();
    blake3::hash(raw.as_bytes()).to_hex().to_string()
}

/// Returns the list of read-only shared external discovery directories currently enabled by `settings`.
pub fn enabled_shared_skill_dirs(workspace: &Path, settings: &ExtensionsSettings) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if settings.sync_user_agents_skills
        && let Some(base) = directories::BaseDirs::new()
    {
        dirs.push(base.home_dir().join(".agents/skills"));
    }
    if settings.sync_project_shared_skills {
        dirs.push(workspace.join(".agents/skills"));
        dirs.push(workspace.join(".claude/skills"));
    }
    if settings.sync_external_plugins
        && let Some(base) = directories::BaseDirs::new()
    {
        dirs.push(base.home_dir().join(".codex/skills"));
    }
    for custom in &settings.custom_discovery_dirs {
        let t = custom.trim();
        if !t.is_empty() {
            dirs.push(expand_tilde(t));
        }
    }
    dirs
}

pub fn enabled_shared_plugin_dirs(settings: &ExtensionsSettings) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if settings.sync_external_plugins
        && let Some(base) = directories::BaseDirs::new()
    {
        dirs.push(base.home_dir().join(".claude/plugins"));
    }
    dirs
}

pub fn enabled_shared_readonly_paths(workspace: &Path, settings: &ExtensionsSettings) -> Vec<PathBuf> {
    let mut out = enabled_shared_skill_dirs(workspace, settings);
    out.extend(enabled_shared_plugin_dirs(settings));
    if settings.sync_project_mcp {
        out.push(workspace.join(".mcp.json"));
    }
    out.into_iter().filter(|p| p.exists()).collect()
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(base) = directories::BaseDirs::new()
    {
        return base.home_dir().join(rest);
    }
    PathBuf::from(raw)
}

/// Synchronizes ONLY enabled opt-in shared discovery folders into Mochi's git-versioned extensions
/// repo (`<data_dir>/extensions/`):
/// - Never writes to or deletes from shared folders.
/// - Reflects upstream additions & removals for unmodified synced entries.
/// - Copy-on-edit: if Mochi modified a synced entry inside `<data_dir>/extensions/`, marks it
///   `customized: true` and preserves Mochi's version even if upstream changes or disappears.
pub fn sync_shared_extensions(
    workspace: &Path,
    data_dir: &Path,
    config_dir: Option<&Path>,
    settings: &ExtensionsSettings,
) -> Result<SyncReport> {
    let _guard = lock_extensions_repo(data_dir)?;
    let ext_dir = ensure_extensions_repo_unlocked(data_dir, config_dir)?;
    let mut manifest = load_sync_manifest(data_dir);
    let mut report = SyncReport::default();

    // 1. Detect copy-on-edit customizations (including intentional deletions/reverts) inside Mochi's repo.
    let mut mcp_cfg = load_mcp_file(&ext_dir.join("mcp.json"));
    for rec in manifest.entries.values_mut() {
        if rec.customized {
            continue;
        }
        match rec.kind.as_str() {
            "skill" => {
                let dst = ext_dir.join("skills").join(&rec.name);
                if !dst.is_dir()
                    || hash_dir_blake3(&dst).is_ok_and(|cur| cur != rec.origin_blake3)
                {
                    rec.customized = true;
                }
            }
            "plugin" => {
                let dst = ext_dir.join("plugins").join(&rec.name);
                if !dst.is_dir()
                    || hash_dir_blake3(&dst).is_ok_and(|cur| cur != rec.origin_blake3)
                {
                    rec.customized = true;
                }
            }
            "mcp" => {
                match mcp_cfg.mcp_servers.get(&rec.name) {
                    None => rec.customized = true,
                    Some(spec) if hash_mcp_spec(spec) != rec.origin_blake3 => rec.customized = true,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // 2. Scan currently enabled shared sources.
    let mut live_keys: BTreeSet<String> = BTreeSet::new();

    // 2a. Shared skills dirs
    for root in enabled_shared_skill_dirs(workspace, settings) {
        let Ok(rd) = fs::read_dir(&root) else { continue };
        let origin_str = root.display().to_string();
        for ent in rd.flatten() {
            let src_dir = ent.path();
            if !src_dir.is_dir() || !src_dir.join("SKILL.md").is_file() {
                continue;
            }
            let Ok(parsed) = parse_skill_md(&src_dir, "shared") else { continue };
            let key = format!("skill:{}", parsed.name);
            if !live_keys.insert(key.clone()) {
                continue;
            }
            let Ok(up_hash) = hash_dir_blake3(&src_dir) else { continue };
            let dst_dir = ext_dir.join("skills").join(&parsed.name);
            match manifest.entries.get_mut(&key) {
                Some(rec) if rec.customized => {
                    // Mochi owns its customized copy — never clobber!
                }
                Some(rec) => {
                    if rec.origin_blake3 != up_hash || !dst_dir.is_dir() {
                        if dst_dir.exists() { let _ = fs::remove_dir_all(&dst_dir); }
                        copy_dir_all(&src_dir, &dst_dir)?;
                        rec.origin_dir = origin_str.clone();
                        rec.origin_blake3 = up_hash;
                        report.updated.push(key);
                    }
                }
                None => {
                    if dst_dir.exists() {
                        // Already a native Mochi skill of the same name — do not overwrite!
                        continue;
                    }
                    copy_dir_all(&src_dir, &dst_dir)?;
                    manifest.entries.insert(
                        key.clone(),
                        SyncRecord {
                            kind: "skill".into(),
                            name: parsed.name.clone(),
                            origin_dir: origin_str.clone(),
                            origin_blake3: up_hash,
                            customized: false,
                        },
                    );
                    report.imported.push(key);
                }
            }
        }
    }

    // 2b. Shared plugin dirs (directories containing SKILL.md or .mcp.json or plugin.json)
    for root in enabled_shared_plugin_dirs(settings) {
        let Ok(rd) = fs::read_dir(&root) else { continue };
        let origin_str = root.display().to_string();
        for ent in rd.flatten() {
            let src_dir = ent.path();
            if !src_dir.is_dir() {
                continue;
            }
            let Some(name) = src_dir.file_name().and_then(|s| s.to_str()) else { continue };
            if validate_skill_name(name).is_err() {
                continue;
            }
            let has_payload = src_dir.join("skills").is_dir()
                || src_dir.join(".mcp.json").is_file()
                || src_dir.join("plugin.json").is_file()
                || src_dir.join(".claude-plugin").is_dir();
            if !has_payload {
                continue;
            }
            let key = format!("plugin:{name}");
            if !live_keys.insert(key.clone()) {
                continue;
            }
            let Ok(up_hash) = hash_dir_blake3(&src_dir) else { continue };
            let dst_dir = ext_dir.join("plugins").join(name);
            match manifest.entries.get_mut(&key) {
                Some(rec) if rec.customized => {}
                Some(rec) => {
                    if rec.origin_blake3 != up_hash || !dst_dir.is_dir() {
                        if dst_dir.exists() { let _ = fs::remove_dir_all(&dst_dir); }
                        copy_dir_all(&src_dir, &dst_dir)?;
                        rec.origin_dir = origin_str.clone();
                        rec.origin_blake3 = up_hash;
                        report.updated.push(key);
                    }
                }
                None => {
                    if dst_dir.exists() {
                        continue;
                    }
                    copy_dir_all(&src_dir, &dst_dir)?;
                    manifest.entries.insert(
                        key.clone(),
                        SyncRecord {
                            kind: "plugin".into(),
                            name: name.to_string(),
                            origin_dir: origin_str.clone(),
                            origin_blake3: up_hash,
                            customized: false,
                        },
                    );
                    report.imported.push(key);
                }
            }
        }
    }

    // 2c. Shared project .mcp.json
    let mut mcp_dirty = false;
    if settings.sync_project_mcp {
        let proj_mcp = workspace.join(".mcp.json");
        if proj_mcp.is_file() {
            let origin_str = proj_mcp.display().to_string();
            for (name, spec) in load_mcp_file(&proj_mcp).mcp_servers {
                let key = format!("mcp:{name}");
                live_keys.insert(key.clone());
                let up_hash = hash_mcp_spec(&spec);
                match manifest.entries.get_mut(&key) {
                    Some(rec) if rec.customized => {}
                    Some(rec) => {
                        if rec.origin_blake3 != up_hash || !mcp_cfg.mcp_servers.contains_key(&name) {
                            mcp_cfg.mcp_servers.insert(name.clone(), spec);
                            mcp_dirty = true;
                            rec.origin_dir = origin_str.clone();
                            rec.origin_blake3 = up_hash;
                            report.updated.push(key);
                        }
                    }
                    None => {
                        if mcp_cfg.mcp_servers.contains_key(&name) {
                            continue;
                        }
                        mcp_cfg.mcp_servers.insert(name.clone(), spec);
                        mcp_dirty = true;
                        manifest.entries.insert(
                            key.clone(),
                            SyncRecord {
                                kind: "mcp".into(),
                                name,
                                origin_dir: origin_str.clone(),
                                origin_blake3: up_hash,
                                customized: false,
                            },
                        );
                        report.imported.push(key);
                    }
                }
            }
        }
    }

    // 3. Reflect upstream removals (or disabled checkboxes) cleanly into Mochi's repo.
    let stale_keys: Vec<String> = manifest
        .entries
        .keys()
        .filter(|k| !live_keys.contains(*k))
        .cloned()
        .collect();
    for key in stale_keys {
        let Some(rec) = manifest.entries.remove(&key) else { continue };
        if rec.customized {
            // Preserve Mochi's customized version as now standalone Mochi-owned.
            report.detached.push(key);
            continue;
        }
        match rec.kind.as_str() {
            "skill" => {
                let dst = ext_dir.join("skills").join(&rec.name);
                if dst.exists() { let _ = fs::remove_dir_all(&dst); }
                report.removed.push(key);
            }
            "plugin" => {
                let dst = ext_dir.join("plugins").join(&rec.name);
                if dst.exists() { let _ = fs::remove_dir_all(&dst); }
                report.removed.push(key);
            }
            "mcp" => {
                if mcp_cfg.mcp_servers.remove(&rec.name).is_some() {
                    mcp_dirty = true;
                }
                report.removed.push(key);
            }
            _ => {}
        }
    }

    if mcp_dirty {
        save_mcp_file(&ext_dir.join("mcp.json"), &mcp_cfg)?;
    }
    save_sync_manifest(&ext_dir, &manifest)?;
    if report.has_changes() {
        let _ = git_commit_if_dirty_unlocked(&ext_dir, &format!("chore(sync): {}", report.summary()));
        crate::system_log::emit(
            None,
            None,
            crate::system_log::SystemEventKind::ExtensionEvent {
                action: "sync".into(),
                kind: "shared".into(),
                name: "extensions".into(),
                ok: true,
                detail: report.summary(),
            },
        );
    }
    Ok(report)
}

/// Computes a fast fingerprint across all Mochi extension roots so the SQLite FTS5 index rebuilds
/// only when an extension file changes.
fn compute_ext_fingerprint(
    workspace: &Path,
    data_dir: &Path,
    conv_ephemeral: Option<&Path>,
    store: &ExtensionsStore,
) -> String {
    let mut roots = vec![extensions_root(data_dir), workspace.join(".mochi/skills")];
    if let Some(eph) = conv_ephemeral {
        roots.push(eph.to_path_buf());
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"ext_fts_trigram\0");
    hasher.update(workspace.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    if let Some(eph) = conv_ephemeral {
        hasher.update(eph.to_string_lossy().as_bytes());
    }
    hasher.update(b"\0");
    if let Ok(st_json) = serde_json::to_string(store) {
        hasher.update(st_json.as_bytes());
    }
    for root in roots {
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(&root)
            .max_depth(4)
            .follow_links(false)
            .into_iter()
            .filter_entry(|e| e.depth() == 0 || e.file_name() != ".git")
            .flatten()
        {
            if let Ok(md) = entry.metadata() {
                hasher.update(entry.path().to_string_lossy().as_bytes());
                hasher.update(&md.len().to_le_bytes());
                if let Ok(mt) = md.modified()
                    && let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH)
                {
                    hasher.update(&dur.as_nanos().to_le_bytes());
                }
            }
        }
    }
    hasher.finalize().to_hex().to_string()
}

fn open_ext_index_db(data_dir: &Path) -> Result<Connection> {
    let cache_dir = data_dir.join("cache");
    fs::create_dir_all(&cache_dir)?;
    let conn = Connection::open(cache_dir.join("ext_index.db"))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA busy_timeout = 5000;
         CREATE TABLE IF NOT EXISTS ext_meta (key TEXT PRIMARY KEY, val TEXT NOT NULL);
         CREATE VIRTUAL TABLE IF NOT EXISTS ext_fts USING fts5(
             kind, name, scope, roles, description, body,
             tokenize='porter unicode61'
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS ext_trigram USING fts5(
             kind, name, scope, roles, description, body,
             tokenize='trigram'
         );",
    )?;
    Ok(conn)
}

fn read_skill_index_body(skill: &SkillEntry) -> String {
    let mut out = String::new();
    let mut append_capped = |p: &Path| {
        if out.len() >= MAX_INDEX_BODY_BYTES { return; }
        if let Ok(raw) = fs::read_to_string(p) {
            let take = MAX_INDEX_BODY_BYTES.saturating_sub(out.len());
            let mut end = raw.len().min(take);
            while end > 0 && !raw.is_char_boundary(end) { end -= 1; }
            out.push_str(&raw[..end]);
            out.push('\n');
        }
    };
    append_capped(&skill.dir.join("SKILL.md"));
    for p in skill.role_files.values() {
        append_capped(p);
    }
    out
}

/// Rebuilds the SQLite FTS5 index if any extension changed, then executes one universal BM25
/// search across Skills, MCPs, and Plugins (optionally scoped to `role_filter`).
pub fn search_extensions_fts(
    workspace: &Path,
    data_dir: &Path,
    conv_ephemeral: Option<&Path>,
    store: &ExtensionsStore,
    role_filter: Option<AgentRole>,
    query: &str,
    limit: usize,
) -> Result<Vec<ExtSearchHit>> {
    let (hits, _) = search_extensions_fts_batch(
        workspace,
        data_dir,
        conv_ephemeral,
        store,
        role_filter,
        &[query.to_string()],
        limit,
    )?;
    Ok(hits)
}

/// Batch version of `search_extensions_fts`: opens SQLite and checks the fingerprint ONCE,
/// counts total extensions available to `role_filter`, runs all `queries`, and returns
/// `(deduplicated_hits, total_available_for_role)`.
pub fn search_extensions_fts_batch(
    workspace: &Path,
    data_dir: &Path,
    conv_ephemeral: Option<&Path>,
    store: &ExtensionsStore,
    role_filter: Option<AgentRole>,
    queries: &[String],
    limit: usize,
) -> Result<(Vec<ExtSearchHit>, usize)> {
    let conn = open_ext_index_db(data_dir)?;
    let fp = compute_ext_fingerprint(workspace, data_dir, conv_ephemeral, store);
    let prev_fp: Option<String> = conn
        .query_row("SELECT val FROM ext_meta WHERE key = 'fp'", [], |r| r.get(0))
        .ok();
    if prev_fp.as_deref() != Some(fp.as_str()) {
        let skills = discover_skills_in(workspace, data_dir, conv_ephemeral, store);
        let mcp_cfg = load_mcp_file(&extensions_mcp_path(data_dir));
        let tx = conn.unchecked_transaction()?;
        tx.execute("DELETE FROM ext_fts", [])?;
        tx.execute("DELETE FROM ext_trigram", [])?;
        {
            let mut ins = tx.prepare(
                "INSERT INTO ext_fts (kind, name, scope, roles, description, body) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            let mut ins_tri = tx.prepare(
                "INSERT INTO ext_trigram (kind, name, scope, roles, description, body) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for sk in &skills {
                let roles_csv = AgentRole::ALL
                    .iter()
                    .filter(|&&r| store.is_enabled_for(ExtensionKind::Skill, &sk.name, r))
                    .map(|r| r.key())
                    .collect::<Vec<_>>()
                    .join(" ");
                let body = read_skill_index_body(sk);
                ins.execute(params!["skill", sk.name, sk.source, roles_csv, sk.description, body])?;
                ins_tri.execute(params!["skill", sk.name, sk.source, roles_csv, sk.description, body])?;
            }
            for (name, spec) in &mcp_cfg.mcp_servers {
                let roles_csv = AgentRole::ALL
                    .iter()
                    .filter(|&&r| store.is_enabled_for(ExtensionKind::Mcp, name, r))
                    .map(|r| r.key())
                    .collect::<Vec<_>>()
                    .join(" ");
                let desc = spec
                    .url
                    .clone()
                    .or_else(|| spec.command.clone())
                    .unwrap_or_else(|| "MCP server".into());
                ins.execute(params!["mcp", name, "mochi", roles_csv, desc, ""])?;
                ins_tri.execute(params!["mcp", name, "mochi", roles_csv, desc, ""])?;
            }
            for p in store.plugins.values().filter(|p| p.enabled) {
                let roles_csv = AgentRole::ALL.iter().map(|r| r.key()).collect::<Vec<_>>().join(" ");
                let body = format!("skills: {} mcps: {}", p.skills.join(" "), p.mcps.join(" "));
                ins.execute(params!["plugin", p.name, "plugin", roles_csv, p.description, body])?;
                ins_tri.execute(params!["plugin", p.name, "plugin", roles_csv, p.description, body])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO ext_meta (key, val) VALUES ('fp', ?1)",
            params![fp],
        )?;
        tx.commit()?;
    }

    let role_key = role_filter.map(|r| r.key());
    let total_available = {
        let mut stmt = conn.prepare("SELECT roles FROM ext_fts")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        rows.flatten()
            .filter(|roles| role_key.is_none_or(|rk| roles.split_whitespace().any(|t| t == rk)))
            .count()
    };
    if total_available == 0 {
        return Ok((Vec::new(), 0));
    }

    let lim = limit.clamp(1, 50) as i64;
    let effective_queries: Vec<&str> = if queries.is_empty() {
        vec![""]
    } else {
        queries.iter().map(String::as_str).collect()
    };
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut hits = Vec::new();
    let mut list_stmt = conn.prepare(
        "SELECT kind, name, scope, roles, description FROM ext_fts LIMIT ?1",
    )?;
    let mut match_stmt = conn.prepare(
        "SELECT kind, name, scope, roles, description
         FROM ext_fts
         WHERE ext_fts MATCH ?1
         ORDER BY bm25(ext_fts, 1.0, 4.0, 0.5, 0.5, 3.0, 1.0)
         LIMIT ?2",
    )?;
    let mut trigram_stmt = conn.prepare(
        "SELECT kind, name, scope, roles, description
         FROM ext_trigram
         WHERE ext_trigram MATCH ?1
         ORDER BY bm25(ext_trigram, 1.0, 4.0, 0.5, 0.5, 3.0, 1.0)
         LIMIT ?2",
    )?;
    let mut cached_all_rows: Option<Vec<ExtSearchHit>> = None;

    for raw_q in effective_queries {
        if hits.len() >= limit {
            break;
        }
        let fts_q = build_safe_fts_query(raw_q);
        // Tier 1: Porter-stemmed FTS5 BM25 across name (4.0), description (3.0), body (1.0), kind, scope.
        let mapped: Vec<(String, String, String, String, String)> = if fts_q.is_empty() {
            list_stmt
                .query_map(params![lim * 3], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?
                .flatten()
                .collect()
        } else {
            match_stmt
                .query_map(params![fts_q, lim * 3], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?
                .flatten()
                .collect()
        };
        for row in mapped {
            if role_key.is_some_and(|rk| !row.3.split_whitespace().any(|t| t == rk)) {
                continue;
            }
            if seen.insert((row.0.clone(), row.1.clone())) {
                hits.push(ExtSearchHit { kind: row.0, name: row.1, scope: row.2, description: row.4 });
                if hits.len() >= limit {
                    break;
                }
            }
        }

        // Tier 2 (mid-word substrings, e.g. "graph" -> "flamegraph"): SQLite built-in FTS5 trigram.
        if !raw_q.trim().is_empty() && hits.len() < limit {
            let tri_q = build_safe_trigram_query(raw_q);
            if !tri_q.is_empty() {
                let tri_rows: Vec<(String, String, String, String, String)> = trigram_stmt
                    .query_map(params![tri_q, lim * 3], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                    })?
                    .flatten()
                    .collect();
                for row in tri_rows {
                    if role_key.is_some_and(|rk| !row.3.split_whitespace().any(|t| t == rk)) {
                        continue;
                    }
                    if seen.insert((row.0.clone(), row.1.clone())) {
                        hits.push(ExtSearchHit { kind: row.0, name: row.1, scope: row.2, description: row.4 });
                        if hits.len() >= limit {
                            break;
                        }
                    }
                }
            }
        }

        // Tier 3 (typo & subsequence tolerance, e.g. "postrgres" -> "postgresql"): strsim fuzzy scoring.
        if !raw_q.trim().is_empty() && hits.len() < limit {
            let rows = cached_all_rows.get_or_insert_with(|| {
                let Ok(mut st) = conn.prepare("SELECT kind, name, scope, roles, description FROM ext_fts") else {
                    return Vec::new();
                };
                let Ok(iter) = st.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                }) else {
                    return Vec::new();
                };
                iter.flatten()
                    .filter(|r| role_key.is_none_or(|rk| r.3.split_whitespace().any(|t| t == rk)))
                    .map(|r| ExtSearchHit { kind: r.0, name: r.1, scope: r.2, description: r.4 })
                    .collect()
            });
            let mut fuzzy_ranked: Vec<(f32, &ExtSearchHit)> = rows
                .iter()
                .filter(|r| !seen.contains(&(r.kind.clone(), r.name.clone())))
                .filter_map(|r| {
                    let s = crate::fuzzy::score_fields_any(
                        raw_q,
                        &[(&r.name, 4.0), (&r.description, 3.0)],
                    );
                    (s >= 1.20).then_some((s, r))
                })
                .collect();
            fuzzy_ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, r) in fuzzy_ranked {
                if seen.insert((r.kind.clone(), r.name.clone())) {
                    hits.push(r.clone());
                    if hits.len() >= limit {
                        break;
                    }
                }
            }
        }
    }
    Ok((hits, total_available))
}

/// Formats up to `limit` compact 1-line FTS5 hints for an incoming task message (KV-cache safe:
/// appended chronologically to the task message, never mutating the static system prompt).
/// Explicitly signals `[Extensions: 0 installed]` when empty so agents skip speculative searches.
pub fn format_task_extension_hints(
    workspace: &Path,
    data_dir: &Path,
    conv_ephemeral: Option<&Path>,
    store: &ExtensionsStore,
    role: AgentRole,
    task_text: &str,
    limit: usize,
) -> String {
    let Ok((hits, total)) = search_extensions_fts_batch(
        workspace,
        data_dir,
        conv_ephemeral,
        store,
        Some(role),
        &[task_text.to_string()],
        limit,
    ) else {
        return String::new();
    };
    if total == 0 {
        return "\n[Extensions: 0 installed]".into();
    }
    if hits.is_empty() {
        return format!("\n[Extensions: {total} installed]");
    }
    let mut out = String::from("\nRelevant Extensions (FTS5):\n");
    for h in hits {
        out.push_str(&format!("- [{} · {}] `{}`: {}\n", h.kind, h.scope, h.name, h.description));
    }
    out
}

fn build_safe_fts_query(raw: &str) -> String {
    let stop: [&str; 22] = [
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
        "will", "what", "when", "where", "how", "make", "build", "create", "please", "need", "want", "use",
    ];
    let mut seen = BTreeSet::new();
    let mut terms = Vec::new();
    for tok in raw.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-') {
        let lo = tok.trim_matches(|c| c == '-' || c == '_').to_ascii_lowercase();
        if lo.len() < 2 || stop.contains(&lo.as_str()) {
            continue;
        }
        if seen.insert(lo.clone()) {
            terms.push(format!("\"{lo}\"*"));
            if terms.len() >= 12 { break; }
        }
    }
    terms.join(" OR ")
}

fn build_safe_trigram_query(raw: &str) -> String {
    let stop: [&str; 22] = [
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
        "will", "what", "when", "where", "how", "make", "build", "create", "please", "need", "want", "use",
    ];
    let mut seen = BTreeSet::new();
    let mut terms = Vec::new();
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let lo = tok.trim_matches(|c| c == '-' || c == '_').to_lowercase();
        if lo.chars().count() < 3 || stop.contains(&lo.as_str()) {
            continue;
        }
        if seen.insert(lo.clone()) {
            let escaped = lo.replace('"', "\"\"");
            terms.push(format!("\"{escaped}\""));
            if terms.len() >= 10 {
                break;
            }
        }
    }
    terms.join(" OR ")
}

/// Convenience helper for CLI / UI to sync with current `UserSettings`.
pub fn sync_from_settings(workspace: &Path, data_dir: &Path, config_dir: &Path, settings: &UserSettings) -> Result<SyncReport> {
    sync_shared_extensions(workspace, data_dir, Some(config_dir), &settings.extensions)
}
