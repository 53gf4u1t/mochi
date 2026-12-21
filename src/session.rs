use crate::config::UserSettings;
pub(crate) use crate::fs_util::now_unix_ms;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{fs, path::{Path, PathBuf}, sync::atomic::AtomicU64};

pub(crate) static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub id: String, pub name: String, pub root_path: PathBuf, #[serde(default)] pub active_conversation_id: Option<String>,
    #[serde(default)] pub allowed_paths: Vec<PathBuf>, #[serde(default)] pub allow_network: bool,
    #[serde(default)] pub trusted_mcp_servers: Vec<String>, pub created_at: u64, pub updated_at: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubConversationRef { pub id: String, pub kind: String, pub rel_path: String, pub updated_at: u64 }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationMeta {
    pub id: String, pub project_id: String, pub title: String, #[serde(default)] pub allowed_paths: Vec<PathBuf>,
    #[serde(default)] pub subconversations: Vec<SubConversationRef>, pub created_at: u64, pub updated_at: u64,
}
#[derive(Debug, Clone)]
pub struct SessionStore { pub data_dir: PathBuf }

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(48));
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' { out.push(c.to_ascii_lowercase()); }
        else if (c.is_whitespace() || c == '.') && !out.ends_with('-') && !out.is_empty() { out.push('-'); }
        if out.len() >= 48 { break; }
    }
    let t = out.trim_matches('-').to_string();
    if t.is_empty() || t == "." || t == ".." { "item".into() } else { t }
}
pub fn canonicalize_abs(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) { return c; }
    if path.is_absolute() { return path.to_path_buf(); }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}
pub fn project_id_for_root(root: &Path) -> (String, String, PathBuf) {
    let canon = canonicalize_abs(root);
    let name = canon.file_name().and_then(|s| s.to_str()).filter(|s| !s.trim().is_empty()).unwrap_or("project").to_string();
    let h = blake3::hash(canon.to_string_lossy().as_bytes()).to_hex();
    (format!("{}-{}", sanitize_slug(&name), &h[..8]), name, canon)
}
pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> { crate::fs_util::save_json_atomic(path, val) }
pub(crate) fn read_json<T: DeserializeOwned>(path: &Path, label: &str) -> Result<T> {
    Ok(serde_json::from_str(&fs::read_to_string(path).with_context(|| format!("read {label} {}", path.display()))?)?)
}

macro_rules! proj_paths { ($($f:ident => $p:literal),*) => { $(pub fn $f(&self, pid: &str) -> PathBuf { self.project_dir(pid).join($p) })* }; }
macro_rules! conv_paths { ($($f:ident => $p:literal),*) => { $(pub fn $f(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join($p) })* }; }

impl SessionStore {
    pub fn new(data_dir: PathBuf) -> Self { Self { data_dir } }
    pub fn default_global() -> Self { Self::new(UserSettings::data_dir()) }
    pub fn from_project_data_dir(project_data_dir: &Path) -> Option<Self> {
        let pd = project_data_dir.parent()?;
        if pd.file_name()?.to_str()? != "projects" { return None; }
        Some(Self::new(pd.parent()?.to_path_buf()))
    }
    pub fn projects_root(&self) -> PathBuf { self.data_dir.join("projects") }
    pub fn project_dir(&self, pid: &str) -> PathBuf { self.projects_root().join(pid) }
    proj_paths!(project_meta_path => "project.json", project_scratchpad_dir => "scratchpad", conversations_dir => "conversations");
    pub fn conversation_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversations_dir(pid).join(cid) }
    conv_paths!(conversation_meta_path => "conversation.json", companion_transcript_path => "companion.jsonl", ledger_path => "ledger.json", conv_scratchpad_dir => "scratchpad", conv_assets_dir => "assets", conv_probes_dir => "probes", conv_cache_dir => "spec_cache");
    pub fn executor_transcript_path(&self, pid: &str, cid: &str, thread: &str) -> PathBuf {
        self.conversation_dir(pid, cid).join("subconversations").join("executors").join(format!("{}.jsonl", sanitize_slug(thread)))
    }
    pub fn ensure_project(&self, workspace_root: &Path) -> Result<ProjectMeta> {
        let (id, name, root_path) = project_id_for_root(workspace_root);
        fs::create_dir_all(self.project_scratchpad_dir(&id))?; fs::create_dir_all(self.conversations_dir(&id))?;
        let meta_path = self.project_meta_path(&id);
        if meta_path.exists() { return self.load_project(&id); }
        let now = now_unix_ms();
        let meta = ProjectMeta { id, name, root_path, active_conversation_id: None, allowed_paths: Vec::new(), allow_network: false, trusted_mcp_servers: Vec::new(), created_at: now, updated_at: now };
        write_json_atomic(&meta_path, &meta)?; Ok(meta)
    }
    pub fn load_project(&self, pid: &str) -> Result<ProjectMeta> { read_json(&self.project_meta_path(pid), "project") }
    pub fn list_projects(&self) -> Result<Vec<ProjectMeta>> {
        let root = self.projects_root(); if !root.exists() { return Ok(Vec::new()); }
        let mut out = Vec::new();
        for ent in fs::read_dir(root)? {
            let p = ent?.path().join("project.json");
            if p.exists() && let Ok(m) = serde_json::from_str::<ProjectMeta>(&fs::read_to_string(&p)?) { out.push(m); }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.updated_at)); Ok(out)
    }
    fn update_project(&self, pid: &str, f: impl FnOnce(&mut ProjectMeta) -> bool) -> Result<ProjectMeta> {
        if pid.is_empty() || pid.contains('/') || pid.contains('\\') || pid.contains("..") { anyhow::bail!("invalid project id '{pid}'"); }
        let meta_path = self.project_meta_path(pid);
        if !meta_path.is_file() { anyhow::bail!("project '{pid}' not found"); }
        let _lock = crate::fs_util::lock_file(&meta_path.with_extension("lock"))?;
        let mut meta = self.load_project(pid)?;
        if f(&mut meta) { meta.updated_at = now_unix_ms(); write_json_atomic(&meta_path, &meta)?; }
        Ok(meta)
    }
    pub fn rename_project(&self, pid: &str, new_name: &str) -> Result<ProjectMeta> {
        let t = new_name.trim(); if t.is_empty() { anyhow::bail!("project name cannot be empty"); }
        self.update_project(pid, |m| { m.name = t.to_string(); true })
    }
    pub fn add_project_allowed_path(&self, pid: &str, path: PathBuf) -> Result<ProjectMeta> {
        let canon = canonicalize_abs(&path);
        self.update_project(pid, |m| { if m.allowed_paths.contains(&canon) { return false; } m.allowed_paths.push(canon); true })
    }
    pub fn set_project_allow_network(&self, project_id: &str, allow: bool) -> Result<ProjectMeta> {
        self.update_project(project_id, |m| { if m.allow_network == allow { return false; } m.allow_network = allow; true })
    }
    pub fn trust_project_mcp(&self, pid: &str, names: &[String]) -> Result<ProjectMeta> {
        self.update_project(pid, |m| { for n in names { if !m.trusted_mcp_servers.contains(n) { m.trusted_mcp_servers.push(n.clone()); } } true })
    }
    pub fn delete_project(&self, pid: &str) -> Result<()> {
        if pid.is_empty() || pid.contains('/') || pid.contains('\\') || pid.contains("..") { anyhow::bail!("invalid project id '{pid}'"); }
        let (root, dir) = (self.projects_root(), self.project_dir(pid));
        if !dir.exists() { anyhow::bail!("project '{pid}' not found"); }
        let (canon_root, canon_dir) = (fs::canonicalize(&root)?, fs::canonicalize(&dir)?);
        if !canon_dir.starts_with(&canon_root) || canon_dir == canon_root { anyhow::bail!("project '{pid}' escapes projects directory"); }
        fs::remove_dir_all(&canon_dir)?; Ok(())
    }
}
