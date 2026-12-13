use crate::config::UserSettings;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub id: String,
    pub name: String,
    pub root_path: PathBuf,
    #[serde(default)]
    pub active_conversation_id: Option<String>,
    #[serde(default)]
    pub allowed_paths: Vec<PathBuf>,
    #[serde(default)]
    pub trusted_mcp_servers: Vec<String>,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubConversationRef {
    pub id: String,
    pub kind: String,
    pub rel_path: String,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationMeta {
    pub id: String,
    pub project_id: String,
    pub title: String,
    #[serde(default)]
    pub allowed_paths: Vec<PathBuf>,
    #[serde(default)]
    pub subconversations: Vec<SubConversationRef>,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone)]
pub struct SessionStore {
    pub data_dir: PathBuf,
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(48));
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            out.push(c.to_ascii_lowercase());
        } else if (c.is_whitespace() || c == '.') && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
        if out.len() >= 48 { break; }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." { "item".into() } else { trimmed }
}

pub fn canonicalize_abs(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) { return c; }
    if path.is_absolute() { return path.to_path_buf(); }
    std::env::current_dir().map(|cwd| cwd.join(path)).unwrap_or_else(|_| path.to_path_buf())
}

pub fn project_id_for_root(root: &Path) -> (String, String, PathBuf) {
    let canon = canonicalize_abs(root);
    let name = canon.file_name().and_then(|s| s.to_str()).filter(|s| !s.trim().is_empty()).unwrap_or("project").to_string();
    let slug = sanitize_slug(&name);
    let h = blake3::hash(canon.to_string_lossy().as_bytes()).to_hex();
    (format!("{slug}-{}", &h[..8]), name, canon)
}

pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    crate::fs_util::atomic_write(path, serde_json::to_string_pretty(val)?)
}

impl SessionStore {
    pub fn new(data_dir: PathBuf) -> Self { Self { data_dir } }
    pub fn default_global() -> Self { Self::new(UserSettings::data_dir()) }
    pub fn from_project_data_dir(project_data_dir: &Path) -> Option<Self> {
        let projects_dir = project_data_dir.parent()?;
        if projects_dir.file_name()?.to_str()? != "projects" { return None; }
        Some(Self::new(projects_dir.parent()?.to_path_buf()))
    }

    pub fn projects_root(&self) -> PathBuf { self.data_dir.join("projects") }
    pub fn project_dir(&self, pid: &str) -> PathBuf { self.projects_root().join(pid) }
    pub fn project_meta_path(&self, pid: &str) -> PathBuf { self.project_dir(pid).join("project.json") }
    pub fn project_scratchpad_dir(&self, pid: &str) -> PathBuf { self.project_dir(pid).join("scratchpad") }
    pub fn conversations_dir(&self, pid: &str) -> PathBuf { self.project_dir(pid).join("conversations") }
    pub fn conversation_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversations_dir(pid).join(cid) }
    pub fn conversation_meta_path(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("conversation.json") }
    pub fn companion_transcript_path(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("companion.jsonl") }
    pub fn ledger_path(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("ledger.json") }
    pub fn conv_scratchpad_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("scratchpad") }
    pub fn conv_assets_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("assets") }
    pub fn conv_probes_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("probes") }
    pub fn conv_cache_dir(&self, pid: &str, cid: &str) -> PathBuf { self.conversation_dir(pid, cid).join("spec_cache") }
    pub fn specifier_transcript_path(&self, pid: &str, cid: &str) -> PathBuf {
        self.conversation_dir(pid, cid).join("subconversations").join("specifier.jsonl")
    }
    pub fn executor_transcript_path(&self, pid: &str, cid: &str, thread: &str) -> PathBuf {
        self.conversation_dir(pid, cid).join("subconversations").join("executors").join(format!("{}.jsonl", sanitize_slug(thread)))
    }

    pub fn ensure_project(&self, workspace_root: &Path) -> Result<ProjectMeta> {
        let (id, name, root_path) = project_id_for_root(workspace_root);
        fs::create_dir_all(self.project_scratchpad_dir(&id))?;
        fs::create_dir_all(self.conversations_dir(&id))?;
        let meta_path = self.project_meta_path(&id);
        if meta_path.exists() { return self.load_project(&id); }
        let now = now_unix_ms();
        let meta = ProjectMeta { id, name, root_path, active_conversation_id: None, allowed_paths: Vec::new(), trusted_mcp_servers: Vec::new(), created_at: now, updated_at: now };
        write_json_atomic(&meta_path, &meta)?;
        Ok(meta)
    }

    pub fn load_project(&self, pid: &str) -> Result<ProjectMeta> {
        let p = self.project_meta_path(pid);
        let raw = fs::read_to_string(&p).with_context(|| format!("read project {}", p.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn list_projects(&self) -> Result<Vec<ProjectMeta>> {
        let root = self.projects_root();
        if !root.exists() { return Ok(Vec::new()); }
        let mut out = Vec::new();
        for ent in fs::read_dir(root)? {
            let p = ent?.path().join("project.json");
            if p.exists() && let Ok(m) = serde_json::from_str::<ProjectMeta>(&fs::read_to_string(&p)?) { out.push(m); }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.updated_at));
        Ok(out)
    }

    pub fn rename_project(&self, pid: &str, new_name: &str) -> Result<ProjectMeta> {
        let t = new_name.trim();
        if t.is_empty() { anyhow::bail!("project name cannot be empty"); }
        let mut meta = self.load_project(pid)?;
        meta.name = t.to_string();
        meta.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &meta)?;
        Ok(meta)
    }

    pub fn add_project_allowed_path(&self, pid: &str, path: PathBuf) -> Result<ProjectMeta> {
        let canon = canonicalize_abs(&path);
        let mut meta = self.load_project(pid)?;
        if !meta.allowed_paths.contains(&canon) {
            meta.allowed_paths.push(canon);
            meta.updated_at = now_unix_ms();
            write_json_atomic(&self.project_meta_path(pid), &meta)?;
        }
        Ok(meta)
    }

    pub fn trust_project_mcp(&self, pid: &str, names: &[String]) -> Result<ProjectMeta> {
        let mut meta = self.load_project(pid)?;
        for n in names { if !meta.trusted_mcp_servers.contains(n) { meta.trusted_mcp_servers.push(n.clone()); } }
        meta.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &meta)?;
        Ok(meta)
    }

    pub fn delete_project(&self, pid: &str) -> Result<()> {
        if pid.is_empty() || pid.contains('/') || pid.contains('\\') || pid.contains("..") {
            anyhow::bail!("invalid project id '{pid}'");
        }
        let root = self.projects_root();
        let dir = self.project_dir(pid);
        if !dir.exists() { anyhow::bail!("project '{pid}' not found"); }
        let canon_root = fs::canonicalize(&root)?;
        let canon_dir = fs::canonicalize(&dir)?;
        if !canon_dir.starts_with(&canon_root) || canon_dir == canon_root {
            anyhow::bail!("project '{pid}' escapes projects directory");
        }
        fs::remove_dir_all(&canon_dir)?;
        Ok(())
    }
}
