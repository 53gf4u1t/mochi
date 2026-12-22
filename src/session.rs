use crate::{archive::{ARCHIVE_SUFFIX, conversation_archive_path, is_conversation_archived, read_archived_conversation_meta, unpack_conversation_archive}, config::UserSettings};
pub(crate) use crate::fs_util::now_unix_ms;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{fs, path::{Path, PathBuf}, process::Command, sync::atomic::{AtomicU64, Ordering}};

static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);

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
fn read_json<T: DeserializeOwned>(path: &Path, label: &str) -> Result<T> {
    Ok(serde_json::from_str(&fs::read_to_string(path).with_context(|| format!("read {label} {}", path.display()))?)?)
}
fn is_invalid_id(id: &str) -> bool { id.is_empty() || id.contains('/') || id.contains('\\') || id.contains("..") }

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
    conv_paths!(conversation_meta_path => "conversation.json", specifier_transcript_path => "specifier.jsonl", ledger_path => "ledger.json", conv_scratchpad_dir => "scratchpad", conv_assets_dir => "assets", conv_probes_dir => "probes", conv_cache_dir => "spec_cache");
    pub fn hardener_transcript_path(&self, pid: &str, cid: &str, slug: &str) -> PathBuf {
        self.conversation_dir(pid, cid).join("subconversations").join("hardeners").join(format!("{}.jsonl", sanitize_slug(slug)))
    }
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
        if is_invalid_id(pid) { anyhow::bail!("invalid project id '{pid}'"); }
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
        if is_invalid_id(pid) { anyhow::bail!("invalid project id '{pid}'"); }
        let (root, dir) = (self.projects_root(), self.project_dir(pid));
        if !dir.exists() { anyhow::bail!("project '{pid}' not found"); }
        let (canon_root, canon_dir) = (fs::canonicalize(&root)?, fs::canonicalize(&dir)?);
        if !canon_dir.starts_with(&canon_root) || canon_dir == canon_root { anyhow::bail!("project '{pid}' escapes projects directory"); }
        fs::remove_dir_all(&canon_dir)?; Ok(())
    }

    pub fn create_conversation(&self, pid: &str, title: Option<&str>) -> Result<ConversationMeta> {
        let (mut proj, now) = (self.load_project(pid)?, now_unix_ms());
        let cid = format!("conv-{now}-{:x}", SEQ_COUNTER.fetch_add(1, Ordering::Relaxed));
        for d in [self.conv_scratchpad_dir(pid, &cid), self.conv_assets_dir(pid, &cid), self.conv_probes_dir(pid, &cid), self.conv_cache_dir(pid, &cid), self.conversation_dir(pid, &cid).join("subconversations").join("executors"), self.conversation_dir(pid, &cid).join("subconversations").join("hardeners")] { fs::create_dir_all(d)?; }
        let conv = ConversationMeta { id: cid.clone(), project_id: pid.into(), title: title.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("New Conversation").into(), allowed_paths: Vec::new(), subconversations: Vec::new(), created_at: now, updated_at: now };
        write_json_atomic(&self.conversation_meta_path(pid, &cid), &conv)?;
        proj.active_conversation_id = Some(cid); proj.updated_at = now;
        write_json_atomic(&self.project_meta_path(pid), &proj)?;
        Ok(conv)
    }
    pub fn ensure_conversation_unpacked(&self, pid: &str, cid: &str) -> Result<bool> {
        if !is_conversation_archived(self, pid, cid) { return Ok(false); }
        unpack_conversation_archive(&conversation_archive_path(self, pid, cid), &self.conversation_dir(pid, cid))?;
        Ok(true)
    }
    pub fn load_conversation(&self, pid: &str, cid: &str) -> Result<ConversationMeta> { let _ = self.ensure_conversation_unpacked(pid, cid)?; read_json(&self.conversation_meta_path(pid, cid), "conversation") }
    pub fn list_conversations(&self, pid: &str) -> Result<Vec<ConversationMeta>> {
        let dir = self.conversations_dir(pid); if !dir.exists() { return Ok(Vec::new()); }
        let mut out = Vec::new();
        for ent in fs::read_dir(dir)? {
            let path = ent?.path();
            if path.is_dir() {
                let p = path.join("conversation.json");
                if p.exists() && let Ok(c) = serde_json::from_str::<ConversationMeta>(&fs::read_to_string(&p)?) { out.push(c); }
            } else if path.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.ends_with(ARCHIVE_SUFFIX)) && let Ok(c) = read_archived_conversation_meta(&path) { out.push(c); }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.updated_at)); Ok(out)
    }
    pub fn get_or_create_active_conversation(&self, pid: &str) -> Result<ConversationMeta> {
        let proj = self.load_project(pid)?;
        if let Some(cid) = &proj.active_conversation_id && (self.conversation_meta_path(pid, cid).exists() || is_conversation_archived(self, pid, cid)) { return self.load_conversation(pid, cid); }
        if let Some(latest) = self.list_conversations(pid)?.into_iter().next() { return self.switch_conversation(pid, &latest.id); }
        self.create_conversation(pid, Some("New Conversation"))
    }
    pub fn resolve_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let (q, all) = (query.trim(), self.list_conversations(pid)?);
        if let Some(c) = all.iter().find(|c| c.id == q) { return Ok(c.clone()); }
        let pref: Vec<_> = all.iter().filter(|c| c.id.starts_with(q)).cloned().collect();
        if pref.len() == 1 { return Ok(pref[0].clone()); }
        if pref.len() > 1 { anyhow::bail!("ambiguous conversation prefix '{q}'"); }
        let ql = q.to_ascii_lowercase();
        all.into_iter().find(|c| c.title.to_ascii_lowercase() == ql).ok_or_else(|| anyhow!("conversation '{q}' not found in project '{pid}'"))
    }
    pub fn switch_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let mut proj = self.load_project(pid)?;
        let conv = self.load_conversation(pid, &self.resolve_conversation(pid, query)?.id)?;
        proj.active_conversation_id = Some(conv.id.clone()); proj.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &proj)?; Ok(conv)
    }
    fn update_conversation(&self, pid: &str, cid: &str, f: impl FnOnce(&mut ConversationMeta, u64) -> bool) -> Result<ConversationMeta> {
        let (mut conv, now) = (self.load_conversation(pid, cid)?, now_unix_ms());
        if f(&mut conv, now) { conv.updated_at = now; write_json_atomic(&self.conversation_meta_path(pid, cid), &conv)?; }
        Ok(conv)
    }
    pub fn rename_conversation(&self, pid: &str, query: &str, new_title: &str) -> Result<ConversationMeta> {
        let t = new_title.trim(); if t.is_empty() { anyhow::bail!("conversation title cannot be empty"); }
        self.update_conversation(pid, &self.resolve_conversation(pid, query)?.id, |c, _| { c.title = t.into(); true })
    }
    pub fn delete_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let (mut proj, target) = (self.load_project(pid)?, self.resolve_conversation(pid, query)?);
        if is_invalid_id(&target.id) { anyhow::bail!("refusing to delete invalid conversation id '{}'", target.id); }
        let convs_root = self.conversations_dir(pid);
        let (cdir, arc) = (self.conversation_dir(pid, &target.id), conversation_archive_path(self, pid, &target.id));
        if cdir.exists() {
            let (canon_root, canon_cdir) = (fs::canonicalize(&convs_root)?, fs::canonicalize(&cdir)?);
            if !canon_cdir.starts_with(&canon_root) || canon_cdir == canon_root { anyhow::bail!("refusing to delete conversation path outside store: {}", canon_cdir.display()); }
            fs::remove_dir_all(&canon_cdir)?;
        }
        if arc.is_file() {
            let (canon_root, canon_arc) = (fs::canonicalize(&convs_root)?, fs::canonicalize(&arc)?);
            if !canon_arc.starts_with(&canon_root) { anyhow::bail!("refusing to delete archive outside store: {}", canon_arc.display()); }
            fs::remove_file(&canon_arc)?;
        }
        let _ = Command::new("git").arg("-C").arg(&proj.root_path).args(["worktree", "prune"]).output();
        if proj.active_conversation_id.as_deref() == Some(&target.id) { proj.active_conversation_id = self.list_conversations(pid)?.into_iter().next().map(|c| c.id); }
        proj.updated_at = now_unix_ms(); write_json_atomic(&self.project_meta_path(pid), &proj)?; Ok(target)
    }
    pub fn register_subconversation(&self, pid: &str, cid: &str, id: &str, kind: &str, rel_path: &str) -> Result<()> {
        self.update_conversation(pid, cid, |c, now| {
            if let Some(ex) = c.subconversations.iter_mut().find(|s| s.id == id) { ex.kind = kind.into(); ex.rel_path = rel_path.into(); ex.updated_at = now; }
            else { c.subconversations.push(SubConversationRef { id: id.into(), kind: kind.into(), rel_path: rel_path.into(), updated_at: now }); }
            true
        })?; Ok(())
    }
    pub fn add_conversation_allowed_path(&self, pid: &str, cid: &str, path: PathBuf) -> Result<ConversationMeta> {
        let canon = canonicalize_abs(&path);
        self.update_conversation(pid, cid, |c, _| { if c.allowed_paths.contains(&canon) { return false; } c.allowed_paths.push(canon); true })
    }
    pub fn attach_asset(&self, pid: &str, cid: &str, src: &Path) -> Result<PathBuf> {
        let _ = self.ensure_conversation_unpacked(pid, cid)?;
        if !src.is_file() { anyhow::bail!("asset not found or not a file: {}", src.display()); }
        let assets = self.conv_assets_dir(pid, cid); fs::create_dir_all(&assets)?;
        let fname = src.file_name().ok_or_else(|| anyhow!("asset has no filename"))?;
        let mut dst = assets.join(fname);
        if dst.exists() { dst = assets.join(format!("{}-{}", now_unix_ms(), fname.to_string_lossy())); }
        fs::copy(src, &dst).with_context(|| format!("copy asset to {}", dst.display()))?; Ok(dst)
    }
}
