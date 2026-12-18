use crate::{archive::{ARCHIVE_SUFFIX, conversation_archive_path, is_conversation_archived, read_archived_conversation_meta, unpack_conversation_archive}, session::{ConversationMeta, SEQ_COUNTER, SessionStore, SubConversationRef, canonicalize_abs, now_unix_ms, read_json, write_json_atomic}};
use anyhow::{Context, Result, anyhow};
use std::{fs, path::{Path, PathBuf}, process::Command, sync::atomic::Ordering};

impl SessionStore {
    pub fn create_conversation(&self, pid: &str, title: Option<&str>) -> Result<ConversationMeta> {
        let (mut proj, now) = (self.load_project(pid)?, now_unix_ms());
        let cid = format!("conv-{now}-{:x}", SEQ_COUNTER.fetch_add(1, Ordering::Relaxed));
        for d in [self.conv_scratchpad_dir(pid, &cid), self.conv_assets_dir(pid, &cid), self.conv_probes_dir(pid, &cid), self.conv_cache_dir(pid, &cid), self.conversation_dir(pid, &cid).join("subconversations").join("executors")] { fs::create_dir_all(d)?; }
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
        if target.id.is_empty() || target.id.contains('/') || target.id.contains('\\') || target.id.contains("..") {
            anyhow::bail!("refusing to delete invalid conversation id '{}'", target.id);
        }
        let convs_root = self.conversations_dir(pid);
        let (cdir, arc) = (self.conversation_dir(pid, &target.id), conversation_archive_path(self, pid, &target.id));
        if cdir.exists() {
            let (canon_root, canon_cdir) = (fs::canonicalize(&convs_root)?, fs::canonicalize(&cdir)?);
            if !canon_cdir.starts_with(&canon_root) || canon_cdir == canon_root {
                anyhow::bail!("refusing to delete conversation path outside store: {}", canon_cdir.display());
            }
            fs::remove_dir_all(&canon_cdir)?;
        }
        if arc.is_file() {
            let (canon_root, canon_arc) = (fs::canonicalize(&convs_root)?, fs::canonicalize(&arc)?);
            if !canon_arc.starts_with(&canon_root) {
                anyhow::bail!("refusing to delete archive outside store: {}", canon_arc.display());
            }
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
