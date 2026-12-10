use crate::archive::{
    ARCHIVE_SUFFIX, conversation_archive_path, is_conversation_archived,
    read_archived_conversation_meta, unpack_conversation_archive,
};
use crate::session::{
    ConversationMeta, SEQ_COUNTER, SessionStore, SubConversationRef, canonicalize_abs,
    now_unix_ms, write_json_atomic,
};
use anyhow::{Context, Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;

impl SessionStore {
    pub fn create_conversation(&self, pid: &str, title: Option<&str>) -> Result<ConversationMeta> {
        let mut proj = self.load_project(pid)?;
        let now = now_unix_ms();
        let seq = SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
        let cid = format!("conv-{now}-{seq:x}");
        for d in [
            self.conv_scratchpad_dir(pid, &cid), self.conv_assets_dir(pid, &cid),
            self.conv_probes_dir(pid, &cid), self.conv_cache_dir(pid, &cid),
            self.conversation_dir(pid, &cid).join("subconversations").join("executors"),
        ] { fs::create_dir_all(d)?; }
        let conv = ConversationMeta {
            id: cid.clone(), project_id: pid.into(),
            title: title.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("New Conversation").into(),
            allowed_paths: Vec::new(), subconversations: Vec::new(), created_at: now, updated_at: now,
        };
        write_json_atomic(&self.conversation_meta_path(pid, &cid), &conv)?;
        proj.active_conversation_id = Some(cid);
        proj.updated_at = now;
        write_json_atomic(&self.project_meta_path(pid), &proj)?;
        Ok(conv)
    }

    /// Transparently unpacks `<cid>.tar.zst` on demand if the conversation was cold-archived.
    pub fn ensure_conversation_unpacked(&self, pid: &str, cid: &str) -> Result<bool> {
        if is_conversation_archived(self, pid, cid) {
            let arc = conversation_archive_path(self, pid, cid);
            unpack_conversation_archive(&arc, &self.conversation_dir(pid, cid))?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn load_conversation(&self, pid: &str, cid: &str) -> Result<ConversationMeta> {
        let _ = self.ensure_conversation_unpacked(pid, cid)?;
        let p = self.conversation_meta_path(pid, cid);
        let raw = fs::read_to_string(&p).with_context(|| format!("read conversation {}", p.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn list_conversations(&self, pid: &str) -> Result<Vec<ConversationMeta>> {
        let dir = self.conversations_dir(pid);
        if !dir.exists() { return Ok(Vec::new()); }
        let mut out = Vec::new();
        for ent in fs::read_dir(dir)? {
            let path = ent?.path();
            if path.is_dir() {
                let p = path.join("conversation.json");
                if p.exists() && let Ok(c) = serde_json::from_str::<ConversationMeta>(&fs::read_to_string(&p)?) { out.push(c); }
            } else if path.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.ends_with(ARCHIVE_SUFFIX))
                && let Ok(c) = read_archived_conversation_meta(&path)
            {
                out.push(c);
            }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.updated_at));
        Ok(out)
    }

    pub fn get_or_create_active_conversation(&self, pid: &str) -> Result<ConversationMeta> {
        let proj = self.load_project(pid)?;
        if let Some(cid) = &proj.active_conversation_id
            && (self.conversation_meta_path(pid, cid).exists() || is_conversation_archived(self, pid, cid))
        {
            return self.load_conversation(pid, cid);
        }
        if let Some(latest) = self.list_conversations(pid)?.into_iter().next() {
            return self.switch_conversation(pid, &latest.id);
        }
        self.create_conversation(pid, Some("New Conversation"))
    }

    pub fn resolve_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let q = query.trim();
        let all = self.list_conversations(pid)?;
        if let Some(c) = all.iter().find(|c| c.id == q) { return Ok(c.clone()); }
        let pref: Vec<_> = all.iter().filter(|c| c.id.starts_with(q)).cloned().collect();
        if pref.len() == 1 { return Ok(pref[0].clone()); }
        if pref.len() > 1 { anyhow::bail!("ambiguous conversation prefix '{q}'"); }
        let ql = q.to_ascii_lowercase();
        if let Some(c) = all.iter().find(|c| c.title.to_ascii_lowercase() == ql) { return Ok(c.clone()); }
        Err(anyhow!("conversation '{q}' not found in project '{pid}'"))
    }

    pub fn switch_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let mut proj = self.load_project(pid)?;
        let conv = self.resolve_conversation(pid, query)?;
        let _ = self.ensure_conversation_unpacked(pid, &conv.id)?;
        let conv = self.load_conversation(pid, &conv.id)?;
        proj.active_conversation_id = Some(conv.id.clone());
        proj.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &proj)?;
        Ok(conv)
    }

    pub fn rename_conversation(&self, pid: &str, query: &str, new_title: &str) -> Result<ConversationMeta> {
        let t = new_title.trim();
        if t.is_empty() { anyhow::bail!("conversation title cannot be empty"); }
        let target = self.resolve_conversation(pid, query)?;
        let mut conv = self.load_conversation(pid, &target.id)?;
        conv.title = t.into();
        conv.updated_at = now_unix_ms();
        write_json_atomic(&self.conversation_meta_path(pid, &conv.id), &conv)?;
        Ok(conv)
    }

    pub fn delete_conversation(&self, pid: &str, query: &str) -> Result<ConversationMeta> {
        let mut proj = self.load_project(pid)?;
        let target = self.resolve_conversation(pid, query)?;
        let cdir = self.conversation_dir(pid, &target.id);
        if cdir.exists() { fs::remove_dir_all(&cdir)?; }
        let arc = conversation_archive_path(self, pid, &target.id);
        if arc.is_file() { fs::remove_file(&arc)?; }
        let _ = Command::new("git").arg("-C").arg(&proj.root_path).args(["worktree", "prune"]).output();
        if proj.active_conversation_id.as_deref() == Some(&target.id) {
            proj.active_conversation_id = self.list_conversations(pid)?.into_iter().next().map(|c| c.id);
        }
        proj.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &proj)?;
        Ok(target)
    }

    pub fn register_subconversation(&self, pid: &str, cid: &str, id: &str, kind: &str, rel_path: &str) -> Result<()> {
        let mut conv = self.load_conversation(pid, cid)?;
        let now = now_unix_ms();
        if let Some(ex) = conv.subconversations.iter_mut().find(|s| s.id == id) {
            ex.kind = kind.into();
            ex.rel_path = rel_path.into();
            ex.updated_at = now;
        } else {
            conv.subconversations.push(SubConversationRef { id: id.into(), kind: kind.into(), rel_path: rel_path.into(), updated_at: now });
        }
        conv.updated_at = now;
        write_json_atomic(&self.conversation_meta_path(pid, cid), &conv)
    }

    pub fn add_conversation_allowed_path(&self, pid: &str, cid: &str, path: PathBuf) -> Result<ConversationMeta> {
        let canon = canonicalize_abs(&path);
        let mut conv = self.load_conversation(pid, cid)?;
        if !conv.allowed_paths.contains(&canon) {
            conv.allowed_paths.push(canon);
            conv.updated_at = now_unix_ms();
            write_json_atomic(&self.conversation_meta_path(pid, cid), &conv)?;
        }
        Ok(conv)
    }

    pub fn attach_asset(&self, pid: &str, cid: &str, src: &Path) -> Result<PathBuf> {
        let _ = self.ensure_conversation_unpacked(pid, cid)?;
        if !src.is_file() { anyhow::bail!("asset not found or not a file: {}", src.display()); }
        let assets = self.conv_assets_dir(pid, cid);
        fs::create_dir_all(&assets)?;
        let fname = src.file_name().ok_or_else(|| anyhow!("asset has no filename"))?;
        let mut dst = assets.join(fname);
        if dst.exists() { dst = assets.join(format!("{}-{}", now_unix_ms(), fname.to_string_lossy())); }
        fs::copy(src, &dst).with_context(|| format!("copy asset to {}", dst.display()))?;
        Ok(dst)
    }
}
