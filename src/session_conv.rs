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

    pub fn load_conversation(&self, pid: &str, cid: &str) -> Result<ConversationMeta> {
        let p = self.conversation_meta_path(pid, cid);
        let raw = fs::read_to_string(&p).with_context(|| format!("read conversation {}", p.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn list_conversations(&self, pid: &str) -> Result<Vec<ConversationMeta>> {
        let dir = self.conversations_dir(pid);
        if !dir.exists() { return Ok(Vec::new()); }
        let mut out = Vec::new();
        for ent in fs::read_dir(dir)? {
            let p = ent?.path().join("conversation.json");
            if p.exists() && let Ok(c) = serde_json::from_str::<ConversationMeta>(&fs::read_to_string(&p)?) { out.push(c); }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.updated_at));
        Ok(out)
    }

    pub fn get_or_create_active_conversation(&self, pid: &str) -> Result<ConversationMeta> {
        let proj = self.load_project(pid)?;
        if let Some(cid) = &proj.active_conversation_id && self.conversation_meta_path(pid, cid).exists() {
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
        proj.active_conversation_id = Some(conv.id.clone());
        proj.updated_at = now_unix_ms();
        write_json_atomic(&self.project_meta_path(pid), &proj)?;
        Ok(conv)
    }

    pub fn rename_conversation(&self, pid: &str, query: &str, new_title: &str) -> Result<ConversationMeta> {
        let t = new_title.trim();
        if t.is_empty() { anyhow::bail!("conversation title cannot be empty"); }
        let mut conv = self.resolve_conversation(pid, query)?;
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
