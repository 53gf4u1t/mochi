use crate::llm::{ChatMessage, Role};
use anyhow::{Result, anyhow};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfPruneStats {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub tokens_saved: usize,
    pub edit_number: usize,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub messages: Vec<ChatMessage>,
    original_system: ChatMessage,
    path: Option<PathBuf>,
    last_disk_hash: Option<String>,
    pub compactions: usize,
    pub self_prune_count: usize,
    pub tokens_self_pruned: usize,
}

impl Transcript {
    pub fn new(system_prompt: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let sys = ChatMessage::system(system_prompt);
        let mut t = Self {
            messages: vec![sys.clone()],
            original_system: sys,
            path,
            last_disk_hash: None,
            compactions: 0,
            self_prune_count: 0,
            tokens_self_pruned: 0,
        };
        t.flush_to_disk()?;
        Ok(t)
    }

    pub fn load_or_new(system_prompt: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let sys_str: String = system_prompt.into();
        if let Some(p) = &path && p.exists() && let Ok(bytes) = fs::read(p) {
            let text = String::from_utf8_lossy(&bytes);
            let mut parsed = Vec::new();
            let mut valid = true;
            for line in text.lines() {
                let tr = line.trim();
                if tr.is_empty() { continue; }
                match serde_json::from_str::<ChatMessage>(tr) {
                    Ok(m) => parsed.push(m),
                    Err(_) => { valid = false; break; }
                }
            }
            if valid && !parsed.is_empty() {
                let sys = ChatMessage::system(sys_str);
                let mut adjusted = false;
                if parsed[0] != sys {
                    if parsed[0].role == Role::System { parsed[0] = sys.clone(); } else { parsed.insert(0, sys.clone()); }
                    adjusted = true;
                }
                let mut t = Self {
                    messages: parsed, original_system: sys, path,
                    last_disk_hash: Some(blake3::hash(&bytes).to_hex().to_string()),
                    compactions: 0, self_prune_count: 0, tokens_self_pruned: 0,
                };
                if adjusted { t.flush_to_disk()?; }
                return Ok(t);
            }
        }
        Self::new(sys_str, path)
    }

    pub fn push(&mut self, msg: ChatMessage) -> Result<()> {
        self.messages.push(msg);
        self.flush_to_disk()
    }

    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut buf = String::new();
        for msg in &self.messages {
            buf.push_str(&serde_json::to_string(msg)?);
            buf.push('\n');
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, buf.as_bytes())?;
        fs::rename(&tmp, path)?;
        self.last_disk_hash = Some(blake3::hash(buf.as_bytes()).to_hex().to_string());
        Ok(())
    }

    pub fn sync_from_disk(&mut self) -> Result<Option<SelfPruneStats>> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        if !path.exists() {
            let p_str = path.display().to_string();
            self.flush_to_disk()?;
            return Err(anyhow!("{p_str} was deleted; restored previous snapshot."));
        }
        let bytes = fs::read(path)?;
        let current_hash = blake3::hash(&bytes).to_hex().to_string();
        if self.last_disk_hash.as_deref() == Some(current_hash.as_str()) {
            return Ok(None);
        }
        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                let p_str = path.display().to_string();
                self.flush_to_disk()?;
                return Err(anyhow!("Invalid UTF-8 in {p_str}; restored previous snapshot."));
            }
        };
        let mut parsed = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<ChatMessage>(trimmed) {
                Ok(msg) => parsed.push(msg),
                Err(err) => {
                    let p_str = path.display().to_string();
                    self.flush_to_disk()?;
                    return Err(anyhow!(
                        "Invalid JSONL at {p_str} line {}: {err}; restored previous snapshot.",
                        line_no + 1
                    ));
                }
            }
        }
        if parsed.is_empty() {
            let p_str = path.display().to_string();
            self.flush_to_disk()?;
            return Err(anyhow!("{p_str} was emptied; restored previous snapshot."));
        }

        let mut system_restored = false;
        if parsed[0] != self.original_system {
            if parsed[0].role == Role::System {
                parsed[0] = self.original_system.clone();
            } else {
                parsed.insert(0, self.original_system.clone());
            }
            system_restored = true;
        }

        let before_tokens = self.estimated_tokens();
        self.messages = parsed;
        let after_tokens = self.estimated_tokens();
        let tokens_saved = before_tokens.saturating_sub(after_tokens);

        if system_restored {
            self.flush_to_disk()?;
        } else {
            self.last_disk_hash = Some(current_hash);
        }
        self.self_prune_count += 1;
        self.tokens_self_pruned += tokens_saved;

        Ok(Some(SelfPruneStats {
            before_tokens,
            after_tokens,
            tokens_saved,
            edit_number: self.self_prune_count,
        }))
    }

    pub fn estimated_tokens(&self) -> usize {
        self.messages.iter().map(|m| m.content.len().div_ceil(4) + 8).sum()
    }

    pub fn should_compact(&self, context_limit: usize, threshold_ratio: f32) -> bool {
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        self.estimated_tokens() >= limit && self.messages.len() > 5
    }

    pub fn emergency_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        if !self.should_compact(context_limit, threshold_ratio) {
            return Ok(false);
        }
        let tail_start = self.messages.len().saturating_sub(4);
        let latest_probe_idx = self.messages[2..tail_start]
            .iter()
            .rposition(|m| m.role == Role::User && m.content.starts_with("Probe '"))
            .map(|rel| rel + 2);

        let mut kept = Vec::with_capacity(self.messages.len());
        kept.push(self.original_system.clone());
        if self.messages.len() > 1 {
            kept.push(self.messages[1].clone());
        }
        let mut digest = String::from("[EMERGENCY COMPACTED HISTORY]\n");
        let mut important_middle = Vec::new();
        for (idx, m) in self.messages.iter().enumerate().take(tail_start).skip(2) {
            let is_ruling = m.role == Role::User
                && (m.content.starts_with("Appeal ") || m.content.starts_with("Specifier "));
            if Some(idx) == latest_probe_idx || is_ruling {
                important_middle.push(m.clone());
            } else {
                let role = match m.role {
                    Role::System => "sys",
                    Role::User => "obs",
                    Role::Assistant => "act",
                };
                let snippet: String = m.content.chars().take(90).collect();
                digest.push_str(&format!("- {role}: {snippet}\n"));
            }
        }
        kept.push(ChatMessage::user(digest));
        kept.extend(important_middle);
        kept.extend(self.messages[tail_start..].iter().cloned());
        self.messages = kept;
        self.compactions += 1;
        self.flush_to_disk()?;
        Ok(true)
    }
}
