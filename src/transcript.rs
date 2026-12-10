use crate::llm::{MessageRole, ResponseItem};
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

/// OpenAI Responses API JSONL transcript (`ResponseItem` per line; line 1 = protected developer instructions).
#[derive(Debug, Clone)]
pub struct Transcript {
    pub items: Vec<ResponseItem>,
    original_developer: ResponseItem,
    path: Option<PathBuf>,
    last_disk_hash: Option<String>,
    pub compactions: usize,
    pub self_prune_count: usize,
    pub tokens_self_pruned: usize,
}

impl Transcript {
    pub fn new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev = ResponseItem::developer(instructions);
        let mut t = Self {
            items: vec![dev.clone()],
            original_developer: dev,
            path,
            last_disk_hash: None,
            compactions: 0,
            self_prune_count: 0,
            tokens_self_pruned: 0,
        };
        t.flush_to_disk()?;
        Ok(t)
    }

    pub fn load_or_new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev_str: String = instructions.into();
        if let Some(p) = &path && p.exists() && let Ok(bytes) = fs::read(p) {
            let text = String::from_utf8_lossy(&bytes);
            let mut parsed = Vec::new();
            let mut valid = true;
            for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                match serde_json::from_str::<ResponseItem>(line) {
                    Ok(item) => parsed.push(item),
                    Err(_) => { valid = false; break; }
                }
            }
            if valid && !parsed.is_empty() {
                let dev = ResponseItem::developer(dev_str);
                let mut adjusted = false;
                if parsed[0] != dev {
                    if parsed[0].is_developer() { parsed[0] = dev.clone(); } else { parsed.insert(0, dev.clone()); }
                    adjusted = true;
                }
                let mut t = Self {
                    items: parsed, original_developer: dev, path,
                    last_disk_hash: Some(blake3::hash(&bytes).to_hex().to_string()),
                    compactions: 0, self_prune_count: 0, tokens_self_pruned: 0,
                };
                if adjusted { t.flush_to_disk()?; }
                return Ok(t);
            }
        }
        Self::new(dev_str, path)
    }

    pub fn instructions(&self) -> &str { self.original_developer.text() }
    pub fn input_items(&self) -> &[ResponseItem] { if self.items.len() > 1 { &self.items[1..] } else { &[] } }

    pub fn push(&mut self, item: ResponseItem) -> Result<()> {
        self.items.push(item);
        self.flush_to_disk()
    }

    pub fn extend(&mut self, items: impl IntoIterator<Item = ResponseItem>) -> Result<()> {
        self.items.extend(items);
        self.flush_to_disk()
    }

    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()); };
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let mut buf = String::new();
        for item in &self.items {
            buf.push_str(&serde_json::to_string(item)?);
            buf.push('\n');
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, buf.as_bytes())?;
        fs::rename(&tmp, path)?;
        self.last_disk_hash = Some(blake3::hash(buf.as_bytes()).to_hex().to_string());
        Ok(())
    }

    pub fn sync_from_disk(&mut self) -> Result<Option<SelfPruneStats>> {
        let Some(path) = &self.path else { return Ok(None); };
        if !path.exists() {
            let p_str = path.display().to_string();
            self.flush_to_disk()?;
            return Err(anyhow!("{p_str} was deleted; restored previous snapshot."));
        }
        let bytes = fs::read(path)?;
        let current_hash = blake3::hash(&bytes).to_hex().to_string();
        if self.last_disk_hash.as_deref() == Some(current_hash.as_str()) { return Ok(None); }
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
            if trimmed.is_empty() { continue; }
            match serde_json::from_str::<ResponseItem>(trimmed) {
                Ok(item) => parsed.push(item),
                Err(err) => {
                    let p_str = path.display().to_string();
                    self.flush_to_disk()?;
                    return Err(anyhow!("Invalid JSONL at {p_str} line {}: {err}; restored previous snapshot.", line_no + 1));
                }
            }
        }
        if parsed.is_empty() {
            let p_str = path.display().to_string();
            self.flush_to_disk()?;
            return Err(anyhow!("{p_str} was emptied; restored previous snapshot."));
        }

        let mut dev_restored = false;
        if parsed[0] != self.original_developer {
            if parsed[0].is_developer() { parsed[0] = self.original_developer.clone(); } else { parsed.insert(0, self.original_developer.clone()); }
            dev_restored = true;
        }
        let before_tokens = self.estimated_tokens();
        self.items = parsed;
        let after_tokens = self.estimated_tokens();
        let tokens_saved = before_tokens.saturating_sub(after_tokens);

        if dev_restored { self.flush_to_disk()?; } else { self.last_disk_hash = Some(current_hash); }
        self.self_prune_count += 1;
        self.tokens_self_pruned += tokens_saved;
        Ok(Some(SelfPruneStats { before_tokens, after_tokens, tokens_saved, edit_number: self.self_prune_count }))
    }

    pub fn estimated_tokens(&self) -> usize { self.items.iter().map(ResponseItem::estimated_tokens).sum() }

    /// Exact KV-cache break-even check: pruning pays off when stale prunable tool waste `P`
    /// exceeds `((1 - alpha) / (H * alpha)) * R` where `alpha` is cached-read price ratio,
    /// `H = min(remaining_turns, 12)`, and `R = total - P` is the kept suffix to re-prefill once.
    pub fn kv_prune_advice(&self, cache_read_ratio: f32, remaining_turns: usize, turns_since_prune: usize) -> Option<(usize, usize)> {
        if turns_since_prune < 4 || self.items.len() <= 6 { return None; }
        let alpha = cache_read_ratio.clamp(0.05, 0.95);
        let horizon = remaining_turns.clamp(1, 12) as f32;
        let stale_end = self.items.len().saturating_sub(4);
        let prunable: usize = self.items[1..stale_end].iter()
            .filter(|it| it.is_function_call_output())
            .map(|it| it.estimated_tokens().saturating_sub(40))
            .filter(|&w| w >= 80)
            .sum();
        if prunable < 1_500 { return None; }
        let kept = self.estimated_tokens().saturating_sub(prunable);
        let break_even = ((((1.0 - alpha) / (horizon * alpha)) * (kept as f32)).ceil() as usize).max(1_500);
        (prunable >= break_even).then_some((prunable, break_even))
    }

    pub fn should_compact(&self, context_limit: usize, threshold_ratio: f32) -> bool {
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        self.estimated_tokens() >= limit && self.items.len() > 5
    }

    pub fn emergency_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        if !self.should_compact(context_limit, threshold_ratio) { return Ok(false); }
        let mut tail_start = self.items.len().saturating_sub(4);
        while tail_start < self.items.len() && self.items[tail_start].is_function_call_output() {
            tail_start += 1;
        }
        let mut kept = Vec::with_capacity(self.items.len());
        kept.push(self.original_developer.clone());
        if self.items.len() > 1 { kept.push(self.items[1].clone()); }
        let mut digest = String::from("[EMERGENCY COMPACTED HISTORY]\n");
        for item in self.items.iter().take(tail_start).skip(2) {
            let (tag, body) = match item {
                ResponseItem::Message { role: MessageRole::Developer, content } => ("dev", content.chars().take(100).collect::<String>()),
                ResponseItem::Message { role: MessageRole::User, content } => ("usr", content.chars().take(100).collect::<String>()),
                ResponseItem::Message { role: MessageRole::Assistant, content } => ("asst", content.chars().take(100).collect::<String>()),
                ResponseItem::FunctionCall { name, .. } => ("call", name.clone()),
                ResponseItem::FunctionCallOutput { output, .. } => ("out", output.chars().take(100).collect::<String>()),
                ResponseItem::Reasoning { .. } => continue,
            };
            digest.push_str(&format!("- {tag}: {body}\n"));
        }
        kept.push(ResponseItem::user(digest));
        kept.extend(self.items[tail_start..].iter().cloned());
        self.items = kept;
        self.compactions += 1;
        self.flush_to_disk()?;
        Ok(true)
    }
}
