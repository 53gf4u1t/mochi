use crate::llm::{MessageRole, ResponseItem};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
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
/// Supports model-driven `mark_prunable` with automatic suffix-optimal KV-cache garbage collection.
#[derive(Debug, Clone)]
pub struct Transcript {
    pub items: Vec<ResponseItem>,
    original_developer: ResponseItem,
    path: Option<PathBuf>,
    marked_prunable: HashMap<String, Option<String>>,
    mark_housekeeping: HashMap<String, Vec<String>>,
    pub compactions: usize,
    pub self_prune_count: usize,
    pub tokens_self_pruned: usize,
}

impl Transcript {
    pub fn new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev = ResponseItem::developer(instructions);
        let mut t = Self {
            items: vec![dev.clone()], original_developer: dev, path,
            marked_prunable: HashMap::new(), mark_housekeeping: HashMap::new(),
            compactions: 0, self_prune_count: 0, tokens_self_pruned: 0,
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
                    marked_prunable: HashMap::new(), mark_housekeeping: HashMap::new(),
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
    pub fn pending_marked_count(&self) -> usize { self.marked_prunable.len() }

    pub fn push(&mut self, item: ResponseItem) -> Result<()> {
        self.append_items(std::slice::from_ref(&item))?;
        self.items.push(item);
        Ok(())
    }
    pub fn extend(&mut self, items: impl IntoIterator<Item = ResponseItem>) -> Result<()> {
        let start = self.items.len();
        self.items.extend(items);
        self.append_items(&self.items[start..])
    }

    fn append_items(&self, slice: &[ResponseItem]) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()); };
        if slice.is_empty() { return Ok(()); }
        if !path.exists() {
            let mut buf = String::new();
            for item in &self.items { buf.push_str(&serde_json::to_string(item)?); buf.push('\n'); }
            return crate::fs_util::atomic_write(path, buf);
        }
        use std::io::Write;
        let mut f = fs::OpenOptions::new().create(true).append(true).open(path)?;
        for item in slice { writeln!(f, "{}", serde_json::to_string(item)?)?; }
        Ok(())
    }

    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()); };
        let mut buf = String::new();
        for item in &self.items { buf.push_str(&serde_json::to_string(item)?); buf.push('\n'); }
        crate::fs_util::atomic_write(path, buf)
    }

    /// Records model-selected `call_id`s as prunable WITHOUT touching `self.items` (KV cache stays 100% warm).
    pub fn mark_prunable(&mut self, mark_call_id: &str, call_ids: &[String], note: Option<String>) -> usize {
        let existing: HashSet<&str> = self.items.iter().skip(1).filter_map(item_call_id).collect();
        let clean_note = note.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let mut added = Vec::new();
        for cid in call_ids {
            if existing.contains(cid.as_str()) && cid != mark_call_id {
                self.marked_prunable.insert(cid.clone(), clean_note.clone());
                added.push(cid.clone());
            }
        }
        if !added.is_empty() && !mark_call_id.is_empty() {
            self.mark_housekeeping.insert(mark_call_id.to_string(), added.clone());
        }
        added.len()
    }

    /// Suffix-optimal KV-cache garbage collector:
    /// For each candidate cut-start `k` (earliest untouched prefix `0..k` stays 100% KV-cached),
    /// computes `net_saving = H * alpha * waste_k - (1 - alpha) * kept_suffix_k` and prunes
    /// starting at the best `k` once `net_saving > 0` (or earliest mark when `force` is true).
    pub fn collect_marked_if_optimal(
        &mut self,
        cache_read_ratio: f32,
        remaining_turns: usize,
        force: bool,
    ) -> Result<Option<SelfPruneStats>> {
        if self.marked_prunable.is_empty() { return Ok(None); }
        let alpha = cache_read_ratio.clamp(0.05, 0.95);
        let horizon = remaining_turns.clamp(1, 12) as f32;

        let marked_pos: Vec<usize> = self.items.iter().enumerate().skip(1)
            .filter(|(_, it)| item_call_id(it).is_some_and(|id| self.marked_prunable.contains_key(id)))
            .map(|(i, _)| i).collect();
        if marked_pos.is_empty() { self.marked_prunable.clear(); return Ok(None); }

        let mut best: Option<(usize, f32)> = None;
        for &k in &marked_pos {
            let (mut waste, mut kept_suffix) = (0usize, 0usize);
            for item in &self.items[k..] {
                let tok = item.estimated_tokens();
                if item_call_id(item).is_some_and(|id| self.marked_prunable.contains_key(id)) { waste += tok; }
                else { kept_suffix += tok; }
            }
            if !force && waste < 200 { continue; }
            let net_saving = (horizon * alpha * waste as f32) - ((1.0 - alpha) * kept_suffix as f32);
            if force || (net_saving > 0.0 && best.is_none_or(|(_, s)| net_saving > s)) {
                best = Some((k, net_saving));
                if force { break; }
            }
        }
        let Some((cut_k, _)) = best else { return Ok(None); };

        let pruned_ids: HashSet<String> = self.items[cut_k..].iter()
            .filter_map(item_call_id)
            .filter(|id| self.marked_prunable.contains_key(*id))
            .map(str::to_string).collect();
        let hk_ids: HashSet<String> = self.mark_housekeeping.iter()
            .filter(|(_, targets)| targets.iter().all(|t| pruned_ids.contains(t)))
            .map(|(hk, _)| hk.clone()).collect();

        let before_tokens = self.estimated_tokens();
        let mut notes = Vec::new();
        for id in &pruned_ids {
            if let Some(Some(n)) = self.marked_prunable.remove(id) && !notes.contains(&n) { notes.push(n); }
        }
        for hk in &hk_ids { self.mark_housekeeping.remove(hk); }

        let mut next = Vec::with_capacity(self.items.len());
        next.extend(self.items[..cut_k].iter().cloned());
        if !notes.is_empty() {
            next.push(ResponseItem::user(format!("[Pruned {} marked tool calls: {}]", pruned_ids.len(), notes.join("; "))));
        }
        for item in self.items[cut_k..].iter() {
            if let Some(id) = item_call_id(item) && (pruned_ids.contains(id) || hk_ids.contains(id)) { continue; }
            next.push(item.clone());
        }
        self.items = next;
        let after_tokens = self.estimated_tokens();
        let tokens_saved = before_tokens.saturating_sub(after_tokens);
        self.self_prune_count += 1;
        self.tokens_self_pruned += tokens_saved;
        self.flush_to_disk()?;
        Ok(Some(SelfPruneStats { before_tokens, after_tokens, tokens_saved, edit_number: self.self_prune_count }))
    }

    pub fn estimated_tokens(&self) -> usize { self.items.iter().map(ResponseItem::estimated_tokens).sum() }

    pub fn should_compact(&self, context_limit: usize, threshold_ratio: f32) -> bool {
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        self.estimated_tokens() >= limit && self.items.len() > 5
    }

    pub fn emergency_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        if !self.should_compact(context_limit, threshold_ratio) { return Ok(false); }
        let mut tail_start = self.items.len().saturating_sub(4);
        while tail_start < self.items.len() && self.items[tail_start].is_function_call_output() { tail_start += 1; }
        let mut kept = Vec::with_capacity(self.items.len());
        kept.push(self.original_developer.clone());
        if self.items.len() > 1 { kept.push(self.items[1].clone()); }
        let mut digest = String::from("[EMERGENCY COMPACTED HISTORY]\n");
        fn clip(s: &str) -> &str { match s.char_indices().nth(100) { Some((idx, _)) => &s[..idx], None => s } }
        for item in self.items.iter().take(tail_start).skip(2) {
            let (tag, body) = match item {
                ResponseItem::Message { role: MessageRole::Developer, content } => ("dev", clip(content)),
                ResponseItem::Message { role: MessageRole::User, content } => ("usr", clip(content)),
                ResponseItem::Message { role: MessageRole::Assistant, content } => ("asst", clip(content)),
                ResponseItem::FunctionCall { name, .. } => ("call", name.as_str()),
                ResponseItem::FunctionCallOutput { output, .. } => ("out", clip(output)),
                ResponseItem::Reasoning { .. } => continue,
            };
            use std::fmt::Write as _;
            let _ = writeln!(digest, "- {tag}: {body}");
        }
        kept.push(ResponseItem::user(digest));
        kept.extend(self.items[tail_start..].iter().cloned());
        self.items = kept;
        self.marked_prunable.clear();
        self.mark_housekeeping.clear();
        self.compactions += 1;
        self.flush_to_disk()?;
        Ok(true)
    }
}

fn item_call_id(item: &ResponseItem) -> Option<&str> {
    match item {
        ResponseItem::FunctionCall { call_id, .. } | ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()),
        _ => None,
    }
}
