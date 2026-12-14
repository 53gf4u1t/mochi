use crate::llm::{
    ItemMeta, MessageRole, ResponseItem, TranscriptRecord, now_unix_ms, stamp_message_with_meta,
};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfPruneStats {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub tokens_saved: usize,
    pub edit_number: usize,
}

/// OpenAI Responses API JSONL transcript (`TranscriptRecord` per line; line 1 = protected developer instructions).
/// Supports model-driven `mark_prunable` with automatic suffix-optimal KV-cache garbage collection,
/// while preserving an immutable, append-only full archive (`<stem>_full.jsonl`) that is never pruned or compacted.
#[derive(Debug, Clone)]
pub struct Transcript {
    pub items: Vec<ResponseItem>,
    pub metas: Vec<Option<ItemMeta>>,
    original_developer: ResponseItem,
    path: Option<PathBuf>,
    full_log_path: Option<PathBuf>,
    marked_prunable: HashMap<String, Option<String>>,
    mark_housekeeping: HashMap<String, Vec<String>>,
    pub compactions: usize,
    pub self_prune_count: usize,
    pub tokens_self_pruned: usize,
}

impl Transcript {
    /// Derives the immutable full un-compacted transcript path (`<stem>_full.jsonl`) for `path`.
    pub fn full_log_path_for(path: &Path) -> PathBuf {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("transcript");
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("jsonl");
        let file_name = format!("{stem}_full.{ext}");
        match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
            _ => PathBuf::from(file_name),
        }
    }

    pub fn new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev = ResponseItem::developer(instructions);
        let full_log_path = path.as_deref().map(Self::full_log_path_for);
        let mut t = Self {
            items: vec![dev.clone()],
            metas: vec![Some(ItemMeta::now())],
            original_developer: dev,
            path,
            full_log_path,
            marked_prunable: HashMap::new(),
            mark_housekeeping: HashMap::new(),
            compactions: 0,
            self_prune_count: 0,
            tokens_self_pruned: 0,
        };
        t.flush_to_disk()?;
        t.seed_full_log_if_needed(true)?;
        Ok(t)
    }

    pub fn load_or_new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev_str: String = instructions.into();
        if let Some(p) = &path && p.exists() && let Ok(bytes) = fs::read(p) {
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
            let mut parsed_items = Vec::with_capacity(lines.len());
            let mut parsed_metas = Vec::with_capacity(lines.len());
            let mut repaired = false;
            for (idx, line) in lines.iter().enumerate() {
                match serde_json::from_str::<TranscriptRecord>(line) {
                    Ok(rec) => {
                        parsed_items.push(rec.item);
                        parsed_metas.push(rec.meta);
                    }
                    Err(_) if idx + 1 == lines.len() && !parsed_items.is_empty() => {
                        // Crash during append can leave a partial trailing line; keep all valid prior items.
                        repaired = true;
                        break;
                    }
                    Err(_) => {
                        parsed_items.clear();
                        parsed_metas.clear();
                        break;
                    }
                }
            }
            if !parsed_items.is_empty() {
                let dev = ResponseItem::developer(dev_str);
                let mut adjusted = repaired;
                if parsed_items[0] != dev {
                    if parsed_items[0].is_developer() {
                        parsed_items[0] = dev.clone();
                    } else {
                        parsed_items.insert(0, dev.clone());
                        parsed_metas.insert(0, Some(ItemMeta::now()));
                    }
                    adjusted = true;
                }
                let full_log_path = path.as_deref().map(Self::full_log_path_for);
                let mut t = Self {
                    items: parsed_items,
                    metas: parsed_metas,
                    original_developer: dev,
                    path,
                    full_log_path,
                    marked_prunable: HashMap::new(),
                    mark_housekeeping: HashMap::new(),
                    compactions: 0,
                    self_prune_count: 0,
                    tokens_self_pruned: 0,
                };
                if adjusted { t.flush_to_disk()?; }
                t.seed_full_log_if_needed(false)?;
                return Ok(t);
            }
        }
        Self::new(dev_str, path)
    }

    pub fn full_log_path(&self) -> Option<&Path> { self.full_log_path.as_deref() }
    pub fn instructions(&self) -> &str { self.original_developer.text() }
    pub fn input_items(&self) -> &[ResponseItem] { if self.items.len() > 1 { &self.items[1..] } else { &[] } }
    pub fn pending_marked_count(&self) -> usize { self.marked_prunable.len() }

    pub fn push(&mut self, item: ResponseItem) -> Result<()> {
        self.push_with_meta(item, Some(ItemMeta::now()))
    }

    pub fn push_with_meta(&mut self, item: ResponseItem, meta: Option<ItemMeta>) -> Result<()> {
        self.items.push(item);
        self.metas.push(meta);
        let idx = self.items.len() - 1;
        if let Err(e) = self.append_range(idx) {
            self.items.pop();
            self.metas.pop();
            return Err(e);
        }
        Ok(())
    }

    /// Stamps an incoming message ONCE at delivery time with the single universal UTC footer
    /// `[from:<from> | sent:<YYYY-MM-DD HH:MM:SSZ> | delivered:<YYYY-MM-DD HH:MM:SSZ>]`
    /// and stores structured `ItemMeta` in the JSONL transcript (never sent on LLM wire JSON).
    pub fn push_user_stamped(&mut self, content: &str, from: &str, sent_ms: u64) -> Result<()> {
        let delivered_ms = now_unix_ms();
        let eff_sent = if sent_ms == 0 { delivered_ms } else { sent_ms };
        let eff_deliv = delivered_ms.max(eff_sent);
        let stamped = stamp_message_with_meta(content, from, eff_sent, eff_deliv);
        let meta = ItemMeta::message(from, eff_sent, eff_deliv);
        self.push_with_meta(ResponseItem::user(stamped), Some(meta))
    }

    pub fn extend(&mut self, items: impl IntoIterator<Item = ResponseItem>) -> Result<()> {
        let now = ItemMeta::now();
        let paired: Vec<(ResponseItem, Option<ItemMeta>)> = items
            .into_iter()
            .map(|it| (it, Some(now.clone())))
            .collect();
        self.extend_with_meta(paired)
    }

    pub fn extend_assistant_output(
        &mut self,
        items: impl IntoIterator<Item = ResponseItem>,
        from: &str,
        model: &str,
    ) -> Result<()> {
        let meta = ItemMeta::assistant(from, model);
        let paired: Vec<(ResponseItem, Option<ItemMeta>)> = items
            .into_iter()
            .map(|it| (it, Some(meta.clone())))
            .collect();
        self.extend_with_meta(paired)
    }

    pub fn extend_with_meta(
        &mut self,
        records: impl IntoIterator<Item = (ResponseItem, Option<ItemMeta>)>,
    ) -> Result<()> {
        let start = self.items.len();
        for (item, meta) in records {
            self.items.push(item);
            self.metas.push(meta);
        }
        if let Err(e) = self.append_range(start) {
            self.items.truncate(start);
            self.metas.truncate(start);
            return Err(e);
        }
        Ok(())
    }

    fn serialize_record(item: &ResponseItem, meta: Option<&ItemMeta>) -> Result<String> {
        #[derive(serde::Serialize)]
        struct RecordRef<'a> {
            #[serde(flatten)]
            item: &'a ResponseItem,
            #[serde(skip_serializing_if = "Option::is_none")]
            meta: Option<&'a ItemMeta>,
        }
        Ok(serde_json::to_string(&RecordRef { item, meta })?)
    }

    fn serialize_all_records(&self) -> Result<String> {
        let mut buf = String::new();
        for (item, meta) in self.items.iter().zip(self.metas.iter()) {
            buf.push_str(&Self::serialize_record(item, meta.as_ref())?);
            buf.push('\n');
        }
        Ok(buf)
    }

    fn seed_full_log_if_needed(&self, overwrite: bool) -> Result<()> {
        let Some(full_path) = &self.full_log_path else { return Ok(()); };
        if !overwrite && full_path.exists() {
            return Ok(());
        }
        let buf = self.serialize_all_records()?;
        crate::fs_util::atomic_write(full_path, buf)
    }

    fn append_range(&self, start: usize) -> Result<()> {
        if start >= self.items.len() { return Ok(()); }
        let mut chunk = String::new();
        for (item, meta) in self.items[start..].iter().zip(self.metas[start..].iter()) {
            chunk.push_str(&Self::serialize_record(item, meta.as_ref())?);
            chunk.push('\n');
        }
        if let Some(path) = &self.path {
            if !path.exists() {
                let buf = self.serialize_all_records()?;
                crate::fs_util::atomic_write(path, buf)?;
            } else {
                use std::io::Write;
                let mut f = fs::OpenOptions::new().create(true).append(true).open(path)?;
                f.write_all(chunk.as_bytes())?;
            }
        }
        if let Some(full_path) = &self.full_log_path {
            if !full_path.exists() {
                let buf = self.serialize_all_records()?;
                crate::fs_util::atomic_write(full_path, buf)?;
            } else {
                use std::io::Write;
                let mut f = fs::OpenOptions::new().create(true).append(true).open(full_path)?;
                f.write_all(chunk.as_bytes())?;
            }
        }
        Ok(())
    }

    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()); };
        let buf = self.serialize_all_records()?;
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

    /// Parses raw `mark_prunable` JSON args, marks matching call IDs, and returns a lean ack.
    pub fn apply_mark_prunable_json(&mut self, mark_call_id: &str, raw_args: &str) -> String {
        let val = crate::prompts::extract_json_value(raw_args).unwrap_or_default();
        let call_ids: Vec<String> = val
            .get("call_ids")
            .and_then(serde_json::Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let note = val.get("note").and_then(serde_json::Value::as_str).map(str::to_string);
        let n = self.mark_prunable(mark_call_id, &call_ids, note);
        format!("ok ({n} marked, {} pending)", self.pending_marked_count())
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

        // O(N) reverse suffix-sum pass: compute (waste_k, kept_suffix_k) for every marked index.
        let mut best: Option<(usize, f32)> = None;
        let (mut waste, mut kept_suffix) = (0usize, 0usize);
        for k in (1..self.items.len()).rev() {
            let item = &self.items[k];
            let tok = item.estimated_tokens();
            let is_marked = item_call_id(item).is_some_and(|id| self.marked_prunable.contains_key(id));
            if is_marked {
                waste += tok;
            } else {
                kept_suffix += tok;
                continue;
            }
            if force {
                // Earliest marked index wins when forcing compaction.
                best = Some((k, 0.0));
                continue;
            }
            if waste < 200 { continue; }
            let net_saving = (horizon * alpha * waste as f32) - ((1.0 - alpha) * kept_suffix as f32);
            if net_saving > 0.0 && best.is_none_or(|(_, s)| net_saving >= s) {
                best = Some((k, net_saving));
            }
        }
        if best.is_none() && force {
            self.marked_prunable.clear();
            return Ok(None);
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
        let mut next_metas = Vec::with_capacity(self.metas.len());
        next.extend(self.items[..cut_k].iter().cloned());
        next_metas.extend(self.metas[..cut_k].iter().cloned());
        if !notes.is_empty() {
            next.push(ResponseItem::user(format!("[Pruned {} marked tool calls: {}]", pruned_ids.len(), notes.join("; "))));
            next_metas.push(Some(ItemMeta::now()));
        }
        for (item, meta) in self.items[cut_k..].iter().zip(self.metas[cut_k..].iter()) {
            if let Some(id) = item_call_id(item) && (pruned_ids.contains(id) || hk_ids.contains(id)) { continue; }
            next.push(item.clone());
            next_metas.push(meta.clone());
        }
        self.items = next;
        self.metas = next_metas;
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
        let target_tokens = ((context_limit as f32) * (threshold_ratio * 0.75).max(0.25)).max(256.0) as usize;
        let max_digest_chars = (target_tokens.saturating_mul(2)).clamp(512, 8192);
        let mut tail_start = self.items.len().saturating_sub(4);
        while tail_start < self.items.len() && self.items[tail_start].is_function_call_output() { tail_start += 1; }
        let mut kept = Vec::with_capacity(self.items.len());
        let mut kept_metas = Vec::with_capacity(self.metas.len());
        kept.push(self.original_developer.clone());
        kept_metas.push(self.metas.first().cloned().flatten());
        if self.items.len() > 1 {
            kept.push(self.items[1].clone());
            kept_metas.push(self.metas.get(1).cloned().flatten());
        }
        let mut digest = String::from("[EMERGENCY COMPACTED HISTORY]\n");
        fn clip(s: &str) -> &str { match s.char_indices().nth(100) { Some((idx, _)) => &s[..idx], None => s } }
        let mut omitted = 0usize;
        for item in self.items.iter().take(tail_start).skip(2) {
            if digest.len() >= max_digest_chars {
                omitted += 1;
                continue;
            }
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
        if omitted > 0 {
            use std::fmt::Write as _;
            let _ = writeln!(digest, "... ({omitted} earlier items omitted)");
        }
        kept.push(ResponseItem::user(digest));
        kept_metas.push(Some(ItemMeta::now()));
        kept.extend(self.items[tail_start..].iter().cloned());
        kept_metas.extend(self.metas[tail_start..].iter().cloned());
        // If kept tail is still above budget, drop oldest tail items (keeping call/output pairs intact) down to 2 tail items.
        while kept.len() > 5 && kept.iter().map(ResponseItem::estimated_tokens).sum::<usize>() > target_tokens {
            kept.remove(3);
            kept_metas.remove(3);
            while kept.len() > 4 && kept[3].is_function_call_output() {
                kept.remove(3);
                kept_metas.remove(3);
            }
        }
        self.items = kept;
        self.metas = kept_metas;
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
