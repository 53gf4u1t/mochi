use crate::{envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel, parse_envelope, render_envelope}, llm::{ItemMeta, MessageRole, ResponseItem, TranscriptRecord, now_unix_ms}};
use anyhow::Result;
use std::{collections::{HashMap, HashSet}, fs, path::{Path, PathBuf}};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfPruneStats { pub before_tokens: usize, pub after_tokens: usize, pub tokens_saved: usize, pub dropped_count: usize, pub edit_number: usize }
#[derive(serde::Serialize)]
struct RecordRef<'a> { #[serde(flatten)] item: &'a ResponseItem, #[serde(skip_serializing_if = "Option::is_none")] meta: Option<&'a ItemMeta> }

/// OpenAI Responses API JSONL transcript (`TranscriptRecord` per line; line 1 = protected developer instructions)
/// with model-driven `mark_prunable`, reasoning-paired suffix-optimal KV-cache GC, and `<stem>_full.jsonl`.
#[derive(Debug, Clone)]
pub struct Transcript {
    pub items: Vec<ResponseItem>, pub metas: Vec<Option<ItemMeta>>, original_developer: ResponseItem,
    path: Option<PathBuf>, full_log_path: Option<PathBuf>, reply_channel: ReplyChannel,
    marked_prunable: HashMap<String, Option<String>>, mark_housekeeping: HashMap<String, Vec<String>>,
    call_handles: HashMap<String, String>, next_handle: usize,
    pub compactions: usize, pub self_prune_count: usize, pub tokens_self_pruned: usize,
}

impl Transcript {
    fn from_parts(items: Vec<ResponseItem>, metas: Vec<Option<ItemMeta>>, original_developer: ResponseItem, path: Option<PathBuf>) -> Self {
        let full_log_path = path.as_deref().map(Self::full_log_path_for);
        Self { items, metas, original_developer, path, full_log_path, reply_channel: ReplyChannel::RuntimeToolsOnly { recipient: Entity::MochiRuntime }, marked_prunable: HashMap::new(), mark_housekeeping: HashMap::new(), call_handles: HashMap::new(), next_handle: 1, compactions: 0, self_prune_count: 0, tokens_self_pruned: 0 }
    }
    pub fn with_reply_channel(mut self, channel: ReplyChannel) -> Self { self.reply_channel = channel; self }
    pub fn set_reply_channel(&mut self, channel: ReplyChannel) { self.reply_channel = channel; }
    pub fn reply_channel(&self) -> ReplyChannel { self.reply_channel }
    pub fn full_log_path_for(path: &Path) -> PathBuf {
        let stem = path.file_stem().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("transcript");
        let ext = path.extension().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("jsonl");
        let name = format!("{stem}_full.{ext}");
        match path.parent() { Some(p) if !p.as_os_str().is_empty() => p.join(name), _ => PathBuf::from(name) }
    }
    pub fn new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev = ResponseItem::developer(instructions);
        let mut t = Self::from_parts(vec![dev.clone()], vec![Some(ItemMeta::now())], dev, path);
        t.flush_to_disk()?; t.seed_full_log_if_needed()?; Ok(t)
    }
    pub fn load_or_new(instructions: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let dev_str: String = instructions.into();
        if let Some(p) = &path && p.exists() {
            let bytes = fs::read(p).map_err(|e| anyhow::anyhow!("read transcript {}: {e}", p.display()))?;
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
            let (mut items, mut metas, mut repaired) = (Vec::with_capacity(lines.len()), Vec::with_capacity(lines.len()), false);
            for (idx, line) in lines.iter().enumerate() {
                match serde_json::from_str::<TranscriptRecord>(line) {
                    Ok(rec) => { items.push(rec.item); metas.push(rec.meta); }
                    Err(_) if idx + 1 == lines.len() && !items.is_empty() => { repaired = true; break; }
                    Err(e) => {
                        let backup = p.with_extension(format!("corrupt.{}.jsonl", now_unix_ms()));
                        let _ = fs::rename(p, &backup);
                        return Err(anyhow::anyhow!("corrupt transcript {} at line {} (quarantined to {}): {e}", p.display(), idx + 1, backup.display()));
                    }
                }
            }
            if !items.is_empty() {
                let dev = ResponseItem::developer(dev_str);
                let mut adjusted = repaired;
                if items[0] != dev {
                    if items[0].is_developer() { items[0] = dev.clone(); }
                    else { items.insert(0, dev.clone()); metas.insert(0, Some(ItemMeta::now())); }
                    adjusted = true;
                }
                let mut t = Self::from_parts(items, metas, dev, path);
                t.rebuild_call_handles();
                if adjusted { t.flush_to_disk()?; }
                t.seed_full_log_if_needed()?;
                return Ok(t);
            }
        }
        Self::new(dev_str, path)
    }
    pub fn full_log_path(&self) -> Option<&Path> { self.full_log_path.as_deref() }
    pub fn instructions(&self) -> &str { self.original_developer.text() }
    pub fn input_items(&self) -> &[ResponseItem] { if self.items.len() > 1 { &self.items[1..] } else { &[] } }
    pub fn pending_marked_count(&self) -> usize { self.marked_prunable.len() }
    pub fn set_instructions(&mut self, instructions: impl Into<String>) -> Result<()> {
        let dev = ResponseItem::developer(instructions);
        if self.original_developer == dev && self.items.first() == Some(&dev) { return Ok(()); }
        self.original_developer = dev.clone();
        if let Some(first) = self.items.first_mut() && first.is_developer() { *first = dev; }
        else { self.items.insert(0, dev); self.metas.insert(0, Some(ItemMeta::now())); }
        self.flush_to_disk()?;
        if self.items.len() == 1 { self.seed_full_log_if_needed()?; }
        Ok(())
    }
    pub fn push(&mut self, item: ResponseItem) -> Result<()> { self.push_with_meta(item, Some(ItemMeta::now())) }
    pub fn push_with_meta(&mut self, item: ResponseItem, meta: Option<ItemMeta>) -> Result<()> {
        self.items.push(item); self.metas.push(meta);
        if let Err(e) = self.append_range(self.items.len() - 1) { self.items.pop(); self.metas.pop(); return Err(e); }
        Ok(())
    }
    pub fn push_envelope(&mut self, from: Entity, event: EnvelopeEvent, body: &str, meta: EnvelopeMeta, sent_ms: u64) -> Result<()> {
        let delivered_ms = now_unix_ms();
        let eff_sent = if sent_ms == 0 { delivered_ms } else { sent_ms };
        let eff_deliv = delivered_ms.max(eff_sent);
        let rendered = render_envelope(from, event, self.reply_channel, body, &meta, eff_sent, eff_deliv);
        let mut im = ItemMeta::message(from.meta_key(), eff_sent, eff_deliv);
        if let Some(ev) = event.label() { im = im.with_event(ev); }
        self.push_with_meta(ResponseItem::user(rendered), Some(im))
    }
    pub fn push_runtime_notice(&mut self, event: EnvelopeEvent, body: &str, meter: Option<String>) -> Result<()> {
        self.push_envelope(Entity::MochiRuntime, event, body, EnvelopeMeta { meter, ..Default::default() }, now_unix_ms())
    }
    pub fn extend(&mut self, items: impl IntoIterator<Item = ResponseItem>) -> Result<()> {
        let now = ItemMeta::now();
        self.extend_with_meta(items.into_iter().map(move |it| (it, Some(now.clone()))))
    }
    pub fn extend_assistant_output(&mut self, items: impl IntoIterator<Item = ResponseItem>, from: &str, model: &str) -> Result<()> {
        let meta = ItemMeta::assistant(from, model);
        self.extend_with_meta(items.into_iter().map(move |it| (it, Some(meta.clone()))))
    }
    pub fn extend_with_meta(&mut self, records: impl IntoIterator<Item = (ResponseItem, Option<ItemMeta>)>) -> Result<()> {
        let start = self.items.len();
        for (item, meta) in records { self.items.push(item); self.metas.push(meta); }
        if let Err(e) = self.append_range(start) { self.items.truncate(start); self.metas.truncate(start); return Err(e); }
        Ok(())
    }
    fn serialize_slice(items: &[ResponseItem], metas: &[Option<ItemMeta>]) -> Result<String> {
        let mut buf = String::new();
        for (item, meta) in items.iter().zip(metas.iter()) {
            buf.push_str(&serde_json::to_string(&RecordRef { item, meta: meta.as_ref() })?);
            buf.push('\n');
        }
        Ok(buf)
    }
    fn seed_full_log_if_needed(&self) -> Result<()> {
        let Some(full_path) = &self.full_log_path else { return Ok(()); };
        if full_path.exists() { return Ok(()); }
        crate::fs_util::atomic_write(full_path, Self::serialize_slice(&self.items, &self.metas)?)
    }
    fn write_or_append(&self, target: &Path, chunk: &str) -> Result<()> {
        if !target.exists() { return crate::fs_util::atomic_write(target, Self::serialize_slice(&self.items, &self.metas)?); }
        use std::io::Write as _;
        fs::OpenOptions::new().create(true).append(true).open(target)?.write_all(chunk.as_bytes())?;
        Ok(())
    }
    fn append_range(&self, start: usize) -> Result<()> {
        if start >= self.items.len() { return Ok(()); }
        let chunk = Self::serialize_slice(&self.items[start..], &self.metas[start..])?;
        for target in [self.path.as_deref(), self.full_log_path.as_deref()].into_iter().flatten() { self.write_or_append(target, &chunk)?; }
        Ok(())
    }
    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()); };
        crate::fs_util::atomic_write(path, Self::serialize_slice(&self.items, &self.metas)?)
    }
    fn rebuild_call_handles(&mut self) {
        self.call_handles.clear();
        let mut max_n = 0usize;
        for item in &self.items {
            if let ResponseItem::FunctionCallOutput { call_id, output } = item && let Some((handle, n)) = parse_leading_handle(output) {
                self.call_handles.insert(handle, call_id.clone()); max_n = max_n.max(n);
            }
        }
        self.next_handle = max_n + 1;
    }
    /// Computes true reclaimable `(live_handle_count, total_reclaimable_tokens)` including
    /// `FunctionCallOutput`, paired `FunctionCall` arguments, and paired `Reasoning` turns.
    pub fn live_prunable_stats(&self) -> (usize, usize) {
        let mut live_ids: HashSet<&str> = HashSet::new();
        let mut out_tok = 0usize;
        for item in &self.items {
            if let ResponseItem::FunctionCallOutput { call_id, output } = item
                && !self.marked_prunable.contains_key(call_id.as_str()) && parse_leading_handle(output).is_some()
            {
                live_ids.insert(call_id.as_str());
                out_tok += item.estimated_tokens();
            }
        }
        if live_ids.is_empty() { return (0, 0); }
        let mut call_tok = 0usize;
        for item in &self.items {
            if let ResponseItem::FunctionCall { call_id, .. } = item && live_ids.contains(call_id.as_str()) {
                call_tok += item.estimated_tokens();
            }
        }
        let mut reasoning_tok = 0usize;
        for (r_idx, cids) in reasoning_call_groups(&self.items) {
            if !cids.is_empty() && cids.iter().all(|c| live_ids.contains(c)) {
                reasoning_tok += self.items[r_idx].estimated_tokens();
            }
        }
        (live_ids.len(), out_tok + call_tok + reasoning_tok)
    }
    pub fn sync_meter(&self, meter: &mut crate::openai_types::ResourceMeter) {
        let (live_outputs, raw_live_tokens) = self.live_prunable_stats();
        meter.apply_transcript_estimate(self.estimated_tokens(), live_outputs, raw_live_tokens);
    }
    pub fn push_tagged_tool_output(&mut self, call_id: &str, body: &str, meter: Option<&crate::openai_types::ResourceMeter>) -> Result<String> {
        let handle = format!("c{}", self.next_handle);
        self.next_handle += 1;
        let text = match meter {
            Some(m) => {
                let mut m_now = m.clone(); self.sync_meter(&mut m_now);
                let body_tok = m_now.scale_tokens(body.len().div_ceil(4));
                m_now.context_tokens = m_now.context_tokens.saturating_add(body_tok);
                m_now.live_outputs += 1; m_now.live_output_tokens = m_now.live_output_tokens.saturating_add(body_tok);
                format!("[{handle}] {body}\n{}", m_now.format())
            }
            None => format!("[{handle}] {body}"),
        };
        self.push(ResponseItem::function_call_output(call_id, text))?;
        self.call_handles.insert(handle.clone(), call_id.to_string());
        Ok(handle)
    }
    pub fn live_call_headers(&self) -> Vec<String> {
        let call_info: HashMap<&str, (&str, &str, usize)> = self.items.iter().filter_map(|item| match item {
            ResponseItem::FunctionCall { call_id, name, arguments } => Some((call_id.as_str(), (name.as_str(), arguments.as_str(), item.estimated_tokens()))),
            _ => None,
        }).collect();
        let mut reasoning_share: HashMap<&str, usize> = HashMap::new();
        for (r_idx, cids) in reasoning_call_groups(&self.items) {
            if !cids.is_empty() {
                let per = self.items[r_idx].estimated_tokens() / cids.len();
                for cid in cids { *reasoning_share.entry(cid).or_insert(0) += per; }
            }
        }
        self.items.iter().filter_map(|item| {
            let ResponseItem::FunctionCallOutput { call_id, output } = item else { return None; };
            if self.marked_prunable.contains_key(call_id.as_str()) { return None; }
            let (handle, _) = parse_leading_handle(output)?;
            let (name, args, call_tok) = call_info.get(call_id.as_str()).copied().unwrap_or(("tool", "", 0));
            let r_tok = reasoning_share.get(call_id.as_str()).copied().unwrap_or(0);
            let total_tok = item.estimated_tokens() + call_tok + r_tok;
            Some(format!("[{handle}] {name}({}) -> ~{total_tok} tok", args.chars().take(68).collect::<String>()))
        }).collect()
    }
    pub fn preview_mark_prunable(&self, mark_call_id: &str, call_ids: &[String]) -> (Vec<String>, Vec<String>, Vec<String>) {
        let existing: HashSet<&str> = self.items.iter().skip(1).filter_map(item_call_id).collect();
        let (mut valid_new, mut seen_new, mut already, mut rejected) = (Vec::new(), HashSet::new(), Vec::new(), Vec::new());
        let mut record = |label: String, resolved: &str| {
            if self.marked_prunable.contains_key(resolved) || !seen_new.insert(resolved.to_string()) { already.push(label); }
            else { valid_new.push(resolved.to_string()); }
        };
        for raw_id in call_ids.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
            if let Some((lo, hi)) = parse_handle_range(raw_id) {
                if lo == 0 || lo > hi || hi - lo > 512 { rejected.push(raw_id.to_string()); continue; }
                let hi_clamped = hi.min(self.next_handle.saturating_sub(1));
                let mut matched = false;
                if lo <= hi_clamped {
                    for n in lo..=hi_clamped {
                        if let Some(res) = self.call_handles.get(&format!("c{n}")).map(String::as_str) && existing.contains(res) && res != mark_call_id { matched = true; record(format!("c{n}"), res); }
                    }
                }
                if !matched { rejected.push(raw_id.to_string()); }
                continue;
            }
            let clean = raw_id.trim_start_matches('[').trim_end_matches(']').trim();
            let norm = clean.strip_prefix('#').unwrap_or(clean).to_ascii_lowercase();
            let res = self.call_handles.get(&norm).map(String::as_str).unwrap_or(clean);
            if existing.contains(res) && res != mark_call_id { record(clean.to_string(), res); } else { rejected.push(clean.to_string()); }
        }
        (valid_new, already, rejected)
    }
    pub fn mark_prunable_checked(&mut self, mark_call_id: &str, call_ids: &[String], note: Option<String>) -> (usize, Vec<String>, Vec<String>) {
        let clean_note = note.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let (added, already, rejected) = self.preview_mark_prunable(mark_call_id, call_ids);
        for resolved in &added { self.marked_prunable.insert(resolved.clone(), clean_note.clone()); }
        if !added.is_empty() && !mark_call_id.is_empty() { self.mark_housekeeping.insert(mark_call_id.to_string(), added.clone()); }
        (added.len(), already, rejected)
    }
    pub fn mark_prunable(&mut self, mark_call_id: &str, call_ids: &[String], note: Option<String>) -> usize {
        self.mark_prunable_checked(mark_call_id, call_ids, note).0
    }
    pub fn apply_mark_prunable(&mut self, mark_call_id: &str, call_ids: &[String], note: Option<String>) -> String {
        if call_ids.is_empty() { return "rejected: pass one or more [cN] call_ids.".into(); }
        let (n, already, rejected) = self.mark_prunable_checked(mark_call_id, call_ids, note);
        let mut extra = Vec::new();
        if !already.is_empty() { extra.push(format!("already marked: {}", already.join(", "))); }
        if !rejected.is_empty() { extra.push(format!("{}: {}", if n == 0 { "unknown or already-pruned" } else { "rejected unknown" }, rejected.join(", "))); }
        if n == 0 { return format!("rejected: {}", extra.join("; ")); }
        if extra.is_empty() { format!("ok ({n} marked, {} pending)", self.pending_marked_count()) }
        else { format!("ok ({n} marked, {} pending; {})", self.pending_marked_count(), extra.join("; ")) }
    }
    pub fn apply_mark_prunable_json(&mut self, mark_call_id: &str, raw_args: &str) -> String {
        let val = crate::prompts::extract_json_value(raw_args).unwrap_or_default();
        let call_ids: Vec<String> = val.get("call_ids").and_then(serde_json::Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
        let note = val.get("note").and_then(serde_json::Value::as_str).map(str::to_string);
        self.apply_mark_prunable(mark_call_id, &call_ids, note)
    }
    /// Suffix-optimal KV-cache garbage collector accounting for net waste, paired `Reasoning`
    /// blocks, deleted housekeeping, and cache block re-materialization cost.
    pub fn collect_marked_if_optimal(&mut self, cache_read_ratio: f32, remaining_turns: usize, force: bool) -> Result<Option<SelfPruneStats>> {
        const CACHE_BLOCK_TOKENS: usize = 2048;
        if self.marked_prunable.is_empty() || self.items.len() <= 1 { return Ok(None); }
        let r_groups = reasoning_call_groups(&self.items);
        let existing_ids: HashSet<&str> = self.items.iter().skip(1).filter_map(item_call_id).collect();
        let hk_live_targets: HashMap<&str, Vec<&str>> = self.mark_housekeeping.iter()
            .map(|(hk, targets)| (hk.as_str(), targets.iter().map(String::as_str).filter(|t| existing_ids.contains(t)).collect()))
            .collect();
        let boundaries = safe_turn_boundaries(&self.items);
        let (alpha, horizon) = (cache_read_ratio.clamp(0.05, 0.95), remaining_turns.clamp(1, 12) as f32);
        let (mut best, mut waste, mut kept_suffix, mut note_tokens, mut pending_pressure_tok) = (None::<(usize, f32)>, 0usize, 0usize, 0usize, 0usize);
        let (mut seen_marked, mut seen_notes, mut active_hk) = (HashSet::<&str>::new(), HashSet::<&str>::new(), HashSet::<&str>::new());
        let mut pending_hk: Vec<(&str, usize)> = Vec::new();
        let mut pending_reasoning: Vec<(usize, usize)> = Vec::new();

        for win in boundaries.windows(2).rev() {
            let (start, end) = (win[0], win[1]);
            let mut chunk_has_marked = false;
            let mut chunk_hk_tokens: HashMap<&str, (usize, bool)> = HashMap::new();
            for k in start..end {
                let (item, tok) = (&self.items[k], self.items[k].estimated_tokens());
                let cid = item_call_id(item);
                if let Some(id) = cid && let Some(maybe_note) = self.marked_prunable.get(id) {
                    chunk_has_marked = true;
                    seen_marked.insert(id);
                    waste += tok;
                    if let Some(n) = maybe_note.as_deref() && seen_notes.insert(n) { note_tokens += (n.len() / 4).max(1) + 4; }
                } else if let Some(id) = cid && self.mark_housekeeping.contains_key(id) {
                    let slot = chunk_hk_tokens.entry(id).or_insert((0, false));
                    slot.0 += tok;
                    if matches!(item, ResponseItem::FunctionCall { .. }) { slot.1 = true; }
                    kept_suffix += tok;
                } else if is_context_pressure_item(item, self.metas[k].as_ref()) {
                    pending_pressure_tok += tok;
                } else if let Some(cids) = r_groups.get(&k)
                    && !cids.is_empty()
                    && cids.iter().all(|c| self.marked_prunable.contains_key(*c) || self.mark_housekeeping.contains_key(*c))
                {
                    pending_reasoning.push((k, tok));
                    kept_suffix += tok;
                } else {
                    kept_suffix += tok;
                }
            }
            for (hk_id, (tok, has_fc)) in chunk_hk_tokens {
                if has_fc { pending_hk.push((hk_id, tok)); }
            }
            if !seen_marked.is_empty() {
                if pending_pressure_tok > 0 {
                    waste += pending_pressure_tok;
                    pending_pressure_tok = 0;
                }
                pending_hk.retain(|&(hk_id, tok)| {
                    let ready = hk_live_targets.get(hk_id).is_some_and(|ts| ts.iter().all(|t| seen_marked.contains(t)));
                    if ready {
                        active_hk.insert(hk_id);
                        kept_suffix = kept_suffix.saturating_sub(tok);
                        false
                    } else {
                        true
                    }
                });
                pending_reasoning.retain(|&(r_idx, tok)| {
                    let ready = r_groups.get(&r_idx).is_some_and(|cids| cids.iter().all(|c| seen_marked.contains(c) || active_hk.contains(c)));
                    if ready {
                        kept_suffix = kept_suffix.saturating_sub(tok);
                        waste += tok;
                        false
                    } else {
                        true
                    }
                });
            }
            if !chunk_has_marked || seen_marked.is_empty() { continue; }
            if force { best = Some((start, 0.0)); continue; }
            let overhead = if seen_notes.is_empty() { 0 } else { note_tokens + 12 };
            let net_waste = waste.saturating_sub(overhead);
            if net_waste == 0 { continue; }
            let net_saving = (horizon * alpha * net_waste as f32) - ((1.0 - alpha) * (kept_suffix + CACHE_BLOCK_TOKENS) as f32) - overhead as f32;
            if net_saving > 0.0 && best.is_none_or(|(_, s)| net_saving >= s) { best = Some((start, net_saving)); }
        }
        if best.is_none() && force { self.marked_prunable.clear(); return Ok(None); }
        let Some((cut_k, _)) = best else { return Ok(None); };

        let pruned_ids: HashSet<String> = self.items[cut_k..].iter().filter_map(item_call_id)
            .filter(|id| self.marked_prunable.contains_key(*id)).map(str::to_string).collect();
        if pruned_ids.is_empty() { return Ok(None); }
        let remaining_ids: HashSet<&str> = self.items.iter().filter_map(item_call_id).filter(|id| !pruned_ids.contains(*id)).collect();
        let suffix_fc_ids: HashSet<&str> = self.items[cut_k..].iter().filter_map(|item| match item {
            ResponseItem::FunctionCall { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        }).collect();
        let hk_ids: HashSet<String> = self.mark_housekeeping.iter()
            .filter(|(hk, targets)| suffix_fc_ids.contains(hk.as_str()) && targets.iter().all(|t| !remaining_ids.contains(t.as_str())))
            .map(|(hk, _)| hk.clone()).collect();
        let prefix_ids: HashSet<String> = self.items[..cut_k].iter().filter_map(item_call_id).map(str::to_string).collect();
        let drop_reasoning: HashSet<usize> = r_groups.iter()
            .filter(|(idx, cids)| **idx >= cut_k && !cids.is_empty() && cids.iter().all(|c| pruned_ids.contains(*c) || hk_ids.contains(*c)))
            .map(|(idx, _)| *idx).collect();
        let tail_was_hk = self.items.last().and_then(item_call_id).is_some_and(|id| hk_ids.contains(id));

        let before_tokens = self.estimated_tokens();
        let mut notes = Vec::new();
        for id in &pruned_ids { if let Some(Some(n)) = self.marked_prunable.remove(id) && !notes.contains(&n) { notes.push(n); } }
        let stale_hk: Vec<String> = self.mark_housekeeping.iter()
            .filter(|(hk, targets)| hk_ids.contains(*hk) || (!prefix_ids.contains(*hk) && targets.iter().all(|t| !remaining_ids.contains(t.as_str()))))
            .map(|(hk, _)| hk.clone()).collect();
        for hk in &stale_hk { self.mark_housekeeping.remove(hk); }

        let (mut next, mut next_metas) = (Vec::with_capacity(self.items.len()), Vec::with_capacity(self.metas.len()));
        next.extend(self.items[..cut_k].iter().cloned()); next_metas.extend(self.metas[..cut_k].iter().cloned());
        let now = now_unix_ms();
        if !notes.is_empty() {
            let env = render_envelope(Entity::MochiRuntime, EnvelopeEvent::PruneSummary, self.reply_channel, &format!("Pruned {} marked outputs: {}", pruned_ids.len(), notes.join("; ")), &EnvelopeMeta::default(), now, now);
            let im = ItemMeta::message(Entity::MochiRuntime.meta_key(), now, now).with_event("Prune Summary");
            next.push(ResponseItem::user(env)); next_metas.push(Some(im));
        }
        let mut kept_after_cut = 0usize;
        for (rel_i, (item, meta)) in self.items[cut_k..].iter().zip(self.metas[cut_k..].iter()).enumerate() {
            if drop_reasoning.contains(&(cut_k + rel_i)) { continue; }
            if is_context_pressure_item(item, meta.as_ref()) { continue; }
            if let Some(id) = item_call_id(item) && (pruned_ids.contains(id) || hk_ids.contains(id)) { continue; }
            kept_after_cut += 1; next.push(item.clone()); next_metas.push(meta.clone());
        }
        if (tail_was_hk || kept_after_cut == 0) && (kept_after_cut > 0 || notes.is_empty()) {
            let env = render_envelope(Entity::MochiRuntime, EnvelopeEvent::PruneSummary, self.reply_channel, &format!("Pruned {} marked outputs; continue with next step.", pruned_ids.len()), &EnvelopeMeta::default(), now, now);
            let im = ItemMeta::message(Entity::MochiRuntime.meta_key(), now, now).with_event("Prune Summary");
            next.push(ResponseItem::user(env)); next_metas.push(Some(im));
        }
        (self.items, self.metas) = (next, next_metas);
        let after_tokens = self.estimated_tokens();
        let tokens_saved = before_tokens.saturating_sub(after_tokens);
        self.self_prune_count += 1; self.tokens_self_pruned += tokens_saved;
        self.flush_to_disk()?;
        Ok(Some(SelfPruneStats { before_tokens, after_tokens, tokens_saved, dropped_count: pruned_ids.len(), edit_number: self.self_prune_count }))
    }
    pub fn estimated_tokens(&self) -> usize { self.items.iter().map(ResponseItem::estimated_tokens).sum() }
    pub fn calibrated_should_compact(&self, calibrated_tokens: usize, context_limit: usize, compaction_ratio: f32) -> bool {
        calibrated_tokens >= ((context_limit as f32) * compaction_ratio).max(1.0) as usize && self.items.len() > 5
    }
    pub fn should_compact(&self, context_limit: usize, threshold_ratio: f32) -> bool {
        self.calibrated_should_compact(self.estimated_tokens(), context_limit, threshold_ratio)
    }
    pub fn emergency_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        self.emergency_compact_calibrated(self.estimated_tokens(), context_limit, threshold_ratio)
    }
    pub fn emergency_compact_calibrated(&mut self, calibrated_tokens: usize, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        use std::fmt::Write as _;
        if !self.calibrated_should_compact(calibrated_tokens, context_limit, threshold_ratio) { return Ok(false); }
        let raw_before = self.estimated_tokens().max(1);
        let target_calibrated = ((context_limit as f32) * (threshold_ratio * 0.75).max(0.25)).max(256.0) as usize;
        let target_tokens = if calibrated_tokens > raw_before {
            ((target_calibrated as u128).saturating_mul(raw_before as u128) / (calibrated_tokens as u128)).max(256) as usize
        } else {
            target_calibrated
        };
        let max_digest_chars = target_tokens.saturating_mul(2).clamp(512, 12288);
        let keep_first_user = self.items.get(1).is_some_and(|it| matches!(it, ResponseItem::Message { .. }));
        let digest_start = if keep_first_user { 2 } else { 1 };
        let boundaries = safe_turn_boundaries(&self.items);
        let min_tail = self.items.len().saturating_sub(4).max(digest_start);
        let tail_start = boundaries.iter().copied().find(|&b| b >= min_tail).unwrap_or(self.items.len());

        let (mut kept, mut kept_metas) = (Vec::with_capacity(self.items.len()), Vec::with_capacity(self.metas.len()));
        kept.push(self.original_developer.clone()); kept_metas.push(self.metas.first().cloned().flatten());
        if keep_first_user { kept.push(self.items[1].clone()); kept_metas.push(self.metas.get(1).cloned().flatten()); }
        let mut digest = String::from("Earlier turns trimmed by emergency auto-cut; full un-trimmed log remains readable on disk.\n");
        let mut omitted = 0usize;
        for item in self.items.iter().take(tail_start).skip(digest_start) {
            if digest.len() >= max_digest_chars { omitted += 1; continue; }
            let (tag, body) = match item {
                ResponseItem::Message { role: MessageRole::Developer, content } => ("dev", compact_snippet(content, 160)),
                ResponseItem::Message { role: MessageRole::User, content } => ("usr", compact_snippet(content, 160)),
                ResponseItem::Message { role: MessageRole::Assistant, content } => ("asst", compact_snippet(content, 200)),
                ResponseItem::FunctionCall { name, arguments, .. } => ("call", format!("{name} {}", compact_snippet(arguments, 180))),
                ResponseItem::FunctionCallOutput { output, .. } => ("out", compact_tool_output_snippet(output, 220)),
                ResponseItem::Reasoning { .. } => continue,
            };
            let _ = writeln!(digest, "- {tag}: {body}");
        }
        if omitted > 0 { let _ = writeln!(digest, "... ({omitted} earlier items omitted)"); }
        let now = now_unix_ms();
        let env = render_envelope(Entity::MochiRuntime, EnvelopeEvent::CompactionDigest, self.reply_channel, &digest, &EnvelopeMeta::default(), now, now);
        kept.push(ResponseItem::user(env)); kept_metas.push(Some(ItemMeta::message(Entity::MochiRuntime.meta_key(), now, now)));
        let tail_base = kept.len();
        kept.extend(self.items[tail_start..].iter().cloned()); kept_metas.extend(self.metas[tail_start..].iter().cloned());

        while kept.len() > tail_base + 2 && kept.iter().map(ResponseItem::estimated_tokens).sum::<usize>() > target_tokens {
            let kept_bounds = safe_turn_boundaries(&kept);
            let next_b = kept_bounds.iter().copied().find(|&b| b > tail_base).unwrap_or(kept.len());
            kept.drain(tail_base..next_b);
            kept_metas.drain(tail_base..next_b);
        }
        strip_orphaned_tool_items(&mut kept, &mut kept_metas);
        (self.items, self.metas) = (kept, kept_metas);
        self.marked_prunable.clear(); self.mark_housekeeping.clear(); self.rebuild_call_handles();
        self.compactions += 1; self.flush_to_disk()?; Ok(true)
    }
}

/// Returns indices `1 = b_0 < b_1 < ... < b_m = items.len()` of safe turn boundaries where
/// no `call_id` spans across `b_j`, no `Reasoning` is separated from its following assistant
/// items, and no `b_j > 1` lands directly on a `FunctionCallOutput`.
fn safe_turn_boundaries(items: &[ResponseItem]) -> Vec<usize> {
    let n = items.len();
    if n <= 1 { return vec![n]; }
    let mut span: HashMap<&str, (usize, usize)> = HashMap::new();
    for (idx, item) in items.iter().enumerate().skip(1) {
        if let Some(cid) = item_call_id(item) {
            span.entry(cid).and_modify(|e| e.1 = idx).or_insert((idx, idx));
        }
    }
    let mut unsafe_cut = vec![false; n];
    for (first, last) in span.values().copied() {
        if first < last { unsafe_cut[(first + 1)..=last].fill(true); }
    }
    for k in 2..n {
        if items[k].is_function_call_output() { unsafe_cut[k] = true; continue; }
        if matches!(items[k - 1], ResponseItem::Reasoning { .. })
            && matches!(items[k], ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. } | ResponseItem::Message { role: MessageRole::Assistant, .. })
        {
            unsafe_cut[k] = true;
        }
    }
    let mut out = Vec::with_capacity(n);
    out.push(1);
    for (k, &is_unsafe) in unsafe_cut.iter().enumerate().skip(2) {
        if !is_unsafe { out.push(k); }
    }
    out.push(n);
    out
}

/// Drops any `FunctionCall` without a matching `FunctionCallOutput`, any `FunctionCallOutput`
/// without a matching `FunctionCall`, and any `Reasoning` whose paired calls were all removed.
fn strip_orphaned_tool_items(items: &mut Vec<ResponseItem>, metas: &mut Vec<Option<ItemMeta>>) {
    let mut fc_ids: HashSet<String> = HashSet::new();
    let mut fco_ids: HashSet<String> = HashSet::new();
    for item in items.iter() {
        match item {
            ResponseItem::FunctionCall { call_id, .. } => { fc_ids.insert(call_id.clone()); }
            ResponseItem::FunctionCallOutput { call_id, .. } => { fco_ids.insert(call_id.clone()); }
            _ => {}
        }
    }
    let r_groups: HashMap<usize, Vec<String>> = reasoning_call_groups(items).into_iter()
        .map(|(k, v)| (k, v.into_iter().map(str::to_string).collect())).collect();
    let drop_reasoning: HashSet<usize> = r_groups.into_iter()
        .filter(|(_, cids)| !cids.is_empty() && cids.iter().all(|c| !(fc_ids.contains(c) && fco_ids.contains(c))))
        .map(|(idx, _)| idx).collect();
    let (mut next_items, mut next_metas) = (Vec::with_capacity(items.len()), Vec::with_capacity(metas.len()));
    for (idx, (item, meta)) in items.drain(..).zip(metas.drain(..)).enumerate() {
        if drop_reasoning.contains(&idx) { continue; }
        if let Some(cid) = item_call_id(&item) && !(fc_ids.contains(cid) && fco_ids.contains(cid)) { continue; }
        next_items.push(item); next_metas.push(meta);
    }
    *items = next_items; *metas = next_metas;
}

/// Maps each `ResponseItem::Reasoning` index to the immediately following contiguous run of
/// `ResponseItem::FunctionCall` `call_id`s from that same assistant turn.
fn reasoning_call_groups(items: &[ResponseItem]) -> HashMap<usize, Vec<&str>> {
    let mut map = HashMap::new();
    let mut i = 1usize;
    while i < items.len() {
        if matches!(items[i], ResponseItem::Reasoning { .. }) {
            let mut cids = Vec::new();
            let mut j = i + 1;
            while j < items.len() {
                match &items[j] {
                    ResponseItem::FunctionCall { call_id, .. } => cids.push(call_id.as_str()),
                    ResponseItem::Reasoning { .. } => {}
                    _ => break,
                }
                j += 1;
            }
            if !cids.is_empty() { map.insert(i, cids); }
        }
        i += 1;
    }
    map
}

fn parse_handle_num(tok: &str) -> Option<usize> {
    let s = tok.trim().trim_start_matches('[').trim_end_matches(']').trim();
    let d = s.strip_prefix('#').unwrap_or(s).trim_start_matches(['c', 'C']);
    (!d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())).then(|| d.parse().ok()).flatten()
}
fn parse_handle_range(raw: &str) -> Option<(usize, usize)> {
    let (a, b) = raw.split_once("..=").or_else(|| raw.split_once("..")).or_else(|| raw.split_once('-'))?;
    Some((parse_handle_num(a)?, parse_handle_num(b)?))
}
fn parse_leading_handle(output: &str) -> Option<(String, usize)> {
    let rest = output.strip_prefix("[c")?;
    let digits = &rest[..rest.find(']')?];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) { return None; }
    let n: usize = digits.parse().ok()?;
    Some((format!("c{n}"), n))
}
fn compact_snippet(raw: &str, max_chars: usize) -> String {
    let flat = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(max_chars) { Some((idx, _)) => format!("{}...", &flat[..idx]), None => flat }
}
fn compact_tool_output_snippet(raw: &str, max_chars: usize) -> String {
    let mut s = raw.trim_start();
    if let Some(rest) = s.strip_prefix("[c") && let Some(end) = rest.find(']') { s = rest[end + 1..].trim_start(); }
    if let Some(idx) = s.rfind("\n[Turn ") { s = &s[..idx]; }
    if let Some(out_idx) = s.find("OUT:") {
        let (header, body) = (s[..out_idx].trim(), s[out_idx + 4..].trim());
        let meaningful: Vec<&str> = body.lines().map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("# SPDX-") && !l.starts_with("// SPDX-")).take(4).collect();
        let combined = if meaningful.is_empty() { format!("{header} OUT: {body}") } else { format!("{header} OUT: {}", meaningful.join(" | ")) };
        return compact_snippet(&combined, max_chars);
    }
    compact_snippet(s, max_chars)
}
fn item_call_id(item: &ResponseItem) -> Option<&str> {
    match item { ResponseItem::FunctionCall { call_id, .. } | ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()), _ => None }
}
fn is_context_pressure_item(item: &ResponseItem, meta: Option<&ItemMeta>) -> bool {
    let Some(label) = EnvelopeEvent::ContextPressure.label() else { return false; };
    if meta.and_then(|m| m.event.as_deref()) == Some(label) {
        return true;
    }
    matches!(item, ResponseItem::Message { role: MessageRole::User, .. })
        && parse_envelope(item.text()).is_some_and(|p| p.from == Entity::MochiRuntime.as_str() && p.event.as_deref() == Some(label))
}
