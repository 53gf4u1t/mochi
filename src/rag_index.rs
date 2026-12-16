use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::{collections::{HashMap, HashSet}, fs, path::Path};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloneExample { pub id: i64, pub project: String, pub chat_id: String, pub prompt: String, pub verdict: String, pub reasoning: String, pub source: String, pub created_at: i64, #[serde(default)] pub media_paths: Vec<String> }
#[derive(Debug, Clone)]
pub struct SimilarExample { pub example: CloneExample, pub cosine_distance: f32, pub similarity: f32, pub hybrid_score: f32, pub lexical_match: bool }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagStats { pub total_messages: usize, pub base_vectors: usize, pub delta_vectors: usize, pub base_index_bytes: u64, pub db_bytes: u64, pub dim: usize, pub memory_usage_bytes: usize, pub hardware_accel: String }

pub(crate) fn index_options(dim: usize) -> IndexOptions { IndexOptions { dimensions: dim, metric: MetricKind::Cos, quantization: ScalarKind::I8, connectivity: 24, expansion_add: 128, expansion_search: 128, multi: false } }
pub(crate) fn open_mmap_base(index_path: Option<&Path>, dim: usize) -> Result<Option<Index>> {
    let Some(p) = index_path else { return Ok(None); };
    if !p.exists() || fs::metadata(p).is_ok_and(|m| m.len() == 0) { return Ok(None); }
    let idx = Index::new(&index_options(dim)).map_err(|e| anyhow!("usearch base init: {e}"))?;
    idx.view(&p.to_string_lossy()).map_err(|e| anyhow!("usearch mmap view {}: {e}", p.display()))?;
    Ok(Some(idx))
}
pub(crate) fn parallel_add(idx: &Index, items: &[(u64, Vec<i8>)]) -> Result<()> {
    fn add_slice(idx: &Index, slice: &[(u64, Vec<i8>)]) -> Result<()> { for (k, v) in slice { idx.add(*k, v).map_err(|e| anyhow!("usearch add: {e}"))?; } Ok(()) }
    let (needed, threads) = (idx.size() + items.len(), std::thread::available_parallelism().map_or(1, |n| n.get()).min(8));
    if needed > idx.capacity() { idx.reserve_capacity_and_threads(needed.max(64), threads).map_err(|e| anyhow!("usearch reserve: {e}"))?; }
    if items.len() < 256 || threads <= 1 { return add_slice(idx, items); }
    std::thread::scope(|s| -> Result<()> {
        let hs: Vec<_> = items.chunks(items.len().div_ceil(threads)).map(|c| s.spawn(move || add_slice(idx, c))).collect();
        for h in hs { h.join().map_err(|_| anyhow!("parallel add worker panicked"))??; }
        Ok(())
    })
}
fn scan_allowed(base: Option<&Index>, delta: &Index, q: &[i8], ids: &[u64], out: &mut HashMap<u64, f32>) {
    let mut buf = vec![0_i8; q.len()];
    for &key in ids { if !out.contains_key(&key) && fetch_vec_i8_into(base, delta, key, &mut buf) { out.insert(key, cos_distance_i8(q, &buf)); } }
}
pub(crate) fn search_pair(base: Option<&Index>, delta: &Index, query_i8: &[i8], k: usize, allowed_sorted: Option<&[u64]>) -> Result<Vec<(u64, f32)>> {
    if k == 0 || allowed_sorted.is_some_and(|ids| ids.is_empty()) { return Ok(Vec::new()); }
    let mut merged: HashMap<u64, f32> = HashMap::new();
    if let Some(ids) = allowed_sorted && ids.len() <= 2_048 { scan_allowed(base, delta, query_i8, ids, &mut merged); } else {
        for idx in base.into_iter().chain(std::iter::once(delta)) {
            if idx.size() == 0 { continue; }
            let want = k.min(idx.size());
            let res = match allowed_sorted { Some(ids) => idx.filtered_search(query_i8, want, |key| ids.binary_search(&key).is_ok()), None => idx.search(query_i8, want) }.map_err(|e| anyhow!("usearch search: {e}"))?;
            for (key, dist) in res.keys.into_iter().zip(res.distances) { merged.entry(key).and_modify(|d| *d = d.min(dist)).or_insert(dist); }
        }
        if let Some(ids) = allowed_sorted && merged.len() < k.min(ids.len()) && ids.len() <= 8_192 { scan_allowed(base, delta, query_i8, ids, &mut merged); }
    }
    let mut pairs: Vec<(u64, f32)> = merged.into_iter().collect();
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1)); pairs.truncate(k); Ok(pairs)
}
pub(crate) fn fetch_vec_i8_into(base: Option<&Index>, delta: &Index, key: u64, buf: &mut [i8]) -> bool {
    let dim = buf.len(); std::iter::once(delta).chain(base).any(|idx| idx.size() > 0 && idx.get(key, buf).is_ok_and(|n| n >= 1) && buf.len() >= dim)
}
pub(crate) fn fetch_vec_i8(base: Option<&Index>, delta: &Index, key: u64, dim: usize) -> Option<Vec<i8>> { let mut buf = vec![0_i8; dim]; fetch_vec_i8_into(base, delta, key, &mut buf).then_some(buf) }
pub(crate) fn cos_distance_i8(a: &[i8], b: &[i8]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return 1.0; }
    let (ab, a2, b2) = a.iter().zip(b).fold((0_i64, 0_i64, 0_i64), |(ab, a2, b2), (&x, &y)| { let (x, y) = (x as i64, y as i64); (ab + x * y, a2 + x * x, b2 + y * y) });
    if a2 == 0 || b2 == 0 { 1.0 } else { (1.0 - (ab as f64 / ((a2 as f64).sqrt() * (b2 as f64).sqrt()))) as f32 }
}
pub(crate) fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let (mut seen, mut tokens) = (HashSet::new(), Vec::new());
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let clean = tok.trim_matches(|c: char| c == '_' || c == '-');
        if clean.len() < 2 { continue; }
        let lower = clean.to_lowercase();
        if seen.insert(lower.clone()) { tokens.push(format!("\"{lower}\"")); if tokens.len() >= 12 { break; } }
    }
    (!tokens.is_empty()).then(|| tokens.join(" OR "))
}
pub(crate) fn score_hits(hits: &[SimilarExample]) -> f32 {
    if hits.is_empty() { return 0.0; }
    let top1 = hits.iter().map(|h| h.similarity).fold(0.0_f32, f32::max);
    let (mut seen, mut by_v, mut total) = (HashSet::new(), HashMap::<String, (f32, usize)>::new(), 0.0_f32);
    for h in hits.iter().filter(|h| h.similarity >= 0.50) {
        let v = h.example.verdict.trim().to_uppercase();
        if seen.insert((h.example.prompt.trim().to_lowercase(), v.clone())) { let e = by_v.entry(v).or_insert((0.0, 0)); e.0 += h.similarity; e.1 += 1; total += h.similarity; }
    }
    if by_v.is_empty() { return top1; }
    let (max_w, agree_n) = by_v.into_values().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((total, 1));
    let agree = if total > 0.0 { (max_w / total).clamp(0.0, 1.0) } else { 1.0 };
    ((top1 * agree) + ((agree_n.saturating_sub(1)).min(3) as f32) * 0.015).clamp(0.0, 1.0)
}
