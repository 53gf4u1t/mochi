use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloneExample {
    pub id: i64, pub project: String, pub chat_id: String, pub prompt: String,
    pub verdict: String, pub reasoning: String, pub source: String, pub created_at: i64,
    #[serde(default)] pub media_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SimilarExample {
    pub example: CloneExample,
    pub cosine_distance: f32,
    pub similarity: f32,
    pub hybrid_score: f32,
    pub lexical_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagStats {
    pub total_messages: usize, pub base_vectors: usize, pub delta_vectors: usize,
    pub base_index_bytes: u64, pub db_bytes: u64, pub dim: usize,
    pub memory_usage_bytes: usize, pub hardware_accel: String,
}

pub(crate) fn index_options(dim: usize) -> IndexOptions {
    IndexOptions {
        dimensions: dim, metric: MetricKind::Cos, quantization: ScalarKind::I8,
        connectivity: 24, expansion_add: 128, expansion_search: 128, multi: false,
    }
}

pub(crate) fn open_mmap_base(index_path: Option<&Path>, dim: usize) -> Result<Option<Index>> {
    let Some(p) = index_path else { return Ok(None); };
    if !p.exists() || fs::metadata(p).is_ok_and(|m| m.len() == 0) { return Ok(None); }
    let idx = Index::new(&index_options(dim)).map_err(|e| anyhow!("usearch base init: {e}"))?;
    idx.view(&p.to_string_lossy()).map_err(|e| anyhow!("usearch mmap view {}: {e}", p.display()))?;
    Ok(Some(idx))
}

pub(crate) fn parallel_add(idx: &Index, items: &[(u64, Vec<i8>)]) -> Result<()> {
    let needed = idx.size() + items.len();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    if needed > idx.capacity() {
        idx.reserve_capacity_and_threads(needed.max(64), threads).map_err(|e| anyhow!("usearch reserve: {e}"))?;
    }
    if items.len() < 256 || threads <= 1 {
        for (key, vec) in items { idx.add(*key, vec).map_err(|e| anyhow!("usearch add: {e}"))?; }
        return Ok(());
    }
    let chunk_sz = items.len().div_ceil(threads);
    std::thread::scope(|s| -> Result<()> {
        let handles: Vec<_> = items.chunks(chunk_sz).map(|chunk| {
            s.spawn(move || -> Result<()> {
                for (key, vec) in chunk { idx.add(*key, vec).map_err(|e| anyhow!("usearch add: {e}"))?; }
                Ok(())
            })
        }).collect();
        for h in handles { h.join().map_err(|_| anyhow!("parallel add worker panicked"))??; }
        Ok(())
    })
}

pub(crate) fn search_pair(
    base: Option<&Index>, delta: &Index, query_i8: &[i8], k: usize, allowed_sorted: Option<&[u64]>,
) -> Result<Vec<(u64, f32)>> {
    if k == 0 || allowed_sorted.is_some_and(|ids| ids.is_empty()) { return Ok(Vec::new()); }
    // Adaptive query plan: for sparse project filters, direct single-buffer scan beats FFI graph walks in both latency and exactness.
    if let Some(ids) = allowed_sorted
        && ids.len() <= 2_048
    {
        let mut buf = vec![0_i8; query_i8.len()];
        let mut pairs = Vec::with_capacity(ids.len());
        for &key in ids {
            if fetch_vec_i8_into(base, delta, key, &mut buf) {
                pairs.push((key, cos_distance_i8(query_i8, &buf)));
            }
        }
        pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
        pairs.truncate(k);
        return Ok(pairs);
    }
    let mut merged: HashMap<u64, f32> = HashMap::new();
    for idx in base.into_iter().chain(std::iter::once(delta)) {
        if idx.size() == 0 { continue; }
        let want = k.min(idx.size());
        let res = match allowed_sorted {
            Some(ids) => idx.filtered_search(query_i8, want, |key| ids.binary_search(&key).is_ok()),
            None => idx.search(query_i8, want),
        }
        .map_err(|e| anyhow!("usearch search: {e}"))?;
        for (key, dist) in res.keys.into_iter().zip(res.distances) {
            merged.entry(key).and_modify(|d| *d = d.min(dist)).or_insert(dist);
        }
    }
    if let Some(ids) = allowed_sorted
        && merged.len() < k.min(ids.len())
        && ids.len() <= 8_192
    {
        let mut buf = vec![0_i8; query_i8.len()];
        for &key in ids {
            if !merged.contains_key(&key) && fetch_vec_i8_into(base, delta, key, &mut buf) {
                merged.insert(key, cos_distance_i8(query_i8, &buf));
            }
        }
    }
    let mut pairs: Vec<(u64, f32)> = merged.into_iter().collect();
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
    pairs.truncate(k);
    Ok(pairs)
}

pub(crate) fn fetch_vec_i8_into(base: Option<&Index>, delta: &Index, key: u64, buf: &mut [i8]) -> bool {
    let dim = buf.len();
    for idx in std::iter::once(delta).chain(base) {
        if idx.size() == 0 { continue; }
        if let Ok(found) = idx.get(key, buf) && found >= 1 && buf.len() >= dim {
            return true;
        }
    }
    false
}

pub(crate) fn fetch_vec_i8(base: Option<&Index>, delta: &Index, key: u64, dim: usize) -> Option<Vec<i8>> {
    let mut buf = vec![0_i8; dim];
    if fetch_vec_i8_into(base, delta, key, &mut buf) { Some(buf) } else { None }
}

pub(crate) fn cos_distance_i8(a: &[i8], b: &[i8]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return 1.0; }
    let (mut ab, mut a2, mut b2) = (0_i64, 0_i64, 0_i64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xi, yi) = (x as i64, y as i64);
        ab += xi * yi; a2 += xi * xi; b2 += yi * yi;
    }
    if a2 == 0 || b2 == 0 { return 1.0; }
    (1.0 - (ab as f64 / ((a2 as f64).sqrt() * (b2 as f64).sqrt()))) as f32
}

pub(crate) fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let (mut seen, mut tokens) = (HashSet::new(), Vec::new());
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let clean = tok.trim_matches(|c: char| c == '_' || c == '-');
        if clean.len() < 2 { continue; }
        let lower = clean.to_lowercase();
        if seen.insert(lower.clone()) {
            tokens.push(format!("\"{lower}\""));
            if tokens.len() >= 12 { break; }
        }
    }
    if tokens.is_empty() { None } else { Some(tokens.join(" OR ")) }
}

pub(crate) fn score_hits(hits: &[SimilarExample]) -> f32 {
    if hits.is_empty() { return 0.0; }
    let top1 = hits.iter().map(|h| h.similarity).fold(0.0_f32, f32::max);
    let (mut seen, mut near) = (HashSet::new(), Vec::new());
    for h in hits.iter().filter(|h| h.similarity >= 0.50) {
        if seen.insert((h.example.prompt.trim().to_lowercase(), h.example.verdict.trim().to_uppercase())) { near.push(h); }
    }
    if near.is_empty() { return top1; }
    let (mut by_v, mut total) = (HashMap::<String, (f32, usize)>::new(), 0.0_f32);
    for h in &near {
        let e = by_v.entry(h.example.verdict.trim().to_uppercase()).or_insert((0.0, 0));
        e.0 += h.similarity; e.1 += 1; total += h.similarity;
    }
    let (max_w, agree_n) = by_v.into_values().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((total, 1));
    let agree = if total > 0.0 { (max_w / total).clamp(0.0, 1.0) } else { 1.0 };
    ((top1 * agree) + ((agree_n.saturating_sub(1)).min(3) as f32) * 0.015).clamp(0.0, 1.0)
}
