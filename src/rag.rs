use crate::{embedder::{Embedder, bytes_to_i8, i8_to_bytes, quantize_i8}, fs_util::now_unix_secs, media::resolve_media_to_base64};
use anyhow::{Context, Result, anyhow};
use rusqlite::{Connection, Params, params};
use serde::{Deserialize, Serialize};
use std::{collections::{HashMap, HashSet}, fs, path::{Path, PathBuf}};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

pub const AUTO_COMPACT_DELTA_THRESHOLD: usize = 2_000;
const FTS_DDL: &str = "CREATE VIRTUAL TABLE IF NOT EXISTS clone_examples_fts USING fts5(prompt, reasoning, content='clone_examples', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');\
    CREATE TRIGGER IF NOT EXISTS clone_examples_ai AFTER INSERT ON clone_examples BEGIN INSERT INTO clone_examples_fts(rowid, prompt, reasoning) VALUES (new.id, new.prompt, new.reasoning); END;";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloneExample { pub id: i64, pub project: String, pub chat_id: String, pub prompt: String, pub verdict: String, pub reasoning: String, pub source: String, pub created_at: i64, #[serde(default)] pub media_paths: Vec<String> }
#[derive(Debug, Clone)]
pub struct SimilarExample { pub example: CloneExample, pub cosine_distance: f32, pub similarity: f32, pub hybrid_score: f32, pub lexical_match: bool }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagStats { pub total_messages: usize, pub base_vectors: usize, pub delta_vectors: usize, pub base_index_bytes: u64, pub db_bytes: u64, pub dim: usize, pub memory_usage_bytes: usize, pub hardware_accel: String }

pub struct RagStore { conn: Connection, db_path: Option<PathBuf>, index_path: Option<PathBuf>, dim: usize, base_index: Option<Index>, delta_index: Index }

fn index_options(dim: usize) -> IndexOptions { IndexOptions { dimensions: dim, metric: MetricKind::Cos, quantization: ScalarKind::I8, connectivity: 24, expansion_add: 128, expansion_search: 128, multi: false } }
fn new_index(dim: usize, ctx: &str) -> Result<Index> { Index::new(&index_options(dim)).map_err(|e| anyhow!("{ctx}: {e}")) }
fn file_len(p: Option<&Path>) -> u64 { p.and_then(|p| fs::metadata(p).ok()).map_or(0, |m| m.len()) }
fn open_mmap_base(index_path: Option<&Path>, dim: usize) -> Result<Option<Index>> {
    let Some(p) = index_path else { return Ok(None); };
    if !p.exists() || fs::metadata(p).is_ok_and(|m| m.len() == 0) { return Ok(None); }
    let idx = new_index(dim, "usearch base init")?;
    idx.view(&p.to_string_lossy()).map_err(|e| anyhow!("usearch mmap view {}: {e}", p.display()))?;
    Ok(Some(idx))
}
fn parallel_add(idx: &Index, items: &[(u64, Vec<i8>)]) -> Result<()> {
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
fn fetch_vec_i8_into(base: Option<&Index>, delta: &Index, key: u64, buf: &mut [i8]) -> bool {
    let dim = buf.len(); std::iter::once(delta).chain(base).any(|idx| idx.size() > 0 && idx.get(key, buf).is_ok_and(|n| n >= 1) && buf.len() >= dim)
}
fn fetch_vec_i8(base: Option<&Index>, delta: &Index, key: u64, dim: usize) -> Option<Vec<i8>> { let mut buf = vec![0_i8; dim]; fetch_vec_i8_into(base, delta, key, &mut buf).then_some(buf) }
fn cos_distance_i8(a: &[i8], b: &[i8]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return 1.0; }
    let (ab, a2, b2) = a.iter().zip(b).fold((0_i64, 0_i64, 0_i64), |(ab, a2, b2), (&x, &y)| { let (x, y) = (x as i64, y as i64); (ab + x * y, a2 + x * x, b2 + y * y) });
    if a2 == 0 || b2 == 0 { 1.0 } else { (1.0 - (ab as f64 / ((a2 as f64).sqrt() * (b2 as f64).sqrt()))) as f32 }
}
fn scan_allowed(base: Option<&Index>, delta: &Index, q: &[i8], ids: &[u64], out: &mut HashMap<u64, f32>) {
    let mut buf = vec![0_i8; q.len()];
    for &key in ids { if !out.contains_key(&key) && fetch_vec_i8_into(base, delta, key, &mut buf) { out.insert(key, cos_distance_i8(q, &buf)); } }
}
fn search_pair(base: Option<&Index>, delta: &Index, query_i8: &[i8], k: usize, allowed_sorted: Option<&[u64]>) -> Result<Vec<(u64, f32)>> {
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
fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let (mut seen, mut tokens) = (HashSet::new(), Vec::new());
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let clean = tok.trim_matches(|c: char| c == '_' || c == '-');
        if clean.len() < 2 { continue; }
        let lower = clean.to_lowercase();
        if seen.insert(lower.clone()) { tokens.push(format!("\"{lower}\"")); if tokens.len() >= 12 { break; } }
    }
    (!tokens.is_empty()).then(|| tokens.join(" OR "))
}
fn score_hits(hits: &[SimilarExample]) -> f32 {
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

impl RagStore {
    pub fn open(db_path: impl AsRef<Path>, dim: usize) -> Result<Self> { let db = db_path.as_ref(); Self::open_with_index_path(db, db.with_extension("usearch"), dim) }
    pub fn open_with_index_path(db_path: impl AsRef<Path>, index_path: impl AsRef<Path>, dim: usize) -> Result<Self> {
        let (db, idx_path) = (db_path.as_ref().to_path_buf(), index_path.as_ref().to_path_buf());
        for p in [db.parent(), idx_path.parent()].into_iter().flatten() { fs::create_dir_all(p)?; }
        Self::from_conn(Connection::open(&db).with_context(|| format!("open SQLite {}", db.display()))?, Some(db), Some(idx_path), dim)
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn open_in_memory(dim: usize) -> Result<Self> { Self::from_conn(Connection::open_in_memory()?, None, None, dim) }
    fn from_conn(conn: Connection, db_path: Option<PathBuf>, index_path: Option<PathBuf>, dim: usize) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(&format!(
            "PRAGMA auto_vacuum=INCREMENTAL; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA mmap_size=67108864; \
             CREATE TABLE IF NOT EXISTS clone_examples (id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL DEFAULT 'global', chat_id TEXT NOT NULL DEFAULT 'default', prompt TEXT NOT NULL, verdict TEXT NOT NULL, reasoning TEXT NOT NULL, source TEXT NOT NULL, created_at INTEGER NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, vec_i8 BLOB, media_json TEXT NOT NULL DEFAULT '[]'); \
             CREATE INDEX IF NOT EXISTS idx_clone_examples_indexed ON clone_examples(indexed); CREATE INDEX IF NOT EXISTS idx_clone_examples_project ON clone_examples(project); {FTS_DDL}"
        ))?;
        let total: i64 = conn.query_row("SELECT COUNT(*) FROM clone_examples", [], |r| r.get(0))?;
        if total > 0 && conn.query_row("SELECT COUNT(*) FROM clone_examples_fts", [], |r| r.get::<_, i64>(0)).unwrap_or(0) == 0 { conn.execute("INSERT INTO clone_examples_fts(clone_examples_fts) VALUES('rebuild')", [])?; }
        let store = Self { base_index: open_mmap_base(index_path.as_deref(), dim)?, delta_index: new_index(dim, "usearch delta init")?, conn, db_path, index_path, dim };
        parallel_add(&store.delta_index, &store.load_unindexed_vecs(None)?)?; Ok(store)
    }
    fn check_dim(&self, embedder: &dyn Embedder) -> Result<()> { if embedder.dim() != self.dim { anyhow::bail!("embedder dim {} != store dim {}", embedder.dim(), self.dim); } Ok(()) }
    fn query_u64s(&self, sql: &str, p: impl Params) -> Result<Vec<u64>> { self.conn.prepare_cached(sql)?.query_map(p, |r| r.get::<_, i64>(0).map(|id| id as u64))?.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into) }
    fn load_unindexed_vecs(&self, skip: Option<&Index>) -> Result<Vec<(u64, Vec<i8>)>> {
        let mut stmt = self.conn.prepare("SELECT id, vec_i8 FROM clone_examples WHERE indexed = 0 AND vec_i8 IS NOT NULL ORDER BY id")?;
        let mut items = Vec::new();
        for r in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, Vec<u8>>(1)?)))? { let (k, b) = r?; if b.len() == self.dim && skip.is_none_or(|i| !i.contains(k)) { items.push((k, bytes_to_i8(&b))); } }
        Ok(items)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn add_message(&mut self, embedder: &dyn Embedder, project: &str, chat_id: &str, prompt: &str, verdict: &str, reasoning: &str, source: &str) -> Result<i64> {
        self.add_message_multimodal(embedder, project, chat_id, prompt, verdict, reasoning, source, &[], &[])
    }
    #[allow(clippy::too_many_arguments)]
    pub fn add_message_multimodal(&mut self, embedder: &dyn Embedder, project: &str, chat_id: &str, prompt: &str, verdict: &str, reasoning: &str, source: &str, media_paths: &[String], image_b64s: &[String]) -> Result<i64> {
        self.check_dim(embedder)?;
        let doc = format!("{prompt}\n{reasoning}");
        let q = quantize_i8(&if image_b64s.is_empty() { embedder.embed_document(&doc)? } else { embedder.embed_multimodal_document(&doc, image_b64s)? });
        let mj = serde_json::to_string(media_paths).unwrap_or_else(|_| "[]".into());
        self.conn.execute("INSERT INTO clone_examples (project, chat_id, prompt, verdict, reasoning, source, created_at, indexed, vec_i8, media_json) VALUES (?1,?2,?3,?4,?5,?6,?7,0,?8,?9)", params![project, chat_id, prompt, verdict, reasoning, source, now_unix_secs() as i64, i8_to_bytes(&q), mj])?;
        let rowid = self.conn.last_insert_rowid();
        if self.delta_index.size() >= self.delta_index.capacity() { self.delta_index.reserve((self.delta_index.capacity() * 2).max(64)).map_err(|e| anyhow!("delta reserve: {e}"))?; }
        self.delta_index.add(rowid as u64, &q).map_err(|e| anyhow!("delta add: {e}"))?;
        if self.index_path.is_some() && self.delta_index.size() >= AUTO_COMPACT_DELTA_THRESHOLD { self.compact_index_inner(false)?; }
        Ok(rowid)
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn insert_precomputed_batch(&mut self, project: &str, rows: &[(String, Vec<i8>)]) -> Result<Vec<i64>> {
        let tx = self.conn.transaction()?;
        let (mut items, mut ids) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        { let mut stmt = tx.prepare("INSERT INTO clone_examples (project, chat_id, prompt, verdict, reasoning, source, created_at, indexed, vec_i8) VALUES (?1,'batch',?2,'PASS','batch','batch',0,0,?3)")?;
          for (text, q) in rows { stmt.execute(params![project, text, i8_to_bytes(q)])?; let id = tx.last_insert_rowid(); ids.push(id); items.push((id as u64, q.clone())); } }
        tx.commit()?; parallel_add(&self.delta_index, &items)?; Ok(ids)
    }
    pub fn search(&self, embedder: &dyn Embedder, query: &str, top_k: usize) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, &[], top_k, None) }
    #[cfg(any(test, feature = "test-support"))]
    pub fn search_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, image_b64s, top_k, None) }
    #[cfg(any(test, feature = "test-support"))]
    pub fn search_scoped(&self, embedder: &dyn Embedder, query: &str, top_k: usize, project: Option<&str>) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, &[], top_k, project) }
    pub fn search_scoped_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize, project: Option<&str>) -> Result<Vec<SimilarExample>> {
        self.check_dim(embedder)?;
        if top_k == 0 || (self.base_index.as_ref().map_or(0, |i| i.size()) + self.delta_index.size()) == 0 { return Ok(Vec::new()); }
        let q_i8 = quantize_i8(&if image_b64s.is_empty() { embedder.embed_query(query)? } else { embedder.embed_multimodal_query(query, image_b64s)? });
        let allowed = project.map(|p| self.query_u64s("SELECT id FROM clone_examples WHERE project = ?1 ORDER BY id", params![p])).transpose()?;
        let fetch_k = (top_k * 3).max(16);
        let dense = search_pair(self.base_index.as_ref(), &self.delta_index, &q_i8, fetch_k, allowed.as_deref())?;
        let fts_hits = match (sanitize_fts5_query(query), project) {
            (Some(fq), Some(proj)) => self.query_u64s("SELECT clone_examples.id FROM clone_examples_fts JOIN clone_examples ON clone_examples.id = clone_examples_fts.rowid WHERE clone_examples_fts MATCH ?1 AND clone_examples.project = ?2 ORDER BY clone_examples_fts.rank LIMIT ?3", params![fq, proj, fetch_k as i64])?,
            (Some(fq), None) => self.query_u64s("SELECT rowid FROM clone_examples_fts WHERE clone_examples_fts MATCH ?1 ORDER BY rank LIMIT ?2", params![fq, fetch_k as i64])?,
            (None, _) => Vec::new(),
        };
        let mut pool: HashMap<u64, (Option<usize>, Option<usize>, f32)> = dense.into_iter().enumerate().map(|(i, (k, d))| (k, (Some(i + 1), None, d))).collect();
        for (i, key) in fts_hits.into_iter().enumerate() {
            if let Some(e) = pool.get_mut(&key) { e.1 = Some(i + 1); }
            else if let Some(dv) = fetch_vec_i8(self.base_index.as_ref(), &self.delta_index, key, self.dim) { pool.insert(key, (None, Some(i + 1), cos_distance_i8(&q_i8, &dv))); }
        }
        let mut ranked: Vec<(u64, f32, f32, bool)> = pool.into_iter().map(|(key, (dr, fr, dist))| {
            let rrf = dr.map_or(0.0, |r| 1.0 / (60.0 + r as f32)) + fr.map_or(0.0, |r| 0.5 / (60.0 + r as f32));
            (key, dist, (1.0 - dist).clamp(0.0, 1.0) + rrf * 12.0, fr.is_some())
        }).collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2)); ranked.truncate(top_k);
        if ranked.is_empty() { return Ok(Vec::new()); }
        let sql = format!("SELECT id, project, chat_id, prompt, verdict, reasoning, source, created_at, media_json FROM clone_examples WHERE id IN ({})", vec!["?"; ranked.len()].join(","));
        let id_params: Vec<rusqlite::types::Value> = ranked.iter().map(|(k, ..)| rusqlite::types::Value::Integer(*k as i64)).collect();
        let mut stmt = self.conn.prepare(&sql)?;
        let mut fetched: HashMap<u64, CloneExample> = stmt.query_map(rusqlite::params_from_iter(id_params), |r| {
            let (id, mj): (i64, String) = (r.get(0)?, r.get(8).unwrap_or_else(|_| "[]".into()));
            Ok((id as u64, CloneExample { id, project: r.get(1)?, chat_id: r.get(2)?, prompt: r.get(3)?, verdict: r.get(4)?, reasoning: r.get(5)?, source: r.get(6)?, created_at: r.get(7)?, media_paths: serde_json::from_str(&mj).unwrap_or_default() }))
        })?.collect::<rusqlite::Result<_>>()?;
        Ok(ranked.into_iter().filter_map(|(k, dist, hyb, lex)| fetched.remove(&k).map(|example| SimilarExample { example, cosine_distance: dist, similarity: (1.0 - dist).clamp(0.0, 1.0), hybrid_score: hyb, lexical_match: lex })).collect())
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn search_raw_i8(&self, query_i8: &[i8], k: usize, allowed_sorted: Option<&[u64]>) -> Result<Vec<(u64, f32)>> { search_pair(self.base_index.as_ref(), &self.delta_index, query_i8, k, allowed_sorted) }
    #[cfg(any(test, feature = "test-support"))]
    pub fn confidence_score(&self, embedder: &dyn Embedder, query: &str, top_k: usize) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, &[], top_k, None) }
    pub fn confidence_score_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, image_b64s, top_k, None) }
    pub fn confidence_score_scoped(&self, embedder: &dyn Embedder, query: &str, top_k: usize, project: Option<&str>) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, &[], top_k, project) }
    pub fn confidence_score_scoped_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize, project: Option<&str>) -> Result<(f32, Vec<SimilarExample>)> {
        let hits = self.search_scoped_multimodal(embedder, query, image_b64s, top_k, project)?; Ok((score_hits(&hits), hits))
    }
    pub fn compact_index(&mut self) -> Result<usize> { self.compact_index_inner(true) }
    fn compact_index_inner(&mut self, full_vacuum: bool) -> Result<usize> {
        let idx_path = self.index_path.clone().ok_or_else(|| anyhow!("cannot compact an in-memory RagStore"))?;
        let _lock = crate::fs_util::lock_file(&idx_path.with_extension("lock"))?;
        let pending: usize = self.conn.query_row("SELECT COUNT(*) FROM clone_examples WHERE indexed = 0 AND vec_i8 IS NOT NULL", [], |r| r.get::<_, i64>(0).map(|n| n as usize))?;
        if pending == 0 && self.base_index.is_some() { return Ok(0); }
        let tmp = idx_path.with_extension(format!("usearch.tmp.{}", std::process::id()));
        if self.base_index.is_none() && self.delta_index.size() == pending && pending > 0 {
            self.delta_index.save(&tmp.to_string_lossy()).map_err(|e| anyhow!("compact save delta: {e}"))?;
        } else {
            let merged = new_index(self.dim, "compact init")?;
            if idx_path.exists() && fs::metadata(&idx_path)?.len() > 0 { merged.load(&idx_path.to_string_lossy()).map_err(|e| anyhow!("compact load: {e}"))?; }
            parallel_add(&merged, &self.load_unindexed_vecs(Some(&merged))?)?;
            merged.save(&tmp.to_string_lossy()).map_err(|e| anyhow!("compact save: {e}"))?;
        }
        self.base_index = None; fs::rename(&tmp, &idx_path)?;
        self.conn.execute("UPDATE clone_examples SET indexed = 1, vec_i8 = NULL WHERE indexed = 0", [])?;
        self.conn.execute_batch(if full_vacuum { "VACUUM; PRAGMA wal_checkpoint(TRUNCATE);" } else { "PRAGMA incremental_vacuum(64); PRAGMA wal_checkpoint(PASSIVE);" })?;
        self.base_index = open_mmap_base(Some(&idx_path), self.dim)?; self.delta_index = new_index(self.dim, "reset delta")?;
        Ok(pending)
    }
    pub fn count(&self) -> Result<usize> { Ok(self.conn.query_row("SELECT COUNT(*) FROM clone_examples", [], |r| r.get::<_, i64>(0))? as usize) }
    pub fn reindex_all(&mut self, embedder: &dyn Embedder, data_dir: &Path) -> Result<usize> {
        self.check_dim(embedder)?;
        let (mut text_only, mut multimodal) = (Vec::new(), Vec::new());
        { let mut stmt = self.conn.prepare("SELECT id, prompt, reasoning, media_json FROM clone_examples ORDER BY id")?;
          for r in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3).unwrap_or_else(|_| "[]".into()))))? {
              let (id, prompt, reasoning, mj) = r?;
              let b64s: Vec<String> = serde_json::from_str::<Vec<String>>(&mj).unwrap_or_default().iter().filter_map(|m| resolve_media_to_base64(data_dir, m)).collect();
              let doc = format!("{prompt}\n{reasoning}");
              if b64s.is_empty() { text_only.push((id, doc)); } else { multimodal.push((id, doc, b64s)); }
          } }
        let mut rows_out = Vec::with_capacity(text_only.len() + multimodal.len());
        for chunk in text_only.chunks(32) {
            let texts: Vec<String> = chunk.iter().map(|(_, d)| d.clone()).collect();
            for ((id, _), vec) in chunk.iter().zip(embedder.embed_batch(&texts)?) { rows_out.push((*id, quantize_i8(&vec))); }
        }
        for (id, doc, b64s) in multimodal { rows_out.push((id, quantize_i8(&embedder.embed_multimodal_document(&doc, &b64s)?))); }
        rows_out.sort_by_key(|(id, _)| *id);
        let tx = self.conn.transaction()?;
        { let mut upd = tx.prepare("UPDATE clone_examples SET vec_i8 = ?1, indexed = 0 WHERE id = ?2")?; for (id, q) in &rows_out { upd.execute(params![i8_to_bytes(q), id])?; } }
        tx.commit()?; self.base_index = None;
        if let Some(p) = &self.index_path && p.exists() { let _ = fs::remove_file(p); }
        self.delta_index = new_index(self.dim, "reindex delta init")?;
        let items: Vec<(u64, Vec<i8>)> = rows_out.into_iter().map(|(id, q)| (id as u64, q)).collect();
        parallel_add(&self.delta_index, &items)?;
        if self.index_path.is_some() && !items.is_empty() { let _ = self.compact_index()?; }
        Ok(items.len())
    }
    pub fn stats(&self) -> Result<RagStats> {
        Ok(RagStats { total_messages: self.count()?, base_vectors: self.base_index.as_ref().map_or(0, |i| i.size()), delta_vectors: self.delta_index.size(), base_index_bytes: file_len(self.index_path.as_deref()), db_bytes: file_len(self.db_path.as_deref()), dim: self.dim, memory_usage_bytes: self.base_index.as_ref().map_or(0, |i| i.memory_usage()) + self.delta_index.memory_usage(), hardware_accel: self.delta_index.hardware_acceleration() })
    }
}
