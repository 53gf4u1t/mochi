use crate::embedder::{Embedder, bytes_to_i8, i8_to_bytes, quantize_i8};
use crate::media::resolve_media_to_base64;
pub use crate::rag_index::{CloneExample, RagStats, SimilarExample};
use crate::rag_index::{
    cos_distance_i8, fetch_vec_i8, index_options, open_mmap_base, parallel_add,
    sanitize_fts5_query, score_hits, search_pair,
};
use anyhow::{Context, Result, anyhow};
use rusqlite::{Connection, params};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use usearch::Index;

pub const AUTO_COMPACT_DELTA_THRESHOLD: usize = 2_000;
const RRF_K: f32 = 60.0;
const RRF_TIE_BOOST: f32 = 12.0;

pub struct RagStore {
    conn: Connection, db_path: Option<PathBuf>, index_path: Option<PathBuf>,
    dim: usize, base_index: Option<Index>, delta_index: Index,
}

impl RagStore {
    pub fn open(db_path: impl AsRef<Path>, dim: usize) -> Result<Self> { let db = db_path.as_ref(); Self::open_with_index_path(db, db.with_extension("usearch"), dim) }
    pub fn open_with_index_path(db_path: impl AsRef<Path>, index_path: impl AsRef<Path>, dim: usize) -> Result<Self> {
        let (db, idx_path) = (db_path.as_ref().to_path_buf(), index_path.as_ref().to_path_buf());
        if let Some(p) = db.parent() { fs::create_dir_all(p)?; }
        if let Some(p) = idx_path.parent() { fs::create_dir_all(p)?; }
        Self::from_conn(Connection::open(&db).with_context(|| format!("open SQLite {}", db.display()))?, Some(db), Some(idx_path), dim)
    }
    pub fn open_in_memory(dim: usize) -> Result<Self> { Self::from_conn(Connection::open_in_memory()?, None, None, dim) }

    fn from_conn(conn: Connection, db_path: Option<PathBuf>, index_path: Option<PathBuf>, dim: usize) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA auto_vacuum=INCREMENTAL; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA mmap_size=67108864;
             CREATE TABLE IF NOT EXISTS clone_examples (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 project TEXT NOT NULL DEFAULT 'global', chat_id TEXT NOT NULL DEFAULT 'default',
                 prompt TEXT NOT NULL, verdict TEXT NOT NULL, reasoning TEXT NOT NULL,
                 source TEXT NOT NULL, created_at INTEGER NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, vec_i8 BLOB,
                 media_json TEXT NOT NULL DEFAULT '[]'
             );
             CREATE INDEX IF NOT EXISTS idx_clone_examples_indexed ON clone_examples(indexed);
             CREATE INDEX IF NOT EXISTS idx_clone_examples_project ON clone_examples(project);
             CREATE VIRTUAL TABLE IF NOT EXISTS clone_examples_fts USING fts5(
                 prompt, reasoning, content='clone_examples', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2'
             );
             CREATE TRIGGER IF NOT EXISTS clone_examples_ai AFTER INSERT ON clone_examples BEGIN
                 INSERT INTO clone_examples_fts(rowid, prompt, reasoning) VALUES (new.id, new.prompt, new.reasoning);
             END;",
        )?;
        let fts_sql: Option<String> = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'clone_examples_fts'",
                [],
                |r| r.get(0),
            )
            .ok();
        if fts_sql.as_deref().is_some_and(|s| !s.contains("porter")) {
            conn.execute_batch(
                "DROP TRIGGER IF EXISTS clone_examples_ai;
                 DROP TABLE IF EXISTS clone_examples_fts;
                 CREATE VIRTUAL TABLE clone_examples_fts USING fts5(
                     prompt, reasoning, content='clone_examples', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2'
                 );
                 CREATE TRIGGER clone_examples_ai AFTER INSERT ON clone_examples BEGIN
                     INSERT INTO clone_examples_fts(rowid, prompt, reasoning) VALUES (new.id, new.prompt, new.reasoning);
                 END;
                 INSERT INTO clone_examples_fts(clone_examples_fts) VALUES('rebuild');",
            )?;
        }
        let _ = conn.execute("ALTER TABLE clone_examples ADD COLUMN media_json TEXT NOT NULL DEFAULT '[]'", []);
        let total: i64 = conn.query_row("SELECT COUNT(*) FROM clone_examples", [], |r| r.get(0))?;
        let fts_n: i64 = conn.query_row("SELECT COUNT(*) FROM clone_examples_fts", [], |r| r.get(0)).unwrap_or(0);
        if total > 0 && fts_n == 0 { conn.execute("INSERT INTO clone_examples_fts(clone_examples_fts) VALUES('rebuild')", [])?; }
        let base_index = open_mmap_base(index_path.as_deref(), dim)?;
        let delta_index = Index::new(&index_options(dim)).map_err(|e| anyhow!("usearch delta init: {e}"))?;
        let mut store = Self { conn, db_path, index_path, dim, base_index, delta_index };
        store.reload_unindexed_delta()?;
        Ok(store)
    }

    fn reload_unindexed_delta(&mut self) -> Result<()> {
        let mut items = Vec::new();
        {
            let mut stmt = self.conn.prepare("SELECT id, vec_i8 FROM clone_examples WHERE indexed = 0 AND vec_i8 IS NOT NULL ORDER BY id")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let (id, blob): (i64, Vec<u8>) = (row.get(0)?, row.get(1)?);
                if blob.len() == self.dim { items.push((id as u64, bytes_to_i8(&blob))); }
            }
        }
        parallel_add(&self.delta_index, &items)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_message(&mut self, embedder: &dyn Embedder, project: &str, chat_id: &str, prompt: &str, verdict: &str, reasoning: &str, source: &str) -> Result<i64> {
        self.add_message_multimodal(embedder, project, chat_id, prompt, verdict, reasoning, source, &[], &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_message_multimodal(&mut self, embedder: &dyn Embedder, project: &str, chat_id: &str, prompt: &str, verdict: &str, reasoning: &str, source: &str, media_paths: &[String], image_b64s: &[String]) -> Result<i64> {
        if embedder.dim() != self.dim { return Err(anyhow!("embedder dim {} != store dim {}", embedder.dim(), self.dim)); }
        let vec = if image_b64s.is_empty() { embedder.embed_document(&format!("{prompt}\n{reasoning}"))? } else { embedder.embed_multimodal_document(&format!("{prompt}\n{reasoning}"), image_b64s)? };
        let (q, ts, mj) = (quantize_i8(&vec), SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0), serde_json::to_string(media_paths).unwrap_or_else(|_| "[]".into()));
        self.conn.execute("INSERT INTO clone_examples (project, chat_id, prompt, verdict, reasoning, source, created_at, indexed, vec_i8, media_json) VALUES (?1,?2,?3,?4,?5,?6,?7,0,?8,?9)", params![project, chat_id, prompt, verdict, reasoning, source, ts, i8_to_bytes(&q), mj])?;
        let rowid = self.conn.last_insert_rowid();
        if self.delta_index.size() >= self.delta_index.capacity() { self.delta_index.reserve((self.delta_index.capacity() * 2).max(64)).map_err(|e| anyhow!("delta reserve: {e}"))?; }
        self.delta_index.add(rowid as u64, &q).map_err(|e| anyhow!("delta add: {e}"))?;
        if self.index_path.is_some() && self.delta_index.size() >= AUTO_COMPACT_DELTA_THRESHOLD { self.compact_index_inner(false)?; }
        Ok(rowid)
    }

    pub fn insert_precomputed_batch(&mut self, project: &str, rows: &[(String, Vec<i8>)]) -> Result<Vec<i64>> {
        let tx = self.conn.transaction()?;
        let (mut items, mut ids) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        {
            let mut stmt = tx.prepare("INSERT INTO clone_examples (project, chat_id, prompt, verdict, reasoning, source, created_at, indexed, vec_i8) VALUES (?1,'batch',?2,'PASS','batch','batch',0,0,?3)")?;
            for (text, q) in rows {
                stmt.execute(params![project, text, i8_to_bytes(q)])?;
                let id = tx.last_insert_rowid(); ids.push(id); items.push((id as u64, q.clone()));
            }
        }
        tx.commit()?; parallel_add(&self.delta_index, &items)?; Ok(ids)
    }

    pub fn search(&self, embedder: &dyn Embedder, query: &str, top_k: usize) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, &[], top_k, None) }
    pub fn search_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, image_b64s, top_k, None) }
    pub fn search_scoped(&self, embedder: &dyn Embedder, query: &str, top_k: usize, project: Option<&str>) -> Result<Vec<SimilarExample>> { self.search_scoped_multimodal(embedder, query, &[], top_k, project) }

    pub fn search_scoped_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize, project: Option<&str>) -> Result<Vec<SimilarExample>> {
        let total_vecs = self.base_index.as_ref().map_or(0, |i| i.size()) + self.delta_index.size();
        if top_k == 0 || total_vecs == 0 || embedder.dim() != self.dim { return Ok(Vec::new()); }
        let qv = if image_b64s.is_empty() { embedder.embed_query(query)? } else { embedder.embed_multimodal_query(query, image_b64s)? };
        let q_i8 = quantize_i8(&qv);
        let allowed = match project {
            Some(p) => {
                let mut stmt = self.conn.prepare_cached("SELECT id FROM clone_examples WHERE project = ?1 ORDER BY id")?;
                Some(stmt.query_map(params![p], |r| r.get::<_, i64>(0).map(|id| id as u64))?.collect::<std::result::Result<Vec<_>, _>>()?)
            }
            None => None,
        };
        let dense = search_pair(self.base_index.as_ref(), &self.delta_index, &q_i8, (top_k * 3).max(16), allowed.as_deref())?;
        let fts_hits = self.search_fts(query, project, (top_k * 3).max(16))?;
        let mut pool: HashMap<u64, (Option<usize>, Option<usize>, f32)> = HashMap::new();
        for (rank, (key, dist)) in dense.into_iter().enumerate() { pool.insert(key, (Some(rank + 1), None, dist)); }
        for (rank, key) in fts_hits.into_iter().enumerate() {
            if let Some(e) = pool.get_mut(&key) { e.1 = Some(rank + 1); }
            else if let Some(dv) = fetch_vec_i8(self.base_index.as_ref(), &self.delta_index, key, self.dim) {
                pool.insert(key, (None, Some(rank + 1), cos_distance_i8(&q_i8, &dv)));
            }
        }
        let mut ranked: Vec<(u64, f32, f32, bool)> = pool.into_iter().map(|(key, (dr, fr, dist))| {
            let rrf = dr.map_or(0.0, |r| 1.0 / (RRF_K + r as f32)) + fr.map_or(0.0, |r| 0.5 / (RRF_K + r as f32));
            (key, dist, (1.0 - dist).clamp(0.0, 1.0) + rrf * RRF_TIE_BOOST, fr.is_some())
        }).collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
        ranked.truncate(top_k);
        if ranked.is_empty() { return Ok(Vec::new()); }
        let placeholders = vec!["?"; ranked.len()].join(",");
        let sql = format!("SELECT id, project, chat_id, prompt, verdict, reasoning, source, created_at, media_json FROM clone_examples WHERE id IN ({placeholders})");
        let id_params: Vec<rusqlite::types::Value> = ranked.iter().map(|(k, _, _, _)| rusqlite::types::Value::Integer(*k as i64)).collect();
        let mut fetched: HashMap<u64, CloneExample> = HashMap::with_capacity(ranked.len());
        {
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(id_params))?;
            while let Some(r) = rows.next()? {
                let mj: String = r.get(8).unwrap_or_else(|_| "[]".into());
                let id: i64 = r.get(0)?;
                fetched.insert(id as u64, CloneExample {
                    id, project: r.get(1)?, chat_id: r.get(2)?, prompt: r.get(3)?,
                    verdict: r.get(4)?, reasoning: r.get(5)?, source: r.get(6)?, created_at: r.get(7)?,
                    media_paths: serde_json::from_str(&mj).unwrap_or_default(),
                });
            }
        }
        let mut out = Vec::with_capacity(ranked.len());
        for (key, dist, hyb, lex) in ranked {
            if let Some(ex) = fetched.remove(&key) {
                out.push(SimilarExample { example: ex, cosine_distance: dist, similarity: (1.0 - dist).clamp(0.0, 1.0), hybrid_score: hyb, lexical_match: lex });
            }
        }
        Ok(out)
    }

    fn search_fts(&self, raw_query: &str, project: Option<&str>, limit: usize) -> Result<Vec<u64>> {
        let Some(fq) = sanitize_fts5_query(raw_query) else { return Ok(Vec::new()); };
        if let Some(proj) = project {
            let mut stmt = self.conn.prepare_cached("SELECT clone_examples.id FROM clone_examples_fts JOIN clone_examples ON clone_examples.id = clone_examples_fts.rowid WHERE clone_examples_fts MATCH ?1 AND clone_examples.project = ?2 ORDER BY clone_examples_fts.rank LIMIT ?3")?;
            return Ok(stmt.query_map(params![fq, proj, limit as i64], |r| r.get::<_, i64>(0).map(|id| id as u64))?.collect::<std::result::Result<Vec<_>, _>>()?);
        }
        let mut stmt = self.conn.prepare_cached("SELECT rowid FROM clone_examples_fts WHERE clone_examples_fts MATCH ?1 ORDER BY rank LIMIT ?2")?;
        Ok(stmt.query_map(params![fq, limit as i64], |r| r.get::<_, i64>(0).map(|id| id as u64))?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn search_raw_i8(&self, query_i8: &[i8], k: usize, allowed_sorted: Option<&[u64]>) -> Result<Vec<(u64, f32)>> { search_pair(self.base_index.as_ref(), &self.delta_index, query_i8, k, allowed_sorted) }

    pub fn confidence_score(&self, embedder: &dyn Embedder, query: &str, top_k: usize) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, &[], top_k, None) }
    pub fn confidence_score_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, image_b64s, top_k, None) }
    pub fn confidence_score_scoped(&self, embedder: &dyn Embedder, query: &str, top_k: usize, project: Option<&str>) -> Result<(f32, Vec<SimilarExample>)> { self.confidence_score_scoped_multimodal(embedder, query, &[], top_k, project) }
    pub fn confidence_score_scoped_multimodal(&self, embedder: &dyn Embedder, query: &str, image_b64s: &[String], top_k: usize, project: Option<&str>) -> Result<(f32, Vec<SimilarExample>)> {
        let hits = self.search_scoped_multimodal(embedder, query, image_b64s, top_k, project)?;
        Ok((score_hits(&hits), hits))
    }

    pub fn compact_index(&mut self) -> Result<usize> {
        self.compact_index_inner(true)
    }

    fn compact_index_inner(&mut self, full_vacuum: bool) -> Result<usize> {
        let idx_path = self.index_path.clone().ok_or_else(|| anyhow!("cannot compact an in-memory RagStore"))?;
        let pending: usize = self.conn.query_row("SELECT COUNT(*) FROM clone_examples WHERE indexed = 0 AND vec_i8 IS NOT NULL", [], |r| r.get::<_, i64>(0).map(|n| n as usize))?;
        if pending == 0 && self.base_index.is_some() { return Ok(0); }
        let tmp = idx_path.with_extension(format!("usearch.tmp.{}", std::process::id()));
        if self.base_index.is_none() && self.delta_index.size() == pending && pending > 0 {
            self.delta_index.save(&tmp.to_string_lossy()).map_err(|e| anyhow!("compact save delta: {e}"))?;
        } else {
            let merged = Index::new(&index_options(self.dim)).map_err(|e| anyhow!("compact init: {e}"))?;
            if idx_path.exists() && fs::metadata(&idx_path)?.len() > 0 { merged.load(&idx_path.to_string_lossy()).map_err(|e| anyhow!("compact load: {e}"))?; }
            let mut items = Vec::with_capacity(pending);
            {
                let mut stmt = self.conn.prepare("SELECT id, vec_i8 FROM clone_examples WHERE indexed = 0 AND vec_i8 IS NOT NULL ORDER BY id")?;
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    let (key, blob): (u64, Vec<u8>) = (row.get::<_, i64>(0)? as u64, row.get(1)?);
                    if blob.len() == self.dim && !merged.contains(key) { items.push((key, bytes_to_i8(&blob))); }
                }
            }
            parallel_add(&merged, &items)?;
            merged.save(&tmp.to_string_lossy()).map_err(|e| anyhow!("compact save: {e}"))?;
        }
        self.base_index = None;
        fs::rename(&tmp, &idx_path)?;
        self.conn.execute("UPDATE clone_examples SET indexed = 1, vec_i8 = NULL WHERE indexed = 0", [])?;
        if full_vacuum {
            self.conn.execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);")?;
        } else {
            self.conn.execute_batch("PRAGMA incremental_vacuum(64); PRAGMA wal_checkpoint(PASSIVE);")?;
        }
        self.base_index = open_mmap_base(Some(&idx_path), self.dim)?;
        self.delta_index = Index::new(&index_options(self.dim)).map_err(|e| anyhow!("reset delta: {e}"))?;
        Ok(pending)
    }

    pub fn count(&self) -> Result<usize> { Ok(self.conn.query_row("SELECT COUNT(*) FROM clone_examples", [], |r| r.get::<_, i64>(0))? as usize) }

    pub fn reindex_all(&mut self, embedder: &dyn Embedder, data_dir: &Path) -> Result<usize> {
        if embedder.dim() != self.dim { return Err(anyhow!("embedder dim {} != store dim {}", embedder.dim(), self.dim)); }
        let mut text_only: Vec<(i64, String)> = Vec::new();
        let mut multimodal: Vec<(i64, String, Vec<String>)> = Vec::new();
        {
            let mut stmt = self.conn.prepare("SELECT id, prompt, reasoning, media_json FROM clone_examples ORDER BY id")?;
            let mut rows = stmt.query([])?;
            while let Some(r) = rows.next()? {
                let (id, prompt, reasoning, mj): (i64, String, String, String) = (r.get(0)?, r.get(1)?, r.get(2)?, r.get(3).unwrap_or_else(|_| "[]".into()));
                let media: Vec<String> = serde_json::from_str(&mj).unwrap_or_default();
                let b64s: Vec<String> = media.iter().filter_map(|m| resolve_media_to_base64(data_dir, m)).collect();
                let doc = format!("{prompt}\n{reasoning}");
                if b64s.is_empty() { text_only.push((id, doc)); } else { multimodal.push((id, doc, b64s)); }
            }
        }
        let mut rows_out = Vec::with_capacity(text_only.len() + multimodal.len());
        for chunk in text_only.chunks(32) {
            let texts: Vec<String> = chunk.iter().map(|(_, d)| d.clone()).collect();
            let vecs = embedder.embed_batch(&texts)?;
            for ((id, _), vec) in chunk.iter().zip(vecs) {
                rows_out.push((*id, quantize_i8(&vec)));
            }
        }
        for (id, doc, b64s) in multimodal {
            let vec = embedder.embed_multimodal_document(&doc, &b64s)?;
            rows_out.push((id, quantize_i8(&vec)));
        }
        rows_out.sort_by_key(|(id, _)| *id);
        let tx = self.conn.transaction()?;
        { let mut upd = tx.prepare("UPDATE clone_examples SET vec_i8 = ?1, indexed = 0 WHERE id = ?2")?; for (id, q) in &rows_out { upd.execute(params![i8_to_bytes(q), id])?; } }
        tx.commit()?;
        self.base_index = None;
        if let Some(p) = &self.index_path && p.exists() { let _ = fs::remove_file(p); }
        self.delta_index = Index::new(&index_options(self.dim)).map_err(|e| anyhow!("reindex delta init: {e}"))?;
        let items: Vec<(u64, Vec<i8>)> = rows_out.iter().map(|(id, q)| (*id as u64, q.clone())).collect();
        parallel_add(&self.delta_index, &items)?;
        if self.index_path.is_some() && !items.is_empty() { let _ = self.compact_index()?; }
        Ok(items.len())
    }

    pub fn stats(&self) -> Result<RagStats> {
        let base_vectors = self.base_index.as_ref().map_or(0, |i| i.size());
        Ok(RagStats {
            total_messages: self.count()?, base_vectors, delta_vectors: self.delta_index.size(),
            base_index_bytes: self.index_path.as_deref().and_then(|p| fs::metadata(p).ok()).map_or(0, |m| m.len()),
            db_bytes: self.db_path.as_deref().and_then(|p| fs::metadata(p).ok()).map_or(0, |m| m.len()),
            dim: self.dim, memory_usage_bytes: self.base_index.as_ref().map_or(0, |i| i.memory_usage()) + self.delta_index.memory_usage(),
            hardware_accel: self.delta_index.hardware_acceleration(),
        })
    }
}
