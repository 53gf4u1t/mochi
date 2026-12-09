use anyhow::{Context, Result, anyhow};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use rusqlite::{Connection, ffi::sqlite3_auto_extension, params};
use serde::{Deserialize, Serialize};
use sqlite_vec::sqlite3_vec_init;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Once;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_EMBED_DIM: usize = 384;
const RELEVANT_NEIGHBOR_SIM: f32 = 0.55;
static SQLITE_VEC_INIT: Once = Once::new();

pub fn register_sqlite_vec() {
    SQLITE_VEC_INIT.call_once(|| unsafe {
        #[allow(clippy::missing_transmute_annotations)]
        sqlite3_auto_extension(Some(std::mem::transmute(sqlite3_vec_init as *const ())));
    });
}

/// Zero-copy little-endian `f32` slice view for `sqlite-vec`.
pub fn f32_slice_as_bytes(vec: &[f32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(vec))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(vec.len() * 4);
        for v in vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Cow::Owned(out)
    }
}

pub trait Embedder: Send {
    fn dim(&self) -> usize;
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    fn embed_one(&mut self, text: &str) -> Result<Vec<f32>> {
        let mut out = self.embed_batch(&[text.to_string()])?;
        out.pop()
            .ok_or_else(|| anyhow!("embedder returned empty output"))
    }
}

pub struct FastEmbedder {
    model: TextEmbedding,
    dim: usize,
}

impl FastEmbedder {
    pub fn try_new(cache_dir: impl AsRef<Path>) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&cache_dir)?;
        let opts = TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_cache_dir(cache_dir)
            .with_show_download_progress(false);
        let model = TextEmbedding::try_new(opts).context("initialize fastembed BGESmallENV15")?;
        Ok(Self {
            model,
            dim: DEFAULT_EMBED_DIM,
        })
    }
}

impl Embedder for FastEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.model
            .embed(texts, None)
            .context("fastembed embed_batch")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloneExample {
    pub id: i64,
    pub prompt: String,
    pub verdict: String,
    pub reasoning: String,
    pub source: String,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarExample {
    pub example: CloneExample,
    pub cosine_distance: f32,
    pub similarity: f32,
}

pub struct RagStore {
    conn: Connection,
    dim: usize,
}

impl RagStore {
    pub fn open(db_path: impl AsRef<Path>, dim: usize) -> Result<Self> {
        register_sqlite_vec();
        let path = db_path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn =
            Connection::open(path).with_context(|| format!("open rag db {}", path.display()))?;
        let store = Self { conn, dim };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory(dim: usize) -> Result<Self> {
        register_sqlite_vec();
        let conn = Connection::open_in_memory()?;
        let store = Self { conn, dim };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS clone_examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                verdict TEXT NOT NULL,
                reasoning TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS clone_examples_vec USING vec0(
                embedding float[{dim}] distance_metric=cosine
            );",
            dim = self.dim
        ))?;
        Ok(())
    }

    pub fn add_example(
        &mut self,
        embedder: &mut dyn Embedder,
        prompt: &str,
        verdict: &str,
        reasoning: &str,
        source: &str,
    ) -> Result<i64> {
        let vec = embedder.embed_one(prompt)?;
        if vec.len() != self.dim {
            return Err(anyhow!(
                "embedding dim mismatch: expected {}, got {}",
                self.dim,
                vec.len()
            ));
        }
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO clone_examples (prompt, verdict, reasoning, source, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![prompt, verdict, reasoning, source, created_at],
        )?;
        let rowid = tx.last_insert_rowid();
        let blob = f32_slice_as_bytes(&vec);
        tx.execute(
            "INSERT INTO clone_examples_vec (rowid, embedding) VALUES (?1, ?2)",
            params![rowid, blob.as_ref()],
        )?;
        tx.commit()?;
        Ok(rowid)
    }

    pub fn search(
        &self,
        embedder: &mut dyn Embedder,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<SimilarExample>> {
        let total = self.count()?;
        if top_k == 0 || total == 0 {
            return Ok(Vec::new());
        }
        let vec = embedder.embed_one(query)?;
        if vec.len() != self.dim {
            return Err(anyhow!(
                "query embedding dim mismatch: expected {}, got {}",
                self.dim,
                vec.len()
            ));
        }
        let blob = f32_slice_as_bytes(&vec);
        let limit = top_k.min(total) as i64;

        let mut stmt = self.conn.prepare(
            "WITH knn AS (
                SELECT rowid, distance
                FROM clone_examples_vec
                WHERE embedding MATCH ?1 AND k = ?2
                ORDER BY distance
            )
            SELECT e.id, e.prompt, e.verdict, e.reasoning, e.source, e.created_at, knn.distance
            FROM knn
            JOIN clone_examples e ON e.id = knn.rowid
            ORDER BY knn.distance",
        )?;

        let rows = stmt.query_map(params![blob.as_ref(), limit], |row| {
            let distance: f64 = row.get(6)?;
            let distance_f32 = distance as f32;
            let similarity = (1.0 - distance_f32).clamp(0.0, 1.0);
            Ok(SimilarExample {
                example: CloneExample {
                    id: row.get(0)?,
                    prompt: row.get(1)?,
                    verdict: row.get(2)?,
                    reasoning: row.get(3)?,
                    source: row.get(4)?,
                    created_at: row.get::<_, i64>(5)? as u64,
                },
                cosine_distance: distance_f32,
                similarity,
            })
        })?;

        let mut hits = Vec::new();
        for item in rows {
            hits.push(item?);
        }
        Ok(hits)
    }

    /// Relevance-filtered, verdict-agreement-weighted RAG confidence in `[0.0, 1.0]`.
    /// Unrelated distant neighbors do not penalize a single strong match, while conflicting
    /// historical verdicts within the relevant neighborhood reduce confidence to force escalation.
    pub fn confidence_score(
        &self,
        embedder: &mut dyn Embedder,
        query: &str,
        top_k: usize,
    ) -> Result<(f32, Vec<SimilarExample>)> {
        let hits = self.search(embedder, query, top_k)?;
        if hits.is_empty() {
            return Ok((0.0, hits));
        }
        let top1 = hits[0].similarity;
        let near: Vec<&SimilarExample> = hits
            .iter()
            .filter(|h| h.similarity >= RELEVANT_NEIGHBOR_SIM)
            .collect();
        if near.is_empty() {
            return Ok((top1, hits));
        }

        let mut by_verdict: HashMap<String, (f32, usize)> = HashMap::new();
        let mut total_weight = 0.0_f32;
        for h in &near {
            let key = h.example.verdict.trim().to_uppercase();
            let entry = by_verdict.entry(key).or_insert((0.0, 0));
            entry.0 += h.similarity;
            entry.1 += 1;
            total_weight += h.similarity;
        }

        let (max_weight, agreeing_count) = by_verdict
            .into_values()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((total_weight, 1));
        let agreement = if total_weight > 0.0 {
            (max_weight / total_weight).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let extra_support = ((agreeing_count.saturating_sub(1)).min(3) as f32) * 0.015;
        let score = ((top1 * agreement) + extra_support).clamp(0.0, 1.0);
        Ok((score, hits))
    }

    pub fn count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM clone_examples", [], |r| r.get(0))?;
        Ok(n as usize)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tempfile::tempdir;

    /// Deterministic unit-test embedder mapping keyword axes into orthogonal unit vectors.
    pub(crate) struct BasisEmbedder;

    impl Embedder for BasisEmbedder {
        fn dim(&self) -> usize {
            4
        }

        fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let s = t.to_lowercase();
                    let mut v = vec![0.0_f32; 4];
                    if s.contains("color") || s.contains("linear") || s.contains("minimal") {
                        v[0] += 1.0;
                    }
                    if s.contains("auth") || s.contains("login") || s.contains("password") {
                        v[1] += 1.0;
                    }
                    if s.contains("database") || s.contains("sqlite") || s.contains("persist") {
                        v[2] += 1.0;
                    }
                    if v.iter().all(|&x| x == 0.0) {
                        v[3] = 1.0;
                    }
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    v.into_iter().map(|x| x / norm).collect()
                })
                .collect())
        }
    }

    #[test]
    fn sqlite_vec_cosine_similarity_and_persistence() -> Result<()> {
        let dir = tempdir()?;
        let db_path = dir.path().join("rag.db");
        let mut emb = BasisEmbedder;

        {
            let mut store = RagStore::open(&db_path, emb.dim())?;
            assert_eq!(store.count()?, 0);
            store.add_example(
                &mut emb,
                "Clean minimal linear-style color palette",
                "PASS",
                "Matches Linear restraint",
                "seed",
            )?;
            store.add_example(
                &mut emb,
                "Persist habits in sqlite database",
                "PASS",
                "Survives refresh",
                "seed",
            )?;
            assert_eq!(store.count()?, 2);
        }

        let store = RagStore::open(&db_path, emb.dim())?;
        // Single strong match must NOT be dragged down by unrelated database example in top_k=3.
        let (high_conf, hits) =
            store.confidence_score(&mut emb, "Minimal linear color theme", 3)?;
        assert!(high_conf >= 0.90, "expected >=0.90, got {high_conf}");
        assert_eq!(hits[0].example.verdict, "PASS");

        let (low_conf, _) = store.confidence_score(&mut emb, "Rounded corner radius 6px", 3)?;
        assert!(
            low_conf < 0.1,
            "expected <0.1 for orthogonal topic, got {low_conf}"
        );
        Ok(())
    }

    #[test]
    fn conflicting_verdicts_lower_confidence_to_force_escalation() -> Result<()> {
        let mut emb = BasisEmbedder;
        let mut store = RagStore::open_in_memory(emb.dim())?;
        store.add_example(
            &mut emb,
            "Require authentication login screen",
            "PASS",
            "Cloud sync needs login",
            "seed",
        )?;
        store.add_example(
            &mut emb,
            "Require authentication password screen",
            "FAIL",
            "Local-first mode rejects login",
            "escalation_verdict",
        )?;

        let (conf, hits) = store.confidence_score(&mut emb, "Authentication login flow", 3)?;
        assert_eq!(hits.len(), 2);
        assert!(
            conf < 0.75,
            "conflicting PASS/FAIL must drop confidence below 0.75, got {conf}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "downloads/runs local ONNX BGESmallENV15 model (~33MB)"]
    fn test_real_fastembed_sqlite_vec_semantic() -> Result<()> {
        let dir = tempdir()?;
        let mut emb = FastEmbedder::try_new(dir.path().join(".fastembed_cache"))?;
        let mut store = RagStore::open_in_memory(emb.dim())?;

        store.add_example(
            &mut emb,
            "Clean minimal design akin to Linear, crisp and uncluttered layout",
            "PASS",
            "User explicitly prefers Linear-inspired minimalism",
            "seed",
        )?;

        let (near_score, _) = store.confidence_score(
            &mut emb,
            "Minimalist crisp UI inspired by Linear without visual clutter",
            1,
        )?;
        let (far_score, _) = store.confidence_score(
            &mut emb,
            "Kubernetes helm chart ingress TLS certificate rotation",
            1,
        )?;

        println!("REAL_FASTEMBED_SCORES near={near_score:.4} far={far_score:.4}");
        assert!(
            near_score > far_score + 0.15,
            "expected semantic paraphrase ({near_score}) >> unrelated ({far_score})"
        );
        Ok(())
    }
}
