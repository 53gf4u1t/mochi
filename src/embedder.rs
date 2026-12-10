use anyhow::{Context, Result, anyhow};
use candle_core::Device;
use fastembed::Qwen3TextEmbedding;
use hf_hub::api::sync::ApiBuilder;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const DEFAULT_EMBED_DIM: usize = 256;
pub const QWEN3_GGUF_REPO: &str = "Qwen/Qwen3-Embedding-0.6B-GGUF";
pub const QWEN3_GGUF_FILE: &str = "Qwen3-Embedding-0.6B-Q8_0.gguf";
pub const QWEN3_TOKENIZER_REPO: &str = "Qwen/Qwen3-Embedding-0.6B";
const EMBED_CACHE_CAP: usize = 256;
const QUERY_INSTRUCT: &str =
    "Given a user preference or taste rubric, retrieve previously verified user decisions on the same topic";

pub fn default_model_cache_dir() -> PathBuf {
    for var in ["MOCHI_CACHE_DIR", "XDG_CACHE_HOME"] {
        if let Ok(v) = std::env::var(var) && !v.trim().is_empty() {
            return if var == "MOCHI_CACHE_DIR" { PathBuf::from(v) } else { PathBuf::from(v).join("mochi").join("models") };
        }
    }
    if let Some(dirs) = directories::ProjectDirs::from("", "", "mochi") {
        return dirs.cache_dir().join("models");
    }
    if let Ok(home) = std::env::var("HOME") && !home.trim().is_empty() {
        return PathBuf::from(home).join(".cache").join("mochi").join("models");
    }
    PathBuf::from(".mochi/models")
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn quantize_i8(vec: &[f32]) -> Vec<i8> {
    let max_abs = vec.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    if max_abs <= f32::EPSILON {
        return vec![0_i8; vec.len()];
    }
    let scale = 127.0 / max_abs;
    vec.iter()
        .map(|&x| (x * scale).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

pub fn i8_to_bytes(vec: &[i8]) -> Vec<u8> {
    vec.iter().map(|&v| v as u8).collect()
}

pub fn bytes_to_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    fn embed_document(&self, doc: &str) -> Result<Vec<f32>> {
        let mut out = self.embed_batch(&[doc.to_string()])?;
        out.pop().ok_or_else(|| anyhow!("embedder returned empty output"))
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_document(query)
    }
}

pub struct Qwen3Embedder {
    model: Qwen3TextEmbedding,
    dim: usize,
    cache: Mutex<HashMap<[u8; 32], Vec<f32>>>,
}

impl Qwen3Embedder {
    pub fn try_new(cache_dir: impl AsRef<Path>, output_dim: usize) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&cache_dir)?;
        let api = ApiBuilder::new()
            .with_cache_dir(cache_dir)
            .with_progress(false)
            .build()
            .context("initialize hf-hub API client")?;

        let gguf_path = api
            .model(QWEN3_GGUF_REPO.to_string())
            .get(QWEN3_GGUF_FILE)
            .with_context(|| format!("fetch {QWEN3_GGUF_REPO}/{QWEN3_GGUF_FILE}"))?;
        let tok_path = api
            .model(QWEN3_TOKENIZER_REPO.to_string())
            .get("tokenizer.json")
            .with_context(|| format!("fetch {QWEN3_TOKENIZER_REPO}/tokenizer.json"))?;

        let model = Qwen3TextEmbedding::from_gguf(&gguf_path, &tok_path, &Device::Cpu, 512)
            .context("load Qwen3-Embedding-0.6B-Q8_0 GGUF")?
            .with_output_dim(output_dim)
            .with_context(|| format!("set Matryoshka output_dim={output_dim}"))?;

        Ok(Self {
            model,
            dim: output_dim,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn format_query_instruction(query: &str) -> String {
        format!("Instruct: {QUERY_INSTRUCT}\nQuery:{query}")
    }
}

impl Embedder for Qwen3Embedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let keys: Vec<[u8; 32]> = texts.iter().map(|t| *blake3::hash(t.as_bytes()).as_bytes()).collect();
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut missing_idx = Vec::new();
        let mut missing_texts = Vec::new();
        {
            let guard = self.cache.lock().unwrap();
            for (i, key) in keys.iter().enumerate() {
                if let Some(cached) = guard.get(key) {
                    results[i] = Some(cached.clone());
                } else {
                    missing_idx.push(i);
                    missing_texts.push(texts[i].as_str());
                }
            }
        }
        if !missing_texts.is_empty() {
            let computed = self.model.embed(&missing_texts).context("Qwen3TextEmbedding embed_batch")?;
            let mut guard = self.cache.lock().unwrap();
            if guard.len() + computed.len() > EMBED_CACHE_CAP {
                guard.clear();
            }
            for (idx, vec) in missing_idx.into_iter().zip(computed) {
                guard.insert(keys[idx], vec.clone());
                results[idx] = Some(vec);
            }
        }
        results.into_iter().map(|v| v.ok_or_else(|| anyhow!("missing embedding slot"))).collect()
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_document(&Self::format_query_instruction(query))
    }
}
