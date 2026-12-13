use crate::embedder::{Embedder, format_vl_query_instruction, l2_normalize};
use crate::fs_util::{download_to_file_sync, shared_blocking_http};
use anyhow::{Context, Result, anyhow};
use hashlink::LruCache;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const QWEN3_VL_GGUF_REPO: &str = "Rizwan313/Qwen3-VL-Embedding-2B-GGUF";
pub const QWEN3_VL_GGUF_FILE: &str = "qwen3-vl-embedding-2b-Q4_K_M.gguf";
pub const QWEN3_VL_MMPROJ_FILE: &str = "mmproj-Q8_0.gguf";
const VL_CACHE_CAP: usize = 256;

/// Native multimodal text+image embedder powered by `Qwen3-VL-Embedding-2B` (`Q4_K_M` + `mmproj-Q8_0`)
/// running through a RAM-optimized local `llama-server --embedding` subprocess (shared by `mochi ragd`).
pub struct Qwen3VlEmbedder {
    host_port: String,
    dim: usize,
    child: Mutex<Option<Child>>,
    cache: Mutex<LruCache<[u8; 32], Vec<f32>>>,
}

impl Qwen3VlEmbedder {
    /// Returns true if `llama-server` is installed on PATH.
    pub fn binary_available() -> bool { which::which("llama-server").is_ok() }

    /// Builds the RAM-optimized `llama-server` argument vector for `Qwen3-VL-Embedding-2B`.
    /// Keeps total active footprint ~1.5 GB (~1.03 GB Q4_K_M + ~421 MB mmproj-Q8_0 + ~24 MB Q8 KV cache).
    pub fn build_server_args(model_gguf: &Path, mmproj_gguf: &Path, port: u16) -> Vec<String> {
        vec![
            "--model".into(), model_gguf.display().to_string(),
            "--mmproj".into(), mmproj_gguf.display().to_string(),
            "--embedding".into(), "--pooling".into(), "last".into(),
            "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string(),
            "--ctx-size".into(), "2048".into(),
            "--batch-size".into(), "2048".into(), "--ubatch-size".into(), "512".into(),
            "--parallel".into(), "1".into(),
            "--cache-type-k".into(), "q8_0".into(), "--cache-type-v".into(), "q8_0".into(),
            "--flash-attn".into(), "on".into(),
            "--image-max-tokens".into(), "256".into(),
            "--no-warmup".into(),
        ]
    }

    /// Downloads `Q4_K_M` + `mmproj-Q8_0` GGUFs into `cache_dir` (if missing) and starts the local server.
    pub fn try_new(cache_dir: impl AsRef<Path>, output_dim: usize) -> Result<Self> {
        if !Self::binary_available() {
            anyhow::bail!("`llama-server` not found on PATH for Qwen3-VL-Embedding-2B");
        }
        let (model_path, mmproj_path) = ensure_vl_gguf_files(cache_dir.as_ref())?;
        let listener = TcpListener::bind("127.0.0.1:0").context("pick free localhost port")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let args = Self::build_server_args(&model_path, &mmproj_path, port);
        let child = Command::new("llama-server")
            .args(&args)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
            .spawn()
            .context("spawn llama-server for Qwen3-VL-Embedding-2B")?;

        let host_port = format!("127.0.0.1:{port}");
        let me = Self {
            host_port, dim: output_dim,
            child: Mutex::new(Some(child)),
            cache: Mutex::new(LruCache::new(VL_CACHE_CAP)),
        };
        me.wait_ready(Duration::from_secs(60))?;
        Ok(me)
    }

    /// Connects directly to an already-running `llama-server` / mock HTTP endpoint (used by tests & external servers).
    pub fn for_endpoint(host_port: impl Into<String>, output_dim: usize) -> Self {
        Self {
            host_port: host_port.into(), dim: output_dim,
            child: Mutex::new(None),
            cache: Mutex::new(LruCache::new(VL_CACHE_CAP)),
        }
    }

    fn wait_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let url = format!("http://{}/health", self.host_port);
        while Instant::now() < deadline {
            if let Some(c) = self.child.lock().as_mut()
                && let Ok(Some(st)) = c.try_wait()
            {
                anyhow::bail!("llama-server exited early ({st})");
            }
            if shared_blocking_http().get(&url).call().is_ok_and(|r| r.status().as_u16() == 200) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        anyhow::bail!("timed out waiting for Qwen3-VL llama-server on {}", self.host_port)
    }

    fn embed_one(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        let mut h = blake3::Hasher::new();
        h.update(text.as_bytes());
        for img in image_b64s { h.update(&[0u8]); h.update(img.as_bytes()); }
        let key = *h.finalize().as_bytes();
        if let Some(hit) = self.cache.lock().get(&key).cloned() {
            return Ok(hit);
        }
        let body = build_embedding_payload(text, image_b64s);
        let url = format!("http://{}/embedding", self.host_port);
        let mut resp = shared_blocking_http()
            .post(&url)
            .header("Content-Type", "application/json")
            .send_json(&body)
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status().as_u16();
        let raw = resp.body_mut().read_to_string().context("read llama-server /embedding body")?;
        if !(200..300).contains(&status) {
            anyhow::bail!("llama-server /embedding HTTP {status}: {}", raw.chars().take(400).collect::<String>());
        }
        let val: Value = serde_json::from_str(&raw).context("parse llama-server /embedding JSON")?;
        let mut vec = parse_embedding_response(&val)?;
        if vec.len() > self.dim { vec.truncate(self.dim); }
        l2_normalize(&mut vec);
        self.cache.lock().insert(key, vec.clone());
        Ok(vec)
    }
}

impl Drop for Qwen3VlEmbedder {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.lock().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Embedder for Qwen3VlEmbedder {
    fn dim(&self) -> usize { self.dim }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed_one(t, &[])).collect()
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_one(&format_vl_query_instruction(query), &[])
    }

    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        self.embed_one(text, image_b64s)
    }

    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        self.embed_one(&format_vl_query_instruction(query), image_b64s)
    }
}

pub fn ensure_vl_gguf_files(cache_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(cache_dir)?;
    let model = download_hf_file(cache_dir, QWEN3_VL_GGUF_REPO, QWEN3_VL_GGUF_FILE)?;
    let mmproj = download_hf_file(cache_dir, QWEN3_VL_GGUF_REPO, QWEN3_VL_MMPROJ_FILE)?;
    Ok((model, mmproj))
}

fn download_hf_file(cache_dir: &Path, repo: &str, file: &str) -> Result<PathBuf> {
    let dest = cache_dir.join(file);
    if dest.exists() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) { return Ok(dest); }
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    let tok = std::env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty());
    download_to_file_sync(&url, &dest, tok.as_deref())?;
    Ok(dest)
}

/// Builds llama.cpp native `/embedding` payload: plain string for text-only, or
/// `{"content": {"prompt_string": "... (__media__) ...", "multimodal_data": [...]}}` when images are present.
pub fn build_embedding_payload(text: &str, image_b64s: &[String]) -> Value {
    if image_b64s.is_empty() { return json!({ "content": text }); }
    let markers = vec!["(__media__)"; image_b64s.len()].join(" ");
    let prompt_string = if text.trim().is_empty() { markers } else { format!("{markers}\n{text}") };
    json!({ "content": { "prompt_string": prompt_string, "multimodal_data": image_b64s } })
}

/// Parses both llama.cpp `/embedding` response shapes (`[{"embedding": [[...]]}]`, `{"embedding": [...]}` or OpenAI `{"data": [{"embedding": [...]}]}`).
pub fn parse_embedding_response(val: &Value) -> Result<Vec<f32>> {
    let arr = val.as_array().and_then(|a| a.first()).and_then(|o| o.get("embedding"))
        .or_else(|| val.get("embedding"))
        .or_else(|| val.get("data").and_then(|d| d.as_array()).and_then(|a| a.first()).and_then(|o| o.get("embedding")))
        .ok_or_else(|| anyhow!("unexpected /embedding response shape: {val}"))?;
    let inner = arr.as_array().and_then(|a| a.first().and_then(|v| v.as_array())).or_else(|| arr.as_array())
        .ok_or_else(|| anyhow!("embedding field is not an array"))?;
    let out: Vec<f32> = inner.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
    if out.is_empty() { anyhow::bail!("empty embedding vector returned by llama-server"); }
    Ok(out)
}
