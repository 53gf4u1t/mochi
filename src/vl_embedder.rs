use crate::config::UserSettings;
use crate::embedder::{Embedder, format_vl_query_instruction, l2_normalize};
use crate::fs_util::{download_to_file_sync, extract_tgz_safely, shared_blocking_http};
use anyhow::{Context, Result, anyhow};
use hashlink::LruCache;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::Builder as TempBuilder;
use walkdir::WalkDir;

pub const QWEN3_VL_GGUF_REPO: &str = "Rizwan313/Qwen3-VL-Embedding-2B-GGUF";
pub const QWEN3_VL_GGUF_FILE: &str = "qwen3-vl-embedding-2b-Q4_K_M.gguf";
pub const QWEN3_VL_MMPROJ_FILE: &str = "mmproj-Q8_0.gguf";
pub const LLAMA_CPP_RELEASE_TAG: &str = "b13171";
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
    /// Locates `llama-server` in Mochi's self-contained `<resources>/llama/` directory, on `PATH`,
    /// or in standard Homebrew locations (zero Homebrew requirement).
    pub fn find_binary_in(models_dir: Option<&Path>) -> Option<PathBuf> {
        let mut search_dirs = Vec::new();
        if let Some(m) = models_dir {
            search_dirs.push(m.parent().unwrap_or(m).join("llama"));
        }
        search_dirs.push(crate::setup::resources_dir(&UserSettings::data_dir()).join("llama"));
        for dir in search_dirs {
            if let Some(p) = find_llama_server_in_dir(&dir) {
                return Some(p);
            }
        }
        if let Ok(p) = which::which("llama-server") {
            return Some(p);
        }
        #[cfg(target_os = "macos")]
        for cand in ["/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server"] {
            let p = PathBuf::from(cand);
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }

    pub fn find_binary() -> Option<PathBuf> { Self::find_binary_in(None) }

    /// Returns true if `llama-server` is installed (managed in `<resources>/llama/` or on PATH).
    pub fn binary_available() -> bool { Self::find_binary().is_some() }

    /// Downloads the official prebuilt `llama-server` release from `ggml-org/llama.cpp` directly
    /// into `<resources>/llama/` (zero Homebrew or external package manager required).
    pub fn ensure_llama_server(models_dir: &Path) -> Result<PathBuf> {
        if let Some(existing) = Self::find_binary_in(Some(models_dir)) {
            return Ok(existing);
        }
        let asset = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => format!("llama-{LLAMA_CPP_RELEASE_TAG}-bin-macos-arm64.tar.gz"),
            ("linux", "x86_64") => format!("llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            ("linux", "aarch64") => format!("llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-13.5-arm64.tar.gz"),
            (os, arch) => anyhow::bail!("no prebuilt GPU llama-server release for {os}/{arch}"),
        };
        let resources_dir = models_dir.parent().unwrap_or(models_dir);
        fs::create_dir_all(resources_dir)?;
        let llama_dir = resources_dir.join("llama");
        let staging = TempBuilder::new().prefix(".llama-staging-").tempdir_in(resources_dir)?;
        let tgz = staging.path().join(&asset);
        let url = format!("https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/{asset}");
        download_to_file_sync(&url, &tgz, None).with_context(|| format!("download {asset}"))?;
        let extract_dir = staging.path().join("out");
        fs::create_dir_all(&extract_dir)?;
        extract_tgz_safely(&tgz, &extract_dir, 1024 * 1024 * 1024, keep_llama_runtime_entry)
            .with_context(|| format!("extract {asset}"))?;
        let staged_bin = find_llama_server_in_dir(&extract_dir)
            .ok_or_else(|| anyhow!("{asset} did not contain llama-server"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&staged_bin, fs::Permissions::from_mode(0o755));
        }
        let backup = resources_dir.join(format!(".llama-backup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&backup);
        let had_prev = llama_dir.exists();
        if had_prev {
            fs::rename(&llama_dir, &backup).context("stage previous llama runtime")?;
        }
        if let Err(e) = fs::rename(&extract_dir, &llama_dir) {
            if had_prev { let _ = fs::rename(&backup, &llama_dir); }
            return Err(e).context("commit llama-server runtime");
        }
        if had_prev { let _ = fs::remove_dir_all(&backup); }
        find_llama_server_in_dir(&llama_dir)
            .ok_or_else(|| anyhow!("committed llama runtime missing llama-server"))
    }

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
        let bin = Self::find_binary_in(Some(cache_dir.as_ref()))
            .ok_or_else(|| anyhow!("`llama-server` not found for Qwen3-VL-Embedding-2B"))?;
        let (model_path, mmproj_path) = ensure_vl_gguf_files(cache_dir.as_ref())?;
        let listener = TcpListener::bind("127.0.0.1:0").context("pick free localhost port")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let args = Self::build_server_args(&model_path, &mmproj_path, port);
        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(target_os = "linux")]
        if let Some(lib_dir) = bin.parent() {
            let cur = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let next = if cur.is_empty() { lib_dir.display().to_string() } else { format!("{}:{cur}", lib_dir.display()) };
            cmd.env("LD_LIBRARY_PATH", next);
        }
        let child = cmd
            .spawn()
            .with_context(|| format!("spawn {} for Qwen3-VL-Embedding-2B", bin.display()))?;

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

fn keep_llama_runtime_entry(rel: &Path) -> bool {
    let Some(name) = rel.file_name().and_then(|s| s.to_str()) else { return false; };
    name == "llama-server"
        || name.ends_with(".dylib")
        || name.ends_with(".metallib")
        || name.ends_with(".so")
        || name.contains(".so.")
}

fn find_llama_server_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() { return None; }
    WalkDir::new(dir)
        .max_depth(3)
        .follow_links(false)
        .into_iter()
        .flatten()
        .find(|e| e.file_type().is_file() && e.file_name().to_str() == Some("llama-server"))
        .map(|e| e.into_path())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_filter_keeps_server_and_shared_libs_only() {
        assert!(keep_llama_runtime_entry(Path::new("llama-b13171/llama-server")));
        assert!(keep_llama_runtime_entry(Path::new("llama-b13171/libggml-metal.0.dylib")));
        assert!(keep_llama_runtime_entry(Path::new("llama-b13171/libllama.so.0")));
        assert!(keep_llama_runtime_entry(Path::new("llama-b13171/ggml-metal.metallib")));
        assert!(!keep_llama_runtime_entry(Path::new("llama-b13171/llama-cli")));
        assert!(!keep_llama_runtime_entry(Path::new("llama-b13171/llama-bench")));
    }

    #[test]
    #[ignore = "downloads official llama.cpp release (~16 MB) into a temp dir and executes --version"]
    fn live_ensure_llama_server_downloads_and_executes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mdir = dir.path().join("resources/models");
        let bin = Qwen3VlEmbedder::ensure_llama_server(&mdir)?;
        assert!(bin.is_file());
        let out = Command::new(&bin).arg("--version").output()?;
        assert!(out.status.success(), "llama-server --version failed: {}", String::from_utf8_lossy(&out.stderr));
        Ok(())
    }
}
