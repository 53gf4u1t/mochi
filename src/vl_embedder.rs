use crate::{config::UserSettings, embedder::{Embedder, embed_cache_key, format_vl_query_instruction, l2_normalize, swap_dir_atomic}, fs_util::{download_to_file_sync, extract_tgz_safely, shared_blocking_http}};
use anyhow::{Context, Result, anyhow};
use hashlink::LruCache;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::{fs, net::TcpListener, path::{Path, PathBuf}, process::{Child, Command, Stdio}, time::{Duration, Instant}};
use tempfile::Builder as TempBuilder;
use walkdir::WalkDir;

pub const QWEN3_VL_GGUF_REPO: &str = "Rizwan313/Qwen3-VL-Embedding-2B-GGUF";
pub const QWEN3_VL_GGUF_FILE: &str = "qwen3-vl-embedding-2b-Q4_K_M.gguf";
pub const QWEN3_VL_MMPROJ_FILE: &str = "mmproj-Q8_0.gguf";
pub const LLAMA_CPP_RELEASE_TAG: &str = "b13171";
const VL_CACHE_CAP: usize = 256;

pub struct Qwen3VlEmbedder { host_port: String, dim: usize, child: Mutex<Option<Child>>, cache: Mutex<LruCache<[u8; 32], Vec<f32>>> }

impl Qwen3VlEmbedder {
    pub fn find_binary_in(models_dir: Option<&Path>) -> Option<PathBuf> {
        let dirs = models_dir.map(|m| m.parent().unwrap_or(m).join("llama")).into_iter().chain(std::iter::once(crate::setup::resources_dir(&UserSettings::data_dir()).join("llama")));
        for dir in dirs { if let Some(p) = find_llama_server_in_dir(&dir) { return Some(p); } }
        if let Ok(p) = which::which("llama-server") { return Some(p); }
        #[cfg(target_os = "macos")]
        if let Some(p) = ["/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server"].into_iter().map(PathBuf::from).find(|p| p.is_file()) { return Some(p); }
        None
    }
    pub fn ensure_llama_server(models_dir: &Path) -> Result<PathBuf> {
        if let Some(existing) = Self::find_binary_in(Some(models_dir)) { return Ok(existing); }
        let suffix = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => "macos-arm64", ("linux", "x86_64") => "ubuntu-cuda-12.8-x64", ("linux", "aarch64") => "ubuntu-cuda-13.5-arm64",
            (os, arch) => anyhow::bail!("no prebuilt GPU llama-server release for {os}/{arch}"),
        };
        let (asset, res_dir) = (format!("llama-{LLAMA_CPP_RELEASE_TAG}-bin-{suffix}.tar.gz"), models_dir.parent().unwrap_or(models_dir));
        fs::create_dir_all(res_dir)?;
        let (llama_dir, staging) = (res_dir.join("llama"), TempBuilder::new().prefix(".llama-staging-").tempdir_in(res_dir)?);
        let (tgz, extract_dir) = (staging.path().join(&asset), staging.path().join("out"));
        download_to_file_sync(&format!("https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/{asset}"), &tgz, None, 256 * 1024 * 1024).with_context(|| format!("download {asset}"))?;
        fs::create_dir_all(&extract_dir)?;
        extract_tgz_safely(&tgz, &extract_dir, 1024 * 1024 * 1024, keep_llama_runtime_entry).with_context(|| format!("extract {asset}"))?;
        let staged_bin = find_llama_server_in_dir(&extract_dir).ok_or_else(|| anyhow!("{asset} did not contain llama-server"))?;
        #[cfg(unix)]
        { use std::os::unix::fs::PermissionsExt; let _ = fs::set_permissions(&staged_bin, fs::Permissions::from_mode(0o755)); }
        swap_dir_atomic(&extract_dir, &llama_dir, ".llama-backup").context("commit llama-server runtime")?;
        find_llama_server_in_dir(&llama_dir).ok_or_else(|| anyhow!("committed llama runtime missing llama-server"))
    }
    pub fn build_server_args(model_gguf: &Path, mmproj_gguf: &Path, port: u16) -> Vec<String> {
        let (m, mm, p) = (model_gguf.display().to_string(), mmproj_gguf.display().to_string(), port.to_string());
        ["--model", &m, "--mmproj", &mm, "--embedding", "--pooling", "last", "--host", "127.0.0.1", "--port", &p, "--ctx-size", "2048", "--batch-size", "2048", "--ubatch-size", "512", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on", "--image-max-tokens", "256", "--no-warmup"].into_iter().map(String::from).collect()
    }
    pub fn try_new(cache_dir: impl AsRef<Path>, output_dim: usize) -> Result<Self> {
        let bin = Self::find_binary_in(Some(cache_dir.as_ref())).ok_or_else(|| anyhow!("`llama-server` not found for Qwen3-VL-Embedding-2B"))?;
        let (model_path, mmproj_path) = ensure_vl_gguf_files(cache_dir.as_ref())?;
        let port = TcpListener::bind("127.0.0.1:0").context("pick free localhost port")?.local_addr()?.port();
        let mut cmd = Command::new(&bin);
        cmd.args(Self::build_server_args(&model_path, &mmproj_path, port)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            cmd.process_group(0);
        }
        #[cfg(target_os = "linux")]
        if let Some(lib_dir) = bin.parent() {
            let cur = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", if cur.is_empty() { lib_dir.display().to_string() } else { format!("{}:{cur}", lib_dir.display()) });
        }
        let child = cmd.spawn().with_context(|| format!("spawn {} for Qwen3-VL-Embedding-2B", bin.display()))?;
        let me = Self { host_port: format!("127.0.0.1:{port}"), dim: output_dim, child: Mutex::new(Some(child)), cache: Mutex::new(LruCache::new(VL_CACHE_CAP)) };
        me.wait_ready(Duration::from_secs(60))?; Ok(me)
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_endpoint(host_port: impl Into<String>, output_dim: usize) -> Self { Self { host_port: host_port.into(), dim: output_dim, child: Mutex::new(None), cache: Mutex::new(LruCache::new(VL_CACHE_CAP)) } }
    fn wait_ready(&self, timeout: Duration) -> Result<()> {
        let (deadline, url) = (Instant::now() + timeout, format!("http://{}/health", self.host_port));
        let health_http: ureq::Agent = ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(2))).timeout_recv_body(Some(Duration::from_secs(3))).build().into();
        while Instant::now() < deadline {
            if let Some(c) = self.child.lock().as_mut() && let Ok(Some(st)) = c.try_wait() {
                use std::io::Read as _;
                let mut err_buf = Vec::new();
                if let Some(err) = c.stderr.take() { let _ = err.take(4096).read_to_end(&mut err_buf); }
                anyhow::bail!("llama-server exited early ({st}): {}", String::from_utf8_lossy(&err_buf).trim());
            }
            if health_http.get(&url).call().is_ok_and(|r| r.status().as_u16() == 200) { return Ok(()); }
            std::thread::sleep(Duration::from_millis(120));
        }
        anyhow::bail!("timed out waiting for Qwen3-VL llama-server on {}", self.host_port)
    }
    fn embed_one(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        use std::io::Read;
        let key = embed_cache_key(text, image_b64s);
        if let Some(hit) = self.cache.lock().get(&key).cloned() { return Ok(hit); }
        let url = format!("http://{}/embedding", self.host_port);
        let payload = serde_json::to_string(&build_embedding_payload(text, image_b64s)).context("serialize llama-server /embedding payload")?;
        let resp = shared_blocking_http().post(&url).header("Content-Type", "application/json").send(payload).with_context(|| format!("POST {url}"))?;
        let status = resp.status().as_u16();
        let mut buf = Vec::with_capacity(4096);
        let max_b = 4 * 1024 * 1024usize;
        resp.into_body().into_reader().take((max_b + 1) as u64).read_to_end(&mut buf).context("read llama-server /embedding body")?;
        if buf.len() > max_b { anyhow::bail!("llama-server /embedding response exceeded {max_b} byte limit"); }
        let raw = String::from_utf8_lossy(&buf);
        if !(200..300).contains(&status) { anyhow::bail!("llama-server /embedding HTTP {status}: {}", raw.chars().take(400).collect::<String>()); }
        let mut vec = parse_embedding_response(&serde_json::from_str::<Value>(&raw).context("parse llama-server /embedding JSON")?)?;
        vec.truncate(self.dim); l2_normalize(&mut vec); self.cache.lock().insert(key, vec.clone()); Ok(vec)
    }
}

impl Drop for Qwen3VlEmbedder { fn drop(&mut self) { if let Some(mut c) = self.child.lock().take() { let _ = c.kill(); let _ = c.wait(); } } }
impl Embedder for Qwen3VlEmbedder {
    fn dim(&self) -> usize { self.dim }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> { texts.iter().map(|t| self.embed_one(t, &[])).collect() }
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> { self.embed_one(&format_vl_query_instruction(query), &[]) }
    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> { self.embed_one(text, image_b64s) }
    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> { self.embed_one(&format_vl_query_instruction(query), image_b64s) }
}

fn keep_llama_runtime_entry(rel: &Path) -> bool { rel.file_name().and_then(|s| s.to_str()).is_some_and(|n| n == "llama-server" || n.ends_with(".dylib") || n.ends_with(".metallib") || n.ends_with(".so") || n.contains(".so.")) }
fn find_llama_server_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() { return None; }
    WalkDir::new(dir).max_depth(3).follow_links(false).into_iter().flatten().find(|e| e.file_type().is_file() && e.file_name().to_str() == Some("llama-server")).map(|e| e.into_path())
}
pub fn ensure_vl_gguf_files(cache_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(cache_dir)?;
    let tok = std::env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty());
    let fetch = |file: &str| -> Result<PathBuf> {
        let dest = cache_dir.join(file);
        if dest.exists() && fs::metadata(&dest).is_ok_and(|m| m.len() > 0) { return Ok(dest); }
        download_to_file_sync(&format!("https://huggingface.co/{QWEN3_VL_GGUF_REPO}/resolve/main/{file}"), &dest, tok.as_deref(), 8 * 1024 * 1024 * 1024)?; Ok(dest)
    };
    Ok((fetch(QWEN3_VL_GGUF_FILE)?, fetch(QWEN3_VL_MMPROJ_FILE)?))
}
pub fn build_embedding_payload(text: &str, image_b64s: &[String]) -> Value {
    if image_b64s.is_empty() { return json!({ "content": text }); }
    let markers = vec!["(__media__)"; image_b64s.len()].join(" ");
    json!({ "content": { "prompt_string": if text.trim().is_empty() { markers } else { format!("{markers}\n{text}") }, "multimodal_data": image_b64s } })
}
pub fn parse_embedding_response(val: &Value) -> Result<Vec<f32>> {
    let arr = val.as_array().and_then(|a| a.first()).and_then(|o| o.get("embedding")).or_else(|| val.get("embedding")).or_else(|| val.get("data").and_then(|d| d.as_array()).and_then(|a| a.first()).and_then(|o| o.get("embedding"))).ok_or_else(|| anyhow!("unexpected /embedding response shape: {val}"))?;
    let inner = arr.as_array().and_then(|a| a.first().and_then(|v| v.as_array())).or_else(|| arr.as_array()).ok_or_else(|| anyhow!("embedding field is not an array"))?;
    let out: Vec<f32> = inner.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
    if out.is_empty() { anyhow::bail!("empty embedding vector returned by llama-server"); } Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runtime_filter_keeps_server_and_shared_libs_only() {
        for p in ["llama-b13171/llama-server", "llama-b13171/libggml-metal.0.dylib", "llama-b13171/libllama.so.0", "llama-b13171/ggml-metal.metallib"] { assert!(keep_llama_runtime_entry(Path::new(p))); }
        for p in ["llama-b13171/llama-cli", "llama-b13171/llama-bench"] { assert!(!keep_llama_runtime_entry(Path::new(p))); }
    }
    #[test]
    #[ignore = "downloads official llama.cpp release (~16 MB) into a temp dir and executes --version"]
    fn live_ensure_llama_server_downloads_and_executes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bin = Qwen3VlEmbedder::ensure_llama_server(&dir.path().join("resources/models"))?;
        assert!(bin.is_file());
        let out = Command::new(&bin).arg("--version").output()?;
        assert!(out.status.success(), "llama-server --version failed: {}", String::from_utf8_lossy(&out.stderr));
        Ok(())
    }
}
