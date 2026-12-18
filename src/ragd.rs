use crate::{config::UserSettings, embedder::{DEFAULT_EMBED_DIM, Embedder, default_model_cache_dir}, embedder_policy::open_configured_embedder};
#[cfg(unix)]
use anyhow::Context;
use anyhow::{Result, anyhow};
#[cfg(unix)]
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::{fs, io::{BufRead, BufReader, Read, Write}, os::unix::{fs::PermissionsExt, net::UnixStream}, time::{Duration, Instant}};
use std::{path::{Path, PathBuf}, sync::OnceLock};

pub const DEFAULT_RAGD_IDLE_SECS: u64 = 300;
#[cfg(unix)]
const MAX_RAGD_LINE_BYTES: u64 = 16 * 1024 * 1024;
pub fn ragd_socket_path(data_dir: &Path) -> PathBuf { data_dir.join("run").join("ragd.sock") }
pub fn ragd_lock_path(data_dir: &Path) -> PathBuf { data_dir.join("run").join("ragd.lock") }

#[cfg(unix)]
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum RagdReq { Ping, Embed { texts: Vec<String> }, EmbedMmDoc { text: String, images: Vec<String> }, EmbedMmQuery { query: String, images: Vec<String> }, Shutdown }
#[cfg(unix)]
#[derive(Serialize, Deserialize)]
struct RagdResp { ok: bool, #[serde(default)] dim: usize, #[serde(default)] vecs: Vec<Vec<f32>>, #[serde(default)] error: Option<String> }

#[cfg(unix)]
pub fn run_ragd_server(data_dir: &Path, model_dir: &Path, dim: usize, idle_secs: u64) -> Result<()> {
    fs::create_dir_all(data_dir.join("run"))?;
    let lock = fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(ragd_lock_path(data_dir))?;
    if lock.try_lock().is_err() { return Ok(()); }
    let embedder = open_configured_embedder(model_dir, dim)?;
    serve_embedder_on_socket(&ragd_socket_path(data_dir), embedder.as_ref(), Duration::from_secs(idle_secs))?;
    drop(lock); Ok(())
}
#[cfg(not(unix))]
pub fn run_ragd_server(_data_dir: &Path, _model_dir: &Path, _dim: usize, _idle_secs: u64) -> Result<()> { Ok(()) }

#[cfg(unix)]
pub fn serve_embedder_on_socket(sock_path: &Path, embedder: &dyn Embedder, idle_timeout: Duration) -> Result<()> {
    if let Some(p) = sock_path.parent() {
        fs::create_dir_all(p)?;
        fs::set_permissions(p, fs::Permissions::from_mode(0o700))?;
    }
    let _ = fs::remove_file(sock_path);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().context("build ragd runtime")?;
    let res = rt.block_on(async {
        let listener = tokio::net::UnixListener::bind(sock_path).with_context(|| format!("bind {}", sock_path.display()))?;
        fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600))?;
        loop {
            match tokio::time::timeout(idle_timeout, listener.accept()).await {
                Ok(Ok((stream, _))) => if handle_conn_async(stream, embedder).await { break Ok(()); },
                Ok(Err(e)) => break Err(e.into()), Err(_) => break Ok(()),
            }
        }
    });
    let _ = fs::remove_file(sock_path); res
}
#[cfg(unix)]
async fn handle_conn_async(stream: tokio::net::UnixStream, embedder: &dyn Embedder) -> bool {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
    let ((rd, mut wr), mut line) = (stream.into_split(), String::new());
    let read_ok = tokio::time::timeout(Duration::from_secs(30), AsyncBufReader::new(rd.take(MAX_RAGD_LINE_BYTES)).read_line(&mut line)).await;
    if !matches!(read_ok, Ok(Ok(n)) if n > 0) || line.trim().is_empty() { return false; }
    let dim = embedder.dim();
    let (res, shutdown) = match serde_json::from_str::<RagdReq>(line.trim()) {
        Ok(RagdReq::Ping) => (Ok(vec![]), false), Ok(RagdReq::Shutdown) => (Ok(vec![]), true),
        Ok(RagdReq::Embed { texts }) => (embedder.embed_batch(&texts), false),
        Ok(RagdReq::EmbedMmDoc { text, images }) => (embedder.embed_multimodal_document(&text, &images).map(|v| vec![v]), false),
        Ok(RagdReq::EmbedMmQuery { query, images }) => (embedder.embed_multimodal_query(&query, &images).map(|v| vec![v]), false),
        Err(e) => (Err(e.into()), false),
    };
    let resp = match res { Ok(vecs) => RagdResp { ok: true, dim, vecs, error: None }, Err(e) => RagdResp { ok: false, dim, vecs: vec![], error: Some(e.to_string()) } };
    if let Ok(mut wire) = serde_json::to_vec(&resp) { wire.push(b'\n'); let _ = tokio::time::timeout(Duration::from_secs(30), wr.write_all(&wire)).await; }
    shutdown
}

pub struct SharedEmbedder { #[cfg_attr(not(unix), allow(dead_code))] sock_path: PathBuf, model_dir: PathBuf, dim: usize, #[cfg_attr(not(unix), allow(dead_code))] allow_spawn: bool, fallback: OnceLock<Box<dyn Embedder>> }
impl SharedEmbedder {
    pub fn default_shared(dim: usize) -> Self { Self { sock_path: ragd_socket_path(&UserSettings::data_dir()), model_dir: default_model_cache_dir(), dim: DEFAULT_EMBED_DIM.min(dim.max(32)), allow_spawn: true, fallback: OnceLock::new() } }
    pub fn for_socket(sock_path: PathBuf, dim: usize) -> Self { Self { sock_path, model_dir: default_model_cache_dir(), dim, allow_spawn: false, fallback: OnceLock::new() } }
    #[cfg(unix)]
    fn rpc(&self, req: &RagdReq) -> Result<RagdResp> {
        let mut stream = UnixStream::connect(&self.sock_path)?;
        stream.set_read_timeout(Some(Duration::from_secs(60)))?; stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut wire = serde_json::to_vec(req)?; wire.push(b'\n'); stream.write_all(&wire)?;
        let mut line = String::new(); BufReader::new(stream.take(MAX_RAGD_LINE_BYTES)).read_line(&mut line)?;
        let resp: RagdResp = serde_json::from_str(line.trim()).context("parse ragd response")?;
        if !resp.ok { return Err(anyhow!("{}", resp.error.unwrap_or_else(|| "ragd error".into()))); }
        Ok(resp)
    }
    #[cfg(unix)]
    fn ensure_daemon(&self) -> bool {
        if self.rpc(&RagdReq::Ping).is_ok() { return true; }
        if !self.allow_spawn { return false; }
        let Ok(exe) = std::env::current_exe() else { return false; };
        if !exe.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with("mochi")) { return false; }
        let idle = std::env::var("MOCHI_RAGD_IDLE_SECS").unwrap_or_else(|_| DEFAULT_RAGD_IDLE_SECS.to_string());
        let Ok(mut child) = std::process::Command::new(exe).args(["ragd", "--dim", &self.dim.to_string(), "--idle-secs", &idle]).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).spawn() else { return false; };
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if self.rpc(&RagdReq::Ping).is_ok() { return true; }
            if child.try_wait().ok().flatten().is_some() { return self.rpc(&RagdReq::Ping).is_ok(); }
            std::thread::sleep(Duration::from_millis(80));
        }
        let _ = child.kill();
        let _ = child.wait();
        false
    }
    #[cfg(unix)]
    fn rpc_one(&self, req: &RagdReq) -> Option<Vec<f32>> { if self.ensure_daemon() { self.rpc(req).ok()?.vecs.pop() } else { None } }
    #[cfg(unix)]
    pub fn shutdown_socket(sock_path: &Path) -> bool { Self::for_socket(sock_path.to_path_buf(), DEFAULT_EMBED_DIM).rpc(&RagdReq::Shutdown).is_ok() }
    fn local_fallback(&self) -> Result<&dyn Embedder> {
        if let Some(e) = self.fallback.get() { return Ok(e.as_ref()); }
        let _ = self.fallback.set(open_configured_embedder(&self.model_dir, self.dim)?);
        self.fallback.get().map(|b| b.as_ref()).ok_or_else(|| anyhow!("local embedder init failed"))
    }
}

impl Embedder for SharedEmbedder {
    fn dim(&self) -> usize { self.dim }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() { return Ok(Vec::new()); }
        #[cfg(unix)]
        if self.ensure_daemon() && let Ok(resp) = self.rpc(&RagdReq::Embed { texts: texts.to_vec() }) { return Ok(resp.vecs); }
        self.local_fallback()?.embed_batch(texts)
    }
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> { self.embed_multimodal_query(query, &[]) }
    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        #[cfg(unix)]
        if let Some(v) = self.rpc_one(&RagdReq::EmbedMmDoc { text: text.to_string(), images: image_b64s.to_vec() }) { return Ok(v); }
        self.local_fallback()?.embed_multimodal_document(text, image_b64s)
    }
    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        #[cfg(unix)]
        if let Some(v) = self.rpc_one(&RagdReq::EmbedMmQuery { query: query.to_string(), images: image_b64s.to_vec() }) { return Ok(v); }
        self.local_fallback()?.embed_multimodal_query(query, image_b64s)
    }
}
