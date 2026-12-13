use crate::config::UserSettings;
use crate::embedder::{DEFAULT_EMBED_DIM, Embedder, default_model_cache_dir};
use crate::embedder_policy::open_configured_embedder;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

pub const DEFAULT_RAGD_IDLE_SECS: u64 = 300;
#[cfg(unix)]
const MAX_RAGD_LINE_BYTES: u64 = 16 * 1024 * 1024;

pub fn ragd_socket_path(data_dir: &Path) -> PathBuf { data_dir.join("run").join("ragd.sock") }
pub fn ragd_lock_path(data_dir: &Path) -> PathBuf { data_dir.join("run").join("ragd.lock") }

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum RagdReq {
    Ping,
    Embed { texts: Vec<String> },
    EmbedMmDoc { text: String, images: Vec<String> },
    EmbedMmQuery { query: String, images: Vec<String> },
    Shutdown,
}

#[derive(Serialize, Deserialize)]
struct RagdResp {
    ok: bool,
    #[serde(default)] dim: usize,
    #[serde(default)] vecs: Vec<Vec<f32>>,
    #[serde(default)] error: Option<String>,
}

/// Runs the shared single-instance Unix-domain-socket embedding daemon for `data_dir`.
/// Exits cleanly after `idle_secs` of inactivity so idle RAM returns to 0 MB.
#[cfg(unix)]
pub fn run_ragd_server(data_dir: &Path, model_dir: &Path, dim: usize, idle_secs: u64) -> Result<()> {
    let run_dir = data_dir.join("run");
    fs::create_dir_all(&run_dir)?;
    let lock_file = fs::OpenOptions::new()
        .create(true).read(true).write(true).truncate(false)
        .open(ragd_lock_path(data_dir))?;
    if lock_file.try_lock().is_err() {
        return Ok(());
    }
    let embedder = open_configured_embedder(model_dir, dim)?;
    let sock_path = ragd_socket_path(data_dir);
    serve_embedder_on_socket(&sock_path, embedder.as_ref(), Duration::from_secs(idle_secs))?;
    drop(lock_file);
    Ok(())
}

#[cfg(not(unix))]
pub fn run_ragd_server(_data_dir: &Path, _model_dir: &Path, _dim: usize, _idle_secs: u64) -> Result<()> {
    Ok(())
}

/// Core evented UDS NDJSON request loop using `tokio::net::UnixListener` + `tokio::time::timeout`
/// (0% idle CPU instead of busy polling, bounded request line size, clean idle shutdown).
#[cfg(unix)]
pub fn serve_embedder_on_socket(sock_path: &Path, embedder: &dyn Embedder, idle_timeout: Duration) -> Result<()> {
    if let Some(p) = sock_path.parent() { fs::create_dir_all(p)?; }
    let _ = fs::remove_file(sock_path);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().context("build ragd runtime")?;
    let res = rt.block_on(async {
        let listener = tokio::net::UnixListener::bind(sock_path).with_context(|| format!("bind {}", sock_path.display()))?;
        let _ = fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600));
        loop {
            match tokio::time::timeout(idle_timeout, listener.accept()).await {
                Ok(Ok((stream, _))) => {
                    if handle_conn_async(stream, embedder).await {
                        break Ok(());
                    }
                }
                Ok(Err(e)) => break Err(e.into()),
                Err(_) => break Ok(()), // idle timeout reached
            }
        }
    });
    let _ = fs::remove_file(sock_path);
    res
}

#[cfg(unix)]
async fn handle_conn_async(stream: tokio::net::UnixStream, embedder: &dyn Embedder) -> bool {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
    let (rd, mut wr) = stream.into_split();
    let mut reader = AsyncBufReader::new(rd.take(MAX_RAGD_LINE_BYTES));
    let mut line = String::new();
    let read_ok = tokio::time::timeout(Duration::from_secs(30), reader.read_line(&mut line)).await;
    if !matches!(read_ok, Ok(Ok(n)) if n > 0) || line.trim().is_empty() {
        return false;
    }
    let (resp, shutdown) = match serde_json::from_str::<RagdReq>(line.trim()) {
        Ok(RagdReq::Ping) => (RagdResp { ok: true, dim: embedder.dim(), vecs: vec![], error: None }, false),
        Ok(RagdReq::Shutdown) => (RagdResp { ok: true, dim: embedder.dim(), vecs: vec![], error: None }, true),
        Ok(RagdReq::Embed { texts }) => match embedder.embed_batch(&texts) {
            Ok(vecs) => (RagdResp { ok: true, dim: embedder.dim(), vecs, error: None }, false),
            Err(e) => (RagdResp { ok: false, dim: embedder.dim(), vecs: vec![], error: Some(e.to_string()) }, false),
        },
        Ok(RagdReq::EmbedMmDoc { text, images }) => match embedder.embed_multimodal_document(&text, &images) {
            Ok(v) => (RagdResp { ok: true, dim: embedder.dim(), vecs: vec![v], error: None }, false),
            Err(e) => (RagdResp { ok: false, dim: embedder.dim(), vecs: vec![], error: Some(e.to_string()) }, false),
        },
        Ok(RagdReq::EmbedMmQuery { query, images }) => match embedder.embed_multimodal_query(&query, &images) {
            Ok(v) => (RagdResp { ok: true, dim: embedder.dim(), vecs: vec![v], error: None }, false),
            Err(e) => (RagdResp { ok: false, dim: embedder.dim(), vecs: vec![], error: Some(e.to_string()) }, false),
        },
        Err(e) => (RagdResp { ok: false, dim: embedder.dim(), vecs: vec![], error: Some(e.to_string()) }, false),
    };
    if let Ok(mut wire) = serde_json::to_vec(&resp) {
        wire.push(b'\n');
        let _ = tokio::time::timeout(Duration::from_secs(30), wr.write_all(&wire)).await;
    }
    shutdown
}

/// Multi-instance embedder backed by the shared lazy `mochi ragd` Unix-domain-socket daemon,
/// with transparent in-process fallback when UDS daemon spawning is unavailable.
pub struct SharedEmbedder {
    sock_path: PathBuf,
    model_dir: PathBuf,
    dim: usize,
    allow_spawn: bool,
    fallback: OnceLock<Box<dyn Embedder>>,
}

impl SharedEmbedder {
    pub fn default_shared(dim: usize) -> Self {
        let data_dir = UserSettings::data_dir();
        Self {
            sock_path: ragd_socket_path(&data_dir),
            model_dir: default_model_cache_dir(),
            dim: DEFAULT_EMBED_DIM.min(dim.max(32)),
            allow_spawn: true,
            fallback: OnceLock::new(),
        }
    }

    pub fn for_socket(sock_path: PathBuf, dim: usize) -> Self {
        Self { sock_path, model_dir: default_model_cache_dir(), dim, allow_spawn: false, fallback: OnceLock::new() }
    }

    #[cfg(unix)]
    fn rpc(&self, req: &RagdReq) -> Result<RagdResp> {
        let mut stream = UnixStream::connect(&self.sock_path)?;
        stream.set_read_timeout(Some(Duration::from_secs(60)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut wire = serde_json::to_vec(req)?;
        wire.push(b'\n');
        stream.write_all(&wire)?;
        let mut line = String::new();
        BufReader::new(stream.take(MAX_RAGD_LINE_BYTES)).read_line(&mut line)?;
        let resp: RagdResp = serde_json::from_str(line.trim()).context("parse ragd response")?;
        if !resp.ok { return Err(anyhow!("{}", resp.error.unwrap_or_else(|| "ragd error".into()))); }
        Ok(resp)
    }

    #[cfg(unix)]
    fn ensure_daemon(&self) -> bool {
        if self.rpc(&RagdReq::Ping).is_ok() { return true; }
        if !self.allow_spawn { return false; }
        let Ok(exe) = std::env::current_exe() else { return false; };
        let name = exe.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !name.starts_with("mochi") { return false; }
        let idle = std::env::var("MOCHI_RAGD_IDLE_SECS").ok().unwrap_or_else(|| DEFAULT_RAGD_IDLE_SECS.to_string());
        let mut child = match std::process::Command::new(exe)
            .args(["ragd", "--dim", &self.dim.to_string(), "--idle-secs", &idle])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return false,
        };
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if self.rpc(&RagdReq::Ping).is_ok() { return true; }
            if child.try_wait().ok().flatten().is_some() {
                // Daemon exited (either crashed or lost lock race to an already-starting peer) — check Ping once more.
                return self.rpc(&RagdReq::Ping).is_ok();
            }
            std::thread::sleep(Duration::from_millis(80));
        }
        false
    }

    #[cfg(unix)]
    pub fn shutdown_socket(sock_path: &Path) -> bool {
        Self::for_socket(sock_path.to_path_buf(), DEFAULT_EMBED_DIM).rpc(&RagdReq::Shutdown).is_ok()
    }
    fn local_fallback(&self) -> Result<&dyn Embedder> {
        if let Some(e) = self.fallback.get() { return Ok(e.as_ref()); }
        let built = open_configured_embedder(&self.model_dir, self.dim)?;
        let _ = self.fallback.set(built);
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

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_multimodal_query(query, &[])
    }

    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        #[cfg(unix)]
        if self.ensure_daemon()
            && let Ok(mut resp) = self.rpc(&RagdReq::EmbedMmDoc { text: text.to_string(), images: image_b64s.to_vec() })
            && let Some(v) = resp.vecs.pop()
        { return Ok(v); }
        self.local_fallback()?.embed_multimodal_document(text, image_b64s)
    }

    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        #[cfg(unix)]
        if self.ensure_daemon()
            && let Ok(mut resp) = self.rpc(&RagdReq::EmbedMmQuery { query: query.to_string(), images: image_b64s.to_vec() })
            && let Some(v) = resp.vecs.pop()
        { return Ok(v); }
        self.local_fallback()?.embed_multimodal_query(query, image_b64s)
    }
}
