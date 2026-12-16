#[cfg(unix)]
use crate::ragd::{SharedEmbedder, ragd_lock_path, ragd_socket_path};
use crate::{embedder::{Embedder, NomicVlEmbedder, swap_dir_atomic}, rag::RagStore, setup::models_dir, vl_embedder::{QWEN3_VL_GGUF_FILE, QWEN3_VL_MMPROJ_FILE, Qwen3VlEmbedder}};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{fs, io::{self, IsTerminal, Write}, path::{Path, PathBuf}};
use tempfile::Builder as TempBuilder;
use walkdir::{DirEntry, WalkDir};

pub const EMBEDDER_MANIFEST_FILE: &str = "embedder.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbedderBackend { Qwen3Vl2b, NomicVlV15 }
impl EmbedderBackend {
    pub fn label(self) -> &'static str { match self { Self::Qwen3Vl2b => "Qwen3-VL-Embedding-2B (GPU: ~1.5 GB warm / 0 MB idle)", Self::NomicVlV15 => "nomic-embed-vision-v1.5 + text-v1.5 (CPU: ~310 MB)" } }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedderManifest { pub backend: EmbedderBackend, pub dim: usize }
impl EmbedderManifest {
    pub fn path(mdir: &Path) -> PathBuf { mdir.join(EMBEDDER_MANIFEST_FILE) }
    pub fn load(mdir: &Path) -> Option<Self> { fs::read_to_string(Self::path(mdir)).ok().and_then(|s| serde_json::from_str(&s).ok()) }
    pub fn save(&self, mdir: &Path) -> Result<()> { crate::fs_util::atomic_write(Self::path(mdir), serde_json::to_string_pretty(self)?) }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedderMismatch { pub installed: EmbedderBackend, pub recommended: EmbedderBackend, pub llama_server_ready: bool, pub message: String }

pub fn hardware_has_gpu() -> bool { cfg!(all(target_os = "macos", target_arch = "aarch64")) || which::which("nvidia-smi").is_ok() }
pub fn preferred_embedder_for_hardware_in(mdir: &Path) -> EmbedderBackend { if hardware_has_gpu() && Qwen3VlEmbedder::find_binary_in(Some(mdir)).is_some() { EmbedderBackend::Qwen3Vl2b } else { EmbedderBackend::NomicVlV15 } }
pub fn detect_hardware_mismatch(mdir: &Path) -> Option<EmbedderMismatch> { detect_hardware_mismatch_for(EmbedderManifest::load(mdir)?.backend, hardware_has_gpu(), Qwen3VlEmbedder::find_binary_in(Some(mdir)).is_some()) }
pub fn detect_hardware_mismatch_for(installed: EmbedderBackend, gpu_avail: bool, llama_server_ready: bool) -> Option<EmbedderMismatch> {
    let (recommended, msg) = match (installed, gpu_avail) {
        (EmbedderBackend::NomicVlV15, true) => (EmbedderBackend::Qwen3Vl2b, if llama_server_ready {
            "GPU detected while CPU embedder (nomic-embed-vision-v1.5 + text-v1.5) is installed. Replace with Qwen3-VL-Embedding-2B (~1.5 GB warm, 0 MB idle) and re-index RAG?"
        } else { "GPU detected while CPU embedder (nomic-embed-vision-v1.5 + text-v1.5) is installed. Install `llama-server` to upgrade to Qwen3-VL-Embedding-2B." }),
        (EmbedderBackend::Qwen3Vl2b, false) => (EmbedderBackend::NomicVlV15,
            "No GPU detected while Qwen3-VL-Embedding-2B is installed. Replace with lightweight CPU multimodal embedder (nomic-embed-vision-v1.5 + text-v1.5, ~310 MB) and re-index RAG?"),
        _ => return None,
    };
    Some(EmbedderMismatch { installed, recommended, llama_server_ready, message: msg.into() })
}

fn dir_any(root: &Path, depth: usize, pred: impl Fn(&DirEntry) -> bool) -> bool {
    root.is_dir() && WalkDir::new(root).max_depth(depth).follow_links(false).into_iter().flatten().any(|e| pred(&e))
}
pub fn is_embedder_installed(mdir: &Path) -> bool {
    match EmbedderManifest::load(mdir).map(|m| m.backend) {
        Some(EmbedderBackend::Qwen3Vl2b) => dir_any(mdir, 5, |e| e.file_name().to_str() == Some(QWEN3_VL_GGUF_FILE)) && dir_any(mdir, 5, |e| e.file_name().to_str() == Some(QWEN3_VL_MMPROJ_FILE)),
        Some(EmbedderBackend::NomicVlV15) => dir_any(mdir, 5, |e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) == Some("onnx")),
        None => false,
    }
}
fn open_backend(backend: EmbedderBackend, mdir: &Path, dim: usize, preload_vision: bool) -> Result<Box<dyn Embedder>> {
    match backend {
        EmbedderBackend::Qwen3Vl2b => Ok(Box::new(Qwen3VlEmbedder::try_new(mdir, dim)?)),
        EmbedderBackend::NomicVlV15 => { let n = NomicVlEmbedder::try_new(mdir, dim)?; if preload_vision { n.ensure_vision_downloaded()?; } Ok(Box::new(n)) }
    }
}
pub fn open_configured_embedder(mdir: &Path, dim: usize) -> Result<Box<dyn Embedder>> {
    if let Some(m) = EmbedderManifest::load(mdir) { return open_backend(m.backend, mdir, dim, false); }
    install_single_embedder(mdir, preferred_embedder_for_hardware_in(mdir), dim)
}
pub fn install_single_embedder(mdir: &Path, backend: EmbedderBackend, dim: usize) -> Result<Box<dyn Embedder>> {
    let parent = mdir.parent().unwrap_or(mdir); fs::create_dir_all(parent)?;
    let staging = TempBuilder::new().prefix(".models-staging-").tempdir_in(parent)?;
    let probe = open_backend(backend, staging.path(), dim, true)?;
    EmbedderManifest { backend, dim }.save(staging.path())?; drop(probe);
    let staged = staging.keep();
    if let Err(e) = swap_dir_atomic(&staged, mdir, ".models-backup") { let _ = fs::remove_dir_all(&staged); return Err(e); }
    open_backend(backend, mdir, dim, false)
}

pub fn replace_embedder_and_reindex(data_dir: &Path, target: EmbedderBackend, dim: usize) -> Result<usize> {
    #[cfg(unix)]
    {
        let _ = SharedEmbedder::shutdown_socket(&ragd_socket_path(data_dir));
        let lock_path = ragd_lock_path(data_dir);
        if lock_path.exists() {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while std::time::Instant::now() < deadline {
                if let Ok(f) = fs::OpenOptions::new().read(true).write(true).open(&lock_path) && f.try_lock().is_ok() { let _ = f.unlock(); break; }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
    }
    let emb = install_single_embedder(&models_dir(data_dir), target, dim)?;
    let db = data_dir.join("rag.db");
    if !db.is_file() { return Ok(0); }
    RagStore::open_with_index_path(&db, data_dir.join("rag.usearch"), emb.dim())?.reindex_all(emb.as_ref(), data_dir)
}

pub fn prompt_hardware_embedder_mismatch(data_dir: &Path, dim: usize) {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() { return; }
    let Some(m) = detect_hardware_mismatch(&models_dir(data_dir)) else { return; };
    let f = crate::banner::CliFmt::stderr();
    if m.recommended == EmbedderBackend::Qwen3Vl2b && !m.llama_server_ready { eprintln!("  {}{}◆{} {}{}{}", f.accent, f.bold, f.reset, f.yellow, m.message, f.reset); return; }
    eprint!("  {}{}▲{} {}{}{} {}[y/N]:{} ", f.yellow, f.bold, f.reset, f.text, m.message, f.reset, f.dim, f.reset);
    let _ = io::stderr().flush();
    let mut ans = String::new();
    if io::stdin().read_line(&mut ans).is_ok() && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        eprintln!("  {}◆{} {}Replacing embedder with {} and re-indexing RAG...{}", f.accent, f.reset, f.dim, m.recommended.label(), f.reset);
        match replace_embedder_and_reindex(data_dir, m.recommended, dim) {
            Ok(n) => eprintln!("  {}{}✓{} {}Switched to {} (re-indexed {n} RAG records).{}", f.green, f.bold, f.reset, f.text, m.recommended.label(), f.reset),
            Err(e) => f.err(format!("Embedder switch failed: {e}")),
        }
    }
}
