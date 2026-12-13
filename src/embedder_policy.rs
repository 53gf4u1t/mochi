use crate::embedder::{Embedder, NomicVlEmbedder};
use crate::rag::RagStore;
use crate::ragd::{SharedEmbedder, ragd_lock_path, ragd_socket_path};
use crate::setup::models_dir;
use crate::vl_embedder::{QWEN3_VL_GGUF_FILE, QWEN3_VL_MMPROJ_FILE, Qwen3VlEmbedder};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tempfile::Builder as TempBuilder;
use walkdir::WalkDir;

pub const EMBEDDER_MANIFEST_FILE: &str = "embedder.json";

/// Strictly ONE local multimodal embedder backend is installed per machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbedderBackend {
    /// GPU tier (Apple Silicon Metal / NVIDIA CUDA): `Qwen3-VL-Embedding-2B` Q4_K_M + mmproj-Q8_0 via `llama-server` (~1.5 GB warm, 0 MB idle).
    Qwen3Vl2b,
    /// CPU-only tier: `nomic-embed-vision-v1.5` + `nomic-embed-text-v1.5` INT8 ONNX (~310 MB, pure Rust/fastembed).
    NomicVlV15,
}

impl EmbedderBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen3Vl2b => "Qwen3-VL-Embedding-2B (GPU: ~1.5 GB warm / 0 MB idle)",
            Self::NomicVlV15 => "nomic-embed-vision-v1.5 + text-v1.5 (CPU: ~310 MB)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedderManifest {
    pub backend: EmbedderBackend,
    pub dim: usize,
}

impl EmbedderManifest {
    pub fn path(mdir: &Path) -> PathBuf { mdir.join(EMBEDDER_MANIFEST_FILE) }
    pub fn load(mdir: &Path) -> Option<Self> {
        fs::read_to_string(Self::path(mdir)).ok().and_then(|s| serde_json::from_str(&s).ok())
    }
    pub fn save(&self, mdir: &Path) -> Result<()> { crate::fs_util::atomic_write(Self::path(mdir), serde_json::to_string_pretty(self)?) }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedderMismatch {
    pub installed: EmbedderBackend,
    pub recommended: EmbedderBackend,
    pub llama_server_ready: bool,
    pub message: String,
}

pub fn hardware_has_gpu() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64")) || which::which("nvidia-smi").is_ok()
}

pub fn preferred_embedder_for_hardware() -> EmbedderBackend {
    preferred_embedder_for_hardware_in(&models_dir(&crate::config::UserSettings::data_dir()))
}

pub fn preferred_embedder_for_hardware_in(mdir: &Path) -> EmbedderBackend {
    if hardware_has_gpu() && Qwen3VlEmbedder::find_binary_in(Some(mdir)).is_some() {
        EmbedderBackend::Qwen3Vl2b
    } else {
        EmbedderBackend::NomicVlV15
    }
}

pub fn detect_hardware_mismatch(mdir: &Path) -> Option<EmbedderMismatch> {
    let cur = EmbedderManifest::load(mdir)?;
    detect_hardware_mismatch_for(cur.backend, hardware_has_gpu(), Qwen3VlEmbedder::find_binary_in(Some(mdir)).is_some())
}

pub fn detect_hardware_mismatch_for(
    installed: EmbedderBackend,
    gpu_avail: bool,
    llama_server_ready: bool,
) -> Option<EmbedderMismatch> {
    match (installed, gpu_avail) {
        (EmbedderBackend::NomicVlV15, true) => Some(EmbedderMismatch {
            installed,
            recommended: EmbedderBackend::Qwen3Vl2b,
            llama_server_ready,
            message: if llama_server_ready {
                "GPU detected while CPU embedder (nomic-embed-vision-v1.5 + text-v1.5) is installed. Replace with Qwen3-VL-Embedding-2B (~1.5 GB warm, 0 MB idle) and re-index RAG?".into()
            } else {
                "GPU detected while CPU embedder (nomic-embed-vision-v1.5 + text-v1.5) is installed. Install `llama-server` to upgrade to Qwen3-VL-Embedding-2B.".into()
            },
        }),
        (EmbedderBackend::Qwen3Vl2b, false) => Some(EmbedderMismatch {
            installed,
            recommended: EmbedderBackend::NomicVlV15,
            llama_server_ready,
            message: "No GPU detected while Qwen3-VL-Embedding-2B is installed. Replace with lightweight CPU multimodal embedder (nomic-embed-vision-v1.5 + text-v1.5, ~310 MB) and re-index RAG?".into(),
        }),
        _ => None,
    }
}

pub fn wipe_models_dir(mdir: &Path) -> Result<()> {
    if !mdir.is_dir() { return Ok(()); }
    for ent in fs::read_dir(mdir)? {
        let p = ent?.path();
        if p.is_dir() { fs::remove_dir_all(&p)?; } else { fs::remove_file(&p)?; }
    }
    Ok(())
}

fn dir_has_name(root: &Path, filename: &str, depth: usize) -> bool {
    root.is_dir() && WalkDir::new(root).max_depth(depth).follow_links(false).into_iter().flatten()
        .any(|e| e.file_name().to_str() == Some(filename))
}

fn dir_has_ext(root: &Path, ext: &str, depth: usize) -> bool {
    root.is_dir() && WalkDir::new(root).max_depth(depth).follow_links(false).into_iter().flatten()
        .any(|e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) == Some(ext))
}

pub fn is_embedder_installed(mdir: &Path) -> bool {
    match EmbedderManifest::load(mdir).map(|m| m.backend) {
        Some(EmbedderBackend::Qwen3Vl2b) => dir_has_name(mdir, QWEN3_VL_GGUF_FILE, 5) && dir_has_name(mdir, QWEN3_VL_MMPROJ_FILE, 5),
        Some(EmbedderBackend::NomicVlV15) => dir_has_ext(mdir, "onnx", 5),
        None => false,
    }
}

/// Loads strictly ONE embedder per machine according to `<models_dir>/embedder.json`.
/// Never downloads a second embedder; initializes the hardware-matched backend once if unset.
pub fn open_configured_embedder(mdir: &Path, dim: usize) -> Result<Box<dyn Embedder>> {
    if let Some(manifest) = EmbedderManifest::load(mdir) {
        return match manifest.backend {
            EmbedderBackend::Qwen3Vl2b => Ok(Box::new(Qwen3VlEmbedder::try_new(mdir, dim)?)),
            EmbedderBackend::NomicVlV15 => Ok(Box::new(NomicVlEmbedder::try_new(mdir, dim)?)),
        };
    }
    install_single_embedder(mdir, preferred_embedder_for_hardware_in(mdir), dim)
}

/// Enforces the single-embedder invariant safely: stages the new backend in a sibling temp dir
/// FIRST so download/init failure never wipes an existing working model, then swaps atomically.
pub fn install_single_embedder(mdir: &Path, backend: EmbedderBackend, dim: usize) -> Result<Box<dyn Embedder>> {
    let parent = mdir.parent().unwrap_or(mdir);
    fs::create_dir_all(parent)?;
    let staging = TempBuilder::new().prefix(".models-staging-").tempdir_in(parent)?;
    let staging_path = staging.path().to_path_buf();
    let _probe_emb: Box<dyn Embedder> = match backend {
        EmbedderBackend::Qwen3Vl2b => Box::new(Qwen3VlEmbedder::try_new(&staging_path, dim)?),
        EmbedderBackend::NomicVlV15 => {
            let n = NomicVlEmbedder::try_new(&staging_path, dim)?;
            n.ensure_vision_downloaded()?;
            Box::new(n)
        }
    };
    EmbedderManifest { backend, dim }.save(&staging_path)?;
    // Drop the staged handle (stops any temp llama-server) before moving directory into final path.
    drop(_probe_emb);

    let backup = parent.join(format!(".models-backup-{}", std::process::id()));
    let _ = fs::remove_dir_all(&backup);
    let had_old = mdir.exists();
    if had_old {
        fs::rename(mdir, &backup)?;
    }
    let staged_kept = staging.keep();
    if let Err(e) = fs::rename(&staged_kept, mdir) {
        let _ = fs::remove_dir_all(&staged_kept);
        if had_old { let _ = fs::rename(&backup, mdir); }
        return Err(e.into());
    }
    if had_old { let _ = fs::remove_dir_all(&backup); }

    match backend {
        EmbedderBackend::Qwen3Vl2b => Ok(Box::new(Qwen3VlEmbedder::try_new(mdir, dim)?)),
        EmbedderBackend::NomicVlV15 => Ok(Box::new(NomicVlEmbedder::try_new(mdir, dim)?)),
    }
}

pub fn replace_embedder_and_reindex(data_dir: &Path, target: EmbedderBackend, dim: usize) -> Result<usize> {
    #[cfg(unix)]
    {
        let _ = SharedEmbedder::shutdown_socket(&ragd_socket_path(data_dir));
        // Wait briefly for the previous ragd process to release its lock and exit cleanly.
        let lock_path = ragd_lock_path(data_dir);
        if lock_path.exists() {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if let Ok(f) = fs::OpenOptions::new().read(true).write(true).open(&lock_path)
                    && f.try_lock().is_ok()
                {
                    let _ = f.unlock();
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    let emb = install_single_embedder(&models_dir(data_dir), target, dim)?;
    let db = data_dir.join("rag.db");
    if !db.is_file() { return Ok(0); }
    let mut store = RagStore::open_with_index_path(&db, data_dir.join("rag.usearch"), emb.dim())?;
    store.reindex_all(emb.as_ref(), data_dir)
}

/// Checks on EVERY interactive startup whether hardware mismatches the installed embedder and offers replacement.
pub fn prompt_hardware_embedder_mismatch(data_dir: &Path, dim: usize) {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() { return; }
    let Some(m) = detect_hardware_mismatch(&models_dir(data_dir)) else { return; };
    let f = crate::banner::CliFmt::stderr();
    if m.recommended == EmbedderBackend::Qwen3Vl2b && !m.llama_server_ready {
        eprintln!("  {}{}◆{} {}{}{}", f.accent, f.bold, f.reset, f.yellow, m.message, f.reset);
        return;
    }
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
