use crate::embedder::{Embedder, NomicVlEmbedder};
use crate::rag::RagStore;
use crate::ragd::{SharedEmbedder, ragd_socket_path};
use crate::setup::{find_in_path, models_dir};
use crate::vl_embedder::{QWEN3_VL_GGUF_FILE, QWEN3_VL_MMPROJ_FILE, Qwen3VlEmbedder};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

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
    pub fn save(&self, mdir: &Path) -> Result<()> {
        fs::create_dir_all(mdir)?;
        let p = Self::path(mdir);
        let tmp = p.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, &p)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedderMismatch {
    pub installed: EmbedderBackend,
    pub recommended: EmbedderBackend,
    pub llama_server_ready: bool,
    pub message: String,
}

pub fn hardware_has_gpu() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64")) || find_in_path("nvidia-smi")
}

pub fn preferred_embedder_for_hardware() -> EmbedderBackend {
    if hardware_has_gpu() && Qwen3VlEmbedder::binary_available() {
        EmbedderBackend::Qwen3Vl2b
    } else {
        EmbedderBackend::NomicVlV15
    }
}

pub fn detect_hardware_mismatch(mdir: &Path) -> Option<EmbedderMismatch> {
    let cur = EmbedderManifest::load(mdir)?;
    detect_hardware_mismatch_for(cur.backend, hardware_has_gpu(), Qwen3VlEmbedder::binary_available())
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
    if depth == 0 || !root.is_dir() { return false; }
    fs::read_dir(root).into_iter().flatten().flatten().any(|ent| {
        let p = ent.path();
        (p.file_name().and_then(|s| s.to_str()) == Some(filename) && p.exists())
            || (p.is_dir() && dir_has_name(&p, filename, depth - 1))
    })
}

fn dir_has_ext(root: &Path, ext: &str, depth: usize) -> bool {
    if depth == 0 || !root.is_dir() { return false; }
    fs::read_dir(root).into_iter().flatten().flatten().any(|ent| {
        let p = ent.path();
        (p.is_file() && p.extension().and_then(|s| s.to_str()) == Some(ext))
            || (p.is_dir() && dir_has_ext(&p, ext, depth - 1))
    })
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
    install_single_embedder(mdir, preferred_embedder_for_hardware(), dim)
}

/// Enforces the single-embedder invariant: wipes `mdir`, downloads ONLY `backend`, writes `embedder.json`.
pub fn install_single_embedder(mdir: &Path, backend: EmbedderBackend, dim: usize) -> Result<Box<dyn Embedder>> {
    wipe_models_dir(mdir)?;
    let emb: Box<dyn Embedder> = match backend {
        EmbedderBackend::Qwen3Vl2b => Box::new(Qwen3VlEmbedder::try_new(mdir, dim)?),
        EmbedderBackend::NomicVlV15 => {
            let n = NomicVlEmbedder::try_new(mdir, dim)?;
            n.ensure_vision_downloaded()?;
            Box::new(n)
        }
    };
    EmbedderManifest { backend, dim }.save(mdir)?;
    Ok(emb)
}

pub fn replace_embedder_and_reindex(data_dir: &Path, target: EmbedderBackend, dim: usize) -> Result<usize> {
    #[cfg(unix)]
    let _ = SharedEmbedder::shutdown_socket(&ragd_socket_path(data_dir));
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
    if m.recommended == EmbedderBackend::Qwen3Vl2b && !m.llama_server_ready {
        eprintln!("[mochi] {}", m.message);
        return;
    }
    eprint!("[mochi] {} [y/N]: ", m.message);
    let _ = io::stderr().flush();
    let mut ans = String::new();
    if io::stdin().read_line(&mut ans).is_ok() && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        eprintln!("[mochi] Replacing embedder with {} and re-indexing RAG...", m.recommended.label());
        match replace_embedder_and_reindex(data_dir, m.recommended, dim) {
            Ok(n) => eprintln!("[mochi] Switched to {} (re-indexed {n} RAG records).", m.recommended.label()),
            Err(e) => eprintln!("[mochi] Embedder switch failed: {e}"),
        }
    }
}
