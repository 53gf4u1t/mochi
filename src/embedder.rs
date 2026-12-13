use crate::media::decode_base64;
use anyhow::{Context, Result, anyhow};
use fastembed::{EmbeddingModel, ImageEmbedding, ImageEmbeddingModel, ImageInitOptions, TextEmbedding, TextInitOptions};
use flate2::read::GzDecoder;
use hashlink::LruCache;
use parking_lot::Mutex;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

pub const DEFAULT_EMBED_DIM: usize = 256;
const EMBED_CACHE_CAP: usize = 256;
const VL_QUERY_INSTRUCT: &str =
    "Given a user preference or taste rubric, retrieve previously verified user decisions on the same topic";

pub fn default_model_cache_dir() -> PathBuf {
    if let Ok(v) = std::env::var("MOCHI_MODELS_DIR") && !v.trim().is_empty() { return PathBuf::from(v); }
    crate::setup::models_dir(&crate::config::UserSettings::data_dir())
}

pub fn format_vl_query_instruction(query: &str) -> String { format!("Instruct: {VL_QUERY_INSTRUCT}\nQuery:{query}") }

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON { for x in vec.iter_mut() { *x /= norm; } }
}

/// Matryoshka-slices each vector to `dim`, L2-normalizes each, averages them, and L2-normalizes the fused vector.
pub fn fuse_normalized_vectors(vecs: &[Vec<f32>], dim: usize) -> Result<Vec<f32>> {
    if vecs.is_empty() { return Err(anyhow!("cannot fuse empty vector list")); }
    let out_dim = dim.min(vecs[0].len());
    let mut acc = vec![0.0_f32; out_dim];
    for raw in vecs {
        let mut v = raw[..out_dim.min(raw.len())].to_vec();
        l2_normalize(&mut v);
        for (a, x) in acc.iter_mut().zip(v.iter()) { *a += x; }
    }
    l2_normalize(&mut acc);
    Ok(acc)
}

pub fn quantize_i8(vec: &[f32]) -> Vec<i8> {
    let max_abs = vec.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    if max_abs <= f32::EPSILON { return vec![0_i8; vec.len()]; }
    let scale = 127.0 / max_abs;
    vec.iter().map(|&x| (x * scale).round().clamp(-127.0, 127.0) as i8).collect()
}

pub fn i8_to_bytes(vec: &[i8]) -> Vec<u8> { bytemuck::cast_slice::<i8, u8>(vec).to_vec() }
pub fn bytes_to_i8(bytes: &[u8]) -> Vec<i8> { bytemuck::cast_slice::<u8, i8>(bytes).to_vec() }

pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_document(&self, doc: &str) -> Result<Vec<f32>> {
        self.embed_batch(&[doc.to_string()])?.pop().ok_or_else(|| anyhow!("embedder returned empty output"))
    }
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> { self.embed_document(query) }
    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        let _ = image_b64s;
        self.embed_document(text)
    }
    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        let _ = image_b64s;
        self.embed_query(query)
    }
}

/// CPU-friendly natively multimodal embedder (`nomic-embed-text-v1.5` INT8 + lazy `nomic-embed-vision-v1.5`, ~310 MB total).
pub struct NomicVlEmbedder {
    cache_dir: PathBuf,
    dim: usize,
    text: Mutex<TextEmbedding>,
    vision: Mutex<Option<ImageEmbedding>>,
    cache: Mutex<LruCache<[u8; 32], Vec<f32>>>,
}

impl NomicVlEmbedder {
    pub fn try_new(cache_dir: impl AsRef<Path>, output_dim: usize) -> Result<Self> {
        let cache_dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&cache_dir)?;
        ensure_onnxruntime_dylib(&cache_dir)?;
        let text = TextEmbedding::try_new(
            TextInitOptions::new(EmbeddingModel::NomicEmbedTextV15Q)
                .with_cache_dir(cache_dir.clone())
                .with_show_download_progress(false),
        ).context("load nomic-embed-text-v1.5 INT8 ONNX")?;
        Ok(Self {
            cache_dir, dim: output_dim,
            text: Mutex::new(text),
            vision: Mutex::new(None),
            cache: Mutex::new(LruCache::new(EMBED_CACHE_CAP)),
        })
    }

    pub fn ensure_vision_downloaded(&self) -> Result<()> {
        let mut guard = self.vision.lock();
        if guard.is_none() {
            let v = ImageEmbedding::try_new(
                ImageInitOptions::new(ImageEmbeddingModel::NomicEmbedVisionV15)
                    .with_cache_dir(self.cache_dir.clone())
                    .with_show_download_progress(false),
            ).context("load nomic-embed-vision-v1.5 ONNX")?;
            *guard = Some(v);
        }
        Ok(())
    }

    fn embed_text_prefixed(&self, prefixed: &[String]) -> Result<Vec<Vec<f32>>> {
        let raw = self.text.lock().embed(prefixed, None).context("nomic text embed")?;
        raw.into_iter().map(|v| fuse_normalized_vectors(&[v], self.dim)).collect()
    }

    fn embed_mm(&self, prefixed_text: &str, image_b64s: &[String]) -> Result<Vec<f32>> {
        let mut h = blake3::Hasher::new();
        h.update(prefixed_text.as_bytes());
        for img in image_b64s { h.update(&[0u8]); h.update(img.as_bytes()); }
        let key = *h.finalize().as_bytes();
        if let Some(hit) = self.cache.lock().get(&key).cloned() { return Ok(hit); }

        let mut parts = Vec::new();
        if !prefixed_text.trim().is_empty() {
            parts.push(self.embed_text_prefixed(&[prefixed_text.to_string()])?.pop().ok_or_else(|| anyhow!("empty text embed"))?);
        }
        let decoded: Vec<Vec<u8>> = image_b64s.iter().filter_map(|b| decode_base64(b)).collect();
        if !decoded.is_empty() {
            self.ensure_vision_downloaded()?;
            let slices: Vec<&[u8]> = decoded.iter().map(|v| v.as_slice()).collect();
            let mut guard = self.vision.lock();
            let img_vecs = guard.as_mut().unwrap().embed_bytes(&slices, None).context("nomic vision embed")?;
            parts.extend(img_vecs);
        }
        let fused = fuse_normalized_vectors(&parts, self.dim)?;
        self.cache.lock().insert(key, fused.clone());
        Ok(fused)
    }
}

impl Embedder for NomicVlEmbedder {
    fn dim(&self) -> usize { self.dim }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() { return Ok(Vec::new()); }
        let prefixed: Vec<String> = texts.iter().map(|t| if t.starts_with("search_") { t.clone() } else { format!("search_document: {t}") }).collect();
        self.embed_text_prefixed(&prefixed)
    }
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> { self.embed_mm(&format!("search_query: {query}"), &[]) }
    fn embed_multimodal_document(&self, text: &str, image_b64s: &[String]) -> Result<Vec<f32>> { self.embed_mm(&format!("search_document: {text}"), image_b64s) }
    fn embed_multimodal_query(&self, query: &str, image_b64s: &[String]) -> Result<Vec<f32>> { self.embed_mm(&format!("search_query: {query}"), image_b64s) }
}

const ORT_VERSION: &str = "1.24.4";

/// Lazily locates or downloads the matching ONNX Runtime shared library (`v1.24.4`) into
/// `<resources>/ort/` and initializes `ort` directly via `ort::init_from` (zero unsafe `set_var`,
/// zero external `tar` binary).
pub fn ensure_onnxruntime_dylib(models_cache_dir: &Path) -> Result<PathBuf> {
    if let Ok(existing) = std::env::var("ORT_DYLIB_PATH") && !existing.trim().is_empty() && Path::new(&existing).is_file() {
        let p = PathBuf::from(existing);
        let _ = ort::init_from(&p).map(|b| b.build());
        return Ok(p);
    }
    let ort_dir = models_cache_dir.parent().unwrap_or(models_cache_dir).join("ort");
    let lib_name = if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
    if let Some(found) = find_ort_lib(&ort_dir, lib_name) {
        let _ = ort::init_from(&found).map(|b| b.build());
        return Ok(found);
    }
    fs::create_dir_all(&ort_dir)?;
    let plat = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "osx-arm64",
        ("linux", "x86_64") => "linux-x64",
        ("linux", "aarch64") => "linux-aarch64",
        (os, arch) => anyhow::bail!("unsupported platform {os}/{arch} for automatic ONNX Runtime download; set ORT_DYLIB_PATH manually"),
    };
    let url = format!("https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-{plat}-{ORT_VERSION}.tgz");
    let tgz = ort_dir.join(format!("ort-{ORT_VERSION}.tgz"));
    crate::fs_util::download_to_file_sync(&url, &tgz, None)?;
    let extract_res = extract_tgz_safely(&tgz, &ort_dir);
    let _ = fs::remove_file(&tgz);
    extract_res?;
    let lib = find_ort_lib(&ort_dir, lib_name).ok_or_else(|| anyhow!("extracted ONNX Runtime archive did not contain {lib_name}"))?;
    let _ = ort::init_from(&lib).map_err(|e| anyhow!("load ONNX Runtime {}: {e}", lib.display()))?.build();
    Ok(lib)
}

fn extract_tgz_safely(tgz_path: &Path, dst_dir: &Path) -> Result<()> {
    const MAX_EXTRACT_BYTES: u64 = 512 * 1024 * 1024;
    let file = File::open(tgz_path).with_context(|| format!("open {}", tgz_path.display()))?;
    let mut ar = tar::Archive::new(GzDecoder::new(file));
    let mut total_bytes = 0u64;
    for entry in ar.entries().context("read ORT tar.gz entries")? {
        let mut ent = entry?;
        let raw_path = ent.path()?;
        let mut clean = PathBuf::new();
        for c in raw_path.components() {
            match c {
                Component::CurDir => {}
                Component::Normal(p) => clean.push(p),
                _ => anyhow::bail!("unsafe path in ORT archive: {}", raw_path.display()),
            }
        }
        if clean.as_os_str().is_empty() { continue; }
        let kind = ent.header().entry_type();
        let dest = dst_dir.join(&clean);
        if kind.is_dir() {
            fs::create_dir_all(&dest)?;
        } else if kind.is_file() {
            total_bytes = total_bytes.saturating_add(ent.size());
            if total_bytes > MAX_EXTRACT_BYTES {
                anyhow::bail!("ORT archive exceeded {MAX_EXTRACT_BYTES} byte extraction limit");
            }
            if let Some(p) = dest.parent() { fs::create_dir_all(p)?; }
            ent.unpack(&dest)?;
        } else if kind.is_symlink() {
            // ORT archives include versioned .dylib/.so symlinks inside `lib/`; allow ONLY relative sibling links.
            if let Ok(Some(link)) = ent.link_name() {
                let link_s = link.to_string_lossy();
                if !link.is_absolute() && !link_s.contains("..") && !link_s.contains('/') && !link_s.contains('\\') {
                    if let Some(p) = dest.parent() { fs::create_dir_all(p)?; }
                    let _ = fs::remove_file(&dest);
                    #[cfg(unix)]
                    let _ = std::os::unix::fs::symlink(&link, &dest);
                }
            }
        }
    }
    Ok(())
}

fn find_ort_lib(dir: &Path, lib_name: &str) -> Option<PathBuf> {
    let direct = dir.join(lib_name);
    if direct.is_file() { return Some(direct); }
    for ent in fs::read_dir(dir).ok()?.flatten() {
        let p = ent.path();
        if p.is_dir() { let cand = p.join("lib").join(lib_name); if cand.is_file() { return Some(cand); } }
    }
    None
}
