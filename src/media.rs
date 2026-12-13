use anyhow::{Context, Result, anyhow};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use image::ImageFormat;
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;

pub fn media_dir(data_dir: &Path) -> PathBuf { data_dir.join("media") }

/// Strictly detects image format from real magic bytes via `image::guess_format`.
/// Returns `None` for non-image payloads (never lies and labels arbitrary files as PNG).
pub fn detect_verified_image_ext(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    match image::guess_format(bytes).ok()? {
        ImageFormat::Png => Some(("png", "image/png")),
        ImageFormat::Jpeg => Some(("jpg", "image/jpeg")),
        ImageFormat::WebP => Some(("webp", "image/webp")),
        ImageFormat::Gif => Some(("gif", "image/gif")),
        _ => None,
    }
}

/// Detects canonical image extension + MIME type from magic bytes, falling back to an explicit hint
/// ONLY when callers pass known image bytes (e.g. tiny synthetic test fixtures).
pub fn detect_image_ext(bytes: &[u8], hint: Option<&str>) -> (&'static str, &'static str) {
    if let Some(pair) = detect_verified_image_ext(bytes) {
        return pair;
    }
    match hint.unwrap_or("png").to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => ("jpg", "image/jpeg"),
        "webp" => ("webp", "image/webp"),
        "gif" => ("gif", "image/gif"),
        _ => ("png", "image/png"),
    }
}

/// Validates that `media_ref` is strictly `media/<64-hex>.<allowed-ext>` with zero traversal components.
fn is_valid_content_addressed_ref(media_ref: &str) -> bool {
    let Some(file) = media_ref.strip_prefix("media/") else { return false; };
    if file.contains('/') || file.contains('\\') || file.contains("..") { return false; }
    let Some((stem, ext)) = file.rsplit_once('.') else { return false; };
    stem.len() == 64
        && stem.bytes().all(|b| b.is_ascii_hexdigit())
        && matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "gif")
}

/// Content-addressed write: hashes raw bytes with BLAKE3 and writes `<data_dir>/media/<hash>.<ext>`
/// ONLY if not already present. Pasting the same image N times stores exactly one file on disk.
pub fn store_image_bytes(data_dir: &Path, bytes: &[u8], ext_hint: Option<&str>) -> Result<String> {
    let dir = media_dir(data_dir);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let hash = blake3::hash(bytes).to_hex();
    let (ext, _) = detect_image_ext(bytes, ext_hint);
    let rel = format!("media/{hash}.{ext}");
    let dst = data_dir.join(&rel);
    if !dst.is_file() {
        let mut tmp = NamedTempFile::new_in(&dir).with_context(|| format!("create temp in {}", dir.display()))?;
        tmp.write_all(bytes).with_context(|| format!("write temp for {}", dst.display()))?;
        if let Err(e) = tmp.persist_noclobber(&dst)
            && !dst.is_file()
        {
            return Err(anyhow!("persist {}: {}", dst.display(), e.error));
        }
    }
    Ok(rel)
}

/// Ingests an image reference (local image file with valid image magic bytes, `file://`,
/// `data:image/...;base64,...`, or existing `media/<64-hex>.<ext>`) into the content-addressed store.
/// Remote `http(s)://` URLs are preserved verbatim.
pub fn ingest_image_ref(data_dir: &Path, raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() { return None; }
    if s.starts_with("http://") || s.starts_with("https://") { return Some(s.to_string()); }
    if is_valid_content_addressed_ref(s) && data_dir.join(s).is_file() { return Some(s.to_string()); }
    if let Some(rest) = s.strip_prefix("data:image/") {
        let (meta, b64) = rest.split_once(',')?;
        let hint = meta.split(';').next();
        let bytes = decode_base64(b64.trim())?;
        return store_image_bytes(data_dir, &bytes, hint).ok();
    }
    let path_str = s.strip_prefix("file://").unwrap_or(s);
    let p = Path::new(path_str);
    if p.is_file() && is_image_ext(p) && fs::metadata(p).ok().is_some_and(|m| m.len() <= MAX_IMAGE_BYTES) {
        let bytes = fs::read(p).ok()?;
        let (ext, _) = detect_verified_image_ext(&bytes)?;
        return store_image_bytes(data_dir, &bytes, Some(ext)).ok();
    }
    None
}

/// Reads a local image file ONLY if it has an explicit image extension, is <= 20 MiB,
/// and starts with verified image magic bytes (PNG/JPEG/WebP/GIF). Rejects non-image host files.
pub fn read_verified_local_image_data_url(raw: &str) -> Option<String> {
    let p = Path::new(raw.strip_prefix("file://").unwrap_or(raw));
    if !p.is_file() || !is_image_ext(p) { return None; }
    if fs::metadata(p).ok()?.len() > MAX_IMAGE_BYTES { return None; }
    let bytes = fs::read(p).ok()?;
    let (_, mime) = detect_verified_image_ext(&bytes)?;
    Some(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}

fn is_image_ext(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif"
    )
}

/// Walks arbitrary Adapter JSON, extracts all verified image refs, deduplicates by BLAKE3 content hash,
/// and returns stable content-addressed refs (`media/<hash>.<ext>` or remote URLs).
pub fn ingest_images_from_json(data_dir: &Path, val: &Value) -> Vec<String> {
    let mut raw_refs = Vec::new();
    collect_raw_image_refs(val, &mut raw_refs);
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for r in raw_refs {
        if let Some(stored) = ingest_image_ref(data_dir, &r) && seen.insert(stored.clone()) {
            out.push(stored);
        }
    }
    out
}

fn collect_raw_image_refs(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            let t = s.trim();
            if t.starts_with("data:image/") || is_valid_content_addressed_ref(t)
                || ((t.starts_with("http://") || t.starts_with("https://"))
                    && [".png", ".jpg", ".jpeg", ".webp", ".gif"].iter().any(|e| t.to_ascii_lowercase().contains(e)))
                || is_image_ext(Path::new(t.strip_prefix("file://").unwrap_or(t)))
            {
                out.push(t.to_string());
            }
        }
        Value::Array(arr) => for v in arr { collect_raw_image_refs(v, out); },
        Value::Object(map) => for v in map.values() { collect_raw_image_refs(v, out); },
        _ => {}
    }
}

/// Resolves ONLY validated content-addressed `media/<64-hex>.<ext>` paths strictly contained inside `<data_dir>/media/`.
/// Never reads arbitrary host filesystem paths (prevents exfiltration via untrusted JSON strings).
pub fn resolve_media_abs_path(data_dir: &Path, media_ref: &str) -> Option<PathBuf> {
    if !is_valid_content_addressed_ref(media_ref) { return None; }
    let root = fs::canonicalize(media_dir(data_dir)).ok()?;
    let target = fs::canonicalize(data_dir.join(media_ref)).ok()?;
    (target.starts_with(&root) && target.is_file()).then_some(target)
}

/// Resolves a verified media ref to raw base64 bytes (for `llama-server /embedding` `multimodal_data`).
pub fn resolve_media_to_base64(data_dir: &Path, media_ref: &str) -> Option<String> {
    if let Some(rest) = media_ref.strip_prefix("data:image/") {
        return rest.split_once(',').map(|(_, b)| b.trim().to_string());
    }
    let p = resolve_media_abs_path(data_dir, media_ref)?;
    let bytes = fs::read(p).ok()?;
    Some(encode_base64(&bytes))
}

/// Resolves a verified media ref to an OpenAI-compatible `data:image/...;base64,...` or `https://` URL.
pub fn resolve_media_to_data_url(data_dir: &Path, media_ref: &str) -> Option<String> {
    if media_ref.starts_with("data:image/") || media_ref.starts_with("http://") || media_ref.starts_with("https://") {
        return Some(media_ref.to_string());
    }
    let p = resolve_media_abs_path(data_dir, media_ref)?;
    let bytes = fs::read(&p).ok()?;
    let (_, mime) = detect_image_ext(&bytes, p.extension().and_then(|e| e.to_str()));
    Some(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}

pub fn encode_base64(input: &[u8]) -> String {
    B64.encode(input)
}

pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    if input.bytes().any(|b| b.is_ascii_whitespace()) {
        let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        B64.decode(&clean).ok()
    } else {
        B64.decode(input.as_bytes()).ok()
    }
}
