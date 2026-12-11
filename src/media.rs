use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

pub fn media_dir(data_dir: &Path) -> PathBuf { data_dir.join("media") }

/// Detects canonical image extension + MIME type from magic bytes, falling back to `hint`.
pub fn detect_image_ext(bytes: &[u8], hint: Option<&str>) -> (&'static str, &'static str) {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) { return ("png", "image/png"); }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) { return ("jpg", "image/jpeg"); }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" { return ("webp", "image/webp"); }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") { return ("gif", "image/gif"); }
    match hint.unwrap_or("png").to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => ("jpg", "image/jpeg"),
        "webp" => ("webp", "image/webp"),
        "gif" => ("gif", "image/gif"),
        _ => ("png", "image/png"),
    }
}

pub fn mime_for_path(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "image/png",
    }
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
        let tmp = dir.join(format!(".{hash}.{}.tmp", std::process::id()));
        fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
        if let Err(e) = fs::rename(&tmp, &dst) {
            let _ = fs::remove_file(&tmp);
            if !dst.is_file() { return Err(e).with_context(|| format!("rename {}", dst.display())); }
        }
    }
    Ok(rel)
}

/// Ingests an image reference (local path, `file://`, `data:image/...;base64,...`, or existing `media/<hash>`)
/// into the content-addressed store. Remote `http(s)://` URLs are preserved verbatim.
pub fn ingest_image_ref(data_dir: &Path, raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() { return None; }
    if s.starts_with("http://") || s.starts_with("https://") { return Some(s.to_string()); }
    if s.starts_with("media/") && data_dir.join(s).is_file() { return Some(s.to_string()); }
    if let Some(rest) = s.strip_prefix("data:image/") {
        let (meta, b64) = rest.split_once(',')?;
        let hint = meta.split(';').next();
        let bytes = decode_base64(b64.trim())?;
        return store_image_bytes(data_dir, &bytes, hint).ok();
    }
    let path_str = s.strip_prefix("file://").unwrap_or(s);
    let p = Path::new(path_str);
    if p.is_file() && is_image_ext(p) {
        let bytes = fs::read(p).ok()?;
        let hint = p.extension().and_then(|e| e.to_str());
        return store_image_bytes(data_dir, &bytes, hint).ok();
    }
    None
}

fn is_image_ext(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif"
    )
}

/// Walks arbitrary Adapter JSON, extracts all image refs, deduplicates by BLAKE3 content hash,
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
            if t.starts_with("data:image/") || t.starts_with("media/")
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

pub fn resolve_media_abs_path(data_dir: &Path, media_ref: &str) -> Option<PathBuf> {
    if media_ref.starts_with("media/") {
        let p = data_dir.join(media_ref);
        return p.is_file().then_some(p);
    }
    let p = PathBuf::from(media_ref.strip_prefix("file://").unwrap_or(media_ref));
    p.is_file().then_some(p)
}

/// Resolves a media ref to raw base64 bytes (for `llama-server /embedding` `multimodal_data`).
pub fn resolve_media_to_base64(data_dir: &Path, media_ref: &str) -> Option<String> {
    if let Some(rest) = media_ref.strip_prefix("data:image/") {
        return rest.split_once(',').map(|(_, b)| b.trim().to_string());
    }
    let p = resolve_media_abs_path(data_dir, media_ref)?;
    let bytes = fs::read(p).ok()?;
    Some(encode_base64(&bytes))
}

/// Resolves a media ref to an OpenAI-compatible `data:image/...;base64,...` or `https://` URL.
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
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for c in input.chunks(3) {
        let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | (*c.get(2).unwrap_or(&0) as u32);
        out.push(T[((n >> 18) & 63) as usize] as char); out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let vals: Option<Vec<u8>> = input.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b'=').map(|b| match b {
        b'A'..=b'Z' => Some(b - b'A'), b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52), b'+' => Some(62), b'/' => Some(63), _ => None,
    }).collect();
    let vals = vals?;
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    for c in vals.chunks(4) {
        if c.len() < 2 { return None; }
        out.push((c[0] << 2) | (c[1] >> 4));
        if c.len() > 2 { out.push((c[1] << 4) | (c[2] >> 2)); }
        if c.len() > 3 { out.push((c[2] << 6) | c[3]); }
    }
    Some(out)
}
