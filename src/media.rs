use anyhow::{Context, Result, anyhow};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use image::ImageFormat;
use serde_json::Value;
use std::{collections::HashSet, fs, io::Write, path::{Path, PathBuf}};
use tempfile::NamedTempFile;

const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
const HTTP_EXTS: [&str; 5] = [".png", ".jpg", ".jpeg", ".webp", ".gif"];

pub fn media_dir(data_dir: &Path) -> PathBuf { data_dir.join("media") }
fn is_http(s: &str) -> bool { s.starts_with("http://") || s.starts_with("https://") }
fn is_allowed_ext(ext: &str) -> bool { matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "gif") }
fn is_image_ext(p: &Path) -> bool { p.extension().and_then(|e| e.to_str()).is_some_and(|e| is_allowed_ext(&e.to_ascii_lowercase())) }

pub fn detect_verified_image_ext(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    match image::guess_format(bytes).ok()? {
        ImageFormat::Png => Some(("png", "image/png")), ImageFormat::Jpeg => Some(("jpg", "image/jpeg")),
        ImageFormat::WebP => Some(("webp", "image/webp")), ImageFormat::Gif => Some(("gif", "image/gif")), _ => None,
    }
}
pub fn detect_image_ext(bytes: &[u8], hint: Option<&str>) -> (&'static str, &'static str) {
    if let Some(pair) = detect_verified_image_ext(bytes) { return pair; }
    match hint.unwrap_or("png").to_ascii_lowercase().as_str() { "jpg" | "jpeg" => ("jpg", "image/jpeg"), "webp" => ("webp", "image/webp"), "gif" => ("gif", "image/gif"), _ => ("png", "image/png") }
}
fn is_valid_content_addressed_ref(media_ref: &str) -> bool {
    let Some(file) = media_ref.strip_prefix("media/") else { return false; };
    !file.contains('/') && !file.contains('\\') && !file.contains("..")
        && file.rsplit_once('.').is_some_and(|(stem, ext)| stem.len() == 64 && stem.bytes().all(|b| b.is_ascii_hexdigit()) && is_allowed_ext(ext))
}
fn read_verified_local_image(raw: &str) -> Option<(Vec<u8>, &'static str, &'static str)> {
    let p = Path::new(raw.strip_prefix("file://").unwrap_or(raw));
    if !p.is_file() || !is_image_ext(p) || fs::metadata(p).ok()?.len() > MAX_IMAGE_BYTES { return None; }
    let bytes = fs::read(p).ok()?;
    let (ext, mime) = detect_verified_image_ext(&bytes)?;
    Some((bytes, ext, mime))
}

pub fn store_image_bytes(data_dir: &Path, bytes: &[u8], ext_hint: Option<&str>) -> Result<String> {
    let dir = media_dir(data_dir); fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let rel = format!("media/{}.{}", blake3::hash(bytes).to_hex(), detect_image_ext(bytes, ext_hint).0);
    let dst = data_dir.join(&rel);
    if !dst.is_file() {
        let mut tmp = NamedTempFile::new_in(&dir).with_context(|| format!("create temp in {}", dir.display()))?;
        tmp.write_all(bytes).with_context(|| format!("write temp for {}", dst.display()))?;
        if let Err(e) = tmp.persist_noclobber(&dst) && !dst.is_file() { return Err(anyhow!("persist {}: {}", dst.display(), e.error)); }
    }
    Ok(rel)
}
pub fn ingest_image_ref(data_dir: &Path, raw: &str) -> Option<String> {
    let s = raw.trim(); if s.is_empty() { return None; }
    if is_http(s) || (is_valid_content_addressed_ref(s) && data_dir.join(s).is_file()) { return Some(s.to_string()); }
    if let Some(rest) = s.strip_prefix("data:image/") {
        let (_meta, b64) = rest.split_once(',')?;
        let trimmed = b64.trim();
        let max_b64_bytes = ((MAX_IMAGE_BYTES as usize) / 3).saturating_mul(4).saturating_add(16);
        if trimmed.len() > max_b64_bytes { return None; }
        let bytes = decode_base64(trimmed)?;
        if bytes.len() as u64 > MAX_IMAGE_BYTES { return None; }
        let (ext, _) = detect_verified_image_ext(&bytes)?;
        return store_image_bytes(data_dir, &bytes, Some(ext)).ok();
    }
    let (bytes, ext, _) = read_verified_local_image(s)?;
    store_image_bytes(data_dir, &bytes, Some(ext)).ok()
}
pub fn read_verified_local_image_data_url(raw: &str) -> Option<String> {
    let (bytes, _, mime) = read_verified_local_image(raw)?;
    Some(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}
pub(crate) fn walk_json_strings(val: &Value, f: &mut dyn FnMut(&str)) {
    match val { Value::String(s) => f(s.trim()), Value::Array(a) => for v in a { walk_json_strings(v, f); }, Value::Object(m) => for v in m.values() { walk_json_strings(v, f); }, _ => {} }
}
pub fn ingest_images_from_json(data_dir: &Path, val: &Value) -> Vec<String> {
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    walk_json_strings(val, &mut |t| {
        let cand = t.starts_with("data:image/") || is_valid_content_addressed_ref(t)
            || (is_http(t) && HTTP_EXTS.iter().any(|e| t.to_ascii_lowercase().contains(e)))
            || is_image_ext(Path::new(t.strip_prefix("file://").unwrap_or(t)));
        if cand && let Some(stored) = ingest_image_ref(data_dir, t) && seen.insert(stored.clone()) { out.push(stored); }
    });
    out
}

pub fn resolve_media_abs_path(data_dir: &Path, media_ref: &str) -> Option<PathBuf> {
    if !is_valid_content_addressed_ref(media_ref) { return None; }
    let (root, target) = (fs::canonicalize(media_dir(data_dir)).ok()?, fs::canonicalize(data_dir.join(media_ref)).ok()?);
    (target.starts_with(&root) && target.is_file()).then_some(target)
}
pub fn resolve_media_to_base64(data_dir: &Path, media_ref: &str) -> Option<String> {
    if let Some(rest) = media_ref.strip_prefix("data:image/") { return rest.split_once(',').map(|(_, b)| b.trim().to_string()); }
    Some(encode_base64(&fs::read(resolve_media_abs_path(data_dir, media_ref)?).ok()?))
}
pub fn resolve_media_to_data_url(data_dir: &Path, media_ref: &str) -> Option<String> {
    if media_ref.starts_with("data:image/") || is_http(media_ref) { return Some(media_ref.to_string()); }
    let p = resolve_media_abs_path(data_dir, media_ref)?; let bytes = fs::read(&p).ok()?;
    Some(format!("data:{};base64,{}", detect_image_ext(&bytes, p.extension().and_then(|e| e.to_str())).1, encode_base64(&bytes)))
}
pub fn encode_base64(input: &[u8]) -> String { B64.encode(input) }
pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    if input.bytes().any(|b| b.is_ascii_whitespace()) { B64.decode(input.bytes().filter(|b| !b.is_ascii_whitespace()).collect::<Vec<_>>()).ok() } else { B64.decode(input.as_bytes()).ok() }
}
