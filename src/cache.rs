pub use crate::fs_util::now_unix_secs;
use anyhow::{Context, Result};
use hashlink::LruCache;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::{Path, PathBuf}, sync::Arc};

const CACHE_DOMAIN: &[u8] = b"mochi-spec-cache";
const IN_MEM_CAP: usize = 512;

#[derive(Debug, Clone, Copy)]
pub struct CacheKeyInput<'a> { pub probe_code: &'a str, pub stdin: &'a str, pub stdout: &'a str, pub metadata: &'a str }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheEntry {
    #[serde(default, skip_serializing)] pub key_hash: String, pub passed: bool, pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub judge_confidence: Option<f32>, pub cached_at_unix: u64,
}

pub fn canonicalize_json(val: &Value) -> String { serde_json::to_string(val).unwrap_or_default() }
pub fn normalize_spec_code(code: &str) -> String { code.split_whitespace().collect::<Vec<_>>().join(" ") }
pub fn compute_hash(input: &CacheKeyInput<'_>) -> String {
    let mut h = blake3::Hasher::new(); h.update(CACHE_DOMAIN);
    for f in [input.probe_code, input.stdin, input.stdout, input.metadata] { h.update(&(f.len() as u64).to_le_bytes()); h.update(f.as_bytes()); }
    h.finalize().to_hex().to_string()
}

#[derive(Clone)]
pub struct SpecCache { dir: PathBuf, mem: Arc<Mutex<LruCache<String, CacheEntry>>> }
impl std::fmt::Debug for SpecCache { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("SpecCache").field("dir", &self.dir).finish() } }
impl SpecCache {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).with_context(|| format!("create spec cache dir {}", dir.display()))?;
        Ok(Self { dir, mem: Arc::new(Mutex::new(LruCache::new(IN_MEM_CAP))) })
    }
    pub fn path_for(&self, hash: &str) -> PathBuf { self.dir.join(format!("{hash}.json")) }
    pub fn get(&self, hash: &str) -> Result<Option<CacheEntry>> {
        if let Some(hit) = self.mem.lock().get(hash).cloned() { return Ok(Some(hit)); }
        let path = self.path_for(hash);
        let raw = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => {
                let _ = fs::remove_file(&path);
                return Ok(None);
            }
        };
        let mut entry: CacheEntry = match serde_json::from_slice(&raw) {
            Ok(e) => e,
            Err(_) => {
                let _ = fs::remove_file(&path);
                return Ok(None);
            }
        };
        entry.key_hash = hash.to_string(); self.mem.lock().insert(hash.to_string(), entry.clone()); Ok(Some(entry))
    }
    pub fn put(&self, entry: &CacheEntry) -> Result<()> {
        crate::fs_util::atomic_write(self.path_for(&entry.key_hash), serde_json::to_string(entry)?)?;
        self.mem.lock().insert(entry.key_hash.clone(), entry.clone()); Ok(())
    }
    fn visit_json(&self, mut f: impl FnMut(PathBuf) -> Result<()>) -> Result<usize> {
        if !self.dir.exists() { return Ok(0); }
        let mut n = 0;
        for entry in fs::read_dir(&self.dir)? { let p = entry?.path(); if p.extension().and_then(|e| e.to_str()) == Some("json") { f(p)?; n += 1; } }
        Ok(n)
    }
    pub fn clear(&self) -> Result<usize> { self.mem.lock().clear(); self.visit_json(|p| { fs::remove_file(p)?; Ok(()) }) }
    pub fn count(&self) -> Result<usize> { self.visit_json(|_| Ok(())) }
}
