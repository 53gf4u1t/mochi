use anyhow::{Context, Result};
use hashlink::LruCache;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_DOMAIN: &[u8] = b"mochi-spec-cache";
const IN_MEM_CAP: usize = 512;

#[derive(Debug, Clone, Copy)]
pub struct CacheKeyInput<'a> {
    pub probe_code: &'a str,
    pub stdin: &'a str,
    pub stdout: &'a str,
    pub metadata: &'a str,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheEntry {
    #[serde(default, skip_serializing)]
    pub key_hash: String,
    pub passed: bool,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_confidence: Option<f32>,
    pub cached_at_unix: u64,
}

/// Deterministic canonical JSON stringification with recursively sorted object keys.
pub fn canonicalize_json(val: &Value) -> String {
    let mut out = String::new();
    write_canonical(val, &mut out);
    out
}

fn write_canonical(val: &Value, out: &mut String) {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 { out.push(','); }
                if let Ok(ks) = serde_json::to_string(k) { out.push_str(&ks); }
                out.push(':');
                write_canonical(v, out);
            }
            out.push('}');
        }
        Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 { out.push(','); }
                write_canonical(item, out);
            }
            out.push(']');
        }
        other => {
            if let Ok(s) = serde_json::to_string(other) { out.push_str(&s); }
        }
    }
}

pub fn normalize_spec_code(code: &str) -> String {
    code.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn compute_hash(input: &CacheKeyInput<'_>) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(CACHE_DOMAIN);
    for field in [input.probe_code, input.stdin, input.stdout, input.metadata] {
        let bytes = field.as_bytes();
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    hasher.finalize().to_hex().to_string()
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Clone)]
pub struct SpecCache {
    dir: PathBuf,
    mem: Arc<Mutex<LruCache<String, CacheEntry>>>,
}

impl std::fmt::Debug for SpecCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecCache").field("dir", &self.dir).finish()
    }
}

impl SpecCache {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).with_context(|| format!("create spec cache dir {}", dir.display()))?;
        Ok(Self { dir, mem: Arc::new(Mutex::new(LruCache::new(IN_MEM_CAP))) })
    }

    pub fn path_for(&self, hash: &str) -> PathBuf {
        self.dir.join(format!("{hash}.json"))
    }

    pub fn get(&self, hash: &str) -> Result<Option<CacheEntry>> {
        if let Some(hit) = self.mem.lock().get(hash).cloned() {
            return Ok(Some(hit));
        }
        let path = self.path_for(hash);
        let raw = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("read cache entry {}", path.display())),
        };
        let mut entry: CacheEntry = serde_json::from_slice(&raw)
            .with_context(|| format!("parse cache entry {}", path.display()))?;
        entry.key_hash = hash.to_string();
        self.mem.lock().insert(hash.to_string(), entry.clone());
        Ok(Some(entry))
    }

    pub fn put(&self, entry: &CacheEntry) -> Result<()> {
        crate::fs_util::atomic_write(self.path_for(&entry.key_hash), serde_json::to_string(entry)?)?;
        self.mem.lock().insert(entry.key_hash.clone(), entry.clone());
        Ok(())
    }

    pub fn clear(&self) -> Result<usize> {
        self.mem.lock().clear();
        let mut removed = 0;
        if !self.dir.exists() { return Ok(0); }
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if entry.path().extension().and_then(|e| e.to_str()) == Some("json") {
                fs::remove_file(entry.path())?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn count(&self) -> Result<usize> {
        if !self.dir.exists() { return Ok(0); }
        let mut count = 0;
        for entry in fs::read_dir(&self.dir)? {
            if entry?.path().extension().and_then(|e| e.to_str()) == Some("json") { count += 1; }
        }
        Ok(count)
    }
}
