use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_DOMAIN: &[u8] = b"mochi-spec-cache-v2";
const IN_MEM_CAP: usize = 512;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy)]
pub struct CacheKeyInput<'a> {
    pub probe_code: &'a str,
    pub stdin: &'a str,
    pub stdout: &'a str,
    pub metadata: &'a str,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheEntry {
    // Filename IS `<key_hash>.json`, so skip duplicating 64 bytes of hex inside every cache file.
    #[serde(default, skip_serializing)]
    pub key_hash: String,
    pub passed: bool,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_confidence: Option<f32>,
    pub cached_at_unix: u64,
}

/// Produces a deterministic sorted-key JSON string so equivalent payloads/outputs hit the cache.
pub fn canonicalize_json(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), Value::String(canonicalize_json(v))))
                .collect();
            let mut out = String::from("{");
            for (idx, (k, v)) in sorted.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let k_json = serde_json::to_string(k).unwrap_or_default();
                let v_raw = v.as_str().unwrap_or("null");
                out.push_str(&k_json);
                out.push(':');
                out.push_str(v_raw);
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&canonicalize_json(item));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Collapses superfluous whitespace in `spec_code` so formatting edits still hit the cache.
pub fn normalize_spec_code(code: &str) -> String {
    code.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Computes an unambiguous, length-prefixed `blake3` hash over probe code, stdin, stdout, and metadata.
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
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct SpecCache {
    dir: PathBuf,
    mem: Arc<Mutex<HashMap<String, CacheEntry>>>,
}

impl SpecCache {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("create spec cache dir {}", dir.display()))?;
        Ok(Self {
            dir,
            mem: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn path_for(&self, hash: &str) -> PathBuf {
        self.dir.join(format!("{hash}.json"))
    }

    pub fn get(&self, hash: &str) -> Result<Option<CacheEntry>> {
        if let Some(hit) = self.mem.lock().unwrap().get(hash).cloned() {
            return Ok(Some(hit));
        }
        let path = self.path_for(hash);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("read cache entry {}", path.display()))?;
        let mut entry: CacheEntry = serde_json::from_str(&raw)
            .with_context(|| format!("parse cache entry {}", path.display()))?;
        entry.key_hash = hash.to_string();
        self.insert_mem(hash, entry.clone());
        Ok(Some(entry))
    }

    pub fn put(&self, entry: &CacheEntry) -> Result<()> {
        fs::create_dir_all(&self.dir)?;
        let target = self.path_for(&entry.key_hash);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(
            "{}.tmp.{}.{}",
            entry.key_hash,
            std::process::id(),
            seq
        ));
        let json = serde_json::to_string(entry)?;
        fs::write(&tmp, json)?;
        fs::rename(&tmp, &target)?;
        self.insert_mem(&entry.key_hash, entry.clone());
        Ok(())
    }

    fn insert_mem(&self, hash: &str, entry: CacheEntry) {
        let mut guard = self.mem.lock().unwrap();
        if guard.len() >= IN_MEM_CAP {
            guard.clear();
        }
        guard.insert(hash.to_string(), entry);
    }

    pub fn clear(&self) -> Result<usize> {
        self.mem.lock().unwrap().clear();
        let mut removed = 0;
        if !self.dir.exists() {
            return Ok(0);
        }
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
        if !self.dir.exists() {
            return Ok(0);
        }
        let mut count = 0;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if entry.path().extension().and_then(|e| e.to_str()) == Some("json") {
                count += 1;
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn blake3_is_deterministic_and_length_prefixed() {
        let a = compute_hash(&CacheKeyInput {
            probe_code: "ab",
            stdin: "c",
            stdout: "out",
            metadata: "v1",
        });
        let b = compute_hash(&CacheKeyInput {
            probe_code: "a",
            stdin: "bc",
            stdout: "out",
            metadata: "v1",
        });
        assert_ne!(a, b);
    }

    #[test]
    fn canonicalize_json_ignores_key_order_and_ram_cache_hits_without_disk() -> Result<()> {
        let v1 = serde_json::json!({"b": 2, "a": {"y": 1, "x": 0}});
        let v2 = serde_json::json!({"a": {"x": 0, "y": 1}, "b": 2});
        assert_eq!(canonicalize_json(&v1), canonicalize_json(&v2));
        assert_eq!(
            normalize_spec_code("assert   a  ==  1\n"),
            "assert a == 1"
        );

        let dir = tempdir()?;
        let cache = SpecCache::open(dir.path().join(".spec_cache"))?;
        let key = compute_hash(&CacheKeyInput {
            probe_code: "ok",
            stdin: "in",
            stdout: &canonicalize_json(&v1),
            metadata: "v1",
        });
        let entry = CacheEntry {
            key_hash: key.clone(),
            passed: true,
            summary: "ok".into(),
            judge_confidence: None,
            cached_at_unix: now_unix_secs(),
        };
        cache.put(&entry)?;
        let disk_bytes = fs::read_to_string(cache.path_for(&key))?;
        assert!(!disk_bytes.contains("key_hash"));

        // Remove disk file; in-memory read-through still serves hit cleanly.
        fs::remove_file(cache.path_for(&key))?;
        assert_eq!(cache.get(&key)?, Some(entry));
        Ok(())
    }

    #[tokio::test]
    async fn concurrent_puts_to_same_key_never_collide() -> Result<()> {
        let dir = tempdir()?;
        let cache = SpecCache::open(dir.path().join(".spec_cache"))?;
        let key = compute_hash(&CacheKeyInput {
            probe_code: "concurrent",
            stdin: "in",
            stdout: "out",
            metadata: "v1",
        });
        let mut handles = Vec::new();
        for i in 0..16 {
            let c = cache.clone();
            let k = key.clone();
            handles.push(tokio::spawn(async move {
                c.put(&CacheEntry {
                    key_hash: k,
                    passed: true,
                    summary: format!("worker-{i}"),
                    judge_confidence: None,
                    cached_at_unix: now_unix_secs(),
                })
            }));
        }
        for h in handles {
            h.await??;
        }
        assert_eq!(cache.count()?, 1);
        assert!(cache.get(&key)?.is_some());
        Ok(())
    }
}
