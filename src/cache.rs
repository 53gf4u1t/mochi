use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_DOMAIN: &[u8] = b"mochi-spec-cache-v1";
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
    pub key_hash: String,
    pub passed: bool,
    pub summary: String,
    pub judge_confidence: Option<f32>,
    pub cached_at_unix: u64,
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
}

impl SpecCache {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("create spec cache dir {}", dir.display()))?;
        Ok(Self { dir })
    }

    pub fn path_for(&self, hash: &str) -> PathBuf {
        self.dir.join(format!("{hash}.json"))
    }

    pub fn get(&self, hash: &str) -> Result<Option<CacheEntry>> {
        let path = self.path_for(hash);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("read cache entry {}", path.display()))?;
        let entry: CacheEntry = serde_json::from_str(&raw)
            .with_context(|| format!("parse cache entry {}", path.display()))?;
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
        Ok(())
    }

    pub fn clear(&self) -> Result<usize> {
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
        let a2 = compute_hash(&CacheKeyInput {
            probe_code: "ab",
            stdin: "c",
            stdout: "out",
            metadata: "v1",
        });
        assert_eq!(a, a2);
        assert_ne!(a, b);
    }

    #[test]
    fn cache_put_get_and_invalidation() -> Result<()> {
        let dir = tempdir()?;
        let cache = SpecCache::open(dir.path().join(".spec_cache"))?;
        let key = compute_hash(&CacheKeyInput {
            probe_code: "check_tasks",
            stdin: "{\"id\":\"1\"}",
            stdout: "{\"tasks\":[\"a\"]}",
            metadata: "v1",
        });
        assert!(cache.get(&key)?.is_none());

        let entry = CacheEntry {
            key_hash: key.clone(),
            passed: true,
            summary: "ok".into(),
            judge_confidence: None,
            cached_at_unix: now_unix_secs(),
        };
        cache.put(&entry)?;
        assert_eq!(cache.count()?, 1);
        assert_eq!(cache.get(&key)?, Some(entry));

        let changed = compute_hash(&CacheKeyInput {
            probe_code: "check_tasks",
            stdin: "{\"id\":\"1\"}",
            stdout: "{\"tasks\":[\"a\"]}",
            metadata: "v2",
        });
        assert!(cache.get(&changed)?.is_none());
        assert_eq!(cache.clear()?, 1);
        assert_eq!(cache.count()?, 0);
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
