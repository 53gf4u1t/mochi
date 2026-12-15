//! Provider API key store (`auth.json` beside `config.json`, written with `0600` permissions).

use crate::fs_util::atomic_write_private;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, path::Path};

impl fmt::Debug for StoredCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey { .. } => f.write_str("ApiKey([redacted])"),
            Self::Unsupported => f.write_str("Unsupported"),
        }
    }
}

impl fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore")
            .field("providers", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredCredential {
    ApiKey {
        key: String,
    },
    /// Gracefully ignores legacy/removed credential variants (e.g. old OAuth entries) on load.
    #[serde(other)]
    Unsupported,
}

impl StoredCredential {
    pub fn api_key(&self) -> Option<&str> {
        match self {
            Self::ApiKey { key } => Some(key.as_str()).filter(|k| !k.trim().is_empty()),
            Self::Unsupported => None,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub providers: BTreeMap<String, StoredCredential>,
}

fn default_version() -> u32 {
    1
}

impl Default for AuthStore {
    fn default() -> Self {
        Self {
            version: 1,
            providers: BTreeMap::new(),
        }
    }
}

impl AuthStore {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read auth store {}", path.display()))?;
        let mut store: Self = serde_json::from_str(&raw).context("parse auth store JSON")?;
        store.providers.retain(|_, c| matches!(c, StoredCredential::ApiKey { .. }));
        Ok(store)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let contents = serde_json::to_string_pretty(self)?;
        atomic_write_private(path, contents)
    }

    pub fn api_key(&self, provider: &str) -> Option<String> {
        self.providers
            .get(provider)
            .and_then(StoredCredential::api_key)
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_string)
    }

    pub fn set_api_key(&mut self, provider: &str, key: String) {
        self.providers
            .insert(provider.into(), StoredCredential::ApiKey { key });
    }

    pub fn remove(&mut self, provider: &str) -> Option<StoredCredential> {
        self.providers.remove(provider)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn auth_store_round_trip_and_api_key_lookup() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("auth.json");
        let mut store = AuthStore::default();
        store.set_api_key("openrouter", "sk-or-123".into());
        store.save(&path)?;

        let loaded = AuthStore::load(&path)?;
        assert_eq!(loaded.api_key("openrouter").as_deref(), Some("sk-or-123"));
        assert!(loaded.api_key("opencode").is_none());
        Ok(())
    }

    #[test]
    fn auth_store_ignores_legacy_oauth_entries_without_error() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("auth.json");
        std::fs::write(
            &path,
            r#"{"version":1,"providers":{"opencode":{"type":"oauth","access":"old","refresh":"r","expires_at":1},"openrouter":{"type":"api_key","key":"sk-or-ok"}}}"#,
        )?;
        let loaded = AuthStore::load(&path)?;
        assert!(loaded.api_key("opencode").is_none());
        assert_eq!(loaded.api_key("openrouter").as_deref(), Some("sk-or-ok"));
        Ok(())
    }
}
