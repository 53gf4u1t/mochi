use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_ORCHESTRATOR_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_SPECIFIER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_EXECUTOR_MODEL: &str = "meta/muse-ember-1.1:free";
pub const DEFAULT_CLONE_URL: &str = "http://127.0.0.1:8000/v1/chat/completions";
pub const DEFAULT_OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.65;

pub const PERSONA_WRITING_GUIDE: &str = "\
How to write persona.md (things hard to infer via Q&A):\n\
- Communication style (concise vs detailed, no jargon)\n\
- Technical depth & control preferences\n\
- Aesthetic & UX taste (e.g., Linear minimalism vs dense dashboards)\n\
- Decision protocol (e.g., always show concrete trade-offs & catches)\n\
- Performance / memory / architecture priorities";

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Paid or non-free model blocked by Mochi $0.00 policy: '{0}' (must end with ':free')")]
    PaidModelBlocked(String),
    #[error("Invalid configuration value: {0}")]
    Invalid(String),
}

/// Enforces Mochi's strict $0.00 OpenRouter policy: only `:free` models are allowed.
pub fn validate_free_model(model: &str) -> Result<(), ConfigError> {
    let trimmed = model.trim();
    if trimmed.len() <= ":free".len() || !trimmed.ends_with(":free") {
        return Err(ConfigError::PaidModelBlocked(model.to_string()));
    }
    Ok(())
}

/// Masks an API key so only prefix and last 4 characters are visible.
pub fn mask_api_key(key: &str) -> String {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return "(unset)".to_string();
    }
    if trimmed.len() <= 12 {
        return "****".to_string();
    }
    let prefix: String = trimmed.chars().take(8).collect();
    let suffix: String = trimmed
        .chars()
        .rev()
        .take(4)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    format!("{prefix}...{suffix}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserSettings {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default)]
    pub openrouter_api_key: Option<String>,
    #[serde(default = "default_orch_model")]
    pub orchestrator_model: String,
    #[serde(default = "default_spec_model")]
    pub specifier_model: String,
    #[serde(default = "default_exec_model")]
    pub executor_model: String,
    #[serde(default = "default_clone_url")]
    pub clone_url: String,
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    #[serde(default = "default_conf_threshold")]
    pub confidence_threshold: f32,
    #[serde(default = "default_cb_threshold")]
    pub circuit_breaker_threshold: usize,
}

fn default_provider() -> String {
    "openrouter".to_string()
}
fn default_orch_model() -> String {
    DEFAULT_ORCHESTRATOR_MODEL.to_string()
}
fn default_spec_model() -> String {
    DEFAULT_SPECIFIER_MODEL.to_string()
}
fn default_exec_model() -> String {
    DEFAULT_EXECUTOR_MODEL.to_string()
}
fn default_clone_url() -> String {
    DEFAULT_CLONE_URL.to_string()
}
fn default_embed_dim() -> usize {
    256
}
fn default_conf_threshold() -> f32 {
    DEFAULT_CONFIDENCE_THRESHOLD
}
fn default_cb_threshold() -> usize {
    3
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            openrouter_api_key: None,
            orchestrator_model: default_orch_model(),
            specifier_model: default_spec_model(),
            executor_model: default_exec_model(),
            clone_url: default_clone_url(),
            embed_dim: default_embed_dim(),
            confidence_threshold: default_conf_threshold(),
            circuit_breaker_threshold: default_cb_threshold(),
        }
    }
}

impl UserSettings {
    pub fn config_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("MOCHI_CONFIG_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg).join("mochi");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home).join(".config").join("mochi");
        }
        PathBuf::from(".mochi")
    }

    pub fn config_file_path() -> PathBuf {
        Self::config_dir().join("config.json")
    }

    pub fn persona_file_path() -> PathBuf {
        Self::config_dir().join("persona.md")
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.provider != "openrouter" {
            return Err(ConfigError::Invalid(format!(
                "unsupported provider '{}' (only 'openrouter' is supported)",
                self.provider
            )));
        }
        validate_free_model(&self.orchestrator_model)?;
        validate_free_model(&self.specifier_model)?;
        validate_free_model(&self.executor_model)?;
        Ok(())
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read user config {}", path.display()))?;
        let settings: Self = serde_json::from_str(&raw).context("parse user config JSON")?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(k) = &self.openrouter_api_key
            && !k.trim().is_empty()
        {
            return Some(k.trim().to_string());
        }
        std::env::var("OPENROUTER_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone)]
pub struct MochiConfig {
    pub workspace_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub state_dir: PathBuf,
    pub orchestrator_model: String,
    pub specifier_model: String,
    pub executor_model: String,
    pub openrouter_url: String,
    pub clone_url: String,
    pub confidence_threshold: f32,
    pub circuit_breaker_threshold: usize,
    pub max_timeout_sec: u64,
    pub max_executor_turns: usize,
    pub persona_path: PathBuf,
}

impl MochiConfig {
    pub fn for_workspace(workspace: impl AsRef<Path>) -> Self {
        let root = workspace.as_ref().to_path_buf();
        Self {
            cache_dir: root.join(".spec_cache"),
            state_dir: root.join(".mochi"),
            persona_path: UserSettings::persona_file_path(),
            workspace_dir: root,
            orchestrator_model: DEFAULT_ORCHESTRATOR_MODEL.to_string(),
            specifier_model: DEFAULT_SPECIFIER_MODEL.to_string(),
            executor_model: DEFAULT_EXECUTOR_MODEL.to_string(),
            openrouter_url: DEFAULT_OPENROUTER_URL.to_string(),
            clone_url: DEFAULT_CLONE_URL.to_string(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            circuit_breaker_threshold: 3,
            max_timeout_sec: 300,
            max_executor_turns: 20,
        }
    }

    pub fn with_settings(mut self, settings: &UserSettings) -> Self {
        self.orchestrator_model = settings.orchestrator_model.clone();
        self.specifier_model = settings.specifier_model.clone();
        self.executor_model = settings.executor_model.clone();
        self.clone_url = settings.clone_url.clone();
        self.confidence_threshold = settings.confidence_threshold;
        self.circuit_breaker_threshold = settings.circuit_breaker_threshold;
        self
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_free_model(&self.orchestrator_model)?;
        validate_free_model(&self.specifier_model)?;
        validate_free_model(&self.executor_model)?;
        if !(0.0..=1.0).contains(&self.confidence_threshold) {
            return Err(ConfigError::Invalid(
                "confidence_threshold must be between 0.0 and 1.0".into(),
            ));
        }
        if self.circuit_breaker_threshold == 0 {
            return Err(ConfigError::Invalid(
                "circuit_breaker_threshold must be >= 1".into(),
            ));
        }
        if self.max_timeout_sec == 0 {
            return Err(ConfigError::Invalid("max_timeout_sec must be >= 1".into()));
        }
        Ok(())
    }

    pub fn rag_db_path(&self) -> PathBuf {
        self.state_dir.join("clone_rag.db")
    }

    pub fn training_jsonl_path(&self) -> PathBuf {
        self.state_dir.join("clone_training.jsonl")
    }

    pub fn ledger_path(&self) -> PathBuf {
        self.state_dir.join("ledger.json")
    }

    pub fn transcript_path(&self) -> PathBuf {
        self.state_dir.join("transcript.jsonl")
    }

    pub fn probes_dir(&self) -> PathBuf {
        self.state_dir.join("probes")
    }
}

/// Loads `persona.md` if present, returning an empty string when missing.
pub fn load_persona(path: impl AsRef<Path>) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// Atomically writes user persona text to `path`.
pub fn save_persona(path: impl AsRef<Path>, content: &str) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, content)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn free_model_guardrail_blocks_paid_models() {
        assert!(validate_free_model(DEFAULT_ORCHESTRATOR_MODEL).is_ok());
        assert!(validate_free_model(DEFAULT_EXECUTOR_MODEL).is_ok());
        assert!(validate_free_model("openai/gpt-4o").is_err());
        assert!(validate_free_model("anthropic/claude-3.5-sonnet").is_err());
        assert!(validate_free_model("").is_err());
        assert!(validate_free_model(":free").is_err());
    }

    #[test]
    fn config_validation_catches_invalid_fields() {
        let mut cfg = MochiConfig::for_workspace(".");
        assert!(cfg.validate().is_ok());
        cfg.executor_model = "openai/gpt-4o-mini".into();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn user_settings_and_persona_save_load_0600_and_masking() -> Result<()> {
        let dir = tempdir()?;
        let cfg_path = dir.path().join("mochi/config.json");
        let persona_path = dir.path().join("mochi/persona.md");
        let settings = UserSettings {
            openrouter_api_key: Some("sk-or-v1-1234567890abcdef".into()),
            ..UserSettings::default()
        };
        settings.save_to(&cfg_path)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&cfg_path)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = UserSettings::load_from(&cfg_path)?;
        assert_eq!(loaded.provider, "openrouter");
        assert_eq!(
            mask_api_key(loaded.openrouter_api_key.as_deref().unwrap()),
            "sk-or-v1...cdef"
        );

        save_persona(&persona_path, "- Concise, zero jargon\n- Show trade-offs\n")?;
        assert!(load_persona(&persona_path).contains("Show trade-offs"));
        Ok(())
    }
}
