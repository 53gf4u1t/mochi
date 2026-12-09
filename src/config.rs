use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_ORCHESTRATOR_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_SPECIFIER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_EXECUTOR_MODEL: &str = "meta/muse-ember-1.1:free";
pub const DEFAULT_CLONE_URL: &str = "http://127.0.0.1:8000/v1/chat/completions";
pub const DEFAULT_OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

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
            persona_path: root.join("persona.md"),
            workspace_dir: root,
            orchestrator_model: DEFAULT_ORCHESTRATOR_MODEL.to_string(),
            specifier_model: DEFAULT_SPECIFIER_MODEL.to_string(),
            executor_model: DEFAULT_EXECUTOR_MODEL.to_string(),
            openrouter_url: DEFAULT_OPENROUTER_URL.to_string(),
            clone_url: DEFAULT_CLONE_URL.to_string(),
            confidence_threshold: 0.75,
            circuit_breaker_threshold: 3,
            max_timeout_sec: 300,
            max_executor_turns: 20,
        }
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
}

/// Loads `persona.md` if present, returning an empty string when missing.
pub fn load_persona(path: impl AsRef<Path>) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
