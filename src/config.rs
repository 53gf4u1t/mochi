use crate::session::{ConversationMeta, ProjectMeta, SessionStore, canonicalize_abs, sanitize_slug};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_ORCHESTRATOR_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_SPECIFIER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_EXECUTOR_MODEL: &str = "meta/muse-ember-1.1:free";
pub const DEFAULT_DECIDER_MODEL: &str = "perplexity/pplx-decider-v1.3:free";
pub const DEFAULT_RESEARCH_MODEL: &str = "nvidia/nemotron-3.5-lightning:free";
pub const DEFAULT_CLONE_MODEL: &str = "mlx-community/Qwen3.5-2B-OptiQ-4bit";
pub const DEFAULT_WEB_SEARCH_PORT: u16 = 18991;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeciderKind { #[default] Decision, Llm }
pub const DEFAULT_CLONE_URL: &str = "http://127.0.0.1:8000/v1/chat/completions";
pub const DEFAULT_OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/responses";
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.65;

pub const PERSONA_WRITING_GUIDE: &str = "\
How to write PERSONA.md (things hard to infer from Q&A):\n\
- Communication style: verbosity, directness, zero code jargon in high-level UX\n\
- Decision protocol: always show concrete trade-offs and catches instead of free lunches\n\
- Visual & UX taste: minimalism, motion, layout density, reference apps liked/disliked\n\
- Architecture & performance priorities: speed, low memory, implementation control";

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Invalid configuration value: {0}")]
    Invalid(String),
}

pub fn validate_model_id(model: &str) -> Result<(), ConfigError> {
    let trimmed = model.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(ConfigError::Invalid(format!("invalid model ID '{model}' (must be non-empty without whitespace)")));
    }
    Ok(())
}

pub fn mask_api_key(key: &str) -> String {
    let trimmed = key.trim();
    if trimmed.is_empty() { return "(unset)".to_string(); }
    if trimmed.len() <= 12 { return "****".to_string(); }
    let prefix: String = trimmed.chars().take(8).collect();
    let suffix: String = trimmed.chars().rev().take(4).collect::<String>().chars().rev().collect();
    format!("{prefix}...{suffix}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserSettings {
    #[serde(default = "d_prov")] pub provider: String,
    #[serde(default)] pub openrouter_api_key: Option<String>, #[serde(default)] pub exa_api_key: Option<String>,
    #[serde(default = "d_orch")] pub orchestrator_model: String, #[serde(default = "d_spec")] pub specifier_model: String,
    #[serde(default = "d_exec")] pub executor_model: String, #[serde(default = "d_decider")] pub decider_model: String,
    #[serde(default)] pub decider_kind: DeciderKind, #[serde(default = "d_research")] pub research_model: String,
    #[serde(default = "d_ws_port")] pub web_search_port: u16, #[serde(default)] pub web_search_url: Option<String>,
    #[serde(default = "d_clone_model")] pub clone_model: String,
    #[serde(default)] pub clone_adapter: Option<String>, #[serde(default = "d_clone_url")] pub clone_url: String,
    #[serde(default = "d_dim")] pub embed_dim: usize, #[serde(default = "d_conf")] pub confidence_threshold: f32,
    #[serde(default = "d_cb")] pub circuit_breaker_threshold: usize, #[serde(default = "d_ctx_ratio")] pub context_budget_ratio: f32,
    #[serde(default)] pub context_limit_override: Option<usize>,
    #[serde(default = "d_turns")] pub max_specifier_turns: usize, #[serde(default = "d_turns")] pub max_executor_turns: usize, #[serde(default = "d_harden")] pub max_hardening_rounds: usize,
    #[serde(default)] pub clone_tune: crate::clone_trainer::CloneTuneConfig,
}
fn d_prov() -> String { "openrouter".into() } fn d_orch() -> String { DEFAULT_ORCHESTRATOR_MODEL.into() }
fn d_spec() -> String { DEFAULT_SPECIFIER_MODEL.into() } fn d_exec() -> String { DEFAULT_EXECUTOR_MODEL.into() }
fn d_decider() -> String { DEFAULT_DECIDER_MODEL.into() } fn d_research() -> String { DEFAULT_RESEARCH_MODEL.into() }
fn d_ws_port() -> u16 { DEFAULT_WEB_SEARCH_PORT } fn d_clone_model() -> String { DEFAULT_CLONE_MODEL.into() }
fn d_clone_url() -> String { DEFAULT_CLONE_URL.into() } fn d_dim() -> usize { 256 } fn d_conf() -> f32 { DEFAULT_CONFIDENCE_THRESHOLD }
fn d_cb() -> usize { 5 } fn d_ctx_ratio() -> f32 { 0.80 } fn d_turns() -> usize { 512 } fn d_harden() -> usize { 6 }
impl Default for UserSettings {
    fn default() -> Self {
        Self {
            provider: d_prov(), openrouter_api_key: None, exa_api_key: None, orchestrator_model: d_orch(), specifier_model: d_spec(),
            executor_model: d_exec(), decider_model: d_decider(), decider_kind: DeciderKind::Decision, research_model: d_research(),
            web_search_port: d_ws_port(), web_search_url: None, clone_model: d_clone_model(), clone_adapter: None,
            clone_url: d_clone_url(), embed_dim: d_dim(), confidence_threshold: d_conf(), circuit_breaker_threshold: d_cb(),
            context_budget_ratio: d_ctx_ratio(), context_limit_override: None,
            max_specifier_turns: d_turns(), max_executor_turns: d_turns(), max_hardening_rounds: d_harden(), clone_tune: Default::default(),
        }
    }
}

fn env_dir(name: &str) -> Option<PathBuf> { std::env::var(name).ok().filter(|v| !v.trim().is_empty()).map(PathBuf::from) }

impl UserSettings {
    pub fn config_dir() -> PathBuf {
        env_dir("MOCHI_CONFIG_DIR").or_else(|| env_dir("XDG_CONFIG_HOME").map(|p| p.join("mochi")))
            .or_else(|| directories::ProjectDirs::from("", "", "mochi").map(|d| d.config_dir().to_path_buf()))
            .or_else(|| env_dir("HOME").map(|p| p.join(".config").join("mochi"))).unwrap_or_else(|| PathBuf::from(".mochi"))
    }
    pub fn data_dir() -> PathBuf {
        env_dir("MOCHI_DATA_DIR").or_else(|| env_dir("MOCHI_CONFIG_DIR"))
            .or_else(|| env_dir("XDG_DATA_HOME").map(|p| p.join("mochi")))
            .or_else(|| directories::ProjectDirs::from("", "", "mochi").map(|d| d.data_dir().to_path_buf()))
            .or_else(|| env_dir("HOME").map(|p| p.join(".local").join("share").join("mochi"))).unwrap_or_else(|| PathBuf::from(".mochi"))
    }
    pub fn config_file_path() -> PathBuf { Self::config_dir().join("config.json") }
    pub fn persona_file_path() -> PathBuf { Self::config_dir().join("PERSONA.md") }
    pub fn rag_db_path() -> PathBuf { Self::data_dir().join("rag.db") }
    pub fn rag_index_path() -> PathBuf { Self::data_dir().join("rag.usearch") }
    pub fn training_jsonl_path() -> PathBuf { Self::data_dir().join("clone_training.jsonl") }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.provider != "openrouter" { return Err(ConfigError::Invalid(format!("unsupported provider '{}' (only 'openrouter' is supported)", self.provider))); }
        validate_model_id(&self.orchestrator_model)?; validate_model_id(&self.specifier_model)?;
        validate_model_id(&self.executor_model)?; validate_model_id(&self.clone_model)?;
        Ok(())
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() { return Ok(Self::default()); }
        let raw = fs::read_to_string(path).with_context(|| format!("read user config {}", path.display()))?;
        let settings: Self = serde_json::from_str(&raw).context("parse user config JSON")?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        #[cfg(unix)] {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn resolve_api_key(&self) -> Option<String> {
        self.openrouter_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or_else(|| std::env::var("OPENROUTER_API_KEY").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
    }
    pub fn resolve_exa_api_key(&self) -> Option<String> {
        self.exa_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or_else(|| std::env::var("EXA_API_KEY").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
    }
}

#[derive(Debug, Clone)]
pub struct MochiConfig {
    pub workspace_dir: PathBuf, pub cache_dir: PathBuf, pub state_dir: PathBuf,
    pub project_id: Option<String>, pub project_name: String, pub project_data_dir: PathBuf,
    pub conversation_id: Option<String>, pub conversation_title: String, pub conversation_dir: PathBuf,
    pub executor_transcript_override: Option<PathBuf>, pub extra_allowed_paths: Vec<PathBuf>, pub sandbox_enabled: bool,
    pub rag_db_path: PathBuf, pub rag_index_path: PathBuf, pub training_jsonl_path: PathBuf,
    pub orchestrator_model: String, pub specifier_model: String, pub executor_model: String, pub decider_model: String, pub decider_kind: DeciderKind,
    pub research_model: String, pub web_search_port: u16, pub web_search_url: Option<String>, pub clone_model: String, pub clone_adapter: Option<String>,
    pub openrouter_url: String, pub clone_url: String,
    pub confidence_threshold: f32, pub circuit_breaker_threshold: usize,
    pub context_budget_ratio: f32, pub context_limit_override: Option<usize>,
    pub max_timeout_sec: u64, pub max_specifier_turns: usize, pub max_executor_turns: usize, pub max_hardening_rounds: usize, pub persona_path: PathBuf,
}

impl MochiConfig {
    pub fn for_workspace(workspace: impl AsRef<Path>) -> Self {
        let root = workspace.as_ref().to_path_buf();
        let state_dir = root.join(".mochi");
        let project_name = canonicalize_abs(&root).file_name().and_then(|s| s.to_str()).filter(|s| !s.trim().is_empty()).unwrap_or("project").to_string();
        Self {
            cache_dir: root.join(".spec_cache"),
            project_id: None, project_name, project_data_dir: state_dir.clone(),
            conversation_id: None, conversation_title: "default".into(), conversation_dir: state_dir.clone(),
            executor_transcript_override: None, extra_allowed_paths: Vec::new(), sandbox_enabled: true,
            rag_db_path: state_dir.join("rag.db"), rag_index_path: state_dir.join("rag.usearch"),
            training_jsonl_path: state_dir.join("clone_training.jsonl"),
            state_dir, persona_path: UserSettings::persona_file_path(), workspace_dir: root,
            orchestrator_model: d_orch(), specifier_model: d_spec(), executor_model: d_exec(), decider_model: d_decider(), decider_kind: DeciderKind::Decision,
            research_model: d_research(), web_search_port: d_ws_port(), web_search_url: None,
            clone_model: d_clone_model(), clone_adapter: None, openrouter_url: DEFAULT_OPENROUTER_URL.into(), clone_url: d_clone_url(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD, circuit_breaker_threshold: d_cb(),
            context_budget_ratio: d_ctx_ratio(), context_limit_override: None,
            max_timeout_sec: 300, max_specifier_turns: d_turns(), max_executor_turns: d_turns(), max_hardening_rounds: d_harden(),
        }
    }

    pub fn with_settings(mut self, settings: &UserSettings) -> Self {
        self.orchestrator_model = settings.orchestrator_model.clone(); self.specifier_model = settings.specifier_model.clone();
        self.executor_model = settings.executor_model.clone(); self.decider_model = settings.decider_model.clone(); self.decider_kind = settings.decider_kind;
        self.research_model = settings.research_model.clone(); self.web_search_port = settings.web_search_port; self.web_search_url = settings.web_search_url.clone();
        self.clone_model = settings.clone_model.clone(); self.clone_adapter = settings.clone_adapter.clone();
        self.clone_url = settings.clone_url.clone(); self.confidence_threshold = settings.confidence_threshold;
        self.circuit_breaker_threshold = settings.circuit_breaker_threshold; self.context_budget_ratio = settings.context_budget_ratio;
        self.context_limit_override = settings.context_limit_override;
        self.max_specifier_turns = settings.max_specifier_turns; self.max_executor_turns = settings.max_executor_turns; self.max_hardening_rounds = settings.max_hardening_rounds;
        self
    }

    pub fn effective_context_budget(&self, model_context_len: Option<usize>) -> usize {
        if let Some(ov) = self.context_limit_override { return ov.max(1024); }
        let base = model_context_len.unwrap_or(128_000);
        ((base as f32) * self.context_budget_ratio.clamp(0.1, 1.0)).max(1024.0) as usize
    }

    pub fn with_global_user_store(mut self) -> Self {
        self.rag_db_path = UserSettings::rag_db_path(); self.rag_index_path = UserSettings::rag_index_path(); self.training_jsonl_path = UserSettings::training_jsonl_path(); self
    }

    pub fn with_conversation(mut self, store: &SessionStore, project: &ProjectMeta, conv: &ConversationMeta) -> Self {
        let (pdir, cdir) = (store.project_dir(&project.id), store.conversation_dir(&project.id, &conv.id));
        self.project_id = Some(project.id.clone()); self.project_name = project.name.clone(); self.project_data_dir = pdir;
        self.conversation_id = Some(conv.id.clone()); self.conversation_title = conv.title.clone(); self.conversation_dir = cdir.clone();
        self.state_dir = cdir; self.cache_dir = store.conv_cache_dir(&project.id, &conv.id);
        for p in project.allowed_paths.iter().chain(conv.allowed_paths.iter()) {
            if !self.extra_allowed_paths.contains(p) { self.extra_allowed_paths.push(p.clone()); }
        }
        self
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_model_id(&self.orchestrator_model)?; validate_model_id(&self.specifier_model)?;
        validate_model_id(&self.executor_model)?; validate_model_id(&self.decider_model)?; validate_model_id(&self.research_model)?; validate_model_id(&self.clone_model)?;
        if !(0.0..=1.0).contains(&self.confidence_threshold) { return Err(ConfigError::Invalid("confidence_threshold must be between 0.0 and 1.0".into())); }
        if self.circuit_breaker_threshold == 0 || self.max_timeout_sec == 0 { return Err(ConfigError::Invalid("circuit_breaker_threshold and max_timeout_sec must be >= 1".into())); }
        Ok(())
    }

    pub fn rag_db_path(&self) -> PathBuf { self.rag_db_path.clone() } pub fn rag_index_path(&self) -> PathBuf { self.rag_index_path.clone() }
    pub fn training_jsonl_path(&self) -> PathBuf { self.training_jsonl_path.clone() } pub fn ledger_path(&self) -> PathBuf { self.conversation_dir.join("ledger.json") }
    pub fn orchestrator_transcript_path(&self) -> PathBuf { self.conversation_dir.join("orchestrator.jsonl") } pub fn research_dir(&self) -> PathBuf { self.conversation_dir.join("subconversations/research") }
    pub fn project_scratchpad_dir(&self) -> PathBuf { self.project_data_dir.join("scratchpad") } pub fn conv_scratchpad_dir(&self) -> PathBuf { self.conversation_dir.join("scratchpad") } pub fn conv_assets_dir(&self) -> PathBuf { self.conversation_dir.join("assets") }
    pub fn probes_dir(&self) -> PathBuf { self.state_dir.join("probes") } pub fn adapters_dir(&self) -> PathBuf { self.state_dir.join("adapters") } pub fn worktrees_dir(&self) -> PathBuf { self.state_dir.join("worktrees") }
    pub fn session_id(&self, role: &str, instance: &str) -> String {
        let (p, c) = (self.project_id.as_deref().unwrap_or(&self.project_name), self.conversation_id.as_deref().unwrap_or("default"));
        format!("mochi:{p}:{c}:{role}:{instance}")
    }
    pub fn transcript_path(&self) -> PathBuf {
        if let Some(p) = &self.executor_transcript_override { return p.clone(); }
        if self.conversation_id.is_some() { self.conversation_dir.join("subconversations/executors/default.jsonl") } else { self.state_dir.join("transcript.jsonl") }
    }
    pub fn executor_thread_transcript_path(&self, thread: &str) -> PathBuf {
        let slug = sanitize_slug(thread);
        if self.conversation_id.is_some() { self.conversation_dir.join(format!("subconversations/executors/{slug}.jsonl")) } else { self.state_dir.join(format!("transcript-{slug}.jsonl")) }
    }
    pub fn specifier_transcript_path(&self) -> PathBuf {
        if self.conversation_id.is_some() { self.conversation_dir.join("subconversations/specifier.jsonl") } else { self.state_dir.join("specifier_transcript.jsonl") }
    }
}

pub fn load_persona(path: impl AsRef<Path>) -> String { fs::read_to_string(path).unwrap_or_default() }
pub fn save_persona(path: impl AsRef<Path>, content: &str) -> Result<()> {
    let p = path.as_ref(); if let Some(par) = p.parent() { fs::create_dir_all(par)?; }
    let tmp = p.with_extension(format!("tmp.{}", std::process::id())); fs::write(&tmp, content)?; fs::rename(&tmp, p)?; Ok(())
}
