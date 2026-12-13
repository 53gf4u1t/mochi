use crate::fs_util::{atomic_write, atomic_write_private};
use crate::auth::{AuthStore, ProviderCredential};
use crate::session::{ConversationMeta, ProjectMeta, SessionStore, canonicalize_abs, sanitize_slug};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{fmt, fs, path::{Path, PathBuf}};

pub const DEFAULT_COMPANION_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_SPECIFIER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const DEFAULT_EXECUTOR_MODEL: &str = "meta/muse-ember-1.1:free";
pub const DEFAULT_DECIDER_MODEL: &str = "perplexity/pplx-decider-v1.3:free";
pub const DEFAULT_RESEARCH_MODEL: &str = "nvidia/nemotron-3.5-lightning:free";
pub const OPENCODE_COMPANION_MODEL: &str = "nemotron-3.5-super-vl-free";
pub const OPENCODE_SPECIFIER_MODEL: &str = "nemotron-3.5-super-vl-free";
pub const OPENCODE_EXECUTOR_MODEL: &str = "muse-ember-1.1-free";
pub const OPENCODE_DECIDER_MODEL: &str = "jev-1.13-free";
pub const OPENCODE_RESEARCH_MODEL: &str = "nemotron-3.5-lightning-free";
pub const DEFAULT_CLONE_MODEL: &str = "mlx-community/Qwen3.5-2B-OptiQ-4bit";
pub const DEFAULT_WEB_SEARCH_PORT: u16 = 18991;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeciderKind { #[default] Decision, Llm }
pub const DEFAULT_CLONE_URL: &str = "http://127.0.0.1:8000/v1/chat/completions"; pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.65;
pub const DEFAULT_OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/responses"; pub const DEFAULT_OPENCODE_URL: &str = "https://opencode.ai/inference/openai/v1/responses";
pub const DEFAULT_OPENROUTER_DECISIONS_URL: &str = "https://openrouter.ai/api/alpha/decisions"; pub const DEFAULT_OPENCODE_DECISIONS_URL: &str = "https://opencode.ai/inference/systemone/v1/systemone";
pub const DEFAULT_OPENROUTER_MODELS_URL: &str = "https://openrouter.ai/api/v1/models"; pub const DEFAULT_OPENCODE_MODELS_URL: &str = "https://opencode.ai/inference/v1/models";
pub const PERSONA_WRITING_GUIDE: &str = "How to write PERSONA.md (things hard to infer from Q&A):\n- Communication style: verbosity, directness, zero code jargon in high-level UX\n- Decision protocol: always show concrete trade-offs and catches instead of free lunches\n- Visual & UX taste: minimalism, motion, layout density, reference apps liked/disliked\n- Architecture & performance priorities: speed, low memory, implementation control";
#[derive(Debug)] pub enum ConfigError { Invalid(String) }
impl fmt::Display for ConfigError { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { match self { Self::Invalid(m) => write!(f, "Invalid configuration value: {m}") } } }
impl std::error::Error for ConfigError {}
pub fn validate_model_id(model: &str) -> Result<(), ConfigError> {
    if model.trim().is_empty() || model.trim().chars().any(char::is_whitespace) { return Err(ConfigError::Invalid(format!("invalid model ID '{model}' (must be non-empty without whitespace)"))); } Ok(())
}
pub fn mask_api_key(key: &str) -> String {
    let t = key.trim(); if t.is_empty() { return "(unset)".into(); } else if t.len() <= 12 { return "****".into(); }
    let (p, s): (String, String) = (t.chars().take(8).collect(), t.chars().rev().take(4).collect::<String>().chars().rev().collect()); format!("{p}...{s}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserSettings {
    #[serde(default = "d_prov")] pub provider: String,
    #[serde(default = "d_prio")] pub provider_priority: Vec<String>, #[serde(default)] pub disabled_providers: Vec<String>,
    #[serde(default)] pub openrouter_api_key: Option<String>, #[serde(default)] pub opencode_api_key: Option<String>,
    #[serde(default)] pub exa_api_key: Option<String>, #[serde(default = "d_true")] pub exa_enabled: bool,
    #[serde(default)] pub tinyfish_api_key: Option<String>, #[serde(default = "d_true")] pub tinyfish_enabled: bool,
    #[serde(default)] pub rustxng_enabled: bool,
    #[serde(skip)] pub auth: AuthStore, #[serde(skip)] pub auth_path: Option<PathBuf>,
    #[serde(default = "d_orch", alias = "orchestrator_model")] pub companion_model: String, #[serde(default = "d_spec")] pub specifier_model: String,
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
fn d_true() -> bool { true }
fn d_prov() -> String { "openrouter".into() } fn d_prio() -> Vec<String> { vec!["opencode".into(), "openrouter".into()] }
fn d_orch() -> String { DEFAULT_COMPANION_MODEL.into() } fn d_spec() -> String { DEFAULT_SPECIFIER_MODEL.into() } fn d_exec() -> String { DEFAULT_EXECUTOR_MODEL.into() }
fn d_decider() -> String { DEFAULT_DECIDER_MODEL.into() } fn d_research() -> String { DEFAULT_RESEARCH_MODEL.into() }
fn d_ws_port() -> u16 { DEFAULT_WEB_SEARCH_PORT } fn d_clone_model() -> String { DEFAULT_CLONE_MODEL.into() }
fn d_clone_url() -> String { DEFAULT_CLONE_URL.into() } fn d_dim() -> usize { 256 } fn d_conf() -> f32 { DEFAULT_CONFIDENCE_THRESHOLD }
fn d_cb() -> usize { 5 } fn d_ctx_ratio() -> f32 { 0.80 } fn d_turns() -> usize { 512 } fn d_harden() -> usize { 6 }
impl Default for UserSettings {
    fn default() -> Self {
        Self {
            provider: d_prov(), provider_priority: d_prio(), disabled_providers: vec!["opencode".into(), "openrouter".into()], openrouter_api_key: None, opencode_api_key: None, exa_api_key: None, exa_enabled: true, tinyfish_api_key: None, tinyfish_enabled: true, rustxng_enabled: false, auth: AuthStore::default(), auth_path: None, companion_model: d_orch(), specifier_model: d_spec(),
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
        env_dir("MOCHI_CONFIG_DIR").or_else(|| env_dir("XDG_CONFIG_HOME").map(|p| p.join("mochi"))).or_else(|| directories::ProjectDirs::from("", "", "mochi").map(|d| d.config_dir().to_path_buf())).or_else(|| env_dir("HOME").map(|p| p.join(".config").join("mochi"))).unwrap_or_else(|| PathBuf::from(".mochi"))
    }
    pub fn data_dir() -> PathBuf {
        env_dir("MOCHI_DATA_DIR").or_else(|| env_dir("MOCHI_CONFIG_DIR")).or_else(|| env_dir("XDG_DATA_HOME").map(|p| p.join("mochi"))).or_else(|| directories::ProjectDirs::from("", "", "mochi").map(|d| d.data_dir().to_path_buf())).or_else(|| env_dir("HOME").map(|p| p.join(".local").join("share").join("mochi"))).unwrap_or_else(|| PathBuf::from(".mochi"))
    }
    pub fn config_file_path() -> PathBuf { Self::config_dir().join("config.json") } pub fn persona_file_path() -> PathBuf { Self::config_dir().join("PERSONA.md") }
    pub fn auth_file_path() -> PathBuf { Self::config_dir().join("auth.json") }
    pub fn auth_file_path_for(config_path: &Path) -> PathBuf { config_path.parent().map(|p| p.join("auth.json")).unwrap_or_else(Self::auth_file_path) }
    pub fn rag_db_path() -> PathBuf { Self::data_dir().join("rag.db") } pub fn rag_index_path() -> PathBuf { Self::data_dir().join("rag.usearch") } pub fn training_jsonl_path() -> PathBuf { Self::data_dir().join("clone_training.jsonl") }

    pub fn is_opencode(&self) -> bool { self.effective_primary_provider() == "opencode" }
    pub fn provider_label_for(p: &str) -> &'static str { if p == "opencode" { "OpenCode" } else { "OpenRouter" } }
    pub fn provider_label(&self) -> &'static str { Self::provider_label_for(self.effective_primary_provider()) }
    pub fn responses_endpoint_for(p: &str) -> &'static str { if p == "opencode" { DEFAULT_OPENCODE_URL } else { DEFAULT_OPENROUTER_URL } }
    pub fn decisions_endpoint_for(p: &str) -> &'static str { if p == "opencode" { DEFAULT_OPENCODE_DECISIONS_URL } else { DEFAULT_OPENROUTER_DECISIONS_URL } }
    pub fn responses_endpoint(&self) -> &'static str { Self::responses_endpoint_for(self.effective_primary_provider()) }
    pub fn decisions_endpoint(&self) -> &'static str { Self::decisions_endpoint_for(self.effective_primary_provider()) }
    pub fn models_endpoint(&self) -> &'static str { if self.is_opencode() { DEFAULT_OPENCODE_MODELS_URL } else { DEFAULT_OPENROUTER_MODELS_URL } }
    pub fn normalized_priority(&self) -> Vec<String> {
        let mut out = Vec::new();
        for p in &self.provider_priority { if matches!(p.as_str(), "opencode" | "openrouter") && !out.contains(p) { out.push(p.clone()); } }
        for p in ["opencode", "openrouter"] { if !out.iter().any(|x| x == p) { out.push(p.into()); } }
        out
    }
    pub fn is_provider_enabled(&self, p: &str) -> bool { !self.disabled_providers.iter().any(|d| d == p) }
    pub fn set_provider_enabled(&mut self, p: &str, enabled: bool) {
        self.disabled_providers.retain(|d| d != p);
        if !enabled { self.disabled_providers.push(p.into()); }
    }
    pub fn active_providers(&self) -> Vec<(String, ProviderCredential)> {
        self.normalized_priority().into_iter().filter(|p| self.is_provider_enabled(p)).filter_map(|p| { let c = self.credential_for(&p)?; Some((p, c)) }).collect()
    }
    pub fn effective_primary_provider(&self) -> &str {
        for p in &self.provider_priority { if matches!(p.as_str(), "opencode" | "openrouter") && self.is_provider_enabled(p) && self.has_credential_for(p) { return p.as_str(); } }
        self.provider.as_str()
    }
    pub fn default_models_for(provider: &str) -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
        if provider == "opencode" { (OPENCODE_COMPANION_MODEL, OPENCODE_SPECIFIER_MODEL, OPENCODE_EXECUTOR_MODEL, OPENCODE_DECIDER_MODEL, OPENCODE_RESEARCH_MODEL) }
        else { (DEFAULT_COMPANION_MODEL, DEFAULT_SPECIFIER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_RESEARCH_MODEL) }
    }
    pub fn apply_provider_defaults(&mut self, provider: &str) {
        self.provider = provider.to_string();
        let mut prio = self.normalized_priority(); prio.retain(|p| p != provider); prio.insert(0, provider.into()); self.provider_priority = prio;
        let (o, s, e, d, r) = Self::default_models_for(provider);
        self.companion_model = o.into(); self.specifier_model = s.into(); self.executor_model = e.into(); self.decider_model = d.into(); self.research_model = r.into();
    }
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !matches!(self.provider.as_str(), "openrouter" | "opencode") { return Err(ConfigError::Invalid(format!("unsupported provider '{}' (supported: 'openrouter', 'opencode')", self.provider))); }
        if self.provider_priority.iter().any(|p| !matches!(p.as_str(), "openrouter" | "opencode")) { return Err(ConfigError::Invalid("provider_priority entries must be 'opencode' or 'openrouter'".into())); }
        validate_model_id(&self.companion_model)?; validate_model_id(&self.specifier_model)?; validate_model_id(&self.executor_model)?; validate_model_id(&self.clone_model)?; Ok(())
    }
    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let auth_path = Self::auth_file_path_for(path);
        let auth = AuthStore::load(&auth_path)?;
        if !path.exists() { let s = UserSettings { auth, auth_path: Some(auth_path), ..Default::default() }; return Ok(s); }
        let mut s: Self = serde_json::from_str(&fs::read_to_string(path).with_context(|| format!("read user config {}", path.display()))?).context("parse user config JSON")?;
        s.auth = auth; s.auth_path = Some(auth_path);
        s.validate()?; Ok(s)
    }
    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        self.auth.save(Self::auth_file_path_for(path.as_ref()))?;
        atomic_write_private(path, serde_json::to_string_pretty(self)?)
    }
    pub fn credential_for(&self, provider: &str) -> Option<ProviderCredential> {
        let store_path = self.auth_path.clone().unwrap_or_else(Self::auth_file_path);
        if let Some(c) = self.auth.runtime_credential(provider, &store_path) { return Some(c); }
        let (legacy, env) = if provider == "opencode" { (self.opencode_api_key.as_deref(), "OPENCODE_API_KEY") } else { (self.openrouter_api_key.as_deref(), "OPENROUTER_API_KEY") };
        legacy.map(str::trim).filter(|s| !s.is_empty()).map(|s| ProviderCredential::api_key(s.to_string()))
            .or_else(|| std::env::var(env).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).map(ProviderCredential::api_key))
    }
    pub fn has_credential_for(&self, provider: &str) -> bool { self.credential_for(provider).is_some() }
    pub fn has_enabled_credential(&self) -> bool { !self.active_providers().is_empty() }
    pub fn resolve_api_key_for(&self, provider: &str) -> Option<String> {
        match self.credential_for(provider) {
            Some(ProviderCredential::ApiKey(k)) => Some(k),
            _ => None,
        }
    }
    pub fn set_api_key_for(&mut self, provider: &str, key: String) { self.clear_legacy_key_for(provider); self.auth.set_api_key(provider, key); }
    pub fn set_api_key(&mut self, key: String) { let p = self.provider.clone(); self.set_api_key_for(&p, key); }
    pub fn clear_legacy_key_for(&mut self, provider: &str) { if provider == "opencode" { self.opencode_api_key = None; } else { self.openrouter_api_key = None; } }
    pub fn clear_credential_for(&mut self, provider: &str) { self.auth.remove(provider); self.clear_legacy_key_for(provider); }
    pub fn resolve_exa_api_key(&self) -> Option<String> {
        self.exa_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
            .or_else(|| std::env::var("EXA_API_KEY").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
    }
    pub fn resolve_tinyfish_api_key(&self) -> Option<String> {
        self.tinyfish_api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
            .or_else(|| std::env::var("TINYFISH_API_KEY").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
    }
    pub fn is_tinyfish_active(&self) -> bool { self.tinyfish_enabled && self.resolve_tinyfish_api_key().is_some() }
    pub fn is_exa_active(&self) -> bool { self.exa_enabled && self.resolve_exa_api_key().is_some() }
    pub fn is_rustxng_active(&self) -> bool { self.rustxng_enabled || self.web_search_url.is_some() }
    pub fn active_search_summary(&self) -> String {
        let mut parts = Vec::new();
        if self.is_tinyfish_active() { parts.push("TinyFish"); }
        if self.is_exa_active() { parts.push("Exa"); }
        if self.is_rustxng_active() { parts.push("RustXNG"); }
        if parts.is_empty() { "None (configure in Setup -> Search)".into() } else { parts.join(" · ") }
    }
}

#[derive(Debug, Clone)]
pub struct MochiConfig {
    pub workspace_dir: PathBuf, pub cache_dir: PathBuf, pub state_dir: PathBuf,
    pub project_id: Option<String>, pub project_name: String, pub project_data_dir: PathBuf,
    pub conversation_id: Option<String>, pub conversation_title: String, pub conversation_dir: PathBuf,
    pub executor_transcript_override: Option<PathBuf>, pub extra_allowed_paths: Vec<PathBuf>, pub sandbox_enabled: bool,
    pub rag_db_path: PathBuf, pub rag_index_path: PathBuf, pub training_jsonl_path: PathBuf,
    pub companion_model: String, pub specifier_model: String, pub executor_model: String, pub decider_model: String, pub decider_kind: DeciderKind,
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
            cache_dir: root.join(".spec_cache"), project_id: None, project_name, project_data_dir: state_dir.clone(),
            conversation_id: None, conversation_title: "default".into(), conversation_dir: state_dir.clone(),
            executor_transcript_override: None, extra_allowed_paths: Vec::new(), sandbox_enabled: true,
            rag_db_path: state_dir.join("rag.db"), rag_index_path: state_dir.join("rag.usearch"), training_jsonl_path: state_dir.join("clone_training.jsonl"),
            state_dir, persona_path: UserSettings::persona_file_path(), workspace_dir: root,
            companion_model: d_orch(), specifier_model: d_spec(), executor_model: d_exec(), decider_model: d_decider(), decider_kind: DeciderKind::Decision,
            research_model: d_research(), web_search_port: d_ws_port(), web_search_url: None,
            clone_model: d_clone_model(), clone_adapter: None, openrouter_url: DEFAULT_OPENROUTER_URL.into(), clone_url: d_clone_url(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD, circuit_breaker_threshold: d_cb(), context_budget_ratio: d_ctx_ratio(), context_limit_override: None,
            max_timeout_sec: 300, max_specifier_turns: d_turns(), max_executor_turns: d_turns(), max_hardening_rounds: d_harden(),
        }
    }

    pub fn with_settings(mut self, s: &UserSettings) -> Self {
        self.openrouter_url = s.responses_endpoint().into(); self.companion_model = s.companion_model.clone(); self.specifier_model = s.specifier_model.clone();
        self.executor_model = s.executor_model.clone(); self.decider_model = s.decider_model.clone(); self.decider_kind = s.decider_kind;
        self.research_model = s.research_model.clone(); self.web_search_port = s.web_search_port; self.web_search_url = s.web_search_url.clone();
        self.clone_model = s.clone_model.clone(); self.clone_adapter = s.clone_adapter.clone(); self.clone_url = s.clone_url.clone();
        self.confidence_threshold = s.confidence_threshold; self.circuit_breaker_threshold = s.circuit_breaker_threshold; self.context_budget_ratio = s.context_budget_ratio;
        self.context_limit_override = s.context_limit_override; self.max_specifier_turns = s.max_specifier_turns; self.max_executor_turns = s.max_executor_turns; self.max_hardening_rounds = s.max_hardening_rounds; self
    }
    pub fn effective_context_budget(&self, model_context_len: Option<usize>) -> usize {
        if let Some(ov) = self.context_limit_override { return ov.max(1024); }
        ((model_context_len.unwrap_or(128_000) as f32) * self.context_budget_ratio.clamp(0.1, 1.0)).max(1024.0) as usize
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
        validate_model_id(&self.companion_model)?; validate_model_id(&self.specifier_model)?;
        validate_model_id(&self.executor_model)?; validate_model_id(&self.decider_model)?; validate_model_id(&self.research_model)?; validate_model_id(&self.clone_model)?;
        if !(0.0..=1.0).contains(&self.confidence_threshold) { return Err(ConfigError::Invalid("confidence_threshold must be between 0.0 and 1.0".into())); }
        if self.circuit_breaker_threshold == 0 || self.max_timeout_sec == 0 { return Err(ConfigError::Invalid("circuit_breaker_threshold and max_timeout_sec must be >= 1".into())); }
        Ok(())
    }

    pub fn rag_db_path(&self) -> PathBuf { self.rag_db_path.clone() } pub fn rag_index_path(&self) -> PathBuf { self.rag_index_path.clone() }
    pub fn training_jsonl_path(&self) -> PathBuf { self.training_jsonl_path.clone() } pub fn ledger_path(&self) -> PathBuf { self.conversation_dir.join("ledger.json") }
    pub fn companion_transcript_path(&self) -> PathBuf { self.conversation_dir.join("companion.jsonl") } pub fn research_dir(&self) -> PathBuf { self.conversation_dir.join("subconversations/research") }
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
pub fn save_persona(path: impl AsRef<Path>, content: &str) -> Result<()> { atomic_write(path, content) }
