use crate::fs_util::{atomic_write, atomic_write_private};
use crate::auth::{AuthStore, OauthTokens, ProviderCredential};
use crate::session::{ConversationMeta, ProjectMeta, SessionStore, canonicalize_abs, sanitize_slug};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, fs, path::{Path, PathBuf}};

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
pub const FREELLMAPI_MODEL: &str = "auto";
pub const DEFAULT_FREELLMAPI_URL: &str = "http://127.0.0.1:31415";
pub const DEFAULT_CLONE_MODEL: &str = "mlx-community/Qwen3.5-2B-OptiQ-4bit";
pub const DEFAULT_WEB_SEARCH_PORT: u16 = 18991;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeciderKind { #[default] Decision, Llm }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    Companion = 0,
    Specifier = 1,
    Executor = 2,
    Decider = 3,
    Research = 4,
    SystemEnhancer = 5,
}

impl ModelRole {
    pub const ALL: [ModelRole; 6] = [
        Self::Companion,
        Self::Specifier,
        Self::Executor,
        Self::Decider,
        Self::Research,
        Self::SystemEnhancer,
    ];
    pub fn index(self) -> usize { self as usize }
    pub fn from_index(idx: usize) -> Self { Self::ALL[idx.min(Self::ALL.len() - 1)] }
    pub fn label(self) -> &'static str {
        match self {
            Self::Companion => "Companion",
            Self::Specifier => "Specifier",
            Self::Executor => "Executor",
            Self::Decider => "Decider",
            Self::Research => "Research",
            Self::SystemEnhancer => "Enhancer",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            Self::Companion => "companion",
            Self::Specifier => "specifier",
            Self::Executor => "executor",
            Self::Decider => "decider",
            Self::Research => "research",
            Self::SystemEnhancer => "enhancer",
        }
    }
}

/// User-configurable Extensions discovery & self-evolution policy (Skills, MCPs, Plugins).
/// All shared external discovery checkboxes default to `false` (None) so Mochi starts isolated
/// and never mutates folders shared with other agents (`~/.agents/skills`, `.claude/skills`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionsSettings {
    /// Sync `~/.agents/skills` (shared with Antigravity, OpenCode, Codex) read-only into Mochi's git repo.
    #[serde(default)]
    pub sync_user_agents_skills: bool,
    /// Sync `<ws>/.agents/skills` and `<ws>/.claude/skills` read-only into Mochi's git repo.
    #[serde(default)]
    pub sync_project_shared_skills: bool,
    /// Sync `<ws>/.mcp.json` project MCP servers.
    #[serde(default)]
    pub sync_project_mcp: bool,
    /// Sync `~/.claude/plugins` and `~/.codex/skills` read-only into Mochi's git repo.
    #[serde(default)]
    pub sync_external_plugins: bool,
    /// Optional extra user-specified external skill/extension folders to sync read-only.
    #[serde(default)]
    pub custom_discovery_dirs: Vec<String>,
    /// Allow Mochi's SystemEnhancer to auto-promote/patch/revert persistent extensions after verified runs.
    #[serde(default = "d_true")]
    pub auto_evolve: bool,
    /// Prompt Permission Modal before launching newly added or modified host MCP servers.
    #[serde(default = "d_true")]
    pub confirm_new_mcps: bool,
}

impl Default for ExtensionsSettings {
    fn default() -> Self {
        Self {
            sync_user_agents_skills: false,
            sync_project_shared_skills: false,
            sync_project_mcp: false,
            sync_external_plugins: false,
            custom_discovery_dirs: Vec::new(),
            auto_evolve: true,
            confirm_new_mcps: true,
        }
    }
}

impl ExtensionsSettings {
    pub fn enabled_sources_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.sync_user_agents_skills { parts.push("~/.agents/skills".into()); }
        if self.sync_project_shared_skills { parts.push(".agents/.claude skills".into()); }
        if self.sync_project_mcp { parts.push(".mcp.json".into()); }
        if self.sync_external_plugins { parts.push("Claude/Codex plugins".into()); }
        for d in &self.custom_discovery_dirs {
            if !d.trim().is_empty() { parts.push(d.trim().to_string()); }
        }
        if parts.is_empty() {
            "None (Mochi-managed only)".into()
        } else {
            parts.join(" · ")
        }
    }
}

pub fn normalize_provider(provider: &str) -> &'static str {
    if provider.eq_ignore_ascii_case("opencode") {
        "opencode"
    } else if provider.eq_ignore_ascii_case("freellmapi") {
        "freellmapi"
    } else {
        "openrouter"
    }
}

/// Formats an explicit `(provider, model_id)` reference (`"opencode:..."`, `"openrouter:..."`, or `"freellmapi:..."`).
pub fn format_model_ref(provider: &str, model_id: &str) -> String {
    let bare = bare_model_id(model_id);
    let prov = normalize_provider(provider);
    format!("{prov}:{bare}")
}

/// Strips any explicit provider prefix (`opencode:`, `openrouter:`, `freellmapi:`) to return the bare wire model ID.
pub fn bare_model_id(raw: &str) -> &str {
    let t = raw.trim();
    t.strip_prefix("opencode:")
        .or_else(|| t.strip_prefix("openrouter:"))
        .or_else(|| t.strip_prefix("freellmapi:"))
        .unwrap_or(t)
}

/// Parses a stored model reference into `(provider, bare_model_id)`.
/// Explicit prefixes (`opencode:...`, `openrouter:...`, `freellmapi:...`) always take precedence;
/// unqualified IDs infer `"openrouter"` when containing `/` (other than `opencode/...`), otherwise `fallback_provider`.
pub fn parse_model_ref<'a>(raw: &'a str, fallback_provider: &'a str) -> (&'a str, &'a str) {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix("opencode:") { return ("opencode", rest); }
    if let Some(rest) = t.strip_prefix("openrouter:") { return ("openrouter", rest); }
    if let Some(rest) = t.strip_prefix("freellmapi:") { return ("freellmapi", rest); }
    if t.contains('/') && !t.starts_with("opencode/") { return ("openrouter", t); }
    (normalize_provider(fallback_provider), t)
}

/// Normalizes and validates a user-chosen profile name (letters, digits, `-`, `_`; spaces become `-`).
pub fn normalize_profile_name(raw: &str) -> Result<String, ConfigError> {
    let clean = sanitize_slug(raw.trim());
    if clean.is_empty() {
        return Err(ConfigError::Invalid("profile name cannot be empty".into()));
    }
    if clean.len() > 40 {
        return Err(ConfigError::Invalid("profile name must be 40 characters or fewer".into()));
    }
    Ok(clean)
}

/// Named preset set of per-role `(provider, model)` assignments for 1-step switching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub companion_model: String,
    pub specifier_model: String,
    pub executor_model: String,
    pub decider_model: String,
    #[serde(default)]
    pub decider_kind: DeciderKind,
    pub research_model: String,
    #[serde(default)]
    pub enhancer_model: String,
}

impl ModelProfile {
    pub fn openrouter_default() -> Self {
        let spec = format_model_ref("openrouter", DEFAULT_SPECIFIER_MODEL);
        Self {
            companion_model: format_model_ref("openrouter", DEFAULT_COMPANION_MODEL),
            specifier_model: spec.clone(),
            executor_model: format_model_ref("openrouter", DEFAULT_EXECUTOR_MODEL),
            decider_model: format_model_ref("openrouter", DEFAULT_DECIDER_MODEL),
            decider_kind: DeciderKind::Decision,
            research_model: format_model_ref("openrouter", DEFAULT_RESEARCH_MODEL),
            enhancer_model: spec,
        }
    }
    pub fn opencode_default() -> Self {
        let spec = format_model_ref("opencode", OPENCODE_SPECIFIER_MODEL);
        Self {
            companion_model: format_model_ref("opencode", OPENCODE_COMPANION_MODEL),
            specifier_model: spec.clone(),
            executor_model: format_model_ref("opencode", OPENCODE_EXECUTOR_MODEL),
            decider_model: format_model_ref("opencode", OPENCODE_DECIDER_MODEL),
            decider_kind: DeciderKind::Decision,
            research_model: format_model_ref("opencode", OPENCODE_RESEARCH_MODEL),
            enhancer_model: spec,
        }
    }
    pub fn freellmapi_default() -> Self {
        let m = format_model_ref("freellmapi", FREELLMAPI_MODEL);
        Self {
            companion_model: m.clone(),
            specifier_model: m.clone(),
            executor_model: m.clone(),
            decider_model: m.clone(),
            decider_kind: DeciderKind::Llm,
            research_model: m.clone(),
            enhancer_model: m,
        }
    }
    pub fn effective_enhancer_model(&self) -> &str {
        let t = self.enhancer_model.trim();
        if t.is_empty() { &self.specifier_model } else { t }
    }
    pub fn model_for(&self, role: ModelRole) -> &str {
        match role {
            ModelRole::Companion => &self.companion_model,
            ModelRole::Specifier => &self.specifier_model,
            ModelRole::Executor => &self.executor_model,
            ModelRole::Decider => &self.decider_model,
            ModelRole::Research => &self.research_model,
            ModelRole::SystemEnhancer => self.effective_enhancer_model(),
        }
    }
    pub fn providers_used(&self, fallback: &str) -> Vec<&'static str> {
        let mut out = Vec::new();
        for r in ModelRole::ALL {
            let (p, _) = parse_model_ref(self.model_for(r), fallback);
            let s = normalize_provider(p);
            if !out.contains(&s) { out.push(s); }
        }
        out
    }
}
pub const DEFAULT_CLONE_URL: &str = "http://127.0.0.1:8000/v1/chat/completions"; pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.65;
pub const DEFAULT_OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/responses"; pub const DEFAULT_OPENCODE_URL: &str = "https://opencode.ai/inference/openai/v1/responses";
pub const DEFAULT_OPENROUTER_DECISIONS_URL: &str = "https://openrouter.ai/api/alpha/decisions"; pub const DEFAULT_OPENCODE_DECISIONS_URL: &str = "https://opencode.ai/inference/systemone/v1/systemone";
pub const DEFAULT_OPENROUTER_MODELS_URL: &str = "https://openrouter.ai/api/v1/models"; pub const DEFAULT_OPENCODE_MODELS_URL: &str = "https://opencode.ai/inference/v1/models";
pub const PERSONA_WRITING_GUIDE: &str = "Standing preferences applied to every conversation. Example:\n• Tone: concise and direct — lead with trade-offs before writing code\n• Engineering: prefer standard libraries, explicit errors, and small modular files\n• UI & workflow: generous spacing, clear hierarchy, keyboard + mouse friendly";
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Invalid configuration value: {0}")]
    Invalid(String),
}
pub fn validate_model_id(model: &str) -> Result<(), ConfigError> {
    if model.trim().is_empty() || model.trim().chars().any(char::is_whitespace) { return Err(ConfigError::Invalid(format!("invalid model ID '{model}' (must be non-empty without whitespace)"))); } Ok(())
}
pub fn is_opencode_url(endpoint: &str) -> bool {
    url::Url::parse(endpoint)
        .ok()
        .and_then(|u| {
            u.host_str().map(|h| {
                h.eq_ignore_ascii_case("opencode.ai")
                    || h.to_ascii_lowercase().ends_with(".opencode.ai")
            })
        })
        .unwrap_or(false)
}

fn trimmed_or_env(opt: Option<&str>, env: &str) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var(env)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

pub fn mask_api_key(key: &str) -> String {
    let t = key.trim();
    let chars: Vec<char> = t.chars().collect();
    if chars.is_empty() { return "(unset)".into(); }
    if chars.len() <= 12 { return "****".into(); }
    let p: String = chars[..8].iter().collect();
    let s: String = chars[chars.len() - 4..].iter().collect();
    format!("{p}...{s}")
}

#[derive(Clone, Serialize, Deserialize)]
pub struct UserSettings {
    #[serde(default = "d_prov")] pub provider: String,
    #[serde(default)] pub openrouter_api_key: Option<String>, #[serde(default)] pub opencode_api_key: Option<String>,
    #[serde(default)] pub exa_api_key: Option<String>, #[serde(default = "d_true")] pub exa_enabled: bool,
    #[serde(default)] pub tinyfish_api_key: Option<String>, #[serde(default = "d_true")] pub tinyfish_enabled: bool,
    #[serde(default)] pub firecrawl_api_key: Option<String>, #[serde(default)] pub firecrawl_enabled: Option<bool>,
    #[serde(default)] pub freellmapi_url: Option<String>, #[serde(default = "d_true")] pub freellmapi_search_enabled: bool,
    #[serde(default)] pub rustxng_enabled: bool,
    #[serde(skip)] pub auth: AuthStore,
    #[serde(skip)] pub auth_path: Option<PathBuf>,
    #[serde(default = "d_orch", alias = "orchestrator_model")] pub companion_model: String, #[serde(default = "d_spec")] pub specifier_model: String,
    #[serde(default = "d_exec")] pub executor_model: String, #[serde(default = "d_decider")] pub decider_model: String,
    #[serde(default)] pub decider_kind: DeciderKind, #[serde(default = "d_research")] pub research_model: String,
    #[serde(default)] pub enhancer_model: String,
    #[serde(default)] pub active_profile: Option<String>,
    #[serde(default)] pub profiles: BTreeMap<String, ModelProfile>,
    #[serde(default)] pub extensions: ExtensionsSettings,
    #[serde(default = "d_ws_port")] pub web_search_port: u16, #[serde(default)] pub web_search_url: Option<String>,
    #[serde(default = "d_clone_model")] pub clone_model: String,
    #[serde(default)] pub clone_adapter: Option<String>, #[serde(default = "d_clone_url")] pub clone_url: String,
    #[serde(default = "d_dim")] pub embed_dim: usize, #[serde(default = "d_conf")] pub confidence_threshold: f32,
    #[serde(default = "d_cb")] pub circuit_breaker_threshold: usize, #[serde(default = "d_ctx_ratio")] pub context_budget_ratio: f32,
    #[serde(default)] pub context_limit_override: Option<usize>,
    #[serde(default = "d_turns")] pub max_specifier_turns: usize, #[serde(default = "d_turns")] pub max_executor_turns: usize, #[serde(default = "d_harden")] pub max_hardening_rounds: usize,
    #[serde(default)] pub clone_tune: crate::clone_trainer::CloneTuneConfig,
    #[serde(default = "d_true")] pub chat_left_rail: bool,
    #[serde(default = "d_true")] pub chat_right_rail: bool,
}

impl fmt::Debug for UserSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserSettings")
            .field("provider", &self.provider)
            .field("companion_model", &self.companion_model)
            .field("specifier_model", &self.specifier_model)
            .field("executor_model", &self.executor_model)
            .field("decider_model", &self.decider_model)
            .field("research_model", &self.research_model)
            .field("enhancer_model", &self.enhancer_model)
            .field("keys", &"[redacted]")
            .finish_non_exhaustive()
    }
}
fn d_true() -> bool { true }
fn d_prov() -> String { "openrouter".into() }
fn d_orch() -> String { DEFAULT_COMPANION_MODEL.into() } fn d_spec() -> String { DEFAULT_SPECIFIER_MODEL.into() } fn d_exec() -> String { DEFAULT_EXECUTOR_MODEL.into() }
fn d_decider() -> String { DEFAULT_DECIDER_MODEL.into() } fn d_research() -> String { DEFAULT_RESEARCH_MODEL.into() }
fn d_ws_port() -> u16 { DEFAULT_WEB_SEARCH_PORT } fn d_clone_model() -> String { DEFAULT_CLONE_MODEL.into() }
fn d_clone_url() -> String { DEFAULT_CLONE_URL.into() } fn d_dim() -> usize { 256 } fn d_conf() -> f32 { DEFAULT_CONFIDENCE_THRESHOLD }
fn d_cb() -> usize { 5 } fn d_ctx_ratio() -> f32 { 0.80 } fn d_turns() -> usize { 512 } fn d_harden() -> usize { 6 }
impl Default for UserSettings {
    fn default() -> Self {
        Self {
            provider: d_prov(), openrouter_api_key: None, opencode_api_key: None, exa_api_key: None, exa_enabled: true, tinyfish_api_key: None, tinyfish_enabled: true, firecrawl_api_key: None, firecrawl_enabled: None, freellmapi_url: None, freellmapi_search_enabled: true, rustxng_enabled: false, auth: AuthStore::default(), auth_path: None, companion_model: d_orch(), specifier_model: d_spec(),
            executor_model: d_exec(), decider_model: d_decider(), decider_kind: DeciderKind::Decision, research_model: d_research(),
            enhancer_model: d_spec(),
            active_profile: None, profiles: BTreeMap::new(), extensions: ExtensionsSettings::default(),
            web_search_port: d_ws_port(), web_search_url: None, clone_model: d_clone_model(), clone_adapter: None,
            clone_url: d_clone_url(), embed_dim: d_dim(), confidence_threshold: d_conf(), circuit_breaker_threshold: d_cb(),
            context_budget_ratio: d_ctx_ratio(), context_limit_override: None,
            max_specifier_turns: d_turns(), max_executor_turns: d_turns(), max_hardening_rounds: d_harden(), clone_tune: Default::default(),
            chat_left_rail: true, chat_right_rail: true,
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

    pub const ALL_PROVIDERS: [&'static str; 3] = ["opencode", "openrouter", "freellmapi"];

    pub fn active_provider(&self) -> &str { self.provider.as_str() }
    pub fn provider_env_var(p: &str) -> &'static str {
        match normalize_provider(p) {
            "opencode" => "OPENCODE_API_KEY",
            "freellmapi" => "FREELLMAPI_API_KEY",
            _ => "OPENROUTER_API_KEY",
        }
    }
    pub fn provider_label_for(p: &str) -> &'static str {
        match normalize_provider(p) {
            "opencode" => "OpenCode",
            "freellmapi" => "FreeLLMApi",
            _ => "OpenRouter",
        }
    }
    pub fn provider_label(&self) -> &'static str { Self::provider_label_for(&self.provider) }
    pub fn freellmapi_base_url(&self) -> String {
        let env_url = std::env::var("FREELLMAPI_URL").ok();
        let raw = self.freellmapi_url.as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| env_url.as_deref().map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or(DEFAULT_FREELLMAPI_URL)
            .trim_end_matches('/');
        raw.strip_suffix("/v1").unwrap_or(raw).to_string()
    }
    pub fn freellmapi_responses_endpoint(&self) -> String {
        format!("{}/v1/responses", self.freellmapi_base_url())
    }
    pub fn freellmapi_search_endpoint(&self) -> String {
        format!("{}/v1/search", self.freellmapi_base_url())
    }
    pub fn responses_endpoint_for(&self, p: &str) -> String {
        match normalize_provider(p) {
            "opencode" => DEFAULT_OPENCODE_URL.to_string(),
            "freellmapi" => self.freellmapi_responses_endpoint(),
            _ => DEFAULT_OPENROUTER_URL.to_string(),
        }
    }
    pub fn responses_endpoint(&self) -> String { self.responses_endpoint_for(&self.provider) }
    pub fn authenticated_providers(&self) -> Vec<String> {
        Self::ALL_PROVIDERS.iter().filter(|p| self.has_credential_for(p)).map(|p| (*p).to_string()).collect()
    }
    pub fn effective_enhancer_model(&self) -> &str {
        let t = self.enhancer_model.trim();
        if t.is_empty() { &self.specifier_model } else { t }
    }
    pub fn model_for_role(&self, role: ModelRole) -> &str {
        match role {
            ModelRole::Companion => &self.companion_model,
            ModelRole::Specifier => &self.specifier_model,
            ModelRole::Executor => &self.executor_model,
            ModelRole::Decider => &self.decider_model,
            ModelRole::Research => &self.research_model,
            ModelRole::SystemEnhancer => self.effective_enhancer_model(),
        }
    }
    pub fn set_model_for_role(&mut self, role: ModelRole, model_ref: String) {
        match role {
            ModelRole::Companion => self.companion_model = model_ref,
            ModelRole::Specifier => self.specifier_model = model_ref,
            ModelRole::Executor => self.executor_model = model_ref,
            ModelRole::Decider => self.decider_model = model_ref,
            ModelRole::Research => self.research_model = model_ref,
            ModelRole::SystemEnhancer => self.enhancer_model = model_ref,
        }
    }
    pub fn current_as_profile(&self) -> ModelProfile {
        ModelProfile {
            companion_model: self.companion_model.clone(),
            specifier_model: self.specifier_model.clone(),
            executor_model: self.executor_model.clone(),
            decider_model: self.decider_model.clone(),
            decider_kind: self.decider_kind,
            research_model: self.research_model.clone(),
            enhancer_model: self.effective_enhancer_model().to_string(),
        }
    }
    pub fn ensure_default_profile(&mut self) {
        if self.profiles.is_empty() {
            self.profiles.insert("default".into(), self.current_as_profile());
            self.active_profile = Some("default".into());
            return;
        }
        let active_ok = self
            .active_profile
            .as_deref()
            .is_some_and(|a| self.profiles.keys().any(|k| k.eq_ignore_ascii_case(a)));
        if !active_ok {
            self.active_profile = self.profiles.keys().next().cloned();
        }
    }
    pub fn active_profile_name(&self) -> String {
        if let Some(a) = self.active_profile.as_deref()
            && let Some((k, _)) = self.resolve_profile(a)
        {
            return k;
        }
        self.available_profiles()
            .into_iter()
            .next()
            .map(|(k, _)| k)
            .unwrap_or_else(|| "default".into())
    }
    /// Returns all saved user profiles. If none have been saved yet, exposes a `"default"`
    /// profile seeded from the current role models (providers and profiles are strictly distinct).
    pub fn available_profiles(&self) -> Vec<(String, ModelProfile)> {
        if self.profiles.is_empty() {
            return vec![("default".into(), self.current_as_profile())];
        }
        self.profiles.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }
    pub fn resolve_profile(&self, name: &str) -> Option<(String, ModelProfile)> {
        let key = name.trim().to_ascii_lowercase();
        self.available_profiles().into_iter().find(|(k, _)| k.to_ascii_lowercase() == key)
    }
    pub fn apply_profile(&mut self, name: &str) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let Some((canon, prof)) = self.resolve_profile(name) else {
            return Err(ConfigError::Invalid(format!("unknown profile '{name}'")));
        };
        self.apply_profile_models(&prof);
        self.active_profile = Some(canon.clone());
        Ok(canon)
    }
    fn apply_profile_models(&mut self, prof: &ModelProfile) {
        self.companion_model = prof.companion_model.clone();
        self.specifier_model = prof.specifier_model.clone();
        self.executor_model = prof.executor_model.clone();
        self.decider_model = prof.decider_model.clone();
        self.decider_kind = prof.decider_kind;
        self.research_model = prof.research_model.clone();
        self.enhancer_model = prof.effective_enhancer_model().to_string();
        let (p, _) = parse_model_ref(&self.executor_model, &self.provider);
        self.provider = p.to_string();
    }
    pub fn create_profile(&mut self, name: &str, base: Option<ModelProfile>) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let clean = normalize_profile_name(name)?;
        if self.profiles.keys().any(|k| k.eq_ignore_ascii_case(&clean)) {
            return Err(ConfigError::Invalid(format!("profile '{clean}' already exists")));
        }
        let prof = base.unwrap_or_else(|| self.current_as_profile());
        self.profiles.insert(clean.clone(), prof);
        Ok(clean)
    }
    pub fn rename_profile(&mut self, old_name: &str, new_name: &str) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let Some((old_canon, prof)) = self.resolve_profile(old_name) else {
            return Err(ConfigError::Invalid(format!("unknown profile '{old_name}'")));
        };
        let clean = normalize_profile_name(new_name)?;
        if clean == old_canon {
            return Ok(clean);
        }
        if self
            .profiles
            .keys()
            .any(|k| k != &old_canon && k.eq_ignore_ascii_case(&clean))
        {
            return Err(ConfigError::Invalid(format!("profile '{clean}' already exists")));
        }
        self.profiles.remove(&old_canon);
        self.profiles.insert(clean.clone(), prof);
        if self
            .active_profile
            .as_deref()
            .is_some_and(|a| a.eq_ignore_ascii_case(&old_canon))
        {
            self.active_profile = Some(clean.clone());
        }
        Ok(clean)
    }
    pub fn update_profile(&mut self, name: &str, prof: ModelProfile) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let canon = self
            .resolve_profile(name)
            .map(|(k, _)| k)
            .ok_or_else(|| ConfigError::Invalid(format!("unknown profile '{name}'")))?;
        self.profiles.insert(canon.clone(), prof.clone());
        if self
            .active_profile
            .as_deref()
            .is_some_and(|a| a.eq_ignore_ascii_case(&canon))
        {
            self.apply_profile_models(&prof);
        }
        Ok(canon)
    }
    pub fn sync_active_profile_from_current(&mut self) {
        self.ensure_default_profile();
        let active = self.active_profile_name();
        let cur = self.current_as_profile();
        self.profiles.insert(active.clone(), cur);
        self.active_profile = Some(active);
    }
    pub fn save_current_as_profile(&mut self, name: &str) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let clean = normalize_profile_name(name)?;
        self.profiles.insert(clean.clone(), self.current_as_profile());
        self.active_profile = Some(clean.clone());
        Ok(clean)
    }
    pub fn delete_profile(&mut self, name: &str) -> Result<String, ConfigError> {
        self.ensure_default_profile();
        let Some((canon, _)) = self.resolve_profile(name) else {
            return Err(ConfigError::Invalid(format!("profile '{name}' not found")));
        };
        if self.profiles.len() <= 1 {
            return Err(ConfigError::Invalid("cannot delete the last remaining profile".into()));
        }
        self.profiles.remove(&canon);
        if self
            .active_profile
            .as_deref()
            .is_some_and(|a| a.eq_ignore_ascii_case(&canon))
            && let Some((next_name, next_prof)) = self.profiles.iter().next().map(|(k, v)| (k.clone(), v.clone()))
        {
            self.apply_profile_models(&next_prof);
            self.active_profile = Some(next_name);
        }
        Ok(canon)
    }
    pub fn default_models_for(provider: &str) -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
        match normalize_provider(provider) {
            "opencode" => (OPENCODE_COMPANION_MODEL, OPENCODE_SPECIFIER_MODEL, OPENCODE_EXECUTOR_MODEL, OPENCODE_DECIDER_MODEL, OPENCODE_RESEARCH_MODEL),
            "freellmapi" => (FREELLMAPI_MODEL, FREELLMAPI_MODEL, FREELLMAPI_MODEL, FREELLMAPI_MODEL, FREELLMAPI_MODEL),
            _ => (DEFAULT_COMPANION_MODEL, DEFAULT_SPECIFIER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_RESEARCH_MODEL),
        }
    }
    pub fn apply_provider_defaults(&mut self, provider: &str) {
        let prov = normalize_provider(provider);
        self.provider = prov.to_string();
        let (o, s, e, d, r) = Self::default_models_for(prov);
        self.companion_model = format_model_ref(prov, o);
        self.specifier_model = format_model_ref(prov, s);
        self.executor_model = format_model_ref(prov, e);
        self.decider_model = format_model_ref(prov, d);
        if prov == "freellmapi" {
            self.decider_kind = DeciderKind::Llm;
        }
        self.research_model = format_model_ref(prov, r);
        self.enhancer_model = format_model_ref(prov, s);
        self.sync_active_profile_from_current();
    }
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !matches!(self.provider.as_str(), "openrouter" | "opencode" | "freellmapi") { return Err(ConfigError::Invalid(format!("unsupported provider '{}' (supported: 'openrouter', 'opencode', 'freellmapi')", self.provider))); }
        validate_model_id(&self.companion_model)?; validate_model_id(&self.specifier_model)?; validate_model_id(&self.executor_model)?;
        validate_model_id(&self.decider_model)?; validate_model_id(&self.research_model)?; validate_model_id(self.effective_enhancer_model())?; validate_model_id(&self.clone_model)?;
        if !(0.0..=1.0).contains(&self.confidence_threshold) { return Err(ConfigError::Invalid(format!("confidence_threshold must be 0.0..=1.0, got {}", self.confidence_threshold))); }
        if self.embed_dim < 32 { return Err(ConfigError::Invalid(format!("embed_dim must be >= 32, got {}", self.embed_dim))); }
        Ok(())
    }
    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let auth_path = Self::auth_file_path_for(path);
        let auth = AuthStore::load(&auth_path)?;
        if !path.exists() {
            let mut s = UserSettings { auth, auth_path: Some(auth_path), ..Default::default() };
            s.ensure_default_profile();
            return Ok(s);
        }
        let mut s: Self = serde_json::from_str(&fs::read_to_string(path).with_context(|| format!("read user config {}", path.display()))?).context("parse user config JSON")?;
        s.auth = auth;
        s.auth_path = Some(auth_path);
        s.ensure_default_profile();
        s.validate()?; Ok(s)
    }
    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        self.auth.save(Self::auth_file_path_for(path.as_ref()))?;
        let res = atomic_write_private(path.as_ref(), serde_json::to_string_pretty(self)?);
        if res.is_ok() {
            crate::system_log::emit(
                None,
                None,
                crate::system_log::SystemEventKind::SettingsChanged {
                    field: "user_settings".into(),
                    old_summary: String::new(),
                    new_summary: format!(
                        "provider={} profile={} companion={} executor={}",
                        self.provider,
                        self.active_profile_name(),
                        self.companion_model,
                        self.executor_model
                    ),
                    source: path.as_ref().display().to_string(),
                },
            );
        }
        res
    }
    pub fn credential_for(&self, provider: &str) -> Option<ProviderCredential> {
        let prov = normalize_provider(provider);
        let store_path = self.auth_path.clone().unwrap_or_else(Self::auth_file_path);
        if let Some(cred) = self.auth.runtime_credential(prov, &store_path) {
            return Some(cred);
        }
        self.api_key_for(prov).map(ProviderCredential::api_key)
    }
    pub fn api_key_for(&self, provider: &str) -> Option<String> {
        let prov = normalize_provider(provider);
        if let Some(k) = self.auth.api_key(prov) { return Some(k); }
        let legacy = match prov {
            "opencode" => self.opencode_api_key.as_deref(),
            "openrouter" => self.openrouter_api_key.as_deref(),
            _ => None,
        };
        trimmed_or_env(legacy, Self::provider_env_var(prov))
    }
    pub fn has_credential_for(&self, provider: &str) -> bool { self.credential_for(provider).is_some() }
    /// Returns true if at least one provider (OpenCode, OpenRouter, or FreeLLMApi) is authenticated.
    pub fn has_any_credential(&self) -> bool { Self::ALL_PROVIDERS.iter().any(|p| self.has_credential_for(p)) }
    pub fn set_api_key_for(&mut self, provider: &str, key: String) { self.clear_inline_api_key(provider); self.auth.set_api_key(provider, key); }
    pub fn set_oauth_for(&mut self, provider: &str, tokens: &OauthTokens) { self.clear_inline_api_key(provider); self.auth.set_oauth(provider, tokens); }
    pub fn set_api_key(&mut self, key: String) { let p = self.provider.clone(); self.set_api_key_for(&p, key); }
    pub fn clear_inline_api_key(&mut self, provider: &str) {
        match normalize_provider(provider) {
            "opencode" => self.opencode_api_key = None,
            "openrouter" => self.openrouter_api_key = None,
            _ => {}
        }
    }
    pub fn clear_credential_for(&mut self, provider: &str) { self.auth.remove(provider); self.clear_inline_api_key(provider); }
    pub fn is_freellmapi_search_active(&self) -> bool {
        self.freellmapi_search_enabled && self.api_key_for("freellmapi").is_some()
    }
    pub fn resolve_exa_api_key(&self) -> Option<String> {
        trimmed_or_env(self.exa_api_key.as_deref(), "EXA_API_KEY")
    }
    pub fn resolve_tinyfish_api_key(&self) -> Option<String> {
        trimmed_or_env(self.tinyfish_api_key.as_deref(), "TINYFISH_API_KEY")
    }
    pub fn resolve_firecrawl_api_key(&self) -> Option<String> {
        trimmed_or_env(self.firecrawl_api_key.as_deref(), "FIRECRAWL_API_KEY")
    }
    pub fn is_tinyfish_active(&self) -> bool { self.tinyfish_enabled && self.resolve_tinyfish_api_key().is_some() }
    /// Active when explicitly enabled (supports keyless tier with omitted `Authorization` header)
    /// OR when auto (`None`) and a `FIRECRAWL_API_KEY` / saved key is configured.
    /// Explicitly disabled (`Some(false)`) stays off even when `FIRECRAWL_API_KEY` is in the environment.
    pub fn is_firecrawl_active(&self) -> bool {
        match self.firecrawl_enabled {
            Some(v) => v,
            None => self.resolve_firecrawl_api_key().is_some(),
        }
    }
    pub fn is_exa_active(&self) -> bool { self.exa_enabled && self.resolve_exa_api_key().is_some() }
    pub fn is_rustxng_active(&self) -> bool { self.rustxng_enabled || self.web_search_url.is_some() }
    pub fn active_search_summary(&self) -> String {
        let mut parts = Vec::new();
        if self.is_tinyfish_active() { parts.push("TinyFish"); }
        if self.is_firecrawl_active() { parts.push("Firecrawl"); }
        if self.is_exa_active() { parts.push("Exa"); }
        if self.is_freellmapi_search_active() { parts.push("FreeLLMApi"); }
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
    pub research_model: String, pub enhancer_model: String, pub web_search_port: u16, pub web_search_url: Option<String>, pub web_research_enabled: bool, pub clone_model: String, pub clone_adapter: Option<String>,
    pub openrouter_url: String, pub clone_url: String,
    pub confidence_threshold: f32, pub circuit_breaker_threshold: usize,
    pub context_budget_ratio: f32, pub context_limit_override: Option<usize>,
    pub max_timeout_sec: u64, pub max_specifier_turns: usize, pub max_executor_turns: usize, pub max_hardening_rounds: usize, pub persona_path: PathBuf,
    pub extensions_settings: ExtensionsSettings,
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
            research_model: d_research(), enhancer_model: d_spec(), web_search_port: d_ws_port(), web_search_url: None,
            web_research_enabled: !matches!(std::env::var("MOCHI_NO_WEB").as_deref(), Ok("1" | "true" | "TRUE" | "yes")),
            clone_model: d_clone_model(), clone_adapter: None, openrouter_url: DEFAULT_OPENROUTER_URL.into(), clone_url: d_clone_url(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD, circuit_breaker_threshold: d_cb(), context_budget_ratio: d_ctx_ratio(), context_limit_override: None,
            max_timeout_sec: 300, max_specifier_turns: d_turns(), max_executor_turns: d_turns(), max_hardening_rounds: d_harden(),
            extensions_settings: ExtensionsSettings::default(),
        }
    }

    pub fn with_settings(mut self, s: &UserSettings) -> Self {
        self.openrouter_url = s.responses_endpoint(); self.companion_model = s.companion_model.clone(); self.specifier_model = s.specifier_model.clone();
        self.executor_model = s.executor_model.clone(); self.decider_model = s.decider_model.clone(); self.decider_kind = s.decider_kind;
        self.research_model = s.research_model.clone(); self.enhancer_model = s.effective_enhancer_model().to_string(); self.web_search_port = s.web_search_port; self.web_search_url = s.web_search_url.clone();
        self.clone_model = s.clone_model.clone(); self.clone_adapter = s.clone_adapter.clone(); self.clone_url = s.clone_url.clone();
        self.confidence_threshold = s.confidence_threshold; self.circuit_breaker_threshold = s.circuit_breaker_threshold; self.context_budget_ratio = s.context_budget_ratio;
        self.context_limit_override = s.context_limit_override; self.max_specifier_turns = s.max_specifier_turns; self.max_executor_turns = s.max_executor_turns; self.max_hardening_rounds = s.max_hardening_rounds;
        self.extensions_settings = s.extensions.clone(); self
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
        validate_model_id(&self.executor_model)?; validate_model_id(&self.decider_model)?; validate_model_id(&self.research_model)?; validate_model_id(&self.enhancer_model)?; validate_model_id(&self.clone_model)?;
        if !(0.0..=1.0).contains(&self.confidence_threshold) { return Err(ConfigError::Invalid("confidence_threshold must be between 0.0 and 1.0".into())); }
        if self.circuit_breaker_threshold == 0 || self.max_timeout_sec == 0 { return Err(ConfigError::Invalid("circuit_breaker_threshold and max_timeout_sec must be >= 1".into())); }
        Ok(())
    }

    pub fn rag_db_path(&self) -> PathBuf { self.rag_db_path.clone() } pub fn rag_index_path(&self) -> PathBuf { self.rag_index_path.clone() }
    pub fn training_jsonl_path(&self) -> PathBuf { self.training_jsonl_path.clone() } pub fn ledger_path(&self) -> PathBuf { self.conversation_dir.join("ledger.json") }
    pub fn companion_transcript_path(&self) -> PathBuf { self.conversation_dir.join("companion.jsonl") } pub fn research_dir(&self) -> PathBuf { self.conversation_dir.join("subconversations/research") }
    /// Project-scoped persistent transcript for `ProjectFactAgent` (shared across all conversations
    /// in the same project so codebase knowledge is reused instead of re-explored every chat).
    pub fn fact_agent_transcript_path(&self) -> PathBuf {
        if self.project_id.is_some() { self.project_data_dir.join("project_fact.jsonl") } else { self.state_dir.join("project_fact.jsonl") }
    }
    pub fn project_session_id(&self, role: &str, instance: &str) -> String {
        let p = self.project_id.as_deref().unwrap_or(&self.project_name);
        format!("mochi:{p}:project:{role}:{instance}")
    }
    pub fn project_scratchpad_dir(&self) -> PathBuf { self.project_data_dir.join("scratchpad") } pub fn conv_scratchpad_dir(&self) -> PathBuf { self.conversation_dir.join("scratchpad") } pub fn conv_assets_dir(&self) -> PathBuf { self.conversation_dir.join("assets") }
    pub fn resolved_data_dir(&self) -> PathBuf {
        SessionStore::from_project_data_dir(&self.project_data_dir)
            .map(|s| s.data_dir)
            .unwrap_or_else(UserSettings::data_dir)
    }
    pub fn extensions_dir(&self) -> PathBuf {
        self.resolved_data_dir().join("extensions")
    }
    pub fn ephemeral_extensions_dir(&self) -> PathBuf { self.conv_scratchpad_dir().join("extensions") }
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
}

/// Maps a configured turn limit (`0` = unlimited) to a loop bound.
pub fn effective_step_limit(configured: usize) -> usize {
    if configured == 0 { usize::MAX } else { configured }
}
pub fn load_persona(path: impl AsRef<Path>) -> String { fs::read_to_string(path).unwrap_or_default() }
pub fn save_persona(path: impl AsRef<Path>, content: &str) -> Result<()> { atomic_write(path, content) }
