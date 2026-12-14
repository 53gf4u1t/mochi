use crate::config::{
    DEFAULT_COMPANION_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_URL,
    DEFAULT_OPENROUTER_URL, DEFAULT_RESEARCH_MODEL, OPENCODE_COMPANION_MODEL,
    OPENCODE_DECIDER_MODEL, OPENCODE_EXECUTOR_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
    parse_model_ref,
};
use crate::llm::{LlmClient, ModelCaps, ModelResponse, ProviderClient, ResponseRequest};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Maps legacy unqualified default model IDs across providers when constructing presets;
/// explicit `provider:model` refs pass through directly to their target provider.
pub fn map_model_for_provider(model: &str, provider: &str) -> String {
    let bare = crate::config::bare_model_id(model);
    match provider {
        "opencode" => match bare {
            DEFAULT_COMPANION_MODEL | "nvidia/nemotron-3.5-super-vl:free" => {
                OPENCODE_COMPANION_MODEL
            }
            DEFAULT_EXECUTOR_MODEL => OPENCODE_EXECUTOR_MODEL,
            DEFAULT_RESEARCH_MODEL => OPENCODE_RESEARCH_MODEL,
            DEFAULT_DECIDER_MODEL => OPENCODE_DECIDER_MODEL,
            other => other,
        },
        "openrouter" => match bare {
            OPENCODE_COMPANION_MODEL => "nvidia/nemotron-3.5-super-vl:free",
            OPENCODE_EXECUTOR_MODEL => DEFAULT_EXECUTOR_MODEL,
            OPENCODE_RESEARCH_MODEL => DEFAULT_RESEARCH_MODEL,
            OPENCODE_DECIDER_MODEL => DEFAULT_DECIDER_MODEL,
            other => other,
        },
        _ => bare,
    }
    .to_string()
}

/// Multi-provider direct `LlmClient` router — **ZERO priority, ZERO auto-fallback**.
///
/// Every authenticated provider (OpenRouter, OpenCode, or both simultaneously) is registered once.
/// Each request targets the exact `(provider, model)` declared on that role; if that provider is
/// not authenticated or fails after transient retries, the exact verbatim error is returned
/// immediately so the user can change that role's model, switch to another Profile, retry, or stop.
pub struct ProviderChainClient {
    default_provider: String,
    clients: HashMap<String, Arc<dyn LlmClient>>,
}

impl ProviderChainClient {
    pub fn new(provider: impl Into<String>, client: Arc<dyn LlmClient>) -> Self {
        let p = provider.into();
        let mut clients = HashMap::new();
        clients.insert(p.clone(), client);
        Self {
            default_provider: p,
            clients,
        }
    }

    pub fn from_map(
        default_provider: impl Into<String>,
        clients: HashMap<String, Arc<dyn LlmClient>>,
    ) -> Self {
        Self {
            default_provider: default_provider.into(),
            clients,
        }
    }

    pub fn from_settings(settings: &UserSettings, custom_endpoint: Option<&str>) -> Option<Self> {
        Self::build(settings, custom_endpoint, None, None)
    }

    pub fn from_settings_in_workspace(
        settings: &UserSettings,
        custom_endpoint: Option<&str>,
        workspace_dir: &Path,
    ) -> Option<Self> {
        Self::build(settings, custom_endpoint, None, Some(workspace_dir))
    }

    pub fn from_settings_with_decisions(
        settings: &UserSettings,
        custom_endpoint: Option<&str>,
        custom_decisions: Option<&str>,
    ) -> Option<Self> {
        Self::build(settings, custom_endpoint, custom_decisions, None)
    }

    fn build(
        settings: &UserSettings,
        custom_endpoint: Option<&str>,
        custom_decisions: Option<&str>,
        workspace_dir: Option<&Path>,
    ) -> Option<Self> {
        let use_custom = custom_endpoint.filter(|u| {
            !u.is_empty() && *u != DEFAULT_OPENROUTER_URL && *u != DEFAULT_OPENCODE_URL
        });
        let mut clients: HashMap<String, Arc<dyn LlmClient>> = HashMap::new();
        for prov in UserSettings::ALL_PROVIDERS {
            let Some(credential) = settings.credential_for(prov) else {
                continue;
            };
            let ep = if prov == settings.active_provider() {
                use_custom
                    .map(str::to_string)
                    .unwrap_or_else(|| settings.responses_endpoint_for_settings(prov))
            } else {
                settings.responses_endpoint_for_settings(prov)
            };
            let mut client = ProviderClient::with_credential(credential, ep)
                .with_provider_label(UserSettings::provider_label_for(prov));
            if let Some(ws) = workspace_dir {
                client = client.with_workspace_dir(ws);
            }
            if let Some(dec) = custom_decisions {
                client = client.with_decisions_endpoint(dec);
            }
            clients.insert(prov.to_string(), Arc::new(client));
        }
        if clients.is_empty() {
            return None;
        }
        let default_provider = if clients.contains_key(settings.active_provider()) {
            settings.active_provider().to_string()
        } else {
            clients
                .keys()
                .next()
                .cloned()
                .unwrap_or_else(|| settings.active_provider().to_string())
        };
        Some(Self {
            default_provider,
            clients,
        })
    }

    pub fn provider_name(&self) -> &str {
        &self.default_provider
    }

    fn resolve_target<'a>(
        &'a self,
        model: &'a str,
    ) -> Result<(&'a str, String, &'a Arc<dyn LlmClient>)> {
        let (prov, bare) = parse_model_ref(model, &self.default_provider);
        let wire_model = if model.starts_with("opencode:")
            || model.starts_with("openrouter:")
            || model.starts_with("freellmapi:")
            || prov == "freellmapi"
        {
            bare.to_string()
        } else {
            map_model_for_provider(bare, prov)
        };
        let Some(client) = self.clients.get(prov) else {
            return Err(anyhow!(
                "{} is not signed in (required by model `{wire_model}`). Sign in to {} or pick a model from a signed-in provider.",
                UserSettings::provider_label_for(prov),
                UserSettings::provider_label_for(prov)
            ));
        };
        Ok((prov, wire_model, client))
    }
}

/// Formats connected provider status for CLI/TUI summaries (both providers can be authenticated at once).
pub fn format_provider_chain(s: &UserSettings) -> String {
    UserSettings::ALL_PROVIDERS
        .iter()
        .map(|p| {
            let status = match s.credential_for(p) {
                Some(c) => format!("Connected · {}", c.summary()),
                None => "Not signed in".into(),
            };
            format!("{} [{status}]", UserSettings::provider_label_for(p))
        })
        .collect::<Vec<_>>()
        .join("  ·  ")
}

#[async_trait]
impl LlmClient for ProviderChainClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let (prov, wire_model, client) = self.resolve_target(req.model)?;
        let mut sub = ResponseRequest::new(&wire_model, req.input);
        sub.instructions = req.instructions;
        sub.tools = req.tools;
        sub.tool_choice = req.tool_choice.clone();
        sub.max_output_tokens = req.max_output_tokens;
        sub.session_id = req.session_id;
        client.respond(sub).await.map_err(|e| {
            anyhow!(
                "{} ({wire_model}): {e}",
                UserSettings::provider_label_for(prov)
            )
        })
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        let (_, wire_model, client) = self.resolve_target(model).ok()?;
        client.model_caps(&wire_model).await
    }

    async fn decide_noul_batch(
        &self,
        model: &str,
        state: Value,
        questions: &[(&str, &str, &str, &str)],
        session_id: Option<&str>,
    ) -> Result<Option<HashMap<String, f32>>> {
        let (prov, wire_model, client) = self.resolve_target(model)?;
        client
            .decide_noul_batch(&wire_model, state, questions, session_id)
            .await
            .map_err(|e| {
                anyhow!(
                    "{} ({wire_model}): {e}",
                    UserSettings::provider_label_for(prov)
                )
            })
    }
}
