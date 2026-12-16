use crate::config::{
    DEFAULT_COMPANION_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_URL,
    DEFAULT_OPENROUTER_URL, DEFAULT_RESEARCH_MODEL, OPENCODE_COMPANION_MODEL,
    OPENCODE_DECIDER_MODEL, OPENCODE_EXECUTOR_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings, parse_model_ref,
};
use crate::llm::{DecisionBatch, DecisionChoice, LlmClient, ModelCaps, ModelResponse, ProviderClient, ResponseRequest};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

/// Maps legacy unqualified default model IDs across providers when constructing presets;
/// explicit `provider:model` refs pass through directly to their target provider.
pub fn map_model_for_provider(model: &str, provider: &str) -> String {
    let bare = crate::config::bare_model_id(model);
    match (provider, bare) {
        ("opencode", DEFAULT_COMPANION_MODEL | "nvidia/nemotron-3.5-super-vl:free") => OPENCODE_COMPANION_MODEL,
        ("opencode", DEFAULT_EXECUTOR_MODEL) => OPENCODE_EXECUTOR_MODEL,
        ("opencode", DEFAULT_RESEARCH_MODEL) => OPENCODE_RESEARCH_MODEL,
        ("opencode", DEFAULT_DECIDER_MODEL) => OPENCODE_DECIDER_MODEL,
        ("openrouter", OPENCODE_COMPANION_MODEL) => "nvidia/nemotron-3.5-super-vl:free",
        ("openrouter", OPENCODE_EXECUTOR_MODEL) => DEFAULT_EXECUTOR_MODEL,
        ("openrouter", OPENCODE_RESEARCH_MODEL) => DEFAULT_RESEARCH_MODEL,
        ("openrouter", OPENCODE_DECIDER_MODEL) => DEFAULT_DECIDER_MODEL,
        _ => bare,
    }.to_string()
}

/// Multi-provider direct `LlmClient` router — zero priority, zero auto-fallback.
/// Each request targets the exact `(provider, model)` declared on that role and returns verbatim errors.
pub struct ProviderChainClient {
    default_provider: String,
    clients: HashMap<String, Arc<dyn LlmClient>>,
}

impl ProviderChainClient {
    pub fn from_map(default_provider: impl Into<String>, clients: HashMap<String, Arc<dyn LlmClient>>) -> Self {
        Self { default_provider: default_provider.into(), clients }
    }

    pub fn from_settings(settings: &UserSettings, custom_endpoint: Option<&str>) -> Option<Self> {
        Self::build(settings, custom_endpoint, None)
    }

    pub fn from_settings_with_decisions(
        settings: &UserSettings, custom_endpoint: Option<&str>, custom_decisions: Option<&str>,
    ) -> Option<Self> {
        Self::build(settings, custom_endpoint, custom_decisions)
    }

    fn build(settings: &UserSettings, custom_endpoint: Option<&str>, custom_decisions: Option<&str>) -> Option<Self> {
        let custom = custom_endpoint.filter(|u| !u.is_empty() && *u != DEFAULT_OPENROUTER_URL && *u != DEFAULT_OPENCODE_URL);
        let active = settings.active_provider();
        let clients: HashMap<String, Arc<dyn LlmClient>> = UserSettings::ALL_PROVIDERS.iter().filter_map(|&prov| {
            let cred = settings.credential_for(prov)?;
            let ep = custom.filter(|_| prov == active)
                .map_or_else(|| settings.responses_endpoint_for(prov), str::to_string);
            let mut client = ProviderClient::with_credential(cred, ep).with_provider_label(UserSettings::provider_label_for(prov));
            if let Some(dec) = custom_decisions { client = client.with_decisions_endpoint(dec); }
            Some((prov.to_string(), Arc::new(client) as Arc<dyn LlmClient>))
        }).collect();
        if clients.is_empty() { return None; }
        let default_provider = if clients.contains_key(active) { active.to_string() }
            else { clients.keys().next().cloned().unwrap_or_else(|| active.to_string()) };
        Some(Self { default_provider, clients })
    }

    pub fn provider_name(&self) -> &str { &self.default_provider }

    fn resolve_target<'a>(&'a self, model: &'a str) -> Result<(&'a str, String, &'a Arc<dyn LlmClient>)> {
        let (prov, bare) = parse_model_ref(model, &self.default_provider);
        let explicit = ["opencode:", "openrouter:", "freellmapi:"].iter().any(|p| model.starts_with(p));
        let wire_model = if explicit || prov == "freellmapi" { bare.to_string() } else { map_model_for_provider(bare, prov) };
        let label = UserSettings::provider_label_for(prov);
        let client = self.clients.get(prov).ok_or_else(|| anyhow!(
            "{label} is not signed in (required by model `{wire_model}`). Sign in to {label} or pick a model from a signed-in provider."
        ))?;
        Ok((prov, wire_model, client))
    }
}

/// Formats connected provider status for CLI/TUI summaries.
pub fn format_provider_chain(s: &UserSettings) -> String {
    UserSettings::ALL_PROVIDERS.iter().map(|p| {
        let status = s.credential_for(p).map_or_else(|| "Not signed in".into(), |c| format!("Connected · {}", c.summary()));
        format!("{} [{status}]", UserSettings::provider_label_for(p))
    }).collect::<Vec<_>>().join("  ·  ")
}

#[async_trait]
impl LlmClient for ProviderChainClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let (prov, wire_model, client) = self.resolve_target(req.model)?;
        let sub = ResponseRequest {
            model: &wire_model, instructions: req.instructions, input: req.input, tools: req.tools,
            tool_choice: req.tool_choice, max_output_tokens: req.max_output_tokens,
            session_id: req.session_id, on_text_delta: req.on_text_delta,
        };
        client.respond(sub).await.map_err(|e| anyhow!("{} ({wire_model}): {e}", UserSettings::provider_label_for(prov)))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        let (_, wire_model, client) = self.resolve_target(model).ok()?;
        client.model_caps(&wire_model).await
    }

    async fn decide_batch(
        &self, model: &str, state: Value, questions: &[DecisionChoice<'_>], session_id: Option<&str>,
    ) -> Result<Option<DecisionBatch>> {
        let (prov, wire_model, client) = self.resolve_target(model)?;
        client.decide_batch(&wire_model, state, questions, session_id).await
            .map_err(|e| anyhow!("{} ({wire_model}): {e}", UserSettings::provider_label_for(prov)))
    }
}
