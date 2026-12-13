use crate::config::{
    DEFAULT_COMPANION_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_URL,
    DEFAULT_OPENROUTER_URL, DEFAULT_RESEARCH_MODEL, OPENCODE_COMPANION_MODEL,
    OPENCODE_DECIDER_MODEL, OPENCODE_EXECUTOR_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use crate::llm::{LlmClient, ModelCaps, ModelResponse, ProviderClient, ResponseRequest};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Maps built-in role default model IDs across providers when switching OpenCode <-> OpenRouter;
/// custom/explicit model IDs pass through unchanged.
pub fn map_model_for_provider(model: &str, provider: &str) -> String {
    match provider {
        "opencode" => match model {
            DEFAULT_COMPANION_MODEL | "nvidia/nemotron-3.5-super-vl:free" => OPENCODE_COMPANION_MODEL,
            DEFAULT_EXECUTOR_MODEL => OPENCODE_EXECUTOR_MODEL,
            DEFAULT_RESEARCH_MODEL => OPENCODE_RESEARCH_MODEL,
            DEFAULT_DECIDER_MODEL => OPENCODE_DECIDER_MODEL,
            other => other,
        },
        "openrouter" => match model {
            OPENCODE_COMPANION_MODEL => "nvidia/nemotron-3.5-super-vl:free",
            OPENCODE_EXECUTOR_MODEL => DEFAULT_EXECUTOR_MODEL,
            OPENCODE_RESEARCH_MODEL => DEFAULT_RESEARCH_MODEL,
            OPENCODE_DECIDER_MODEL => DEFAULT_DECIDER_MODEL,
            other => other,
        },
        _ => model,
    }
    .to_string()
}

/// Single active-provider `LlmClient` (no silent auto-fallback).
/// Only the currently selected provider is called; persistent errors are surfaced verbatim to the
/// caller/user so they can explicitly switch providers or stop.
pub struct ProviderChainClient {
    provider: String,
    client: Arc<dyn LlmClient>,
}

impl ProviderChainClient {
    pub fn new(provider: impl Into<String>, client: Arc<dyn LlmClient>) -> Self {
        Self { provider: provider.into(), client }
    }

    pub fn from_settings(settings: &UserSettings, custom_endpoint: Option<&str>) -> Option<Self> {
        Self::from_settings_with_decisions(settings, custom_endpoint, None)
    }

    pub fn from_settings_with_decisions(
        settings: &UserSettings,
        custom_endpoint: Option<&str>,
        custom_decisions: Option<&str>,
    ) -> Option<Self> {
        let prov = settings.active_provider().to_string();
        let credential = settings.credential_for(&prov)?;
        let use_custom = custom_endpoint
            .filter(|u| !u.is_empty() && *u != DEFAULT_OPENROUTER_URL && *u != DEFAULT_OPENCODE_URL);
        let ep = use_custom.unwrap_or_else(|| UserSettings::responses_endpoint_for(&prov));
        let mut client = ProviderClient::with_credential(credential, ep);
        if let Some(dec) = custom_decisions {
            client = client.with_decisions_endpoint(dec);
        }
        Some(Self { provider: prov, client: Arc::new(client) })
    }

    pub fn provider_name(&self) -> &str {
        &self.provider
    }
}

/// Formats active + standby provider status for CLI/TUI summaries (single active provider).
pub fn format_provider_chain(s: &UserSettings) -> String {
    UserSettings::ALL_PROVIDERS
        .iter()
        .map(|p| {
            let role = if s.is_active_provider(p) { "Active" } else { "Standby" };
            let cred = s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "unset".into());
            format!("{} [{role}, {cred}]", UserSettings::provider_label_for(p))
        })
        .collect::<Vec<_>>()
        .join("  ·  ")
}

#[async_trait]
impl LlmClient for ProviderChainClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let mapped = map_model_for_provider(req.model, &self.provider);
        let mut sub = ResponseRequest::new(&mapped, req.input);
        sub.instructions = req.instructions;
        sub.tools = req.tools;
        sub.tool_choice = req.tool_choice.clone();
        sub.max_output_tokens = req.max_output_tokens;
        sub.session_id = req.session_id;
        self.client
            .respond(sub)
            .await
            .map_err(|e| anyhow!("{} ({mapped}): {e}", UserSettings::provider_label_for(&self.provider)))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        let mapped = map_model_for_provider(model, &self.provider);
        self.client.model_caps(&mapped).await
    }

    async fn decide_noul_batch(
        &self,
        model: &str,
        state: Value,
        questions: &[(&str, &str, &str, &str)],
        session_id: Option<&str>,
    ) -> Result<Option<HashMap<String, f32>>> {
        let mapped = map_model_for_provider(model, &self.provider);
        self.client
            .decide_noul_batch(&mapped, state, questions, session_id)
            .await
            .map_err(|e| anyhow!("{} ({mapped}): {e}", UserSettings::provider_label_for(&self.provider)))
    }
}
