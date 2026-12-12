use crate::config::{
    DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_URL, DEFAULT_OPENROUTER_URL,
    DEFAULT_ORCHESTRATOR_MODEL, DEFAULT_RESEARCH_MODEL, OPENCODE_DECIDER_MODEL,
    OPENCODE_EXECUTOR_MODEL, OPENCODE_ORCHESTRATOR_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use crate::llm::{LlmClient, ModelCaps, ModelResponse, ProviderClient, ResponseRequest};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Maps built-in role default model IDs across providers when falling back from OpenCode <-> OpenRouter;
/// custom/explicit model IDs pass through unchanged.
pub fn map_model_for_provider(model: &str, provider: &str) -> String {
    match provider {
        "opencode" => match model {
            DEFAULT_ORCHESTRATOR_MODEL | "nvidia/nemotron-3.5-super-vl:free" => OPENCODE_ORCHESTRATOR_MODEL,
            DEFAULT_EXECUTOR_MODEL => OPENCODE_EXECUTOR_MODEL,
            DEFAULT_RESEARCH_MODEL => OPENCODE_RESEARCH_MODEL,
            DEFAULT_DECIDER_MODEL => OPENCODE_DECIDER_MODEL,
            other => other,
        },
        "openrouter" => match model {
            OPENCODE_ORCHESTRATOR_MODEL => "nvidia/nemotron-3.5-super-vl:free",
            OPENCODE_EXECUTOR_MODEL => DEFAULT_EXECUTOR_MODEL,
            OPENCODE_RESEARCH_MODEL => DEFAULT_RESEARCH_MODEL,
            OPENCODE_DECIDER_MODEL => DEFAULT_DECIDER_MODEL,
            other => other,
        },
        _ => model,
    }
    .to_string()
}

/// Priority-ordered multi-provider `LlmClient` that tries each enabled, configured provider in order
/// (default: `opencode` -> `openrouter`), remapping built-in model IDs on fallback and returning a
/// combined error only once every enabled provider has failed.
pub struct ProviderChainClient {
    entries: Vec<(String, Arc<dyn LlmClient>)>,
}

impl ProviderChainClient {
    pub fn from_clients(entries: Vec<(String, Arc<dyn LlmClient>)>) -> Self {
        Self { entries }
    }

    pub fn from_settings(settings: &UserSettings, custom_endpoint: Option<&str>) -> Option<Self> {
        Self::from_settings_with_decisions(settings, custom_endpoint, None)
    }

    pub fn from_settings_with_decisions(settings: &UserSettings, custom_endpoint: Option<&str>, custom_decisions: Option<&str>) -> Option<Self> {
        let active = settings.active_providers();
        if active.is_empty() { return None; }
        let use_custom = custom_endpoint.filter(|u| !u.is_empty() && *u != DEFAULT_OPENROUTER_URL && *u != DEFAULT_OPENCODE_URL);
        let entries: Vec<(String, Arc<dyn LlmClient>)> = active
            .into_iter()
            .enumerate()
            .map(|(idx, (prov, key))| {
                let ep = if idx == 0 && let Some(u) = use_custom { u } else { UserSettings::responses_endpoint_for(&prov) };
                let mut client = ProviderClient::with_endpoint(key, ep);
                if idx == 0 && let Some(dec) = custom_decisions { client = client.with_decisions_endpoint(dec); }
                (prov, Arc::new(client) as Arc<dyn LlmClient>)
            })
            .collect();
        Some(Self { entries })
    }

    pub fn provider_names(&self) -> Vec<&str> {
        self.entries.iter().map(|(p, _)| p.as_str()).collect()
    }
}

pub fn format_provider_chain(s: &UserSettings) -> String {
    s.normalized_priority().iter().enumerate().map(|(i, p)| {
        let st = if s.is_provider_enabled(p) { "ON" } else { "OFF" };
        let k = s.resolve_api_key_for(p).map(|k| crate::config::mask_api_key(&k)).unwrap_or_else(|| "unset".into());
        format!("{}. {p} [{st}, {k}]", i + 1)
    }).collect::<Vec<_>>().join(" -> ")
}

#[async_trait]
impl LlmClient for ProviderChainClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        if self.entries.is_empty() { return Err(anyhow!("No enabled LLM providers have an API key configured.")); }
        let mut errs = Vec::new();
        for (prov, client) in &self.entries {
            let mapped = map_model_for_provider(req.model, prov);
            let mut sub = ResponseRequest::new(&mapped, req.input);
            sub.instructions = req.instructions;
            sub.tools = req.tools;
            sub.tool_choice = req.tool_choice.clone();
            sub.max_output_tokens = req.max_output_tokens;
            sub.session_id = req.session_id;
            match client.respond(sub).await {
                Ok(resp) => return Ok(resp),
                Err(e) => errs.push(format!("{prov} ({mapped}): {e}")),
            }
        }
        Err(anyhow!("All configured providers failed ({}): {}", self.provider_names().join(" -> "), errs.join(" | ")))
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        for (prov, client) in &self.entries {
            let mapped = map_model_for_provider(model, prov);
            if let Some(caps) = client.model_caps(&mapped).await { return Some(caps); }
        }
        None
    }

    async fn decide_noul_batch(
        &self, model: &str, state: Value, questions: &[(&str, &str, &str, &str)], session_id: Option<&str>,
    ) -> Result<Option<HashMap<String, f32>>> {
        if self.entries.is_empty() { return Err(anyhow!("No enabled LLM providers have an API key configured.")); }
        let mut errs = Vec::new();
        for (prov, client) in &self.entries {
            let mapped = map_model_for_provider(model, prov);
            match client.decide_noul_batch(&mapped, state.clone(), questions, session_id).await {
                Ok(Some(v)) => return Ok(Some(v)),
                Ok(None) => errs.push(format!("{prov} ({mapped}): decisions unsupported")),
                Err(e) => errs.push(format!("{prov} ({mapped}): {e}")),
            }
        }
        Err(anyhow!("All configured decision providers failed ({}): {}", self.provider_names().join(" -> "), errs.join(" | ")))
    }

    async fn decide_noul(
        &self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str, session_id: Option<&str>,
    ) -> Result<Option<(bool, f32)>> {
        if self.entries.is_empty() { return Err(anyhow!("No enabled LLM providers have an API key configured.")); }
        let mut errs = Vec::new();
        for (prov, client) in &self.entries {
            let mapped = map_model_for_provider(model, prov);
            match client.decide_noul(&mapped, state.clone(), instructions, true_crit, false_crit, session_id).await {
                Ok(Some(v)) => return Ok(Some(v)),
                Ok(None) => errs.push(format!("{prov} ({mapped}): decisions unsupported")),
                Err(e) => errs.push(format!("{prov} ({mapped}): {e}")),
            }
        }
        Err(anyhow!("All configured decision providers failed ({}): {}", self.provider_names().join(" -> "), errs.join(" | ")))
    }
}
