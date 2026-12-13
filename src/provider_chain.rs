use crate::config::{
    DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_URL, DEFAULT_OPENROUTER_URL,
    DEFAULT_COMPANION_MODEL, DEFAULT_RESEARCH_MODEL, OPENCODE_DECIDER_MODEL,
    OPENCODE_EXECUTOR_MODEL, OPENCODE_COMPANION_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use crate::llm::{LlmClient, ModelCaps, ModelResponse, ProviderClient, ResponseRequest};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PROVIDER_COOLDOWN: Duration = Duration::from_secs(300);

/// Maps built-in role default model IDs across providers when falling back from OpenCode <-> OpenRouter;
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

/// Priority-ordered multi-provider `LlmClient` that tries each enabled, configured provider in order
/// (default: `opencode` -> `openrouter`), remapping built-in model IDs on fallback and returning a
/// combined error only once every enabled provider has failed.
pub struct ProviderChainClient {
    entries: Vec<(String, Arc<dyn LlmClient>)>,
    cooldowns: Mutex<HashMap<String, Instant>>,
}

impl ProviderChainClient {
    pub fn from_clients(entries: Vec<(String, Arc<dyn LlmClient>)>) -> Self {
        Self { entries, cooldowns: Mutex::new(HashMap::new()) }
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
            .map(|(idx, (prov, credential))| {
                let ep = if idx == 0 && let Some(u) = use_custom { u } else { UserSettings::responses_endpoint_for(&prov) };
                let mut client = ProviderClient::with_credential(credential, ep);
                if idx == 0 && let Some(dec) = custom_decisions { client = client.with_decisions_endpoint(dec); }
                (prov, Arc::new(client) as Arc<dyn LlmClient>)
            })
            .collect();
        Some(Self { entries, cooldowns: Mutex::new(HashMap::new()) })
    }

    fn is_cooled_down(&self, prov: &str) -> bool {
        let now = Instant::now();
        self.cooldowns.lock().ok().and_then(|m| m.get(prov).copied()).is_some_and(|until| until > now)
    }

    fn mark_cooldown(&self, prov: &str) {
        if let Ok(mut m) = self.cooldowns.lock() {
            m.insert(prov.to_string(), Instant::now() + PROVIDER_COOLDOWN);
        }
    }

    pub fn provider_names(&self) -> Vec<&str> {
        self.entries.iter().map(|(p, _)| p.as_str()).collect()
    }
}

pub fn format_provider_chain(s: &UserSettings) -> String {
    s.normalized_priority().iter().enumerate().map(|(i, p)| {
        let st = if s.is_provider_enabled(p) { "ON" } else { "OFF" };
        let k = s.credential_for(p).map(|c| c.summary()).unwrap_or_else(|| "unset".into());
        format!("{}. {p} [{st}, {k}]", i + 1)
    }).collect::<Vec<_>>().join(" -> ")
}

#[async_trait]
impl LlmClient for ProviderChainClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        if self.entries.is_empty() { return Err(anyhow!("No enabled LLM providers have credentials configured.")); }
        let mut errs = Vec::new();
        let any_warm = self.entries.iter().any(|(p, _)| !self.is_cooled_down(p));
        for (prov, client) in &self.entries {
            if any_warm && self.is_cooled_down(prov) {
                continue;
            }
            let mapped = map_model_for_provider(req.model, prov);
            let mut sub = ResponseRequest::new(&mapped, req.input);
            sub.instructions = req.instructions;
            sub.tools = req.tools;
            sub.tool_choice = req.tool_choice.clone();
            sub.max_output_tokens = req.max_output_tokens;
            sub.session_id = req.session_id;
            match client.respond(sub).await {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    let s = e.to_string();
                    let lo = s.to_ascii_lowercase();
                    if self.entries.len() > 1 && (lo.contains("quota/plan refusal") || lo.contains("http 401") || lo.contains("http 402")) {
                        self.mark_cooldown(prov);
                    }
                    errs.push(format!("{prov} ({mapped}): {s}"));
                }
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
        if self.entries.is_empty() { return Err(anyhow!("No enabled LLM providers have credentials configured.")); }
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
}
