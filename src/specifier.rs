use crate::circuit::{
    Appeal, AppealResolution, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator,
};
use crate::config::validate_model_id;
use crate::ledger::LivingLedger;
use crate::llm::{ChatMessage, LlmClient};
use crate::probe::ProbeSpec;
use crate::prompts::{
    extract_json_value, specifier_adjudicate_prompt, specifier_generate_prompt,
};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::Mutex;

pub struct Specifier {
    specifier_model: String,
    llm: Arc<dyn LlmClient>,
    active_probes: Mutex<Vec<ProbeSpec>>,
}

impl Specifier {
    pub fn new(specifier_model: impl Into<String>, llm: Arc<dyn LlmClient>) -> Result<Self> {
        let model = specifier_model.into();
        validate_model_id(&model)?;
        Ok(Self {
            specifier_model: model,
            llm,
            active_probes: Mutex::new(Vec::new()),
        })
    }

    pub async fn set_probes(&self, probes: Vec<ProbeSpec>) {
        *self.active_probes.lock().await = probes;
    }

    pub async fn generate_probes(&self, ledger_snapshot: &LivingLedger) -> Result<Vec<ProbeSpec>> {
        validate_model_id(&self.specifier_model)?;
        let prompt = specifier_generate_prompt(ledger_snapshot);
        let resp = self
            .llm
            .chat(
                &self.specifier_model,
                &[ChatMessage::user(prompt)],
                Some(3072),
            )
            .await?;
        let val = extract_json_value(&resp.content)?;
        let probes: Vec<ProbeSpec> =
            serde_json::from_value(val).context("parse generated ProbeSpec array")?;
        *self.active_probes.lock().await = probes.clone();
        Ok(probes)
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "resolution", rename_all = "snake_case")]
enum SpecifierVerdictJson {
    ProbeFixed {
        updated_spec_code: String,
        explanation: String,
        #[serde(default)]
        updated_check: Option<serde_json::Value>,
    },
    EscalateToUser {
        question: String,
        contradiction: String,
    },
    RejectedBySpecifier {
        guidance: String,
    },
}

#[async_trait]
impl SpecifierAdjudicator for Specifier {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        validate_model_id(&self.specifier_model)?;
        let probe = {
            let guard = self.active_probes.lock().await;
            guard
                .iter()
                .find(|p| p.name == appeal.probe_name)
                .cloned()
                .unwrap_or(ProbeSpec {
                    name: appeal.probe_name.clone(),
                    adapter_cmd: Vec::new(),
                    resource_version: "v1".into(),
                    requests: Vec::new(),
                })
        };
        let prompt = specifier_adjudicate_prompt(appeal, &probe);
        let resp = self
            .llm
            .chat(
                &self.specifier_model,
                &[ChatMessage::user(prompt)],
                Some(1536),
            )
            .await?;
        let val = match extract_json_value(&resp.content) {
            Ok(v) => v,
            Err(_) => {
                let retry_prompt = format!(
                    "{}\nPrevious reply had no JSON. Output ONLY one valid JSON object.",
                    specifier_adjudicate_prompt(appeal, &probe)
                );
                let r2 = self
                    .llm
                    .chat(
                        &self.specifier_model,
                        &[ChatMessage::user(retry_prompt)],
                        Some(1536),
                    )
                    .await?;
                extract_json_value(&r2.content)?
            }
        };
        let parsed: SpecifierVerdictJson =
            serde_json::from_value(val).context("parse Specifier adjudication JSON")?;
        Ok(match parsed {
            SpecifierVerdictJson::ProbeFixed {
                updated_spec_code,
                explanation,
                updated_check,
            } => AppealResolution::ProbeFixed {
                updated_spec_code,
                explanation,
                updated_check,
            },
            SpecifierVerdictJson::EscalateToUser {
                question,
                contradiction,
            } => AppealResolution::EscalateToUser {
                question,
                contradiction,
            },
            SpecifierVerdictJson::RejectedBySpecifier { guidance } => {
                AppealResolution::RejectedBySpecifier { guidance }
            }
        })
    }

    async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
        validate_model_id(&self.specifier_model)?;
        let prompt = format!(
            "Clarify Probe '{}/{}' for the Executor concisely:\nQuestion: {}",
            req.probe_name, req.request_id, req.question
        );
        let resp = self
            .llm
            .chat(
                &self.specifier_model,
                &[ChatMessage::user(prompt)],
                Some(1024),
            )
            .await?;
        Ok(ElaborationResponse {
            clarification: resp.content.trim().to_string(),
        })
    }
}
