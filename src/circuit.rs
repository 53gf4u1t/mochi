use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttemptRecord {
    pub attempt_no: u32,
    pub probe_name: String,
    pub request_id: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Appeal {
    pub probe_name: String,
    pub request_id: String,
    pub is_executor_fault: bool,
    pub flaw_description: String,
    pub tried_and_failed: Vec<String>,
    pub logical_proof: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "resolution", rename_all = "snake_case")]
pub enum AppealResolution {
    RejectedExecutorFault { reason: String },
    ProbeFixed {
        updated_spec_code: String,
        explanation: String,
        #[serde(default)]
        updated_check: Option<serde_json::Value>,
    },
    EscalateToUser { question: String, contradiction: String },
    RejectedBySpecifier { guidance: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElaborationRequest {
    pub probe_name: String,
    pub request_id: String,
    pub question: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElaborationResponse {
    pub clarification: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitState {
    Closed { streak: usize },
    Tripped { streak: usize, history: Vec<String> },
}

#[async_trait]
pub trait SpecifierAdjudicator: Send + Sync {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution>;
    async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse>;
}

#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    threshold: usize,
    streaks: HashMap<(String, String), Vec<AttemptRecord>>,
}

impl CircuitBreaker {
    pub fn new(threshold: usize) -> Self {
        Self {
            threshold: threshold.max(1),
            streaks: HashMap::new(),
        }
    }

    pub fn threshold(&self) -> usize {
        self.threshold
    }

    pub fn current_streak(&self, probe_name: &str, request_id: &str) -> usize {
        self.streaks
            .get(&(probe_name.to_string(), request_id.to_string()))
            .map(|v| v.len())
            .unwrap_or(0)
    }

    pub fn record_outcome(
        &mut self,
        probe_name: &str,
        request_id: &str,
        passed: bool,
        summary: &str,
    ) -> CircuitState {
        let key = (probe_name.to_string(), request_id.to_string());
        if passed {
            self.streaks.remove(&key);
            return CircuitState::Closed { streak: 0 };
        }
        let entries = self.streaks.entry(key).or_default();
        let attempt_no = (entries.len() + 1) as u32;
        entries.push(AttemptRecord {
            attempt_no,
            probe_name: probe_name.to_string(),
            request_id: request_id.to_string(),
            summary: summary.to_string(),
        });
        let streak = entries.len();
        if streak >= self.threshold {
            let history = entries
                .iter()
                .map(|r| format!("#{}: {}", r.attempt_no, r.summary))
                .collect();
            CircuitState::Tripped { streak, history }
        } else {
            CircuitState::Closed { streak }
        }
    }

    pub fn reset(&mut self, probe_name: &str, request_id: &str) {
        self.streaks
            .remove(&(probe_name.to_string(), request_id.to_string()));
    }

    pub fn validate_appeal(appeal: &Appeal) -> std::result::Result<(), String> {
        if appeal.is_executor_fault {
            return Err(
                "Executor admitted fault (is_executor_fault=true); fix implementation instead of appealing."
                    .into(),
            );
        }
        if appeal.flaw_description.trim().is_empty() {
            return Err("Appeal must explain what is wrong with the Probe Request.".into());
        }
        if appeal.tried_and_failed.is_empty()
            || appeal.tried_and_failed.iter().all(|s| s.trim().is_empty())
        {
            return Err("Appeal must list concrete attempts already tried and failed.".into());
        }
        if appeal.logical_proof.trim().len() < 10 {
            return Err(
                "Appeal must provide a clear logical proof of contradiction or impossibility."
                    .into(),
            );
        }
        Ok(())
    }

    pub async fn adjudicate_appeal(
        &mut self,
        appeal: &Appeal,
        specifier: &dyn SpecifierAdjudicator,
    ) -> Result<AppealResolution> {
        if let Err(reason) = Self::validate_appeal(appeal) {
            return Ok(AppealResolution::RejectedExecutorFault { reason });
        }
        let resolution = specifier.adjudicate(appeal).await?;
        if matches!(resolution, AppealResolution::ProbeFixed { .. }) {
            self.reset(&appeal.probe_name, &appeal.request_id);
        }
        Ok(resolution)
    }
}
