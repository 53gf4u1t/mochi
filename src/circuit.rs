use crate::probe::ProbeSpec;
use crate::protocol::EscalationPacket;
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

const MAX_ATTEMPT_HISTORY: usize = 16;
const MAX_SUMMARY_CHARS: usize = 240;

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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands_run: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub observed_evidence: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub requested_resolution: String,
}

impl Appeal {
    pub fn from_escalation_packet(pkt: EscalationPacket) -> Self {
        Self {
            probe_name: pkt.situation.probe_name,
            request_id: pkt.situation.request_id,
            is_executor_fault: pkt.situation.is_executor_fault,
            flaw_description: pkt.situation.summary,
            tried_and_failed: pkt.background.tried_and_failed,
            logical_proof: pkt.assessment.flaw_analysis,
            commands_run: pkt.background.commands_run,
            observed_evidence: pkt.background.observed_evidence,
            requested_resolution: pkt.recommendation.requested_resolution,
        }
    }

    pub fn to_toml_string(&self) -> String {
        toml::to_string_pretty(self).unwrap_or_else(|_| serde_json::to_string(self).unwrap_or_default())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "resolution", rename_all = "snake_case")]
pub enum AppealResolution {
    RejectedExecutorFault { reason: String },
    ProbeFixed {
        explanation: String,
        #[serde(default)]
        updated_probe: Option<ProbeSpec>,
    },
    EscalateToUser { question: String, contradiction: String },
    DemandElaboration { guidance: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitState {
    Closed { streak: usize },
    Tripped { streak: usize, history: Vec<String> },
}

#[async_trait]
pub trait SpecifierAdjudicator: Send + Sync {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution>;
}

#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    threshold: usize,
    streaks: HashMap<(String, String), (usize, VecDeque<AttemptRecord>)>,
}

impl CircuitBreaker {
    pub fn new(threshold: usize) -> Self {
        Self {
            threshold: threshold.max(1),
            streaks: HashMap::new(),
        }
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
        let (streak, entries) = self.streaks.entry(key).or_insert_with(|| (0, VecDeque::new()));
        *streak += 1;
        let attempt_no = *streak as u32;
        if entries.len() >= MAX_ATTEMPT_HISTORY {
            entries.pop_front();
        }
        entries.push_back(AttemptRecord {
            attempt_no,
            probe_name: probe_name.to_string(),
            request_id: request_id.to_string(),
            summary: summary.chars().take(MAX_SUMMARY_CHARS).collect(),
        });
        if *streak >= self.threshold {
            let history = entries
                .iter()
                .map(|r| format!("#{}: {}", r.attempt_no, r.summary))
                .collect();
            CircuitState::Tripped { streak: *streak, history }
        } else {
            CircuitState::Closed { streak: *streak }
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
