use crate::{probe::ProbeSpec, protocol::EscalationPacket};
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

const MAX_ATTEMPT_HISTORY: usize = 16;
const MAX_SUMMARY_CHARS: usize = 240;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Appeal {
    pub probe_name: String, pub request_id: String, pub is_executor_fault: bool, pub flaw_description: String, pub tried_and_failed: Vec<String>, pub logical_proof: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub commands_run: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub observed_evidence: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub requested_resolution: String,
}
impl Appeal {
    pub fn from_escalation_packet(pkt: EscalationPacket) -> Self {
        Self { probe_name: pkt.situation.probe_name, request_id: pkt.situation.request_id, is_executor_fault: pkt.situation.is_executor_fault, flaw_description: pkt.situation.summary, tried_and_failed: pkt.background.tried_and_failed, logical_proof: pkt.assessment.flaw_analysis, commands_run: pkt.background.commands_run, observed_evidence: pkt.background.observed_evidence, requested_resolution: pkt.recommendation.requested_resolution }
    }
    pub fn to_toml_string(&self) -> String { toml::to_string_pretty(self).unwrap_or_else(|_| serde_json::to_string(self).unwrap_or_default()) }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "resolution", rename_all = "snake_case")]
pub enum AppealResolution {
    RejectedExecutorFault { reason: String }, ProbeFixed { explanation: String, #[serde(default)] updated_probe: Option<Box<ProbeSpec>> },
    EscalateToUser { question: String, contradiction: String }, RejectAppeal { guidance: String },
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitState { Closed { streak: usize }, Tripped { streak: usize, history: Vec<String> } }
#[async_trait]
pub trait SpecifierAdjudicator: Send + Sync { async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution>; }

#[derive(Debug, Clone)]
struct AttemptRun { first_attempt: u32, count: usize, summary: String }

#[derive(Debug, Clone, Default)]
struct StreakEntry {
    streak: usize,
    runs: VecDeque<AttemptRun>,
    identical_no_edit_streak: usize,
}

#[derive(Debug, Clone)]
pub struct CircuitBreaker { threshold: usize, streaks: HashMap<(String, String), StreakEntry> }
impl CircuitBreaker {
    pub fn new(threshold: usize) -> Self { Self { threshold: threshold.max(1), streaks: HashMap::new() } }
    pub fn threshold(&self) -> usize { self.threshold }
    pub fn reset(&mut self, probe_name: &str, request_id: &str) { self.streaks.remove(&(probe_name.to_string(), request_id.to_string())); }
    pub fn reset_probe(&mut self, probe_name: &str) { self.streaks.retain(|(p, _), _| p != probe_name); }
    pub fn note_workspace_edited(&mut self) {
        for entry in self.streaks.values_mut() { entry.identical_no_edit_streak = 0; }
    }
    pub fn identical_no_edit_streak(&self, probe_name: Option<&str>) -> usize {
        let target = probe_name.map(str::trim).filter(|s| !s.is_empty());
        self.streaks.iter()
            .filter(|((p, _), _)| target.is_none_or(|t| p == t))
            .map(|(_, e)| e.identical_no_edit_streak)
            .max()
            .unwrap_or(0)
    }
    pub fn record_outcome(&mut self, probe_name: &str, request_id: &str, passed: bool, summary: &str) -> CircuitState {
        let key = (probe_name.to_string(), request_id.to_string());
        if passed { self.streaks.remove(&key); return CircuitState::Closed { streak: 0 }; }
        let norm: String = summary.chars().take(MAX_SUMMARY_CHARS).collect();
        let entry = self.streaks.entry(key).or_default();
        entry.streak += 1;
        if let Some(last) = entry.runs.back_mut() && last.summary.trim() == norm.trim() {
            last.count += 1;
            entry.identical_no_edit_streak = if entry.identical_no_edit_streak > 0 { entry.identical_no_edit_streak + 1 } else { 1 };
        } else {
            if entry.runs.len() >= MAX_ATTEMPT_HISTORY { entry.runs.pop_front(); }
            entry.runs.push_back(AttemptRun { first_attempt: entry.streak as u32, count: 1, summary: norm });
            entry.identical_no_edit_streak = 1;
        }
        if entry.streak >= self.threshold {
            let history = entry.runs.iter().map(|r| {
                if r.count > 1 { format!("{}x identical: {}", r.count, r.summary) }
                else { format!("#{}: {}", r.first_attempt, r.summary) }
            }).collect();
            CircuitState::Tripped { streak: entry.streak, history }
        } else {
            CircuitState::Closed { streak: entry.streak }
        }
    }
    pub fn validate_appeal(appeal: &Appeal) -> std::result::Result<(), String> {
        if appeal.is_executor_fault { return Err("Executor admitted fault (is_executor_fault=true); fix implementation instead of appealing.".into()); }
        if appeal.flaw_description.trim().is_empty() { return Err("Appeal must explain what is wrong with the Probe Request.".into()); }
        if appeal.tried_and_failed.is_empty() || appeal.tried_and_failed.iter().all(|s| s.trim().is_empty()) { return Err("Appeal must list concrete attempts already tried and failed.".into()); }
        if appeal.logical_proof.trim().len() < 10 { return Err("Appeal must provide a clear logical proof of contradiction or impossibility.".into()); }
        Ok(())
    }
    pub async fn adjudicate_appeal(&mut self, appeal: &Appeal, specifier: &dyn SpecifierAdjudicator) -> Result<AppealResolution> {
        if let Err(reason) = Self::validate_appeal(appeal) { return Ok(AppealResolution::RejectedExecutorFault { reason }); }
        let resolution = specifier.adjudicate(appeal).await?;
        if matches!(resolution, AppealResolution::ProbeFixed { .. }) { self.reset_probe(&appeal.probe_name); }
        Ok(resolution)
    }
}
