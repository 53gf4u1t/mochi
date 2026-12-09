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
    RejectedExecutorFault {
        reason: String,
    },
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
    Closed {
        streak: usize,
    },
    Tripped {
        streak: usize,
        history: Vec<String>,
    },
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

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAdjudicator {
        resolution: AppealResolution,
    }

    #[async_trait]
    impl SpecifierAdjudicator for MockAdjudicator {
        async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
            Ok(self.resolution.clone())
        }

        async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
            Ok(ElaborationResponse {
                clarification: format!("Clarified {}: return ISO-8601 UTC", req.request_id),
            })
        }
    }

    #[test]
    fn streak_resets_on_pass_and_trips_at_three_consecutive_fails() {
        let mut cb = CircuitBreaker::new(3);
        assert!(matches!(
            cb.record_outcome("p1", "r1", false, "err1"),
            CircuitState::Closed { streak: 1 }
        ));
        assert!(matches!(
            cb.record_outcome("p1", "r1", false, "err2"),
            CircuitState::Closed { streak: 2 }
        ));
        // Independent probe/request stays separate.
        assert_eq!(cb.current_streak("p1", "r2"), 0);

        // Pass resets streak back to 0.
        assert!(matches!(
            cb.record_outcome("p1", "r1", true, "ok"),
            CircuitState::Closed { streak: 0 }
        ));

        assert!(matches!(
            cb.record_outcome("p1", "r1", false, "errA"),
            CircuitState::Closed { streak: 1 }
        ));
        assert!(matches!(
            cb.record_outcome("p1", "r1", false, "errB"),
            CircuitState::Closed { streak: 2 }
        ));
        match cb.record_outcome("p1", "r1", false, "errC") {
            CircuitState::Tripped { streak, history } => {
                assert_eq!(streak, 3);
                assert_eq!(history.len(), 3);
            }
            other => panic!("expected Tripped, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn appeal_guardrails_and_specifier_resolutions() -> Result<()> {
        let mut cb = CircuitBreaker::new(3);
        for i in 1..=3 {
            cb.record_outcome("p1", "r1", false, &format!("fail {i}"));
        }

        let spec_fix = MockAdjudicator {
            resolution: AppealResolution::ProbeFixed {
                updated_spec_code: "assert count >= 1".into(),
                explanation: "Fixed off-by-one assertion".into(),
                updated_check: None,
            },
        };

        // Guardrail 1: executor fault rejected locally without troubling Specifier.
        let own_fault = Appeal {
            probe_name: "p1".into(),
            request_id: "r1".into(),
            is_executor_fault: true,
            flaw_description: "forgot import".into(),
            tried_and_failed: vec!["run".into()],
            logical_proof: "my code has a syntax error".into(),
        };
        let r1 = cb.adjudicate_appeal(&own_fault, &spec_fix).await?;
        assert!(matches!(r1, AppealResolution::RejectedExecutorFault { .. }));
        assert_eq!(cb.current_streak("p1", "r1"), 3);

        // Guardrail 2: empty attempts or trivial proof rejected.
        let weak = Appeal {
            is_executor_fault: false,
            tried_and_failed: vec![],
            ..own_fault.clone()
        };
        assert!(matches!(
            cb.adjudicate_appeal(&weak, &spec_fix).await?,
            AppealResolution::RejectedExecutorFault { .. }
        ));

        // Valid logical appeal -> Specifier fixes Probe -> streak resets to 0.
        let valid = Appeal {
            probe_name: "p1".into(),
            request_id: "r1".into(),
            is_executor_fault: false,
            flaw_description: "Probe expects count==0 right after adding 1 item".into(),
            tried_and_failed: vec!["add_item then get_count".into()],
            logical_proof: "Adding 1 item implies count >= 1, contradicting expected count==0"
                .into(),
        };
        let r2 = cb.adjudicate_appeal(&valid, &spec_fix).await?;
        assert!(matches!(r2, AppealResolution::ProbeFixed { .. }));
        assert_eq!(cb.current_streak("p1", "r1"), 0);

        // Specifier contradiction -> EscalateToUser.
        let escalate_spec = MockAdjudicator {
            resolution: AppealResolution::EscalateToUser {
                question: "Should deleted habits still count toward streaks?".into(),
                contradiction: "Req A says preserve history; Req B says purge all traces".into(),
            },
        };
        let r3 = cb.adjudicate_appeal(&valid, &escalate_spec).await?;
        assert!(matches!(r3, AppealResolution::EscalateToUser { .. }));
        Ok(())
    }
}
