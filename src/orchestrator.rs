use crate::circuit::{Appeal, AppealResolution, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator};
use crate::clone::CloneBackend;
use crate::config::{MochiConfig, load_persona, validate_free_model};
use crate::ledger::{LivingLedger, Requirement, RequirementStatus};
use crate::llm::{ChatMessage, LlmClient};
use crate::probe::ProbeSpec;
use crate::prompts::{
    extract_json_value, orchestrator_system_prompt, specifier_adjudicate_prompt,
    specifier_generate_prompt,
};
use crate::rag::{Embedder, RagStore};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String,
    pub options: Vec<String>,
    pub allow_custom: bool,
    pub clone_prediction: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LedgerUpdateJson {
    id: String,
    summary: String,
    #[serde(default)]
    rationale: String,
    #[serde(default)]
    context: String,
    #[serde(default)]
    high_stake: bool,
}

#[derive(Debug, Deserialize)]
struct OrchestratorReplyJson {
    question: String,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default = "default_true")]
    allow_custom: bool,
    #[serde(default)]
    ledger_updates: Vec<LedgerUpdateJson>,
}

fn default_true() -> bool {
    true
}

pub struct Orchestrator {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    pub ledger: LivingLedger,
    persona: String,
}

impl Orchestrator {
    pub fn new(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        clone: Option<Arc<dyn CloneBackend>>,
        project_goal: impl Into<String>,
    ) -> Self {
        let persona = load_persona(&config.persona_path);
        Self {
            config,
            llm,
            clone,
            ledger: LivingLedger::new(project_goal),
            persona,
        }
    }

    /// Queries the local Clone (if running) for a probable answer—treated strictly as
    /// a prediction to personalize the question, NEVER ground truth—then asks the
    /// Orchestrator `:free` model to refine the question + options and update the ledger.
    pub async fn draft_personalized_question(
        &mut self,
        user_message: &str,
    ) -> Result<ClarifyingQuestion> {
        validate_free_model(&self.config.orchestrator_model)?;

        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!(
                "Predict how this user would briefly answer in 1st person.\nPersona:\n{}",
                self.persona
            );
            clone.predict(&sys, user_message).await.ok()
        } else {
            None
        };

        let sys_prompt = orchestrator_system_prompt(&self.persona);
        let pred_note = clone_prediction
            .as_deref()
            .unwrap_or("(no local clone available)");
        let user_prompt = format!(
            "User message: {user_message}\n\
             Probable Clone Prediction (ONLY a prediction, never ground truth): {pred_note}\n\
             Current Ledger:\n{}",
            self.ledger.to_specifier_prompt()
        );

        let resp = self
            .llm
            .chat(
                &self.config.orchestrator_model,
                &[
                    ChatMessage::system(sys_prompt),
                    ChatMessage::user(user_prompt),
                ],
                Some(1536),
            )
            .await?;

        if let Ok(val) = extract_json_value(&resp.content)
            && let Ok(parsed) = serde_json::from_value::<OrchestratorReplyJson>(val)
        {
            for upd in parsed.ledger_updates {
                self.ledger.upsert(Requirement {
                    id: upd.id,
                    summary: upd.summary,
                    rationale: upd.rationale,
                    context: upd.context,
                    high_stake: upd.high_stake,
                    status: RequirementStatus::Pending,
                    probe_name: None,
                });
            }
            return Ok(ClarifyingQuestion {
                question: parsed.question,
                options: parsed.options,
                allow_custom: parsed.allow_custom,
                clone_prediction,
            });
        }

        Ok(ClarifyingQuestion {
            question: resp.content.trim().to_string(),
            options: Vec::new(),
            allow_custom: true,
            clone_prediction,
        })
    }

    /// Continuously records confirmed user answers into the Living Ledger and optional RAG/JSONL training store.
    pub async fn ingest_user_answer(
        &mut self,
        req_id: &str,
        question: &str,
        answer: &str,
        rationale: &str,
        high_stake: bool,
        rag: Option<(&mut RagStore, &dyn Embedder, &Path)>,
    ) -> Result<()> {
        self.ledger.upsert(Requirement {
            id: req_id.to_string(),
            summary: answer.to_string(),
            rationale: rationale.to_string(),
            context: question.to_string(),
            high_stake,
            status: RequirementStatus::Pending,
            probe_name: None,
        });
        self.ledger.save(self.config.ledger_path())?;

        if let Some((store, embedder, jsonl_path)) = rag {
            store.add_example(embedder, question, answer, rationale, "orchestrator_qa")?;
            if let Some(parent) = jsonl_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let rec = serde_json::json!({
                "messages": [
                    {"role": "system", "content": "Mimic the user's real preferences and reasoning."},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": format!("{answer} ({rationale})")}
                ]
            });
            let mut f = OpenOptions::new().create(true).append(true).open(jsonl_path)?;
            writeln!(f, "{}", serde_json::to_string(&rec)?)?;
        }
        Ok(())
    }

    pub fn ledger_snapshot(&self) -> LivingLedger {
        self.ledger.clone()
    }
}

pub struct Specifier {
    specifier_model: String,
    llm: Arc<dyn LlmClient>,
    active_probes: Mutex<Vec<ProbeSpec>>,
}

impl Specifier {
    pub fn new(specifier_model: impl Into<String>, llm: Arc<dyn LlmClient>) -> Result<Self> {
        let model = specifier_model.into();
        validate_free_model(&model)?;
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
        validate_free_model(&self.specifier_model)?;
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
        validate_free_model(&self.specifier_model)?;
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
        validate_free_model(&self.specifier_model)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DEFAULT_ORCHESTRATOR_MODEL, DEFAULT_SPECIFIER_MODEL};
    use crate::llm::MockLlmClient;
    use crate::rag::tests::BasisEmbedder;
    use tempfile::tempdir;

    struct StubClone;

    #[async_trait]
    impl CloneBackend for StubClone {
        async fn predict(&self, _sys: &str, _user: &str) -> Result<String> {
            Ok("Web app with Linear minimalism and sqlite persistence".into())
        }
    }

    #[tokio::test]
    async fn orchestrator_uses_clone_prediction_and_updates_ledger_and_rag() -> Result<()> {
        let dir = tempdir()?;
        let cfg = MochiConfig::for_workspace(dir.path());
        let llm = Arc::new(MockLlmClient::new([r#"<think>asking cleanly</think>
```json
{
  "question": "Last time you favored a minimal Linear-inspired web app. Same style here?",
  "options": ["Yes, minimal web app", "Desktop native CLI"],
  "allow_custom": true,
  "ledger_updates": [
    {"id": "style", "summary": "Minimal Linear-inspired UI", "rationale": "Avoid Notion bloat", "context": "web", "high_stake": true}
  ]
}
```"#]));

        let mut orch = Orchestrator::new(
            cfg.clone(),
            llm.clone(),
            Some(Arc::new(StubClone)),
            "Habit tracker",
        );
        let q = orch
            .draft_personalized_question("Make it super clean and minimal")
            .await?;

        assert!(q.clone_prediction.is_some());
        assert_eq!(q.options.len(), 2);
        assert_eq!(orch.ledger.requirements.len(), 1);
        assert!(
            llm.recorded_calls()[0].messages[1]
                .content
                .contains("ONLY a prediction, never ground truth")
        );

        let emb = BasisEmbedder;
        let mut store = RagStore::open_in_memory(emb.dim())?;
        let jsonl = dir.path().join("clone_training.jsonl");
        orch.ingest_user_answer(
            "style",
            &q.question,
            "Minimal Linear-inspired web app",
            "Clean and crisp",
            true,
            Some((&mut store, &emb, &jsonl)),
        )
        .await?;

        assert_eq!(store.count()?, 1);
        assert!(cfg.ledger_path().exists());
        assert!(jsonl.exists());
        Ok(())
    }

    #[tokio::test]
    async fn specifier_generates_probes_and_adjudicates_appeals() -> Result<()> {
        let llm = Arc::new(MockLlmClient::new([
            r#"<think>building spec</think>
[{"name":"core","adapter_cmd":["python3","adapter.py"],"resource_version":"v1","requests":[{"id":"r1","spec_code":"ok","action":"ping","payload":{},"intermediate_cleanup":null,"timeout_sec":10,"high_stake":false,"check":{"kind":"deterministic","rule":{"type":"ok_only"}}}]}]"#,
            r#"{"resolution":"probe_fixed","updated_spec_code":"count >= 1","explanation":"Off-by-one"}"#,
        ]));

        let spec = Specifier::new(DEFAULT_SPECIFIER_MODEL, llm)?;
        let ledger = LivingLedger::new("Habit tracker");
        let probes = spec.generate_probes(&ledger).await?;
        assert_eq!(probes.len(), 1);
        assert_eq!(probes[0].name, "core");

        let res = spec
            .adjudicate(&Appeal {
                probe_name: "core".into(),
                request_id: "r1".into(),
                is_executor_fault: false,
                flaw_description: "Expected 0 after insert".into(),
                tried_and_failed: vec!["insert".into()],
                logical_proof: "Insert increments count to 1".into(),
            })
            .await?;
        assert!(matches!(res, AppealResolution::ProbeFixed { .. }));
        assert_ne!(DEFAULT_ORCHESTRATOR_MODEL, "");
        Ok(())
    }
}
