use crate::clone::CloneBackend;
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::embedder::Embedder;
use crate::ledger::{LivingLedger, Requirement, RequirementStatus};
use crate::llm::{ChatMessage, LlmClient};
use crate::prompts::{
    extract_json_value, orchestrator_draft_prompt, orchestrator_refine_prompt,
};
use crate::rag::RagStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String,
    pub options: Vec<String>,
    pub multi_select: bool,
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
    #[serde(default)]
    multi_select: bool,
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
    history: Vec<ChatMessage>,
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
            history: Vec::new(),
        }
    }

    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    /// Drafts a direct question aligned with how a Clone sees the user, queries the local
    /// Clone for a probable prediction (never treated as ground truth), and refines the
    /// question/options to confirm with the user while continuously updating the ledger.
    pub async fn draft_personalized_question(
        &mut self,
        user_message: &str,
    ) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.orchestrator_model)?;
        self.history.push(ChatMessage::user(user_message));

        let mut messages = vec![ChatMessage::system(orchestrator_draft_prompt(&self.persona))];
        let recent_start = self.history.len().saturating_sub(12);
        messages.extend(self.history[recent_start..].iter().cloned());
        messages.push(ChatMessage::user(format!(
            "Current Ledger:\n{}",
            self.ledger.to_specifier_prompt()
        )));

        let draft_resp = self
            .llm
            .chat(&self.config.orchestrator_model, &messages, Some(1536))
            .await?;

        let mut parsed_draft = extract_json_value(&draft_resp.content)
            .ok()
            .and_then(|v| serde_json::from_value::<OrchestratorReplyJson>(v).ok())
            .unwrap_or_else(|| OrchestratorReplyJson {
                question: draft_resp.content.trim().to_string(),
                options: Vec::new(),
                multi_select: false,
                allow_custom: true,
                ledger_updates: Vec::new(),
            });
        self.apply_ledger_updates(&mut parsed_draft);

        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!(
                "Answer in 1st person as the user based on their preferences.\nPersona:\n{}",
                self.persona
            );
            clone.predict(&sys, &parsed_draft.question).await.ok()
        } else {
            None
        };

        let final_reply = if let Some(pred) = &clone_prediction {
            let refine_msgs = vec![
                ChatMessage::system(orchestrator_refine_prompt(&self.persona)),
                ChatMessage::user(format!(
                    "User message: {user_message}\n\
                     Drafted question: {}\n\
                     Drafted options: {:?}\n\
                     Clone probable 1st-person prediction (NEVER ground truth): {pred}\n\
                     Current Ledger:\n{}",
                    parsed_draft.question,
                    parsed_draft.options,
                    self.ledger.to_specifier_prompt()
                )),
            ];
            if let Ok(refined_resp) = self
                .llm
                .chat(&self.config.orchestrator_model, &refine_msgs, Some(1536))
                .await
                && let Ok(val) = extract_json_value(&refined_resp.content)
                && let Ok(mut refined) = serde_json::from_value::<OrchestratorReplyJson>(val)
            {
                self.apply_ledger_updates(&mut refined);
                refined
            } else {
                parsed_draft
            }
        } else {
            parsed_draft
        };

        self.history.push(ChatMessage::assistant(&final_reply.question));
        Ok(ClarifyingQuestion {
            question: final_reply.question,
            options: final_reply.options,
            multi_select: final_reply.multi_select,
            allow_custom: final_reply.allow_custom,
            clone_prediction,
        })
    }

    fn apply_ledger_updates(&mut self, reply: &mut OrchestratorReplyJson) {
        for upd in reply.ledger_updates.drain(..) {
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
    }

    pub async fn ingest_user_answer(
        &mut self,
        req_id: &str,
        question: &str,
        answer: &str,
        rationale: &str,
        high_stake: bool,
        rag: Option<(&mut RagStore, &dyn Embedder, &Path, &str, &str)>,
    ) -> Result<()> {
        self.history.push(ChatMessage::user(answer));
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

        if let Some((store, embedder, jsonl_path, project, chat_id)) = rag {
            store.add_message(
                embedder,
                project,
                chat_id,
                question,
                answer,
                rationale,
                "orchestrator_qa",
            )?;
            if let Some(parent) = jsonl_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let rec = serde_json::json!({
                "project": project,
                "chat_id": chat_id,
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
