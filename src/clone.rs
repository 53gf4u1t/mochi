use crate::probe::{JudgeOutcome, SubjectiveEvaluator};
use crate::prompts::extract_json_value;
use crate::rag::{Embedder, RagStore, SimilarExample};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use tokio::sync::Mutex;

#[async_trait]
pub trait CloneBackend: Send + Sync {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String>;
}

/// Stateless OpenAI-compatible HTTP client targeting local `optiq serve` (`mlx-optiq`).
pub struct OptiqCloneClient {
    http: Client,
    endpoint: String,
    model: String,
    adapter: Option<String>,
}

impl OptiqCloneClient {
    pub fn new(
        endpoint: impl Into<String>,
        model: impl Into<String>,
        adapter: Option<String>,
    ) -> Self {
        Self {
            http: Client::new(),
            endpoint: endpoint.into(),
            model: model.into(),
            adapter,
        }
    }
}

#[derive(Serialize)]
struct CloneChatReq<'a> {
    model: &'a str,
    messages: Vec<CloneMsg<'a>>,
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    adapter: Option<&'a str>,
}

#[derive(Serialize)]
struct CloneMsg<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct CloneChatResp {
    choices: Vec<CloneChoice>,
}

#[derive(Deserialize)]
struct CloneChoice {
    message: CloneMessage,
}

#[derive(Deserialize)]
struct CloneMessage {
    content: String,
}

#[async_trait]
impl CloneBackend for OptiqCloneClient {
    async fn predict(&self, system_prompt: &str, user_prompt: &str) -> Result<String> {
        let req = CloneChatReq {
            model: &self.model,
            messages: vec![
                CloneMsg {
                    role: "system",
                    content: system_prompt,
                },
                CloneMsg {
                    role: "user",
                    content: user_prompt,
                },
            ],
            temperature: 0.1,
            max_tokens: 1024,
            adapter: self.adapter.as_deref(),
        };
        let resp = self
            .http
            .post(&self.endpoint)
            .json(&req)
            .send()
            .await
            .with_context(|| format!("connect to clone server at {}", self.endpoint))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("clone server returned {status}: {body}"));
        }
        let parsed: CloneChatResp = resp.json().await?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| anyhow!("clone server returned no choices"))
    }
}

#[derive(Debug, Clone)]
pub enum ConfidenceDecision {
    TrustedVerdict {
        passed: bool,
        reasoning: String,
        confidence: f32,
        nearest: Vec<SimilarExample>,
    },
    LowStakeFallback {
        passed: bool,
        reasoning: String,
        confidence: f32,
    },
    EscalateToUser {
        question: String,
        confidence: f32,
        nearest: Vec<SimilarExample>,
        clone_guess: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct CloneVerdictJson {
    passed: bool,
    reasoning: String,
}

struct RagInner<E: Embedder> {
    store: RagStore,
    embedder: E,
}

pub struct CloneJudge<E: Embedder, B: CloneBackend> {
    rag: Mutex<RagInner<E>>,
    backend: B,
    persona: String,
    confidence_threshold: f32,
}

impl<E: Embedder, B: CloneBackend> CloneJudge<E, B> {
    pub fn new(
        store: RagStore,
        embedder: E,
        backend: B,
        persona: impl Into<String>,
        confidence_threshold: f32,
    ) -> Self {
        Self {
            rag: Mutex::new(RagInner { store, embedder }),
            backend,
            persona: persona.into(),
            confidence_threshold,
        }
    }

    pub async fn judge(
        &self,
        rubric: &str,
        context: &str,
        adapter_output: &Value,
        high_stake: bool,
    ) -> Result<ConfidenceDecision> {
        let query = if context.is_empty() {
            rubric.to_string()
        } else {
            format!("{rubric}\nContext: {context}")
        };

        let (confidence, nearest) = {
            let inner = self.rag.lock().await;
            inner.store.confidence_score(&inner.embedder, &query, 3)?
        };

        let few_shot = format_rag_few_shot(&nearest);
        let system = format!(
            "You are the user's taste Clone judging a deliverable. Respond ONLY with JSON {{\"passed\": bool, \"reasoning\": string}}.\nPersona:\n{}{}",
            self.persona, few_shot
        );
        let user = format!("Rubric: {rubric}\nContext: {context}\nAdapter Output: {adapter_output}");

        if confidence < self.confidence_threshold && high_stake {
            // If Clone server is offline or returns empty, escalate gracefully with `clone_guess: None`.
            let clone_guess = match self.backend.predict(&system, &user).await {
                Ok(raw) if !raw.trim().is_empty() => {
                    let (p, r) = parse_clone_verdict(&raw);
                    Some(format!("{}: {r}", if p { "PASS" } else { "FAIL" }))
                }
                _ => None,
            };
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!(
                    "Unseen/uncertain high-stake taste check (RAG confidence {:.2} < {:.2}): {}. Verdict & reasoning?",
                    confidence, self.confidence_threshold, rubric
                ),
                confidence,
                nearest,
                clone_guess,
            });
        }

        let raw = self.backend.predict(&system, &user).await?;
        if raw.trim().is_empty() && high_stake {
            return Ok(ConfidenceDecision::EscalateToUser {
                question: format!(
                    "Clone returned empty verdict on high-stake check (RAG confidence {:.2}): {}. Verdict & reasoning?",
                    confidence, rubric
                ),
                confidence,
                nearest,
                clone_guess: None,
            });
        }
        let (passed, reasoning) = parse_clone_verdict(&raw);

        if confidence >= self.confidence_threshold {
            Ok(ConfidenceDecision::TrustedVerdict {
                passed,
                reasoning,
                confidence,
                nearest,
            })
        } else {
            Ok(ConfidenceDecision::LowStakeFallback {
                passed,
                reasoning,
                confidence,
            })
        }
    }

    /// Feeds user escalation verdict + reasoning back into both `RagStore` and `clone_training.jsonl`.
    pub async fn record_user_verdict(
        &self,
        prompt: &str,
        verdict: &str,
        reasoning: &str,
        training_jsonl_path: impl AsRef<Path>,
    ) -> Result<i64> {
        let rowid = {
            let mut inner = self.rag.lock().await;
            let RagInner { store, embedder } = &mut *inner;
            store.add_example(embedder, prompt, verdict, reasoning, "escalation_verdict")?
        };

        let path = training_jsonl_path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let sft_record = serde_json::json!({
            "messages": [
                {
                    "role": "system",
                    "content": "You are the user's personal taste Clone. Reply from the 1st-person user perspective."
                },
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": format!("Verdict: {verdict}\nReasoning: {reasoning}")
                }
            ]
        });
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(file, "{}", serde_json::to_string(&sft_record)?)?;
        Ok(rowid)
    }

    /// Queries the stateless Clone for a probable user answer (treated strictly as a prediction).
    pub async fn predict_user_answer(&self, draft_question: &str) -> Result<String> {
        let system = format!(
            "Mimic how the user thinks and speaks in 1st person. Answer briefly.\nPersona:\n{}",
            self.persona
        );
        self.backend.predict(&system, draft_question).await
    }
}

#[async_trait]
impl<E: Embedder + 'static, B: CloneBackend + 'static> SubjectiveEvaluator for CloneJudge<E, B> {
    async fn evaluate(
        &self,
        rubric: &str,
        context: &str,
        adapter_output: &Value,
        high_stake: bool,
    ) -> Result<JudgeOutcome> {
        match self.judge(rubric, context, adapter_output, high_stake).await? {
            ConfidenceDecision::TrustedVerdict {
                passed,
                reasoning,
                confidence,
                ..
            } => Ok(JudgeOutcome {
                passed,
                escalated: false,
                confidence,
                summary: format!("Clone trusted (conf {confidence:.2}): {reasoning}"),
            }),
            ConfidenceDecision::LowStakeFallback {
                passed,
                reasoning,
                confidence,
            } => Ok(JudgeOutcome {
                passed,
                escalated: false,
                confidence,
                summary: format!("Low-stake fallback (conf {confidence:.2}): {reasoning}"),
            }),
            ConfidenceDecision::EscalateToUser {
                question,
                confidence,
                ..
            } => Ok(JudgeOutcome {
                passed: false,
                escalated: true,
                confidence,
                summary: question,
            }),
        }
    }
}

fn format_rag_few_shot(nearest: &[SimilarExample]) -> String {
    let relevant: Vec<&SimilarExample> = nearest.iter().filter(|h| h.similarity >= 0.50).take(3).collect();
    if relevant.is_empty() {
        return String::new();
    }
    let mut out = String::from("\nVerified User Precedents:\n");
    for h in relevant {
        out.push_str(&format!(
            "- (sim {:.2}) \"{}\" => {} ({})\n",
            h.similarity, h.example.prompt, h.example.verdict, h.example.reasoning
        ));
    }
    out
}

pub fn parse_clone_verdict(raw: &str) -> (bool, String) {
    if let Ok(val) = extract_json_value(raw)
        && let Ok(parsed) = serde_json::from_value::<CloneVerdictJson>(val)
    {
        return (parsed.passed, parsed.reasoning);
    }
    let upper = raw.trim().to_uppercase();
    let negative = upper.contains("NOT PASS")
        || upper.contains("DOES NOT PASS")
        || upper.contains("FAIL");
    let passed = !negative && upper.contains("PASS");
    (passed, raw.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::tests::BasisEmbedder;
    use std::sync::Mutex as StdMutex;
    use tempfile::tempdir;

    struct StubCloneBackend {
        reply: Result<String, String>,
        seen_systems: StdMutex<Vec<String>>,
    }

    #[async_trait]
    impl CloneBackend for StubCloneBackend {
        async fn predict(&self, system: &str, _user: &str) -> Result<String> {
            self.seen_systems.lock().unwrap().push(system.to_string());
            match &self.reply {
                Ok(s) => Ok(s.clone()),
                Err(e) => Err(anyhow!("{e}")),
            }
        }
    }

    #[test]
    fn parse_clone_verdict_handles_think_fences_and_negations() {
        let fenced = "<think>considering...</think>\n```json\n{\"passed\": true, \"reasoning\": \"crisp\"}\n```";
        assert_eq!(parse_clone_verdict(fenced), (true, "crisp".into()));

        let neg = "Verdict: DOES NOT PASS because it feels bloated.";
        assert!(!parse_clone_verdict(neg).0);
    }

    #[tokio::test]
    async fn confidence_gate_routes_trusted_low_stake_and_escalations_with_feedback() -> Result<()> {
        let dir = tempdir()?;
        let emb = BasisEmbedder;
        let mut store = RagStore::open_in_memory(emb.dim())?;
        store.add_example(
            &emb,
            "Linear minimal color palette",
            "PASS",
            "Crisp low-contrast surface",
            "seed",
        )?;

        let judge = CloneJudge::new(
            store,
            emb,
            StubCloneBackend {
                reply: Ok(r#"{"passed":true,"reasoning":"clean minimal layout"}"#.into()),
                seen_systems: StdMutex::new(Vec::new()),
            },
            "Likes minimalism",
            0.75,
        );

        let d1 = judge
            .judge("Minimal linear color theme", "", &Value::Null, true)
            .await?;
        assert!(matches!(
            d1,
            ConfidenceDecision::TrustedVerdict { passed: true, .. }
        ));
        assert!(
            judge.backend.seen_systems.lock().unwrap()[0].contains("Verified User Precedents"),
            "few-shot RAG precedents should be injected into Clone prompt"
        );

        let d2 = judge
            .judge("Corner radius 4px", "", &Value::Null, false)
            .await?;
        assert!(matches!(
            d2,
            ConfidenceDecision::LowStakeFallback { passed: true, .. }
        ));

        let d3 = judge
            .judge("Require authentication login flow", "", &Value::Null, true)
            .await?;
        assert!(matches!(d3, ConfidenceDecision::EscalateToUser { .. }));

        let jsonl = dir.path().join("clone_training.jsonl");
        judge
            .record_user_verdict(
                "Require authentication login flow",
                "FAIL",
                "Local-first tool needs zero login friction",
                &jsonl,
            )
            .await?;

        let d4 = judge
            .judge("Authentication password screen", "", &Value::Null, true)
            .await?;
        assert!(matches!(d4, ConfidenceDecision::TrustedVerdict { .. }));

        let sft_line = fs::read_to_string(&jsonl)?;
        let parsed: Value = serde_json::from_str(sft_line.trim())?;
        assert_eq!(parsed["messages"].as_array().map(|a| a.len()), Some(3));
        Ok(())
    }

    #[tokio::test]
    async fn offline_clone_still_escalates_high_stake_unseen_topic_cleanly() -> Result<()> {
        let emb = BasisEmbedder;
        let store = RagStore::open_in_memory(emb.dim())?;
        let judge = CloneJudge::new(
            store,
            emb,
            StubCloneBackend {
                reply: Err("connection refused".into()),
                seen_systems: StdMutex::new(Vec::new()),
            },
            "Likes minimalism",
            0.75,
        );
        let decision = judge
            .judge("Require authentication flow", "", &Value::Null, true)
            .await?;
        match decision {
            ConfidenceDecision::EscalateToUser { clone_guess, .. } => {
                assert!(clone_guess.is_none());
            }
            other => panic!("expected EscalateToUser, got {other:?}"),
        }
        Ok(())
    }
}
