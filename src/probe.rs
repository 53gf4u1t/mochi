use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;
use tokio::io::{AsyncWriteExt, BufReader, Lines};
use tokio::process::{ChildStdin, ChildStdout};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanupCommand {
    pub action: String,
    #[serde(default)]
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DeterministicRule {
    OkOnly,
    ExactOutput { expected: Value },
    FieldEquals { pointer: String, expected: Value },
    Contains { substring: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CheckKind {
    Deterministic {
        rule: DeterministicRule,
    },
    Subjective {
        rubric: String,
        #[serde(default)]
        context: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeRequest {
    pub id: String,
    pub spec_code: String,
    pub action: String,
    #[serde(default)]
    pub payload: Value,
    #[serde(default)]
    pub intermediate_cleanup: Option<CleanupCommand>,
    #[serde(default = "default_probe_timeout")]
    pub timeout_sec: u64,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub high_stake: bool,
    pub check: CheckKind,
}

impl ProbeRequest {
    pub(crate) fn effective_timeout_ms(&self) -> u64 {
        self.timeout_ms
            .unwrap_or_else(|| self.timeout_sec.saturating_mul(1000))
            .max(50)
    }
}

fn default_probe_timeout() -> u64 {
    15
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSpec {
    pub name: String,
    pub adapter_cmd: Vec<String>,
    #[serde(default = "default_resource_version")]
    pub resource_version: String,
    pub requests: Vec<ProbeRequest>,
}

fn default_resource_version() -> String {
    "v1".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AdapterRequest<'a> {
    pub op: &'a str,
    pub id: &'a str,
    pub action: &'a str,
    pub scope: &'a str,
    pub payload: &'a Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterResponse {
    pub id: String,
    pub ok: bool,
    #[serde(default)]
    pub output: Value,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub metadata: Value,
}

#[derive(Debug, Clone)]
pub struct JudgeOutcome {
    pub passed: bool,
    pub escalated: bool,
    pub confidence: f32,
    pub summary: String,
}

#[async_trait]
pub trait SubjectiveEvaluator: Send + Sync {
    async fn evaluate(
        &self,
        rubric: &str,
        context: &str,
        adapter_output: &Value,
        high_stake: bool,
    ) -> Result<JudgeOutcome>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestOutcome {
    pub request_id: String,
    pub passed: bool,
    pub from_cache: bool,
    pub escalated: bool,
    pub confidence: Option<f32>,
    pub summary: String,
    pub raw_stdout: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub probe_name: String,
    pub outcomes: Vec<RequestOutcome>,
    pub cleanup_ok: bool,
    pub cleanup_error: Option<String>,
    pub cache_hits: usize,
}

impl ProbeReport {
    pub fn all_passed(&self) -> bool {
        self.cleanup_ok
            && self
                .outcomes
                .iter()
                .all(|outcome| outcome.passed && !outcome.escalated)
    }

    pub fn format_summary(&self) -> String {
        let mut out = format!(
            "Probe '{}' | all_passed={} | cleanup_ok={} | cache_hits={}/{}\n",
            self.probe_name,
            self.all_passed(),
            self.cleanup_ok,
            self.cache_hits,
            self.outcomes.len()
        );
        for o in &self.outcomes {
            let tag = if o.escalated {
                "ESCALATED"
            } else if o.passed {
                "PASS"
            } else {
                "FAIL"
            };
            let cache = if o.from_cache { " [CACHED]" } else { "" };
            out.push_str(&format!("  - [{}]{} {}: {}\n", tag, cache, o.request_id, o.summary));
        }
        if let Some(err) = &self.cleanup_error {
            out.push_str(&format!("  - [CLEANUP ERROR] {err}\n"));
        }
        out
    }
}

pub(crate) async fn send_and_recv(
    stdin: &mut ChildStdin,
    lines: &mut Lines<BufReader<ChildStdout>>,
    req: &AdapterRequest<'_>,
    timeout_ms: u64,
) -> Result<(AdapterResponse, String)> {
    let payload = format!("{}\n", serde_json::to_string(req)?);
    let wait = Duration::from_millis(timeout_ms);
    tokio::time::timeout(wait, async {
        stdin.write_all(payload.as_bytes()).await?;
        stdin.flush().await?;
        Ok::<(), anyhow::Error>(())
    })
    .await
    .map_err(|_| anyhow!("stdin write timed out after {timeout_ms}ms"))??;

    let raw_out = tokio::time::timeout(wait, lines.next_line())
        .await
        .map_err(|_| anyhow!("adapter response timed out after {timeout_ms}ms"))??
        .ok_or_else(|| anyhow!("adapter closed stdout unexpectedly"))?;

    let resp: AdapterResponse = serde_json::from_str(&raw_out)
        .with_context(|| format!("invalid adapter JSON response: {raw_out}"))?;
    if resp.id != req.id {
        return Err(anyhow!(
            "adapter response id mismatch: expected '{}', got '{}'",
            req.id,
            resp.id
        ));
    }
    Ok((resp, raw_out))
}

pub fn eval_deterministic(rule: &DeterministicRule, output: &Value) -> (bool, String) {
    match rule {
        DeterministicRule::OkOnly => (true, "adapter ok=true".into()),
        DeterministicRule::ExactOutput { expected } => {
            if output == expected {
                (true, "exact output matched".into())
            } else {
                (false, format!("expected {expected}, got {output}"))
            }
        }
        DeterministicRule::FieldEquals { pointer, expected } => match output.pointer(pointer) {
            Some(actual) if actual == expected => {
                (true, format!("field {pointer} matched {expected}"))
            }
            Some(actual) => (false, format!("field {pointer}: expected {expected}, got {actual}")),
            None => (false, format!("field {pointer} missing in {output}")),
        },
        DeterministicRule::Contains { substring } => {
            if output.to_string().contains(substring) {
                (true, format!("output contains '{substring}'"))
            } else {
                (false, format!("output missing substring '{substring}'"))
            }
        }
    }
}
