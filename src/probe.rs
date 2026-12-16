use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout};

const MAX_ADAPTER_LINE_BYTES: usize = 1024 * 1024;

pub const HIGH_STAKE_THRESHOLD: u8 = 7;
pub const DEFAULT_STAKE: u8 = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanupCommand {
    pub action: String,
    #[serde(default)]
    pub payload: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CheckKind {
    /// Compiled Rust Probe check: runs `<probe_binary> --check <request_id>` with Adapter JSON on stdin.
    #[default]
    RustCheck,
    /// Subjective taste check judged by the User Clone (+ RAG confidence gate when high-stake).
    Subjective { rubric: String, #[serde(default)] context: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeRequest {
    pub id: String,
    #[serde(default)] pub spec_code: String,
    pub action: String,
    #[serde(default)] pub payload: Value,
    #[serde(default)] pub intermediate_cleanup: Option<CleanupCommand>,
    #[serde(default = "default_probe_timeout")] pub timeout_sec: u64,
    #[serde(default)] pub timeout_ms: Option<u64>,
    /// Gravity of decision (1..=10; 0 inherits Probe header `@stake` or defaults to 5; >= 7 is high-stake).
    #[serde(default)] pub stake: u8,
    #[serde(default)] pub check: CheckKind,
}

impl ProbeRequest {
    pub fn effective_stake(&self) -> u8 {
        if self.stake == 0 { DEFAULT_STAKE } else { self.stake.min(10) }
    }

    pub fn is_high_stake(&self) -> bool {
        self.effective_stake() >= HIGH_STAKE_THRESHOLD
    }

    pub(crate) fn effective_timeout_ms(&self) -> u64 {
        self.timeout_ms.unwrap_or_else(|| self.timeout_sec.saturating_mul(1000)).max(50)
    }
}

fn default_probe_timeout() -> u64 { 15 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSpec {
    pub name: String,
    #[serde(default)]
    pub adapter_cmd: Vec<String>,
    #[serde(default = "default_resource_version")]
    pub resource_version: String,
    pub requests: Vec<ProbeRequest>,
    /// Active task prohibitions/constraints propagated to Executor and its ToolGuard.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_binary: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_source_hash: Option<String>,
}

fn default_resource_version() -> String { "v1".to_string() }

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AdapterRequest<'a> {
    pub op: &'a str, pub id: &'a str, pub action: &'a str, pub scope: &'a str, pub payload: &'a Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterResponse {
    pub id: String, pub ok: bool,
    #[serde(default)] pub output: Value,
    #[serde(default)] pub error: Option<String>,
    #[serde(default)] pub metadata: Value,
}

#[derive(Debug, Clone)]
pub struct JudgeOutcome { pub passed: bool, pub escalated: bool, pub confidence: Option<f32>, pub summary: String, pub media_paths: Vec<String> }

#[async_trait]
pub trait SubjectiveEvaluator: Send + Sync {
    async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<JudgeOutcome>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestOutcome {
    pub request_id: String, pub passed: bool, pub from_cache: bool,
    pub escalated: bool, pub confidence: Option<f32>, pub summary: String, pub raw_stdout: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub probe_name: String, pub outcomes: Vec<RequestOutcome>,
    pub cleanup_ok: bool, pub cleanup_error: Option<String>, pub cache_hits: usize,
}

impl ProbeReport {
    pub fn all_passed(&self) -> bool {
        self.cleanup_ok && self.outcomes.iter().all(|o| o.passed && !o.escalated)
    }

    pub fn format_summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!(
            "Probe '{}' | all_passed={} | cleanup_ok={} | cache_hits={}/{}\n",
            self.probe_name, self.all_passed(), self.cleanup_ok, self.cache_hits, self.outcomes.len()
        );
        for o in &self.outcomes {
            let tag = if o.escalated { "ESCALATED" } else if o.passed { "PASS" } else { "FAIL" };
            let cache = if o.from_cache { " [CACHED]" } else { "" };
            let _ = writeln!(out, "  - [{}]{} {}: {}", tag, cache, o.request_id, o.summary);
        }
        if let Some(err) = &self.cleanup_error {
            let _ = writeln!(out, "  - [CLEANUP ERROR] {err}");
        }
        out
    }
}

pub(crate) async fn send_and_recv(
    stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, req: &AdapterRequest<'_>, timeout_ms: u64,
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

    let raw_out = tokio::time::timeout(wait, read_bounded_line(reader, MAX_ADAPTER_LINE_BYTES))
        .await
        .map_err(|_| anyhow!("adapter response timed out after {timeout_ms}ms"))??
        .ok_or_else(|| anyhow!("adapter closed stdout unexpectedly"))?;

    let resp: AdapterResponse = serde_json::from_str(&raw_out)
        .with_context(|| format!("invalid adapter JSON response: {}", raw_out.chars().take(240).collect::<String>()))?;
    if resp.id != req.id {
        return Err(anyhow!("adapter response id mismatch: expected '{}', got '{}'", req.id, resp.id));
    }
    Ok((resp, raw_out))
}

async fn read_bounded_line(reader: &mut BufReader<ChildStdout>, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() {
            if buf.is_empty() { return Ok(None); }
            break;
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_bytes {
                anyhow::bail!("adapter stdout line exceeded {max_bytes} byte limit");
            }
            buf.extend_from_slice(&avail[..pos]);
            reader.consume(pos + 1);
            break;
        }
        let n = avail.len();
        if buf.len() + n > max_bytes {
            anyhow::bail!("adapter stdout line exceeded {max_bytes} byte limit");
        }
        buf.extend_from_slice(avail);
        reader.consume(n);
    }
    if buf.last() == Some(&b'\r') { buf.pop(); }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}
