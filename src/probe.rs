use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fmt::Write as _, path::PathBuf, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncWriteExt, BufReader}, process::{ChildStdin, ChildStdout}};

const MAX_ADAPTER_LINE_BYTES: usize = 1024 * 1024;
pub const HIGH_STAKE_THRESHOLD: u8 = 7;
pub const DEFAULT_STAKE: u8 = 5;
pub const SLOW_PROBE_WARN_MS: u64 = 45_000;

/// Non-blocking warning emitted when a Probe run exceeds 45s, guiding Specifier to keep heavy runtimes warm.
pub fn slow_probe_warning(elapsed_ms: u64, case_count: usize) -> Option<String> {
    if elapsed_ms <= SLOW_PROBE_WARN_MS { return None; }
    let secs = elapsed_ms as f64 / 1000.0;
    Some(format!(
        "[Warning: Probe run took {secs:.1}s across {case_count} case(s) (>45s). Heavy runtimes (JVM/Spark/browsers/compilers) should stay warm in one persistent process/session across NDJSON requests in `adapter` instead of cold-booting per case so Executor `mochi probe run` stays fast and avoids timeouts.]"
    ))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseVisibility { #[default] Public, Private }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanupCommand { pub action: String, #[serde(default)] pub payload: Value }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CheckKind { #[default] RustCheck, Subjective { rubric: String, #[serde(default)] context: String } }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeRequest {
    pub id: String, #[serde(default)] pub spec_code: String, pub action: String, #[serde(default)] pub payload: Value,
    #[serde(default, skip_serializing)] pub expected: Value,
    #[serde(default, skip_serializing)] pub visibility: CaseVisibility,
    #[serde(default)] pub intermediate_cleanup: Option<CleanupCommand>, #[serde(default = "default_probe_timeout")] pub timeout_sec: u64,
    #[serde(default)] pub timeout_ms: Option<u64>, #[serde(default)] pub stake: u8, #[serde(default)] pub check: CheckKind,
}
impl ProbeRequest {
    pub fn effective_stake(&self) -> u8 { if self.stake == 0 { DEFAULT_STAKE } else { self.stake.min(10) } }
    pub fn is_high_stake(&self) -> bool { self.effective_stake() >= HIGH_STAKE_THRESHOLD }
    pub fn is_private(&self) -> bool { self.visibility == CaseVisibility::Private }
    pub(crate) fn effective_timeout_ms(&self) -> u64 { self.timeout_ms.unwrap_or_else(|| self.timeout_sec.saturating_mul(1000)).max(50) }
}
fn default_probe_timeout() -> u64 { 15 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSpec {
    pub name: String,
    #[serde(default)] pub requests: Vec<ProbeRequest>,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub spec_code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub context: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub constraints: Vec<String>,
    #[serde(default, skip_serializing)] pub probe_dir: Option<PathBuf>,
    #[serde(default, skip_serializing)] pub probe_source_path: Option<PathBuf>,
    #[serde(default, skip_serializing)] pub probe_binary: Option<PathBuf>,
    #[serde(default, skip_serializing)] pub probe_source_hash: Option<String>,
}
impl ProbeSpec {
    /// Builds the canonical stdin envelope passed to `probe.rs --check <case_id>`.
    pub fn check_stdin_envelope(req: &ProbeRequest, observed: &Value) -> Value {
        serde_json::json!({
            "case_id": req.id,
            "payload": req.payload,
            "expected": req.expected,
            "observed": observed,
        })
    }
    fn base_contract_map(&self) -> serde_json::Map<String, Value> {
        let mut obj = serde_json::Map::new();
        obj.insert("name".into(), serde_json::json!(self.name));
        if let Some(s) = &self.summary { obj.insert("summary".into(), serde_json::json!(s)); }
        if let Some(c) = &self.context { obj.insert("context".into(), serde_json::json!(c)); }
        if !self.constraints.is_empty() { obj.insert("constraints".into(), serde_json::json!(self.constraints)); }
        if !self.spec_code.is_empty() { obj.insert("spec_code".into(), serde_json::json!(self.spec_code)); }
        if let Some(dir) = &self.probe_dir {
            obj.insert("probe_dir".into(), serde_json::json!(dir.display().to_string()));
            obj.insert("probe_source".into(), serde_json::json!(dir.join("probe.rs").display().to_string()));
            obj.insert("adapter".into(), serde_json::json!(dir.join("adapter").display().to_string()));
            let adapter_rs = dir.join("adapter.rs");
            if adapter_rs.is_file() {
                obj.insert("adapter_source".into(), serde_json::json!(adapter_rs.display().to_string()));
            }
            obj.insert("public_cases_dir".into(), serde_json::json!(dir.join("public").display().to_string()));
        } else if let Some(src) = &self.probe_source_path {
            obj.insert("probe_source".into(), serde_json::json!(src.display().to_string()));
        }
        obj
    }
    /// Public-safe contract view sent to Executor: includes read-only `probe.rs` + `public/` cases only,
    /// exposing only the count of held-out `private/` cases (never private IDs, payloads, or expectations).
    pub fn public_contract_value(&self) -> Value {
        let public_cases: Vec<Value> = self.requests.iter().filter(|r| !r.is_private()).map(|r| {
            serde_json::json!({
                "id": r.id,
                "action": r.action,
                "payload": r.payload,
                "expected": r.expected,
                "stake": r.effective_stake(),
                "check": r.check,
            })
        }).collect();
        let private_count = self.requests.iter().filter(|r| r.is_private()).count();
        let mut obj = self.base_contract_map();
        obj.insert("public_cases".into(), Value::Array(public_cases));
        obj.insert("private_case_count".into(), serde_json::json!(private_count));
        Value::Object(obj)
    }
    /// Full audit contract view for Exploiter and ToolGuard: includes every request's `expected` and `visibility`.
    pub fn audit_contract_value(&self) -> Value {
        let requests: Vec<Value> = self.requests.iter().map(|r| {
            let mut m = serde_json::json!({
                "id": r.id,
                "action": r.action,
                "payload": r.payload,
                "expected": r.expected,
                "visibility": r.visibility,
                "stake": r.effective_stake(),
                "check": r.check,
                "timeout_ms": r.effective_timeout_ms(),
            });
            if let Some(c) = &r.intermediate_cleanup { m["intermediate_cleanup"] = serde_json::json!(c); }
            if !r.spec_code.is_empty() && r.spec_code != self.spec_code { m["spec_code"] = serde_json::json!(r.spec_code); }
            m
        }).collect();
        let mut obj = self.base_contract_map();
        if let Some(dir) = &self.probe_dir {
            obj.insert("private_cases_dir".into(), serde_json::json!(dir.join("private").display().to_string()));
        }
        obj.insert("requests".into(), Value::Array(requests));
        Value::Object(obj)
    }
    pub fn public_contracts_json(probes: &[ProbeSpec]) -> Result<String> {
        let arr: Vec<Value> = probes.iter().map(Self::public_contract_value).collect();
        Ok(serde_json::to_string(&arr)?)
    }
}
#[derive(Debug, Clone, Serialize)]
pub(crate) struct AdapterRequest<'a> { pub op: &'a str, pub id: &'a str, pub action: &'a str, pub scope: &'a str, pub payload: &'a Value }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterResponse { pub id: String, pub ok: bool, #[serde(default)] pub output: Value, #[serde(default)] pub error: Option<String>, #[serde(default)] pub metadata: Value }
#[derive(Debug, Clone)]
pub struct JudgeOutcome { pub passed: bool, pub escalated: bool, pub confidence: Option<f32>, pub summary: String, pub media_paths: Vec<String> }
#[async_trait]
pub trait SubjectiveEvaluator: Send + Sync { async fn evaluate(&self, rubric: &str, context: &str, adapter_output: &Value, high_stake: bool) -> Result<JudgeOutcome>; }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestOutcome {
    pub request_id: String, pub passed: bool, pub from_cache: bool, pub escalated: bool, pub confidence: Option<f32>, pub summary: String, pub raw_stdout: String,
    #[serde(default)] pub is_private: bool,
    #[serde(default)] pub adapter_error: bool,
    #[serde(default)] pub skipped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub media_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub observed_preview: Option<String>,
    #[serde(default, skip_serializing)] pub escalation_prompt: Option<String>,
    #[serde(default, skip_serializing)] pub escalation_request_id: Option<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub probe_name: String,
    pub outcomes: Vec<RequestOutcome>,
    pub cleanup_ok: bool,
    pub cleanup_error: Option<String>,
    pub cache_hits: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
}

impl ProbeReport {
    pub fn all_passed(&self) -> bool { self.cleanup_ok && self.outcomes.iter().all(|o| o.passed && !o.escalated) }
    pub fn format_summary(&self) -> String {
        let elapsed = format!("{:.1}s", self.elapsed_ms as f64 / 1000.0);
        let mut out = format!("Probe '{}' | all_passed={} | cleanup_ok={} | cache_hits={}/{} | elapsed={elapsed}\n", self.probe_name, self.all_passed(), self.cleanup_ok, self.cache_hits, self.outcomes.len());
        for o in &self.outcomes {
            let tag = if o.skipped { "SKIP" } else if o.escalated { "ESCALATED" } else if o.passed { "PASS" } else { "FAIL" };
            let obs_suffix = if !o.is_private && !o.passed
                && let Some(obs) = o.observed_preview.as_deref().filter(|s| !s.is_empty())
            {
                format!(" | observed={obs}")
            } else {
                String::new()
            };
            let _ = writeln!(out, "  - [{tag}]{} {}: {}{obs_suffix}", if o.from_cache { " [CACHED]" } else { "" }, o.request_id, o.summary);
        }
        if let Some(err) = &self.cleanup_error { let _ = writeln!(out, "  - [CLEANUP ERROR] {err}"); }
        out
    }
}

pub(crate) async fn send_and_recv(stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, req: &AdapterRequest<'_>, timeout_ms: u64) -> Result<(AdapterResponse, String)> {
    let (payload, wait) = (format!("{}\n", serde_json::to_string(req)?), Duration::from_millis(timeout_ms));
    tokio::time::timeout(wait, async { stdin.write_all(payload.as_bytes()).await?; stdin.flush().await?; Ok::<(), anyhow::Error>(()) })
        .await.map_err(|_| anyhow!("stdin write timed out after {timeout_ms}ms"))??;
    let raw_out = tokio::time::timeout(wait, read_bounded_line(reader, MAX_ADAPTER_LINE_BYTES))
        .await.map_err(|_| anyhow!("adapter response timed out after {timeout_ms}ms"))??.ok_or_else(|| anyhow!("adapter closed stdout unexpectedly"))?;
    let resp: AdapterResponse = serde_json::from_str(&raw_out).with_context(|| format!("invalid adapter JSON response: {}", raw_out.chars().take(240).collect::<String>()))?;
    if resp.id != req.id { return Err(anyhow!("adapter response id mismatch: expected '{}', got '{}'", req.id, resp.id)); }
    Ok((resp, raw_out))
}

async fn read_bounded_line(reader: &mut BufReader<ChildStdout>, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() { if buf.is_empty() { return Ok(None); } break; }
        let (take, done) = match avail.iter().position(|&b| b == b'\n') { Some(pos) => (pos, true), None => (avail.len(), false) };
        if buf.len() + take > max_bytes { anyhow::bail!("adapter stdout line exceeded {max_bytes} byte limit"); }
        buf.extend_from_slice(&avail[..take]);
        reader.consume(if done { take + 1 } else { take });
        if done { break; }
    }
    if buf.last() == Some(&b'\r') { buf.pop(); }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}
