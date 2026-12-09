use crate::cache::{
    CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code,
    now_unix_secs,
};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

const STDERR_CAP_BYTES: usize = 8 * 1024;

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
    fn effective_timeout_ms(&self) -> u64 {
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
struct AdapterRequest<'a> {
    op: &'a str,
    id: &'a str,
    action: &'a str,
    scope: &'a str,
    payload: &'a Value,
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
            out.push_str(&format!(
                "  - [{}]{} {}: {}\n",
                tag, cache, o.request_id, o.summary
            ));
        }
        if let Some(err) = &self.cleanup_error {
            out.push_str(&format!("  - [CLEANUP ERROR] {err}\n"));
        }
        out
    }
}

#[derive(Clone)]
pub struct ProbeRunner {
    cache: SpecCache,
}

impl ProbeRunner {
    pub fn new(cache: SpecCache) -> Self {
        Self { cache }
    }

    /// Executes independent Probes concurrently (bounded by `max_concurrency`) and returns
    /// reports in deterministic input order.
    pub async fn run_many(
        &self,
        specs: &[ProbeSpec],
        evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
        max_concurrency: usize,
    ) -> Result<Vec<ProbeReport>> {
        if specs.len() <= 1 {
            let mut out = Vec::with_capacity(specs.len());
            for spec in specs {
                out.push(self.run(spec, evaluator.as_deref()).await?);
            }
            return Ok(out);
        }

        let sem = Arc::new(Semaphore::new(max_concurrency.max(1)));
        let mut set: JoinSet<(usize, Result<ProbeReport>)> = JoinSet::new();
        for (idx, spec) in specs.iter().enumerate() {
            let runner = self.clone();
            let spec = spec.clone();
            let eval = evaluator.clone();
            let permit_sem = Arc::clone(&sem);
            set.spawn(async move {
                let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
                let res = runner.run(&spec, eval.as_deref()).await;
                (idx, res)
            });
        }

        let mut ordered: Vec<Option<ProbeReport>> = vec![None; specs.len()];
        while let Some(joined) = set.join_next().await {
            let (idx, res) = joined.context("probe task panicked")?;
            ordered[idx] = Some(res?);
        }
        Ok(ordered.into_iter().flatten().collect())
    }

    pub async fn run(
        &self,
        spec: &ProbeSpec,
        evaluator: Option<&dyn SubjectiveEvaluator>,
    ) -> Result<ProbeReport> {
        let (program, args) = spec
            .adapter_cmd
            .split_first()
            .ok_or_else(|| anyhow!("Probe '{}' has empty adapter_cmd", spec.name))?;

        let mut child: Child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("spawn adapter '{}' for probe '{}'", program, spec.name))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("adapter stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("adapter stdout unavailable"))?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.stderr.take().map(|mut stderr| {
            let buf = Arc::clone(&stderr_buf);
            tokio::spawn(async move {
                let mut chunk = [0u8; 2048];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    let text = String::from_utf8_lossy(&chunk[..n]);
                    let mut guard = buf.lock().await;
                    guard.push_str(&text);
                    if guard.len() > STDERR_CAP_BYTES {
                        let excess = guard.len() - STDERR_CAP_BYTES;
                        let mut cut = excess;
                        while cut < guard.len() && !guard.is_char_boundary(cut) {
                            cut += 1;
                        }
                        guard.drain(..cut);
                    }
                }
            })
        });
        let mut lines = BufReader::new(stdout).lines();

        let mut outcomes = Vec::with_capacity(spec.requests.len());
        let mut cache_hits = 0usize;
        let mut adapter_alive = true;

        for req in &spec.requests {
            let timeout_ms = req.effective_timeout_ms();
            let outcome = match self
                .execute_request(
                    &spec.resource_version,
                    req,
                    timeout_ms,
                    &mut stdin,
                    &mut lines,
                    evaluator,
                )
                .await
            {
                Ok(outcome) => {
                    if outcome.from_cache {
                        cache_hits += 1;
                    }
                    outcome
                }
                Err(err) => {
                    adapter_alive = false;
                    let stderr_tail = snapshot_stderr(&stderr_buf).await;
                    let detail = if stderr_tail.is_empty() {
                        format!("adapter transport/timeout failure: {err}")
                    } else {
                        format!("adapter transport/timeout failure: {err} | stderr: {stderr_tail}")
                    };
                    outcomes.push(RequestOutcome {
                        request_id: req.id.clone(),
                        passed: false,
                        from_cache: false,
                        escalated: false,
                        confidence: None,
                        summary: detail,
                        raw_stdout: String::new(),
                    });
                    break;
                }
            };
            outcomes.push(outcome);

            if let Some(cleanup) = &req.intermediate_cleanup {
                let cleanup_id = format!("{}__cleanup", req.id);
                let cleanup_req = AdapterRequest {
                    op: "cleanup",
                    id: &cleanup_id,
                    action: &cleanup.action,
                    scope: "intermediate",
                    payload: &cleanup.payload,
                };
                if let Err(err) = send_and_recv_ms(&mut stdin, &mut lines, &cleanup_req, timeout_ms)
                    .await
                    .and_then(|(resp, _)| {
                        if resp.ok {
                            Ok(())
                        } else {
                            Err(anyhow!(
                                "intermediate cleanup failed: {}",
                                resp.error.unwrap_or_default()
                            ))
                        }
                    })
                {
                    adapter_alive = false;
                    outcomes.push(RequestOutcome {
                        request_id: cleanup_id,
                        passed: false,
                        from_cache: false,
                        escalated: false,
                        confidence: None,
                        summary: err.to_string(),
                        raw_stdout: String::new(),
                    });
                    break;
                }
            }
        }

        let (cleanup_ok, cleanup_error) = if adapter_alive {
            let final_req = AdapterRequest {
                op: "finalize",
                id: "__final_cleanup__",
                action: "finalize",
                scope: "final",
                payload: &Value::Null,
            };
            match send_and_recv_ms(&mut stdin, &mut lines, &final_req, 5_000).await {
                Ok((resp, _)) if resp.ok => (true, None),
                Ok((resp, _)) => (
                    false,
                    Some(
                        resp.error
                            .unwrap_or_else(|| "adapter finalize returned ok=false".into()),
                    ),
                ),
                Err(err) => {
                    let stderr_tail = snapshot_stderr(&stderr_buf).await;
                    let msg = if stderr_tail.is_empty() {
                        format!("finalize failed: {err}")
                    } else {
                        format!("finalize failed: {err} | stderr: {stderr_tail}")
                    };
                    (false, Some(msg))
                }
            }
        } else {
            (
                false,
                Some("adapter exited or timed out before finalize".into()),
            )
        };

        drop(stdin);
        if adapter_alive {
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
        }
        let _ = child.kill().await;
        if let Some(t) = stderr_task {
            t.abort();
        }

        Ok(ProbeReport {
            probe_name: spec.name.clone(),
            outcomes,
            cleanup_ok,
            cleanup_error,
            cache_hits,
        })
    }

    async fn execute_request(
        &self,
        resource_version: &str,
        req: &ProbeRequest,
        timeout_ms: u64,
        stdin: &mut ChildStdin,
        lines: &mut Lines<BufReader<ChildStdout>>,
        evaluator: Option<&dyn SubjectiveEvaluator>,
    ) -> Result<RequestOutcome> {
        let wire = AdapterRequest {
            op: "request",
            id: &req.id,
            action: &req.action,
            scope: "request",
            payload: &req.payload,
        };
        let (resp, _stdin_line, stdout_line) =
            send_and_recv_raw(stdin, lines, &wire, timeout_ms).await?;

        // Canonical semantic hash: independent of JSON key ordering, whitespace in spec_code, or wire ID.
        let norm_code = normalize_spec_code(&req.spec_code);
        let canon_stdin = format!("{}|{}", req.action, canonicalize_json(&req.payload));
        let canon_stdout = format!(
            "ok={}|out={}|err={}",
            resp.ok,
            canonicalize_json(&resp.output),
            resp.error.as_deref().unwrap_or("")
        );
        let canon_meta = format!(
            "rv={};resp_meta={}",
            resource_version,
            canonicalize_json(&resp.metadata)
        );
        let key_hash = compute_hash(&CacheKeyInput {
            probe_code: &norm_code,
            stdin: &canon_stdin,
            stdout: &canon_stdout,
            metadata: &canon_meta,
        });

        if let Some(hit) = self.cache.get(&key_hash)? {
            return Ok(RequestOutcome {
                request_id: req.id.clone(),
                passed: hit.passed,
                from_cache: true,
                escalated: false,
                confidence: hit.judge_confidence,
                summary: hit.summary,
                raw_stdout: stdout_line,
            });
        }

        let (passed, escalated, confidence, summary) = if !resp.ok {
            (
                false,
                false,
                None,
                resp.error
                    .clone()
                    .unwrap_or_else(|| "adapter returned ok=false".into()),
            )
        } else {
            match &req.check {
                CheckKind::Deterministic { rule } => {
                    let (ok, msg) = eval_deterministic(rule, &resp.output);
                    (ok, false, None, msg)
                }
                CheckKind::Subjective { rubric, context } => {
                    let eval = evaluator.ok_or_else(|| {
                        anyhow!(
                            "Subjective check on '{}' requires a SubjectiveEvaluator",
                            req.id
                        )
                    })?;
                    let judge = eval
                        .evaluate(rubric, context, &resp.output, req.high_stake)
                        .await?;
                    (
                        judge.passed,
                        judge.escalated,
                        Some(judge.confidence),
                        judge.summary,
                    )
                }
            }
        };

        if !escalated {
            self.cache.put(&CacheEntry {
                key_hash,
                passed,
                summary: summary.clone(),
                judge_confidence: confidence,
                cached_at_unix: now_unix_secs(),
            })?;
        }

        Ok(RequestOutcome {
            request_id: req.id.clone(),
            passed,
            from_cache: false,
            escalated,
            confidence,
            summary,
            raw_stdout: stdout_line,
        })
    }
}

async fn snapshot_stderr(buf: &Arc<Mutex<String>>) -> String {
    buf.lock().await.trim().to_string()
}

async fn send_and_recv_ms(
    stdin: &mut ChildStdin,
    lines: &mut Lines<BufReader<ChildStdout>>,
    req: &AdapterRequest<'_>,
    timeout_ms: u64,
) -> Result<(AdapterResponse, String)> {
    let (resp, _, raw_out) = send_and_recv_raw(stdin, lines, req, timeout_ms).await?;
    Ok((resp, raw_out))
}

async fn send_and_recv_raw(
    stdin: &mut ChildStdin,
    lines: &mut Lines<BufReader<ChildStdout>>,
    req: &AdapterRequest<'_>,
    timeout_ms: u64,
) -> Result<(AdapterResponse, String, String)> {
    let mut stdin_line = serde_json::to_string(req)?;
    let write_payload = format!("{stdin_line}\n");
    let wait = Duration::from_millis(timeout_ms);
    tokio::time::timeout(wait, async {
        stdin.write_all(write_payload.as_bytes()).await?;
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
    stdin_line.truncate(stdin_line.trim_end().len());
    Ok((resp, stdin_line, raw_out))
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
            Some(actual) => (
                false,
                format!("field {pointer}: expected {expected}, got {actual}"),
            ),
            None => (false, format!("field {pointer} missing in {output}")),
        },
        DeterministicRule::Contains { substring } => {
            let text = output.to_string();
            if text.contains(substring) {
                (true, format!("output contains '{substring}'"))
            } else {
                (false, format!("output missing substring '{substring}'"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;

    struct CountingJudge {
        calls: AtomicUsize,
        escalate: bool,
    }

    #[async_trait]
    impl SubjectiveEvaluator for CountingJudge {
        async fn evaluate(
            &self,
            _rubric: &str,
            _context: &str,
            _adapter_output: &Value,
            _high_stake: bool,
        ) -> Result<JudgeOutcome> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(JudgeOutcome {
                passed: !self.escalate,
                escalated: self.escalate,
                confidence: if self.escalate { 0.2 } else { 0.92 },
                summary: if self.escalate {
                    "needs user verdict".into()
                } else {
                    "looks crisp".into()
                },
            })
        }
    }

    fn base_req(id: &str, action: &str, rule: DeterministicRule) -> ProbeRequest {
        ProbeRequest {
            id: id.into(),
            spec_code: "ok".into(),
            action: action.into(),
            payload: Value::Null,
            intermediate_cleanup: None,
            timeout_sec: 5,
            timeout_ms: None,
            high_stake: false,
            check: CheckKind::Deterministic { rule },
        }
    }

    fn python_adapter_script(
        fail_finalize: bool,
        hang_on_hang_action: bool,
        wrong_id: bool,
        fail_cleanup: bool,
    ) -> String {
        format!(
            r#"
import json, sys, time
tasks = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op")
    action = req.get("action")
    if op == "finalize":
        ok = {finalize_ok}
        print(json.dumps({{"id": req["id"], "ok": ok, "output": {{"cleaned": ok}}, "error": None if ok else "cleanup error", "metadata": {{}}}}), flush=True)
        break
    if op == "cleanup" and action == "reset":
        tasks.clear()
        ok = not {fail_cleanup}
        print(json.dumps({{"id": req["id"], "ok": ok, "output": {{"tasks": list(tasks)}}, "error": None if ok else "reset error", "metadata": {{}}}}), flush=True)
        continue
    rid = "wrong_id" if {wrong_id} else req["id"]
    if action == "add_task":
        tasks.append(req["payload"]["task"])
        print(json.dumps({{"id": rid, "ok": True, "output": {{"tasks": list(tasks)}}, "metadata": {{}}}}), flush=True)
    elif action == "hang" and {hang}:
        time.sleep(2)
    else:
        print(json.dumps({{"id": rid, "ok": True, "output": {{"tasks": list(tasks)}}, "metadata": {{}}}}), flush=True)
"#,
            finalize_ok = if fail_finalize { "False" } else { "True" },
            hang = if hang_on_hang_action { "True" } else { "False" },
            wrong_id = if wrong_id { "True" } else { "False" },
            fail_cleanup = if fail_cleanup { "True" } else { "False" },
        )
    }

    #[tokio::test]
    async fn stateful_probe_intermediate_cleanup_and_canonical_cache_hits() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);
        let script = python_adapter_script(false, false, false, false);
        let judge = CountingJudge {
            calls: AtomicUsize::new(0),
            escalate: false,
        };

        let mut spec = ProbeSpec {
            name: "task_state_probe".into(),
            adapter_cmd: vec!["python3".into(), "-u".into(), "-c".into(), script],
            resource_version: "v1".into(),
            requests: vec![
                ProbeRequest {
                    spec_code: "assert tasks == ['task_a']".into(),
                    payload: serde_json::json!({"task": "task_a"}),
                    ..base_req(
                        "r1",
                        "add_task",
                        DeterministicRule::FieldEquals {
                            pointer: "/tasks".into(),
                            expected: serde_json::json!(["task_a"]),
                        },
                    )
                },
                ProbeRequest {
                    spec_code: "assert tasks == ['task_a', 'task_b']".into(),
                    payload: serde_json::json!({"task": "task_b"}),
                    intermediate_cleanup: Some(CleanupCommand {
                        action: "reset".into(),
                        payload: Value::Null,
                    }),
                    ..base_req(
                        "r2",
                        "add_task",
                        DeterministicRule::FieldEquals {
                            pointer: "/tasks".into(),
                            expected: serde_json::json!(["task_a", "task_b"]),
                        },
                    )
                },
                ProbeRequest {
                    id: "r3_after_reset".into(),
                    spec_code: "subjective   check\nafter reset".into(),
                    action: "add_task".into(),
                    payload: serde_json::json!({"task": "fresh"}),
                    intermediate_cleanup: None,
                    timeout_sec: 5,
                    timeout_ms: None,
                    high_stake: false,
                    check: CheckKind::Subjective {
                        rubric: "Only fresh task remains".into(),
                        context: "post-cleanup".into(),
                    },
                },
            ],
        };

        let r1 = runner.run(&spec, Some(&judge)).await?;
        assert!(r1.all_passed());
        assert_eq!(r1.cache_hits, 0);
        assert_eq!(judge.calls.load(Ordering::SeqCst), 1);

        // Whitespace change + request ID rename STILL hits canonical cache!
        spec.requests[2].id = "r3_renamed".into();
        spec.requests[2].spec_code = "subjective check after reset".into();
        let r2 = runner.run(&spec, Some(&judge)).await?;
        assert!(r2.all_passed());
        assert_eq!(r2.cache_hits, 3);
        assert_eq!(judge.calls.load(Ordering::SeqCst), 1);

        spec.resource_version = "v2".into();
        let r3 = runner.run(&spec, Some(&judge)).await?;
        assert!(r3.all_passed());
        assert_eq!(r3.cache_hits, 0);
        assert_eq!(judge.calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn run_many_executes_probes_in_parallel_and_preserves_order() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);
        let script = r#"
import json, sys, time
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "finalize":
        print(json.dumps({"id": req["id"], "ok": True, "output": {}, "metadata": {}}), flush=True)
        break
    time.sleep(0.18)
    print(json.dumps({"id": req["id"], "ok": True, "output": {"tag": req["payload"]["tag"]}, "metadata": {}}), flush=True)
"#;
        let specs: Vec<ProbeSpec> = (0..3)
            .map(|i| ProbeSpec {
                name: format!("p{i}"),
                adapter_cmd: vec!["python3".into(), "-u".into(), "-c".into(), script.into()],
                resource_version: "v1".into(),
                requests: vec![ProbeRequest {
                    payload: serde_json::json!({"tag": i}),
                    ..base_req("r1", "ping", DeterministicRule::OkOnly)
                }],
            })
            .collect();

        let t0 = std::time::Instant::now();
        let reports = runner.run_many(&specs, None, 3).await?;
        let elapsed_ms = t0.elapsed().as_millis();
        assert_eq!(reports.len(), 3);
        assert_eq!(reports[0].probe_name, "p0");
        assert_eq!(reports[1].probe_name, "p1");
        assert_eq!(reports[2].probe_name, "p2");
        assert!(
            elapsed_ms < 500,
            "expected parallel <500ms, got {elapsed_ms}ms"
        );
        Ok(())
    }

    #[tokio::test]
    async fn noisy_stderr_adapter_does_not_deadlock() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);
        let script = r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    sys.stderr.write("X" * 102400 + "\n")
    sys.stderr.flush()
    print(json.dumps({"id": req["id"], "ok": True, "output": {}, "metadata": {}}), flush=True)
    if req.get("op") == "finalize":
        break
"#;
        let spec = ProbeSpec {
            name: "noisy".into(),
            adapter_cmd: vec!["python3".into(), "-u".into(), "-c".into(), script.into()],
            resource_version: "v1".into(),
            requests: vec![base_req("r1", "ping", DeterministicRule::OkOnly)],
        };
        let report = runner.run(&spec, None).await?;
        assert!(report.all_passed());
        Ok(())
    }

    #[tokio::test]
    async fn mismatched_response_id_and_failing_intermediate_cleanup_fail_cleanly() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);

        let bad_id_spec = ProbeSpec {
            name: "bad_id".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_adapter_script(false, false, true, false),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                payload: serde_json::json!({"task": "a"}),
                ..base_req("r1", "add_task", DeterministicRule::OkOnly)
            }],
        };
        let bad_id_report = runner.run(&bad_id_spec, None).await?;
        assert!(!bad_id_report.all_passed());
        assert!(bad_id_report.outcomes[0].summary.contains("id mismatch"));

        let bad_cleanup_spec = ProbeSpec {
            name: "bad_mid_cleanup".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_adapter_script(false, false, false, true),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                payload: serde_json::json!({"task": "a"}),
                intermediate_cleanup: Some(CleanupCommand {
                    action: "reset".into(),
                    payload: Value::Null,
                }),
                ..base_req("r1", "add_task", DeterministicRule::OkOnly)
            }],
        };
        let bad_cleanup_report = runner.run(&bad_cleanup_spec, None).await?;
        assert!(!bad_cleanup_report.all_passed());
        assert!(
            bad_cleanup_report
                .outcomes
                .iter()
                .any(|o| o.summary.contains("intermediate cleanup failed"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn escalated_verdict_is_never_cached() -> Result<()> {
        let dir = tempdir()?;
        let cache = SpecCache::open(dir.path().join(".spec_cache"))?;
        let runner = ProbeRunner::new(cache.clone());
        let judge = CountingJudge {
            calls: AtomicUsize::new(0),
            escalate: true,
        };
        let spec = ProbeSpec {
            name: "escalate_no_cache".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_adapter_script(false, false, false, false),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                id: "r1".into(),
                spec_code: "subj".into(),
                action: "add_task".into(),
                payload: serde_json::json!({"task": "a"}),
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: true,
                check: CheckKind::Subjective {
                    rubric: "Unseen high-stake rule".into(),
                    context: String::new(),
                },
            }],
        };
        let r1 = runner.run(&spec, Some(&judge)).await?;
        assert!(r1.outcomes[0].escalated);
        assert!(!r1.all_passed());
        assert_eq!(cache.count()?, 0);

        let r2 = runner.run(&spec, Some(&judge)).await?;
        assert_eq!(r2.cache_hits, 0);
        assert_eq!(judge.calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn failing_final_cleanup_fails_report_even_when_requests_pass() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);
        let spec = ProbeSpec {
            name: "bad_cleanup".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_adapter_script(true, false, false, false),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                payload: serde_json::json!({"task": "a"}),
                ..base_req("r1", "add_task", DeterministicRule::OkOnly)
            }],
        };

        let report = runner.run(&spec, None).await?;
        assert!(report.outcomes[0].passed);
        assert!(!report.cleanup_ok);
        assert!(!report.all_passed());
        Ok(())
    }

    #[tokio::test]
    async fn hanging_adapter_times_out_and_is_killed() -> Result<()> {
        let dir = tempdir()?;
        let runner = ProbeRunner::new(SpecCache::open(dir.path().join(".spec_cache"))?);
        let spec = ProbeSpec {
            name: "timeout_probe".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_adapter_script(false, true, false, false),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                timeout_ms: Some(150),
                ..base_req("r_hang", "hang", DeterministicRule::OkOnly)
            }],
        };

        let report = runner.run(&spec, None).await?;
        assert!(!report.all_passed());
        assert!(!report.cleanup_ok);
        assert!(report.outcomes[0].summary.contains("timed out"));
        Ok(())
    }
}
