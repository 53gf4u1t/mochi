use crate::cache::{
    CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code,
    now_unix_secs,
};
use crate::probe::{
    AdapterRequest, CheckKind, CleanupCommand, ProbeReport, ProbeRequest, ProbeSpec,
    RequestOutcome, SubjectiveEvaluator, send_and_recv,
};
use crate::rust_probe::{discover_adapter_in, run_rust_check};
use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
use process_wrap::tokio::{CommandWrap, KillOnDrop};
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const STDERR_CAP_BYTES: usize = 8 * 1024;

#[derive(Clone)]
pub struct ProbeRunner { cache: SpecCache, workspace: PathBuf, adapters_dir: Option<PathBuf> }

impl ProbeRunner {
    pub fn new(cache: SpecCache, workspace: impl Into<PathBuf>) -> Self {
        Self { cache, workspace: workspace.into(), adapters_dir: None }
    }
    pub fn with_adapters_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.adapters_dir = Some(dir.into()); self }

    pub async fn run_many(&self, specs: &[ProbeSpec], evaluator: Option<Arc<dyn SubjectiveEvaluator>>, max_concurrency: usize) -> Result<Vec<ProbeReport>> {
        if specs.len() <= 1 {
            let mut out = Vec::with_capacity(specs.len());
            for spec in specs { out.push(self.run(spec, evaluator.as_deref()).await?); }
            return Ok(out);
        }
        let sem = Arc::new(Semaphore::new(max_concurrency.max(1)));
        let mut set: JoinSet<(usize, Result<ProbeReport>)> = JoinSet::new();
        for (idx, spec) in specs.iter().enumerate() {
            let (runner, spec, eval, permit_sem) = (self.clone(), spec.clone(), evaluator.clone(), Arc::clone(&sem));
            set.spawn(async move {
                let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
                (idx, runner.run(&spec, eval.as_deref()).await)
            });
        }
        let mut ordered: Vec<Option<ProbeReport>> = vec![None; specs.len()];
        while let Some(joined) = set.join_next().await {
            let (idx, res) = joined.context("probe task panicked")?;
            ordered[idx] = Some(res?);
        }
        Ok(ordered.into_iter().flatten().collect())
    }

    pub async fn run(&self, spec: &ProbeSpec, evaluator: Option<&dyn SubjectiveEvaluator>) -> Result<ProbeReport> {
        let adapter_cmd = if spec.adapter_cmd.is_empty() {
            discover_adapter_in(self.adapters_dir.as_deref(), &self.workspace, &spec.name)
        } else {
            spec.adapter_cmd.clone()
        };
        let (program, args) = adapter_cmd.split_first().ok_or_else(|| {
            let loc = self.adapters_dir.as_deref().unwrap_or(&self.workspace);
            anyhow!("Probe '{}' has no adapter in {} (expected {}/{}.*)", spec.name, loc.display(), loc.display(), spec.name)
        })?;
        let mut wrap = CommandWrap::with_new(program, |cmd| {
            cmd.args(args).current_dir(&self.workspace)
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        });
        #[cfg(unix)]
        wrap.wrap(ProcessGroup::leader());
        wrap.wrap(KillOnDrop);
        let mut child = wrap.spawn().with_context(|| format!("spawn adapter '{}' for probe '{}'", program, spec.name))?;

        let mut stdin = child.stdin().take().ok_or_else(|| anyhow!("adapter stdin unavailable"))?;
        let stdout = child.stdout().take().ok_or_else(|| anyhow!("adapter stdout unavailable"))?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.stderr().take().map(|mut stderr| {
            let buf = Arc::clone(&stderr_buf);
            tokio::spawn(async move {
                let mut chunk = [0u8; 2048];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 { break; }
                    let mut guard = buf.lock();
                    guard.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if guard.len() > STDERR_CAP_BYTES {
                        let mut cut = guard.len() - STDERR_CAP_BYTES;
                        while cut < guard.len() && !guard.is_char_boundary(cut) { cut += 1; }
                        guard.drain(..cut);
                    }
                }
            })
        });
        let mut reader = BufReader::new(stdout);
        let (mut outcomes, mut cache_hits, mut adapter_alive) = (Vec::with_capacity(spec.requests.len()), 0usize, true);

        for req in &spec.requests {
            let timeout_ms = req.effective_timeout_ms();
            match self.execute_request(spec, req, timeout_ms, &mut stdin, &mut reader, evaluator).await {
                Ok(outcome) => {
                    if outcome.from_cache { cache_hits += 1; }
                    outcomes.push(outcome);
                }
                Err(err) => {
                    adapter_alive = false;
                    outcomes.push(fail_outcome(&req.id, &err.to_string(), &stderr_buf));
                    break;
                }
            }
            if let Some(cleanup) = &req.intermediate_cleanup
                && let Err(msg) = run_cleanup(&mut stdin, &mut reader, &req.id, cleanup, timeout_ms).await
            {
                adapter_alive = false;
                outcomes.push(RequestOutcome {
                    request_id: format!("{}__cleanup", req.id), passed: false, from_cache: false,
                    escalated: false, confidence: None, summary: msg, raw_stdout: String::new(), cache_key: None, media_paths: vec![],
                });
                break;
            }
        }

        let (cleanup_ok, cleanup_error) = run_finalize(adapter_alive, &mut stdin, &mut reader, &stderr_buf).await;
        drop(stdin);
        if adapter_alive { let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await; }
        let _ = Box::into_pin(child.kill()).await;
        if let Some(t) = stderr_task {
            let _ = tokio::time::timeout(Duration::from_millis(100), t).await;
        }
        Ok(ProbeReport { probe_name: spec.name.clone(), outcomes, cleanup_ok, cleanup_error, cache_hits })
    }

    async fn execute_request(
        &self, spec: &ProbeSpec, req: &ProbeRequest, timeout_ms: u64,
        stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, evaluator: Option<&dyn SubjectiveEvaluator>,
    ) -> Result<RequestOutcome> {
        let wire = AdapterRequest { op: "request", id: &req.id, action: &req.action, scope: "request", payload: &req.payload };
        let (resp, stdout_line) = send_and_recv(stdin, reader, &wire, timeout_ms).await?;

        let norm_code = normalize_spec_code(&req.spec_code);
        let canon_stdin = format!("{}|{}", req.action, canonicalize_json(&req.payload));
        let canon_stdout = format!("ok={}|out={}|err={}", resp.ok, canonicalize_json(&resp.output), resp.error.as_deref().unwrap_or(""));
        let src_tag = spec.probe_source_hash.as_deref().unwrap_or("");
        let canon_meta = format!("rv={};src={src_tag};resp_meta={}", spec.resource_version, canonicalize_json(&resp.metadata));
        let key_hash = compute_hash(&CacheKeyInput { probe_code: &norm_code, stdin: &canon_stdin, stdout: &canon_stdout, metadata: &canon_meta });

        let is_rust_check = matches!(&req.check, CheckKind::RustCheck);
        if let Some(hit) = self.cache.get(&key_hash)?
            && (!is_rust_check || hit.passed)
        {
            return Ok(RequestOutcome {
                request_id: req.id.clone(), passed: hit.passed, from_cache: true, escalated: false,
                confidence: hit.judge_confidence, summary: hit.summary, raw_stdout: stdout_line, cache_key: Some(key_hash), media_paths: vec![],
            });
        }
        let (passed, escalated, confidence, summary, media_paths) = if !resp.ok {
            (false, false, None, resp.error.clone().unwrap_or_else(|| "adapter returned ok=false".into()), vec![])
        } else {
            match &req.check {
                CheckKind::Subjective { rubric, context } => {
                    let eval = evaluator.ok_or_else(|| anyhow!("Subjective check on '{}' requires a SubjectiveEvaluator", req.id))?;
                    let judge = eval.evaluate(rubric, context, &resp.output, req.is_high_stake()).await?;
                    (judge.passed, judge.escalated, judge.confidence, judge.summary, judge.media_paths)
                }
                CheckKind::RustCheck => {
                    let bin = spec.probe_binary.as_deref().ok_or_else(|| anyhow!("RustCheck on '{}' requires a compiled probe_binary", req.id))?;
                    let (ok, msg) = run_rust_check(bin, &req.id, &resp.output, timeout_ms).await?;
                    (ok, false, None, msg, vec![])
                }
            }
        };
        // Never cache `passed == false` for `RustCheck`: Rust checks can inspect workspace files on disk
        // whose contents change across fixes even when an Adapter returns identical stdout JSON.
        if !escalated && (!is_rust_check || passed) {
            self.cache.put(&CacheEntry { key_hash: key_hash.clone(), passed, summary: summary.clone(), judge_confidence: confidence, cached_at_unix: now_unix_secs() })?;
        }
        Ok(RequestOutcome { request_id: req.id.clone(), passed, from_cache: false, escalated, confidence, summary, raw_stdout: stdout_line, cache_key: Some(key_hash), media_paths })
    }
}

fn fail_outcome(id: &str, err: &str, stderr_buf: &Arc<Mutex<String>>) -> RequestOutcome {
    let tail = stderr_buf.lock().trim().to_string();
    let detail = if tail.is_empty() { format!("adapter transport/timeout failure: {err}") } else { format!("adapter transport/timeout failure: {err} | stderr: {tail}") };
    RequestOutcome { request_id: id.to_string(), passed: false, from_cache: false, escalated: false, confidence: None, summary: detail, raw_stdout: String::new(), cache_key: None, media_paths: vec![] }
}

async fn run_cleanup(stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, req_id: &str, cleanup: &CleanupCommand, timeout_ms: u64) -> std::result::Result<(), String> {
    let cleanup_id = format!("{req_id}__cleanup");
    let req = AdapterRequest { op: "cleanup", id: &cleanup_id, action: &cleanup.action, scope: "intermediate", payload: &cleanup.payload };
    match send_and_recv(stdin, reader, &req, timeout_ms).await {
        Ok((resp, _)) if resp.ok => Ok(()),
        Ok((resp, _)) => Err(format!("intermediate cleanup failed: {}", resp.error.unwrap_or_default())),
        Err(e) => Err(e.to_string()),
    }
}

async fn run_finalize(adapter_alive: bool, stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, stderr_buf: &Arc<Mutex<String>>) -> (bool, Option<String>) {
    if !adapter_alive { return (false, Some("adapter exited or timed out before finalize".into())); }
    let final_req = AdapterRequest { op: "finalize", id: "__final_cleanup__", action: "finalize", scope: "final", payload: &Value::Null };
    match send_and_recv(stdin, reader, &final_req, 5_000).await {
        Ok((resp, _)) if resp.ok => (true, None),
        Ok((resp, _)) => (false, Some(resp.error.unwrap_or_else(|| "adapter finalize returned ok=false".into()))),
        Err(err) => {
            let tail = stderr_buf.lock().trim().to_string();
            (false, Some(if tail.is_empty() { format!("finalize failed: {err}") } else { format!("finalize failed: {err} | stderr: {tail}") }))
        }
    }
}
