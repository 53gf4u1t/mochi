use crate::{
    cache::{CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code, now_unix_secs},
    probe::{AdapterRequest, CheckKind, CleanupCommand, ProbeReport, ProbeRequest, ProbeSpec, RequestOutcome, SubjectiveEvaluator, send_and_recv},
    rust_probe::{adapter_launch_cmd, discover_adapter_in, run_rust_check_caged},
    tool_output::{PROBE_INLINE_ERR_BYTES, format_bounded_output, format_file_error},
};
use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use process_wrap::tokio::{CommandWrap, KillOnDrop};
use serde_json::Value;
use std::{path::{Path, PathBuf}, process::Stdio, sync::Arc, time::Duration};
use tokio::{io::{AsyncReadExt, BufReader}, process::{ChildStdin, ChildStdout}, sync::Semaphore, task::JoinSet};

const STDERR_CAP_BYTES: usize = 16 * 1024;

#[derive(Clone)]
pub struct ProbeRunner {
    cache: SpecCache, workspace: PathBuf, adapters_dir: Option<PathBuf>,
    tool_outputs_dir: Option<PathBuf>, adapter_override: Option<Vec<String>>,
    sandbox_enabled: bool, reveal_probe_paths: bool,
}

impl ProbeRunner {
    pub fn new(cache: SpecCache, workspace: impl Into<PathBuf>) -> Self {
        Self { cache, workspace: workspace.into(), adapters_dir: None, tool_outputs_dir: None, adapter_override: None, sandbox_enabled: true, reveal_probe_paths: false }
    }
    pub fn with_adapters_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.adapters_dir = Some(dir.into()); self }
    pub fn with_tool_outputs_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.tool_outputs_dir = Some(dir.into()); self }
    pub fn with_sandbox_enabled(mut self, enabled: bool) -> Self { self.sandbox_enabled = enabled; self }
    pub fn with_reveal_probe_paths(mut self, reveal: bool) -> Self { self.reveal_probe_paths = reveal; self }
    pub fn with_adapter_override_path(mut self, path: &Path) -> Result<Self> { self.adapter_override = Some(adapter_launch_cmd(path)?); Ok(self) }

    pub async fn run_many(&self, specs: &[ProbeSpec], evaluator: Option<Arc<dyn SubjectiveEvaluator>>, max_concurrency: usize) -> Result<Vec<ProbeReport>> {
        if specs.len() <= 1 {
            let mut out = Vec::with_capacity(specs.len());
            for spec in specs { out.push(self.run(spec, evaluator.as_deref()).await?); }
            return Ok(out);
        }
        let (sem, mut set) = (Arc::new(Semaphore::new(max_concurrency.max(1))), JoinSet::new());
        for (idx, spec) in specs.iter().enumerate() {
            let (runner, spec, eval, psem) = (self.clone(), spec.clone(), evaluator.clone(), Arc::clone(&sem));
            set.spawn(async move { let _p = psem.acquire_owned().await.expect("semaphore open"); (idx, runner.run(&spec, eval.as_deref()).await) });
        }
        let mut ordered = vec![None; specs.len()];
        while let Some(joined) = set.join_next().await { let (idx, res) = joined.context("probe task panicked")?; ordered[idx] = Some(res?); }
        Ok(ordered.into_iter().flatten().collect())
    }

    pub async fn run(&self, spec: &ProbeSpec, evaluator: Option<&dyn SubjectiveEvaluator>) -> Result<ProbeReport> {
        let adapter_cmd = match &self.adapter_override {
            Some(cmd) if !cmd.is_empty() => cmd.clone(),
            _ => discover_adapter_in(self.adapters_dir.as_deref(), &self.workspace, &spec.name)?,
        };
        let (program, args) = adapter_cmd.split_first().ok_or_else(|| anyhow!("Probe '{}' has no Adapter command", spec.name))?;
        let adapter_file = PathBuf::from(adapter_cmd.last().map(String::as_str).unwrap_or(program.as_str()));
        let mut wrap = CommandWrap::with_new(program, |cmd| { cmd.args(args).current_dir(&self.workspace).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()); });
        #[cfg(unix)]
        wrap.wrap(ProcessGroup::leader());
        wrap.wrap(KillOnDrop);
        let mut child = wrap.spawn().with_context(|| format!("spawn adapter '{}' for probe '{}'", adapter_file.display(), spec.name))?;
        let mut stdin = child.stdin().take().ok_or_else(|| anyhow!("adapter stdin unavailable"))?;
        let stdout = child.stdout().take().ok_or_else(|| anyhow!("adapter stdout unavailable"))?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.stderr().take().map(|mut stderr| {
            let buf = Arc::clone(&stderr_buf);
            tokio::spawn(async move {
                let mut chunk = [0u8; 2048];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 { break; }
                    let mut g = buf.lock(); g.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if g.len() > STDERR_CAP_BYTES { let mut cut = g.len() - STDERR_CAP_BYTES; while cut < g.len() && !g.is_char_boundary(cut) { cut += 1; } g.drain(..cut); }
                }
            })
        });
        let (mut reader, mut outcomes, mut cache_hits, mut alive) = (BufReader::new(stdout), Vec::with_capacity(spec.requests.len()), 0usize, true);
        let spill = self.tool_outputs_dir.as_deref();
        for req in &spec.requests {
            let timeout_ms = req.effective_timeout_ms();
            match self.execute_request(spec, req, &adapter_file, timeout_ms, &mut stdin, &mut reader, evaluator).await {
                Ok(o) => { if o.from_cache { cache_hits += 1; } outcomes.push(o); }
                Err(err) => {
                    alive = false;
                    let raw = with_stderr("adapter transport/timeout failure", err, &stderr_buf);
                    outcomes.push(failed_outcome(&req.id, format_file_error(&adapter_file, &raw, spill, "adapter_err")));
                    break;
                }
            }
            if let Some(cleanup) = &req.intermediate_cleanup && let Err(msg) = run_cleanup(&mut stdin, &mut reader, &req.id, cleanup, timeout_ms).await {
                alive = false;
                outcomes.push(failed_outcome(format!("{}__cleanup", req.id), format_file_error(&adapter_file, &msg, spill, "adapter_cleanup")));
                break;
            }
        }
        let (cleanup_ok, cleanup_error) = run_finalize(alive, &adapter_file, &mut stdin, &mut reader, &stderr_buf, spill).await;
        drop(stdin);
        if alive { let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await; }
        let _ = Box::into_pin(child.kill()).await;
        if let Some(t) = stderr_task { let _ = tokio::time::timeout(Duration::from_millis(100), t).await; }
        Ok(ProbeReport { probe_name: spec.name.clone(), outcomes, cleanup_ok, cleanup_error, cache_hits })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_request(&self, spec: &ProbeSpec, req: &ProbeRequest, adapter_file: &Path, timeout_ms: u64, stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, evaluator: Option<&dyn SubjectiveEvaluator>) -> Result<RequestOutcome> {
        let (resp, raw_stdout) = send_and_recv(stdin, reader, &AdapterRequest { op: "request", id: &req.id, action: &req.action, scope: "request", payload: &req.payload }, timeout_ms).await?;
        let (norm_code, canon_stdin) = (normalize_spec_code(&req.spec_code), format!("{}|{}", req.action, canonicalize_json(&req.payload)));
        let canon_stdout = format!("ok={}|out={}|err={}", resp.ok, canonicalize_json(&resp.output), resp.error.as_deref().unwrap_or(""));
        let canon_meta = format!("rv={};src={};resp_meta={}", spec.resource_version, spec.probe_source_hash.as_deref().unwrap_or(""), canonicalize_json(&resp.metadata));
        let key_hash = compute_hash(&CacheKeyInput { probe_code: &norm_code, stdin: &canon_stdin, stdout: &canon_stdout, metadata: &canon_meta });
        let is_rust = matches!(&req.check, CheckKind::RustCheck);
        if let Some(hit) = self.cache.get(&key_hash)? && (!is_rust || hit.passed) {
            return Ok(RequestOutcome { request_id: req.id.clone(), passed: hit.passed, from_cache: true, escalated: false, confidence: hit.judge_confidence, summary: hit.summary, raw_stdout, cache_key: Some(key_hash), media_paths: vec![] });
        }
        let spill = self.tool_outputs_dir.as_deref();
        let (passed, escalated, confidence, summary, media_paths) = if !resp.ok {
            let err_txt = resp.error.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("adapter returned ok=false");
            (false, false, None, format_file_error(adapter_file, err_txt, spill, "adapter_err"), vec![])
        } else {
            match &req.check {
                CheckKind::Subjective { rubric, context } => {
                    let j = evaluator.ok_or_else(|| anyhow!("Subjective check on '{}' requires a SubjectiveEvaluator", req.id))?.evaluate(rubric, context, &resp.output, req.is_high_stake()).await?;
                    (j.passed, j.escalated, j.confidence, j.summary, j.media_paths)
                }
                CheckKind::RustCheck => {
                    let bin = spec.probe_binary.as_deref().ok_or_else(|| anyhow!("RustCheck on '{}' requires a compiled probe_binary", req.id))?;
                    let probe_file = spec.probe_source_path.as_deref().unwrap_or(bin);
                    let (ok, msg) = run_rust_check_caged(bin, &req.id, &resp.output, timeout_ms, self.sandbox_enabled).await?;
                    let summary = if ok {
                        msg
                    } else if self.reveal_probe_paths {
                        format_file_error(probe_file, &msg, spill, "probe_check")
                    } else {
                        let bounded = format_bounded_output(msg.trim(), PROBE_INLINE_ERR_BYTES, 900, 900, spill, "probe_check", 0);
                        format!("Probe '{}' request '{}': {bounded}", spec.name, req.id)
                    };
                    (ok, false, None, summary, vec![])
                }
            }
        };
        if !escalated && (!is_rust || passed) {
            self.cache.put(&CacheEntry { key_hash: key_hash.clone(), passed, summary: summary.clone(), judge_confidence: confidence, cached_at_unix: now_unix_secs() })?;
        }
        Ok(RequestOutcome { request_id: req.id.clone(), passed, from_cache: false, escalated, confidence, summary, raw_stdout, cache_key: Some(key_hash), media_paths })
    }
}

fn failed_outcome(id: impl Into<String>, summary: String) -> RequestOutcome { RequestOutcome { request_id: id.into(), passed: false, from_cache: false, escalated: false, confidence: None, summary, raw_stdout: String::new(), cache_key: None, media_paths: vec![] } }
fn with_stderr(prefix: &str, err: impl std::fmt::Display, stderr_buf: &Mutex<String>) -> String {
    let tail = stderr_buf.lock().trim().to_string();
    if tail.is_empty() { format!("{prefix}: {err}") } else { format!("{prefix}: {err} | stderr: {tail}") }
}
async fn run_cleanup(stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, req_id: &str, cleanup: &CleanupCommand, timeout_ms: u64) -> std::result::Result<(), String> {
    let cid = format!("{req_id}__cleanup");
    match send_and_recv(stdin, reader, &AdapterRequest { op: "cleanup", id: &cid, action: &cleanup.action, scope: "intermediate", payload: &cleanup.payload }, timeout_ms).await {
        Ok((r, _)) if r.ok => Ok(()), Ok((r, _)) => Err(format!("intermediate cleanup failed: {}", r.error.unwrap_or_default())), Err(e) => Err(e.to_string()),
    }
}
async fn run_finalize(alive: bool, adapter_file: &Path, stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, stderr_buf: &Mutex<String>, spill: Option<&Path>) -> (bool, Option<String>) {
    if !alive { return (false, Some(format_file_error(adapter_file, "adapter exited or timed out before finalize", spill, "adapter_cleanup"))); }
    match send_and_recv(stdin, reader, &AdapterRequest { op: "finalize", id: "__final_cleanup__", action: "finalize", scope: "final", payload: &Value::Null }, 5_000).await {
        Ok((r, _)) if r.ok => (true, None),
        Ok((r, _)) => (false, Some(format_file_error(adapter_file, r.error.as_deref().unwrap_or("adapter finalize returned ok=false"), spill, "adapter_cleanup"))),
        Err(err) => (false, Some(format_file_error(adapter_file, &with_stderr("finalize failed", err, stderr_buf), spill, "adapter_cleanup"))),
    }
}
