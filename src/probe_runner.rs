use crate::{
    cache::{CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code, now_unix_secs},
    probe::{AdapterRequest, CheckKind, CleanupCommand, ProbeReport, ProbeRequest, ProbeSpec, RequestOutcome, SubjectiveEvaluator, send_and_recv},
    rust_probe::{resolve_probe_adapter_cmd, run_rust_check_caged},
    sandbox::spawn_adapter_process,
    tool_output::format_file_error,
};
use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
use serde_json::Value;
use std::{path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, BufReader}, process::{ChildStdin, ChildStdout}, sync::Semaphore, task::JoinSet};

const STDERR_CAP_BYTES: usize = 16 * 1024;

#[derive(Clone)]
pub struct ProbeRunner {
    cache: SpecCache, workspace: PathBuf, probes_dir: Option<PathBuf>,
    tool_outputs_dir: Option<PathBuf>, hidden_repo_root: Option<PathBuf>,
    sandbox_enabled: bool, redact_private: bool, skip_subjective: bool,
}

impl ProbeRunner {
    pub fn new(cache: SpecCache, workspace: impl Into<PathBuf>) -> Self {
        Self { cache, workspace: workspace.into(), probes_dir: None, tool_outputs_dir: None, hidden_repo_root: None, sandbox_enabled: true, redact_private: true, skip_subjective: false }
    }
    pub fn with_probes_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.probes_dir = Some(dir.into()); self }
    pub fn with_tool_outputs_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.tool_outputs_dir = Some(dir.into()); self }
    pub fn with_hidden_repo_root(mut self, root: impl Into<PathBuf>) -> Self { self.hidden_repo_root = Some(root.into()); self }
    pub fn with_sandbox_enabled(mut self, enabled: bool) -> Self { self.sandbox_enabled = enabled; self }
    pub fn with_redact_private(mut self, redact: bool) -> Self { self.redact_private = redact; self }
    pub fn with_skip_subjective(mut self, skip: bool) -> Self { self.skip_subjective = skip; self }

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
        let started = Instant::now();
        let (adapter_file, adapter_cmd) = resolve_probe_adapter_cmd(spec)?;
        let (program, args) = adapter_cmd.split_first().ok_or_else(|| anyhow!("Probe '{}' has no Adapter command", spec.name))?;
        let probe_dir = spec.probe_dir.as_deref().or_else(|| adapter_file.parent()).unwrap_or_else(|| Path::new("."));
        let probes_dir = self.probes_dir.as_deref().or_else(|| probe_dir.parent());
        let mut child = spawn_adapter_process(program, args, &self.workspace, probe_dir, probes_dir, self.hidden_repo_root.as_deref(), self.sandbox_enabled)
            .await.with_context(|| format!("spawn adapter '{}' for probe '{}'", adapter_file.display(), spec.name))?;
        let mut stdin = child.take_stdin().ok_or_else(|| anyhow!("adapter stdin unavailable"))?;
        let stdout = child.take_stdout().ok_or_else(|| anyhow!("adapter stdout unavailable"))?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.take_stderr().map(|mut stderr| {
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
        let (mut reader, mut outcomes, mut cache_hits, mut alive, mut private_idx) = (BufReader::new(stdout), Vec::with_capacity(spec.requests.len()), 0usize, true, 0usize);
        let spill = self.tool_outputs_dir.as_deref();
        for req in &spec.requests {
            let priv_num = if req.is_private() { private_idx += 1; Some(private_idx) } else { None };
            let timeout_ms = req.effective_timeout_ms();
            match self.execute_request(spec, req, priv_num, &adapter_file, timeout_ms, &mut stdin, &mut reader, evaluator).await {
                Ok(o) => { if o.from_cache { cache_hits += 1; } outcomes.push(o); }
                Err(err) => {
                    alive = false;
                    let raw = with_stderr("adapter transport/timeout failure", err, &stderr_buf);
                    let id = priv_num.filter(|_| self.redact_private).map_or_else(|| req.id.clone(), |n| format!("private#{n}"));
                    outcomes.push(failed_outcome(id, req.is_private(), format_file_error(&adapter_file, &raw, spill, "adapter_err")));
                    break;
                }
            }
            if let Some(cleanup) = &req.intermediate_cleanup && let Err(msg) = run_cleanup(&mut stdin, &mut reader, &req.id, cleanup, timeout_ms).await {
                alive = false;
                let id = priv_num.filter(|_| self.redact_private).map_or_else(|| format!("{}__cleanup", req.id), |n| format!("private#{n}__cleanup"));
                outcomes.push(failed_outcome(id, req.is_private(), format_file_error(&adapter_file, &msg, spill, "adapter_cleanup")));
                break;
            }
        }
        let (cleanup_ok, cleanup_error) = run_finalize(alive, &adapter_file, &mut stdin, &mut reader, &stderr_buf, spill).await;
        drop(stdin);
        if alive { child.wait_brief(Duration::from_millis(200)).await; }
        child.kill_all().await;
        if let Some(t) = stderr_task { let _ = tokio::time::timeout(Duration::from_millis(100), t).await; }
        let elapsed_ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        Ok(ProbeReport { probe_name: spec.name.clone(), outcomes, cleanup_ok, cleanup_error, cache_hits, elapsed_ms })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_request(&self, spec: &ProbeSpec, req: &ProbeRequest, priv_num: Option<usize>, adapter_file: &Path, timeout_ms: u64, stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, evaluator: Option<&dyn SubjectiveEvaluator>) -> Result<RequestOutcome> {
        let is_priv = req.is_private();
        let redact = is_priv && self.redact_private;
        let display_id = priv_num.filter(|_| redact).map_or_else(|| req.id.clone(), |n| format!("private#{n}"));
        let probe_file = spec.probe_source_path.as_deref().or(spec.probe_binary.as_deref()).unwrap_or_else(|| Path::new("probe.rs"));
        let redact_summary = |passed: bool, raw_summary: String, adapter_failed: bool| -> String {
            if !redact { return raw_summary; }
            if passed { return "ok".into(); }
            if adapter_failed { return raw_summary; }
            let n = priv_num.unwrap_or(1);
            format!(
                "Probe '{}' private case #{n}: FAIL (hidden test case did not pass — inspect `{}` and verify general logic and edge cases without hard-coding public inputs)",
                spec.name, probe_file.display()
            )
        };
        let (resp, raw_stdout) = send_and_recv(stdin, reader, &AdapterRequest { op: "request", id: &req.id, action: &req.action, scope: "request", payload: &req.payload }, timeout_ms).await?;
        let (norm_code, canon_stdin) = (normalize_spec_code(&req.spec_code), format!("{}|{}|exp={}", req.action, canonicalize_json(&req.payload), canonicalize_json(&req.expected)));
        let canon_stdout = format!("ok={}|out={}|err={}", resp.ok, canonicalize_json(&resp.output), resp.error.as_deref().unwrap_or(""));
        let canon_meta = format!("src={};resp_meta={}", spec.probe_source_hash.as_deref().unwrap_or(""), canonicalize_json(&resp.metadata));
        let key_hash = compute_hash(&CacheKeyInput { probe_code: &norm_code, stdin: &canon_stdin, stdout: &canon_stdout, metadata: &canon_meta });
        let is_rust = matches!(&req.check, CheckKind::RustCheck);
        if !self.skip_subjective && let Some(hit) = self.cache.get(&key_hash)? && (!is_rust || hit.passed) {
            return Ok(RequestOutcome {
                request_id: display_id, passed: hit.passed, from_cache: true, escalated: false, confidence: hit.judge_confidence,
                summary: redact_summary(hit.passed, hit.summary, !resp.ok), raw_stdout: if redact { String::new() } else { raw_stdout },
                is_private: is_priv, adapter_error: !resp.ok, skipped: false, cache_key: Some(key_hash), media_paths: vec![],
            });
        }
        let spill = self.tool_outputs_dir.as_deref();
        let (passed, escalated, skipped, confidence, raw_summary, media_paths) = if !resp.ok {
            let err_txt = resp.error.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("adapter returned ok=false");
            (false, false, false, None, format_file_error(adapter_file, err_txt, spill, "adapter_err"), vec![])
        } else {
            match &req.check {
                CheckKind::Subjective { .. } if self.skip_subjective => {
                    (true, false, true, None, "subjective check deferred during baseline adapter check (adapter returned ok=true)".into(), vec![])
                }
                CheckKind::Subjective { rubric, context } => {
                    let j = evaluator.ok_or_else(|| anyhow!("Subjective check on '{}' requires a SubjectiveEvaluator", req.id))?.evaluate(rubric, context, &resp.output, req.is_high_stake()).await?;
                    (j.passed, j.escalated, false, j.confidence, j.summary, j.media_paths)
                }
                CheckKind::RustCheck => {
                    let bin = spec.probe_binary.as_deref().ok_or_else(|| anyhow!("RustCheck on '{}' requires a compiled probe_binary", req.id))?;
                    let (ok, msg) = run_rust_check_caged(bin, req, &resp.output, timeout_ms, self.sandbox_enabled).await?;
                    let summary = if ok { msg } else { format_file_error(probe_file, &msg, spill, "probe_check") };
                    (ok, false, false, None, summary, vec![])
                }
            }
        };
        if !escalated && !skipped && (!is_rust || passed) {
            self.cache.put(&CacheEntry { key_hash: key_hash.clone(), passed, summary: raw_summary.clone(), judge_confidence: confidence, cached_at_unix: now_unix_secs() })?;
        }
        Ok(RequestOutcome {
            request_id: display_id, passed, from_cache: false, escalated, confidence,
            summary: redact_summary(passed, raw_summary, !resp.ok), raw_stdout: if redact { String::new() } else { raw_stdout },
            is_private: is_priv, adapter_error: !resp.ok, skipped, cache_key: Some(key_hash), media_paths,
        })
    }
}

fn failed_outcome(id: impl Into<String>, is_private: bool, summary: String) -> RequestOutcome { RequestOutcome { request_id: id.into(), passed: false, from_cache: false, escalated: false, confidence: None, summary, raw_stdout: String::new(), is_private, adapter_error: true, skipped: false, cache_key: None, media_paths: vec![] } }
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
