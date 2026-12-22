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
use std::{collections::HashSet, fs::{self, File}, io::Read, path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, BufReader}, process::{ChildStdin, ChildStdout}, sync::Semaphore, task::{JoinHandle, JoinSet}};

const STDERR_CAP_BYTES: usize = 16 * 1024;
const OBSERVED_PREVIEW_MAX_CHARS: usize = 300;
const FINALIZE_TIMEOUT_MIN_MS: u64 = 15_000;
const FINALIZE_TIMEOUT_MAX_MS: u64 = 60_000;
pub(crate) const MAX_VERIFIED_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
const IMAGE_MAGIC_PROBE_BYTES: usize = 32;
const MAX_CANDIDATE_PATH_LEN: usize = 4096;

enum RequestExecResult { Outcome(RequestOutcome), AdapterTransportErr(anyhow::Error) }

#[derive(Clone)]
pub struct ProbeRunner {
    cache: SpecCache, workspace: PathBuf, probes_dir: Option<PathBuf>, tool_outputs_dir: Option<PathBuf>,
    hidden_repo_root: Option<PathBuf>, exec_only_links: Vec<PathBuf>,
    sandbox_enabled: bool, redact_private: bool, skip_subjective: bool,
}

impl ProbeRunner {
    pub fn new(cache: SpecCache, workspace: impl Into<PathBuf>) -> Self {
        Self { cache, workspace: workspace.into(), probes_dir: None, tool_outputs_dir: None, hidden_repo_root: None, exec_only_links: Vec::new(), sandbox_enabled: true, redact_private: true, skip_subjective: false }
    }
    pub fn with_probes_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.probes_dir = Some(dir.into()); self }
    pub fn with_tool_outputs_dir(mut self, dir: impl Into<PathBuf>) -> Self { self.tool_outputs_dir = Some(dir.into()); self }
    pub fn with_hidden_repo_root(mut self, root: impl Into<PathBuf>) -> Self { self.hidden_repo_root = Some(root.into()); self }
    pub fn with_exec_only_links(mut self, links: Vec<PathBuf>) -> Self { self.exec_only_links = links; self }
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
        let uncaged_guard = if !self.sandbox_enabled {
            Some(crate::shell::acquire_uncaged_probe_guards(self.hidden_repo_root.as_deref(), probe_dir, &self.workspace).await?)
        } else { None };
        let mut child = spawn_adapter_process(program, args, &self.workspace, probe_dir, probes_dir, self.hidden_repo_root.as_deref(), &self.exec_only_links, self.sandbox_enabled)
            .await.with_context(|| format!("spawn adapter '{}' for probe '{}'", adapter_file.display(), spec.name))?;
        let mut stdin = Some(child.take_stdin().ok_or_else(|| anyhow!("adapter stdin unavailable"))?);
        let stdout = child.take_stdout().ok_or_else(|| anyhow!("adapter stdout unavailable"))?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let mut stderr_task = child.take_stderr().map(|mut stderr| {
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
        let (mut reader, mut outcomes, mut cache_hits, mut alive, mut private_idx, mut saw_private) =
            (BufReader::new(stdout), Vec::with_capacity(spec.requests.len()), 0usize, true, 0usize, false);
        let finalize_timeout_ms = spec.requests.iter().map(ProbeRequest::effective_timeout_ms).max().unwrap_or(FINALIZE_TIMEOUT_MIN_MS).clamp(FINALIZE_TIMEOUT_MIN_MS, FINALIZE_TIMEOUT_MAX_MS);
        for req in &spec.requests {
            let is_priv = req.is_private();
            if is_priv { saw_private = true; }
            let redact = is_priv && self.redact_private;
            let priv_num = is_priv.then(|| { private_idx += 1; private_idx });
            let (spill, timeout_ms) = ((!redact).then_some(self.tool_outputs_dir.as_deref()).flatten(), req.effective_timeout_ms());
            let Some(stdin_ref) = stdin.as_mut() else { break; };
            match self.execute_request(spec, req, priv_num, &adapter_file, timeout_ms, stdin_ref, &mut reader, &stderr_buf, evaluator).await {
                RequestExecResult::Outcome(o) => { if o.from_cache { cache_hits += 1; } outcomes.push(o); }
                RequestExecResult::AdapterTransportErr(err) => {
                    alive = false; drain_stderr(&mut stdin, &mut stderr_task).await;
                    let id = priv_num.filter(|_| redact).map_or_else(|| req.id.clone(), |n| format!("private#{n}"));
                    let summary = if redact {
                        format!("Probe '{}' private case #{}: ADAPTER TRANSPORT/TIMEOUT ERROR (adapter exited, timed out, or broke protocol on a hidden test case — inspect `{}`)", spec.name, priv_num.unwrap_or(1), adapter_file.display())
                    } else { format_file_error(&adapter_file, &with_stderr("adapter transport/timeout failure", err, &stderr_buf), spill, "adapter_err") };
                    outcomes.push(failed_outcome(id, is_priv, summary));
                    break;
                }
            }
            if let Some(cleanup) = &req.intermediate_cleanup {
                let Some(stdin_ref) = stdin.as_mut() else { break; };
                if let Err(msg) = run_cleanup(stdin_ref, &mut reader, &req.id, cleanup, timeout_ms).await {
                    alive = false; drain_stderr(&mut stdin, &mut stderr_task).await;
                    let id = priv_num.filter(|_| redact).map_or_else(|| format!("{}__cleanup", req.id), |n| format!("private#{n}__cleanup"));
                    let summary = if redact {
                        format!("Probe '{}' private case #{}: INTERMEDIATE CLEANUP ERROR (adapter cleanup failed after a hidden test case — inspect `{}`)", spec.name, priv_num.unwrap_or(1), adapter_file.display())
                    } else { format_file_error(&adapter_file, &append_stderr(&msg, &stderr_buf), spill, "adapter_cleanup") };
                    outcomes.push(failed_outcome(id, is_priv, summary));
                    break;
                }
            }
        }
        let redact_fin = saw_private && self.redact_private;
        let (mut cleanup_ok, mut cleanup_error) = run_finalize(
            alive, &adapter_file, &mut stdin, &mut reader, &stderr_buf, &mut stderr_task,
            (!redact_fin).then_some(self.tool_outputs_dir.as_deref()).flatten(), finalize_timeout_ms, redact_fin,
        ).await;
        drop(stdin.take());
        if alive && cleanup_ok { child.wait_brief(Duration::from_millis(200)).await; }
        child.kill_all().await;
        if let Some(t) = stderr_task.take() { let _ = tokio::time::timeout(Duration::from_millis(100), t).await; }
        if let Some(guard) = uncaged_guard
            && let Some((tag, root, touched)) = crate::shell::verify_and_release_uncaged_probe_guards(guard).await?.into_iter().next()
        {
            let list = touched.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
            let msg = format!("SANDBOX DENIED [{tag}]: Adapter mutated protected path '{}' ({list}); all unauthorized edits were reverted. Use cwd/MOCHI_WORKSPACE-relative paths only.", root.display());
            cleanup_ok = false; cleanup_error = Some(msg.clone());
            outcomes.push(failed_outcome("__sandbox_violation__", false, format_file_error(&adapter_file, &msg, None, "adapter_sandbox")));
        }
        let elapsed_ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        Ok(ProbeReport { probe_name: spec.name.clone(), outcomes, cleanup_ok, cleanup_error, cache_hits, elapsed_ms })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_request(
        &self, spec: &ProbeSpec, req: &ProbeRequest, priv_num: Option<usize>, adapter_file: &Path, timeout_ms: u64,
        stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, stderr_buf: &Mutex<String>, evaluator: Option<&dyn SubjectiveEvaluator>,
    ) -> RequestExecResult {
        let is_priv = req.is_private();
        let redact = is_priv && self.redact_private;
        let display_id = priv_num.filter(|_| redact).map_or_else(|| req.id.clone(), |n| format!("private#{n}"));
        let probe_file = spec.probe_source_path.as_deref().or(spec.probe_binary.as_deref()).unwrap_or_else(|| Path::new("probe.rs"));
        let spill = (!redact).then_some(self.tool_outputs_dir.as_deref()).flatten();
        let redact_check_summary = |passed: bool, raw_summary: String| -> String {
            if !redact { return raw_summary; }
            if passed { return "ok".into(); }
            format!("Probe '{}' private case #{}: FAIL (hidden test case did not pass — inspect `{}` and verify general logic and edge cases without hard-coding public inputs)", spec.name, priv_num.unwrap_or(1), probe_file.display())
        };
        let (resp, raw_stdout) = match send_and_recv(stdin, reader, &AdapterRequest { op: "request", id: &req.id, action: &req.action, scope: "request", payload: &req.payload }, timeout_ms).await {
            Ok(v) => v, Err(err) => return RequestExecResult::AdapterTransportErr(err),
        };
        if !resp.ok {
            if !redact && stderr_buf.lock().is_empty() { tokio::time::sleep(Duration::from_millis(15)).await; }
            let summary = if redact {
                format!("Probe '{}' private case #{}: ADAPTER ERROR (adapter returned ok=false on a hidden test case — inspect `{}` and verify general handling without hard-coding public inputs)", spec.name, priv_num.unwrap_or(1), adapter_file.display())
            } else {
                let err_txt = resp.error.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("adapter returned ok=false");
                format_file_error(adapter_file, &append_stderr(err_txt, stderr_buf), spill, "adapter_err")
            };
            return RequestExecResult::Outcome(RequestOutcome {
                request_id: display_id, passed: false, from_cache: false, escalated: false, confidence: None,
                summary, raw_stdout: if redact { String::new() } else { raw_stdout }, is_private: is_priv, adapter_error: true,
                skipped: false, cache_key: None, media_paths: vec![], observed_preview: None, escalation_prompt: None, escalation_request_id: None,
            });
        }
        let is_rust = matches!(&req.check, CheckKind::RustCheck);
        let canon_check = match &req.check {
            CheckKind::RustCheck => serde_json::json!("rust"),
            CheckKind::Subjective { rubric, context } => serde_json::json!({ "kind": "subjective", "rubric": rubric, "context": context, "high": req.is_high_stake() }),
        };
        let (norm_code, canon_stdin) = (normalize_spec_code(&req.spec_code), format!("{}|{}|exp={}", req.action, canonicalize_json(&req.payload), canonicalize_json(&req.expected)));
        let canon_stdout = format!("ok={}|out={}|err={}", resp.ok, canonicalize_json(&resp.output), resp.error.as_deref().unwrap_or(""));
        let canon_meta = serde_json::json!({ "probe": spec.name, "req_id": req.id, "check": canon_check, "src": spec.probe_source_hash.as_deref().unwrap_or(""), "resp_meta": resp.metadata }).to_string();
        let key_hash = compute_hash(&CacheKeyInput { probe_code: &norm_code, stdin: &canon_stdin, stdout: &canon_stdout, metadata: &canon_meta });
        let make_probe_error = |err_msg: String, raw_stdout: String| -> RequestExecResult {
            let summary = if redact { redact_check_summary(false, err_msg) } else { format_file_error(probe_file, &err_msg, spill, "probe_check") };
            RequestExecResult::Outcome(RequestOutcome {
                request_id: display_id.clone(), passed: false, from_cache: false, escalated: false, confidence: None,
                summary, raw_stdout: if redact { String::new() } else { raw_stdout }, is_private: is_priv, adapter_error: false, skipped: false,
                cache_key: None, media_paths: vec![], observed_preview: (!is_priv && is_rust).then(|| compact_observed_preview(&resp.output, OBSERVED_PREVIEW_MAX_CHARS)),
                escalation_prompt: None, escalation_request_id: None,
            })
        };
        if !self.skip_subjective {
            match self.cache.get(&key_hash) {
                Ok(Some(hit)) if !is_rust || hit.passed => {
                    let media_paths = if redact { vec![] } else { extract_verified_output_images(&resp.output, &self.workspace) };
                    return RequestExecResult::Outcome(RequestOutcome {
                        request_id: display_id, passed: hit.passed, from_cache: true, escalated: false, confidence: hit.judge_confidence,
                        summary: redact_check_summary(hit.passed, hit.summary), raw_stdout: if redact { String::new() } else { raw_stdout },
                        is_private: is_priv, adapter_error: false, skipped: false, cache_key: Some(key_hash), media_paths,
                        observed_preview: None, escalation_prompt: None, escalation_request_id: None,
                    });
                }
                Ok(_) => {}
                Err(err) => return make_probe_error(format!("SpecCache read error: {err:#}"), raw_stdout),
            }
        }
        let (passed, escalated, skipped, confidence, raw_summary, media_paths) = match &req.check {
            CheckKind::Subjective { .. } if self.skip_subjective => (true, false, true, None, "subjective check deferred during baseline adapter check (adapter returned ok=true)".into(), vec![]),
            CheckKind::Subjective { rubric, context } => {
                let Some(eval) = evaluator else { return make_probe_error(format!("Subjective check on '{}' requires a SubjectiveEvaluator", req.id), raw_stdout); };
                match eval.evaluate(rubric, context, &resp.output, req.is_high_stake()).await {
                    Ok(mut j) => {
                        if !redact { merge_media_paths(&mut j.media_paths, extract_verified_output_images(&resp.output, &self.workspace)); }
                        (j.passed, j.escalated, false, j.confidence, j.summary, j.media_paths)
                    }
                    Err(err) => return make_probe_error(format!("subjective evaluator error on '{}': {err:#}", req.id), raw_stdout),
                }
            }
            CheckKind::RustCheck => {
                let Some(bin) = spec.probe_binary.as_deref() else { return make_probe_error(format!("RustCheck on '{}' requires a compiled probe_binary", req.id), raw_stdout); };
                match run_rust_check_caged(bin, req, &resp.output, timeout_ms, self.sandbox_enabled).await {
                    Ok((ok, msg)) => {
                        let summary = if ok { msg } else if redact { String::new() } else { format_file_error(probe_file, &msg, spill, "probe_check") };
                        let media_paths = if redact { vec![] } else { extract_verified_output_images(&resp.output, &self.workspace) };
                        (ok, false, false, None, summary, media_paths)
                    }
                    Err(err) => return make_probe_error(format!("{err:#}"), raw_stdout),
                }
            }
        };
        if !escalated && !skipped && (!is_rust || passed)
            && let Err(err) = self.cache.put(&CacheEntry { key_hash: key_hash.clone(), passed, summary: raw_summary.clone(), judge_confidence: confidence, cached_at_unix: now_unix_secs() })
        { return make_probe_error(format!("SpecCache write error: {err:#}"), raw_stdout); }
        let observed_preview = (!is_priv && !passed && is_rust).then(|| compact_observed_preview(&resp.output, OBSERVED_PREVIEW_MAX_CHARS));
        let (summary, escalation_prompt, escalation_request_id) = if escalated {
            let esc_summary = if redact { format!("Probe '{}' private case #{}: ESCALATED (hidden subjective case requires human review)", spec.name, priv_num.unwrap_or(1)) } else { raw_summary.clone() };
            (esc_summary, Some(raw_summary), Some(req.id.clone()))
        } else { (redact_check_summary(passed, raw_summary), None, None) };
        RequestExecResult::Outcome(RequestOutcome {
            request_id: display_id, passed, from_cache: false, escalated, confidence, summary,
            raw_stdout: if redact { String::new() } else { raw_stdout }, is_private: is_priv, adapter_error: false, skipped,
            cache_key: Some(key_hash), media_paths, observed_preview, escalation_prompt, escalation_request_id,
        })
    }
}

fn compact_observed_preview(val: &Value, max_chars: usize) -> String {
    let s = serde_json::to_string(val).unwrap_or_default();
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() { format!("{head}...") } else { head }
}

fn has_disallowed_url_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    [b"http://".as_slice(), b"https://", b"data:", b"file://"].iter().any(|p| b.len() >= p.len() && b[..p.len()].eq_ignore_ascii_case(p))
}

/// Canonicalized roots permitted for local Probe output images: `workspace` and `/tmp`
/// (resolving symlinks such as macOS `/tmp` -> `/private/tmp`). Fails closed if unavailable.
pub(crate) fn canonical_allowed_image_roots(workspace: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::with_capacity(2);
    if let Ok(ws) = fs::canonicalize(workspace) { roots.push(ws); }
    if let Ok(tmp) = fs::canonicalize(Path::new("/tmp")) && !roots.contains(&tmp) { roots.push(tmp); }
    roots
}

/// Resolves a candidate local image path against `workspace`, canonicalizes it, enforces strict
/// containment inside `allowed_roots`, and verifies it is a non-empty regular file `<= 20 MiB`.
pub(crate) fn resolve_contained_image_path(raw: &str, workspace: &Path, allowed_roots: &[PathBuf]) -> Option<PathBuf> {
    let s = raw.trim();
    if s.is_empty() || s.len() > MAX_CANDIDATE_PATH_LEN || s.bytes().any(|b| matches!(b, b'\0' | b'\n' | b'\r')) || has_disallowed_url_prefix(s) { return None; }
    let p = Path::new(s);
    let canon = fs::canonicalize(if p.is_absolute() { p.to_path_buf() } else { workspace.join(p) }).ok()?;
    if !allowed_roots.iter().any(|root| canon.starts_with(root)) { return None; }
    let meta = fs::metadata(&canon).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_VERIFIED_IMAGE_BYTES { return None; }
    Some(canon)
}

/// Fails closed on containment, file size (`<= 20 MiB` stream-capped), and image magic bytes,
/// returning `(canonical_path, bytes, ext, mime_type)` for archival.
pub(crate) fn read_contained_verified_image(raw: &str, workspace: &Path, allowed_roots: &[PathBuf]) -> Option<(PathBuf, Vec<u8>, &'static str, &'static str)> {
    let canon = resolve_contained_image_path(raw, workspace, allowed_roots)?;
    let file = File::open(&canon).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_VERIFIED_IMAGE_BYTES { return None; }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
    file.take(MAX_VERIFIED_IMAGE_BYTES.saturating_add(1)).read_to_end(&mut bytes).ok()?;
    if bytes.is_empty() || (bytes.len() as u64) > MAX_VERIFIED_IMAGE_BYTES { return None; }
    let (ext, mime) = crate::media::detect_verified_image_ext(&bytes)?;
    Some((canon, bytes, ext, mime))
}

/// Walks all string fields in an Adapter JSON `output` and returns deduplicated, canonicalized
/// local image paths strictly contained within `workspace` or `/tmp` (with verified magic bytes
/// and `<= 20 MiB` file size). Fails closed on symlinks or `..` paths escaping those roots.
pub fn extract_verified_output_images(output: &Value, workspace: &Path) -> Vec<String> {
    let allowed_roots = canonical_allowed_image_roots(workspace);
    if allowed_roots.is_empty() { return Vec::new(); }
    let (mut checked, mut out) = (HashSet::new(), Vec::new());
    crate::media::walk_json_strings(output, &mut |s| {
        let Some(canon) = resolve_contained_image_path(s, workspace, &allowed_roots) else { return };
        if !checked.insert(canon.clone()) { return; }
        let Ok(file) = File::open(&canon) else { return };
        let Ok(meta) = file.metadata() else { return };
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_VERIFIED_IMAGE_BYTES { return; }
        let (mut head, mut n, mut limited) = ([0u8; IMAGE_MAGIC_PROBE_BYTES], 0usize, file.take(IMAGE_MAGIC_PROBE_BYTES as u64));
        while n < head.len() {
            match limited.read(&mut head[n..]) { Ok(0) => break, Ok(r) => n += r, Err(_) => return }
        }
        if n > 0 && crate::media::detect_verified_image_ext(&head[..n]).is_some() && let Some(ps) = canon.to_str() { out.push(ps.to_string()); }
    });
    out
}

fn merge_media_paths(existing: &mut Vec<String>, extra: Vec<String>) {
    if extra.is_empty() { return; }
    let mut seen: HashSet<String> = existing.iter().cloned().collect();
    for p in existing.iter() { if let Ok(c) = fs::canonicalize(p) && let Some(s) = c.to_str() { seen.insert(s.to_string()); } }
    for p in extra { if seen.insert(p.clone()) { existing.push(p); } }
}

async fn drain_stderr(stdin: &mut Option<ChildStdin>, stderr_task: &mut Option<JoinHandle<()>>) {
    drop(stdin.take());
    if let Some(t) = stderr_task.take() { let _ = tokio::time::timeout(Duration::from_millis(200), t).await; }
}

fn failed_outcome(id: impl Into<String>, is_private: bool, summary: String) -> RequestOutcome {
    RequestOutcome {
        request_id: id.into(), passed: false, from_cache: false, escalated: false, confidence: None,
        summary, raw_stdout: String::new(), is_private, adapter_error: true, skipped: false,
        cache_key: None, media_paths: vec![], observed_preview: None, escalation_prompt: None, escalation_request_id: None,
    }
}

fn append_stderr(msg: &str, stderr_buf: &Mutex<String>) -> String {
    let tail = stderr_buf.lock().trim().to_string();
    if tail.is_empty() { msg.to_string() } else { format!("{msg} | stderr: {tail}") }
}
fn with_stderr(prefix: &str, err: impl std::fmt::Display, stderr_buf: &Mutex<String>) -> String { append_stderr(&format!("{prefix}: {err}"), stderr_buf) }

async fn run_cleanup(stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, req_id: &str, cleanup: &CleanupCommand, timeout_ms: u64) -> std::result::Result<(), String> {
    let cid = format!("{req_id}__cleanup");
    match send_and_recv(stdin, reader, &AdapterRequest { op: "cleanup", id: &cid, action: &cleanup.action, scope: "intermediate", payload: &cleanup.payload }, timeout_ms).await {
        Ok((r, _)) if r.ok => Ok(()), Ok((r, _)) => Err(format!("intermediate cleanup failed: {}", r.error.unwrap_or_default())), Err(e) => Err(e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_finalize(
    alive: bool, adapter_file: &Path, stdin: &mut Option<ChildStdin>, reader: &mut BufReader<ChildStdout>,
    stderr_buf: &Mutex<String>, stderr_task: &mut Option<JoinHandle<()>>, spill: Option<&Path>, timeout_ms: u64, redact_stderr: bool,
) -> (bool, Option<String>) {
    if !alive { return (false, Some(format_file_error(adapter_file, "adapter exited or timed out before finalize", spill, "adapter_cleanup"))); }
    let Some(stdin_ref) = stdin.as_mut() else { return (false, Some(format_file_error(adapter_file, "adapter stdin closed before finalize", spill, "adapter_cleanup"))); };
    match send_and_recv(stdin_ref, reader, &AdapterRequest { op: "finalize", id: "__final_cleanup__", action: "finalize", scope: "final", payload: &Value::Null }, timeout_ms).await {
        Ok((r, _)) if r.ok => (true, None),
        Ok((r, _)) => {
            drain_stderr(stdin, stderr_task).await;
            let err_txt = r.error.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("adapter finalize returned ok=false");
            let msg = if redact_stderr { err_txt.to_string() } else { append_stderr(err_txt, stderr_buf) };
            (false, Some(format_file_error(adapter_file, &msg, spill, "adapter_cleanup")))
        }
        Err(err) => {
            drain_stderr(stdin, stderr_task).await;
            let msg = if redact_stderr { format!("finalize failed: {err}") } else { with_stderr("finalize failed", err, stderr_buf) };
            (false, Some(format_file_error(adapter_file, &msg, spill, "adapter_cleanup")))
        }
    }
}

// --- Baseline Workspace Verification (used by publish_probe & baseline mochi probe run) ---

const BASELINE_SKIP_DIRS: [&str; 8] = [".git", ".mochi", "target", "node_modules", ".venv", "__pycache__", ".spec_cache", "worktrees"];
static BASELINE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn baseline_unique_stamp() -> String {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{}-{nanos}-{}", std::process::id(), BASELINE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

#[derive(Debug, Clone)]
pub struct BaselineVerification {
    pub protocol_ok: bool, pub cleanup_ok: bool, pub deterministic_total: usize, pub deterministic_failed: usize,
    pub all_deterministic_passed: bool, pub silent_failures: Vec<String>, pub elapsed_ms: u64, pub summary: String,
}

/// Captures git `HEAD` SHA when workspace is a clean writable git repository.
pub fn capture_baseline_rev(workspace: &Path) -> Option<String> {
    if !crate::worktree::is_git_working_tree_clean(workspace) || !crate::worktree::is_git_dir_writable(workspace) { return None; }
    let out = crate::worktree::git(workspace).args(["rev-parse", "--verify", "HEAD"]).output().ok()?;
    let sha = out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())?;
    (!sha.is_empty()).then_some(sha)
}

/// Captures an atomic baseline snapshot copy of `real_workspace` into `dst`.
pub fn snapshot_baseline_copy(real_workspace: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() { fs::create_dir_all(parent)?; }
    let tmp_dst = dst.with_file_name(format!(".snapshot_tmp_{}", baseline_unique_stamp()));
    let res = (|| -> Result<()> {
        fs::create_dir_all(&tmp_dst)?;
        let _ = copy_baseline_workspace(real_workspace, &tmp_dst, real_workspace)?;
        if let Ok(meta) = fs::symlink_metadata(dst) {
            if meta.file_type().is_dir() && !meta.file_type().is_symlink() { fs::remove_dir_all(dst)?; } else { fs::remove_file(dst)?; }
        }
        fs::rename(&tmp_dst, dst).with_context(|| format!("finalize baseline snapshot {}", dst.display()))?;
        Ok(())
    })();
    if res.is_err() { let _ = fs::remove_dir_all(&tmp_dst); }
    res
}

struct BaselineGuard {
    _git_guard: Option<crate::worktree::WorktreeGuard>, workspace_dir: PathBuf, cleanup_dir: PathBuf,
    linked_origin_files: Vec<PathBuf>, cleaned: bool,
}

impl BaselineGuard {
    fn create(real_workspace: &Path, scratch_root: &Path, baseline_rev: Option<&str>, baseline_snapshot: Option<&Path>) -> Result<Self> {
        let run_dir = scratch_root.join(format!("baseline-{}", baseline_unique_stamp()));
        let wt_root = run_dir.join("wt");
        fs::create_dir_all(&run_dir)?;
        if let Some(rev) = baseline_rev.map(str::trim).filter(|s| !s.is_empty())
            && crate::worktree::is_git_workspace(real_workspace) && crate::worktree::is_git_dir_writable(real_workspace)
        { return Self::create_git_worktree(real_workspace, run_dir, wt_root, rev); }
        if let Some(snap) = baseline_snapshot {
            if !snap.is_dir() { let _ = fs::remove_dir_all(&run_dir); return Err(anyhow!("baseline snapshot directory missing: {}", snap.display())); }
            return Self::create_copy(snap, real_workspace, run_dir, wt_root);
        }
        if crate::worktree::is_git_workspace(real_workspace) && crate::worktree::is_git_working_tree_clean(real_workspace) && crate::worktree::is_git_dir_writable(real_workspace) {
            return Self::create_git_worktree(real_workspace, run_dir, wt_root, "HEAD");
        }
        Self::create_copy(real_workspace, real_workspace, run_dir, wt_root)
    }
    fn create_copy(src: &Path, origin_root: &Path, run_dir: PathBuf, wt_root: PathBuf) -> Result<Self> {
        let linked = match copy_baseline_workspace(src, &wt_root, origin_root) { Ok(l) => l, Err(e) => { let _ = fs::remove_dir_all(&run_dir); return Err(e); } };
        Ok(Self { _git_guard: None, workspace_dir: wt_root, cleanup_dir: run_dir, linked_origin_files: linked, cleaned: false })
    }
    fn create_git_worktree(real_workspace: &Path, run_dir: PathBuf, wt_root: PathBuf, rev: &str) -> Result<Self> {
        let (repo_root, rel) = crate::worktree::resolve_repo_root(real_workspace);
        let out = crate::worktree::with_repo_worktree_lock(&repo_root, || {
            crate::worktree::git(&repo_root).args(["worktree", "add", "--detach"]).arg(&wt_root).arg(rev).output()
        }).context("spawn git worktree add --detach")?;
        if !out.status.success() {
            let _ = fs::remove_dir_all(&run_dir);
            return Err(anyhow!("git worktree add --detach {rev} failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        let ws_dir = if rel.as_os_str().is_empty() { wt_root.clone() } else { wt_root.join(rel) };
        Ok(Self { _git_guard: Some(crate::worktree::WorktreeGuard::new(repo_root, wt_root, None)), workspace_dir: ws_dir, cleanup_dir: run_dir, linked_origin_files: Vec::new(), cleaned: false })
    }
    async fn cleanup_async(mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        if let Some(mut g) = self._git_guard.take() { g.remove_now_async().await; }
        let dir = self.cleanup_dir.clone();
        let _ = tokio::task::spawn_blocking(move || { let _ = fs::remove_dir_all(&dir); }).await;
    }
}

impl Drop for BaselineGuard {
    fn drop(&mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        if let Some(g) = &mut self._git_guard { g.remove_now(); }
        let _ = fs::remove_dir_all(&self.cleanup_dir);
    }
}

fn rel_symlink_stays_inside(rel_link: &Path, link_target: &Path) -> bool {
    if !link_target.is_relative() { return false; }
    let mut depth: isize = rel_link.parent().map_or(0, |p| p.components().filter(|c| matches!(c, std::path::Component::Normal(_))).count() as isize);
    for c in link_target.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::Normal(_) => depth += 1,
            std::path::Component::ParentDir => { depth -= 1; if depth < 0 { return false; } }
            std::path::Component::RootDir | std::path::Component::Prefix(_) => return false,
        }
    }
    true
}

fn is_unreadable_origin_file(path: &Path, canon_origin: &Path) -> bool {
    if !path.is_absolute() || !path.starts_with(canon_origin) { return false; }
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file())
        && matches!(File::open(path), Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied)
}

fn copy_baseline_workspace(src: &Path, dst: &Path, origin_root: &Path) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dst)?;
    let (canon_dst, canon_origin, mut linked_origin_files) = (crate::sandbox::canonicalize_best_effort(dst), crate::sandbox::canonicalize_best_effort(origin_root), Vec::new());
    for entry in walkdir::WalkDir::new(src).follow_links(false).into_iter().filter_entry(|e| {
        if e.depth() == 0 { return true; }
        if BASELINE_SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()) { return false; }
        let cp = crate::sandbox::canonicalize_best_effort(e.path());
        !(cp == canon_dst || canon_dst.starts_with(&cp))
    }).flatten() {
        let Ok(rel) = entry.path().strip_prefix(src) else { continue; };
        if rel.as_os_str().is_empty() { continue; }
        let meta = match fs::symlink_metadata(entry.path()) {
            Ok(m) => m,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied) => continue,
            Err(e) => return Err(e).with_context(|| format!("inspect {}", entry.path().display())),
        };
        let (target, ft) = (dst.join(rel), meta.file_type());
        if ft.is_dir() { fs::create_dir_all(&target)?; }
        else if ft.is_symlink() {
            let link_target = match fs::read_link(entry.path()) {
                Ok(t) => t,
                Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied) => continue,
                Err(e) => return Err(e).with_context(|| format!("read symlink {}", entry.path().display())),
            };
            let keep_unreadable = is_unreadable_origin_file(&link_target, &canon_origin);
            if rel_symlink_stays_inside(rel, &link_target) || keep_unreadable {
                if let Some(p) = target.parent() { fs::create_dir_all(p)?; }
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(&link_target, &target).with_context(|| format!("symlink {} -> {}", target.display(), link_target.display()))?;
                    if keep_unreadable && !linked_origin_files.contains(&link_target) { linked_origin_files.push(link_target); }
                }
            }
        } else if ft.is_file() {
            if let Some(p) = target.parent() { fs::create_dir_all(p)?; }
            match fs::copy(entry.path(), &target) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                    if fs::hard_link(entry.path(), &target).is_err() {
                        #[cfg(unix)]
                        {
                            let abs = crate::sandbox::canonicalize_best_effort(entry.path());
                            std::os::unix::fs::symlink(&abs, &target).with_context(|| format!("symlink unreadable {} -> {}", target.display(), abs.display()))?;
                            if !linked_origin_files.contains(&abs) { linked_origin_files.push(abs); }
                        }
                    }
                }
                Err(e) => return Err(e).with_context(|| format!("copy {} -> {}", entry.path().display(), target.display())),
            }
        }
    }
    Ok(linked_origin_files)
}

/// Runs a Probe (`probe.rs` + `adapter`) against a throwaway copy of the unmodified baseline
/// workspace to verify Adapter NDJSON protocol health and baseline falsification.
pub async fn verify_probe_baseline(
    config: &crate::config::MochiConfig, spec: &ProbeSpec, scratch_root: &Path, baseline_rev: Option<&str>, baseline_snapshot: Option<&Path>,
) -> Result<BaselineVerification> {
    let (ws_c, sr_c, rev_c, snap_c) = (config.workspace_dir.clone(), scratch_root.to_path_buf(), baseline_rev.map(str::to_string), baseline_snapshot.map(Path::to_path_buf));
    let guard = tokio::task::spawn_blocking(move || BaselineGuard::create(&ws_c, &sr_c, rev_c.as_deref(), snap_c.as_deref()))
        .await.context("create baseline workspace panicked")??;
    let run_res = async {
        ProbeRunner::new(SpecCache::open(guard.cleanup_dir.join("cache"))?, &guard.workspace_dir)
            .with_probes_dir(config.probes_dir()).with_tool_outputs_dir(config.tool_outputs_dir())
            .with_hidden_repo_root(&config.workspace_dir).with_exec_only_links(guard.linked_origin_files.clone())
            .with_sandbox_enabled(config.sandbox_enabled).with_redact_private(false).with_skip_subjective(true)
            .run(spec, None).await
    }.await;
    guard.cleanup_async().await;
    let report = run_res?;
    let protocol_ok = report.cleanup_ok && report.outcomes.iter().all(|o| !o.adapter_error);
    let deterministic_total = report.outcomes.iter().filter(|o| !o.skipped).count();
    let deterministic_failed = report.outcomes.iter().filter(|o| !o.skipped && !o.passed).count();
    let rust_ids: HashSet<&str> = spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)).map(|r| r.id.as_str()).collect();
    let silent_failures: Vec<String> = report.outcomes.iter()
        .filter(|o| !o.skipped && !o.passed && !o.adapter_error && rust_ids.contains(o.request_id.as_str()))
        .filter(|o| crate::rust_probe::is_synthesized_silent_check_summary(&o.request_id, &o.summary))
        .map(|o| o.request_id.clone()).collect();
    let mut summary = report.format_summary();
    if let Some(warn) = crate::probe::slow_probe_warning(report.elapsed_ms, report.outcomes.len()) { summary.push_str(&warn); summary.push('\n'); }
    Ok(BaselineVerification {
        protocol_ok, cleanup_ok: report.cleanup_ok, deterministic_total, deterministic_failed,
        all_deterministic_passed: deterministic_total > 0 && deterministic_failed == 0,
        silent_failures, elapsed_ms: report.elapsed_ms, summary,
    })
}
