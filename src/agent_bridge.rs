use crate::config::MochiConfig;
use crate::ext_runtime::AgentExtensions;
use crate::ledger::{load_probe_meta, parse_probe_metadata_comments};
use crate::rust_probe::{RustCheckOutcome, compile_rust_probe_with_spill, load_rust_probe_from_src, run_rust_check_caged, run_rust_check_typed, validate_rust_probe_purity_with_src};
use crate::sandbox::canonicalize_best_effort;
use crate::tool_output::format_file_error;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

pub const BRIDGE_ADDR_ENV: &str = "MOCHI_BRIDGE_ADDR";
pub const BRIDGE_TOKEN_ENV: &str = "MOCHI_BRIDGE_TOKEN";
const MAX_BRIDGE_LINE_BYTES: u64 = 4 * 1024 * 1024;

pub type ProbeRunFuture = Pin<Box<dyn Future<Output = Result<String>> + Send>>;
pub type ProbeRunHandler = Arc<dyn Fn(Option<String>, bool) -> ProbeRunFuture + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeEnvelope { pub token: String, pub op: BridgeOp }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BridgeOp {
    ProbeCheck { probe_path: PathBuf, case_id: Option<String>, check_input_json: Option<String>, #[serde(default)] batch: bool },
    ProbeRun { probe_filter: Option<String>, json: bool },
    RustBuild { src_path: PathBuf, out_path: PathBuf },
    SkillRead { name: String, file: Option<String> },
    ExtSearch { queries: Vec<String> },
    McpCall { server: String, tool: String, arguments: Value },
    McpReadResource { server: String, uri: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeResponse { pub ok: bool, pub output: String }

impl BridgeResponse {
    fn ok(output: impl Into<String>) -> Self { Self { ok: true, output: output.into() } }
    fn err(output: impl Into<String>) -> Self { Self { ok: false, output: output.into() } }
    fn from_res(res: Result<String>) -> Self { match res { Ok(o) => Self::ok(o), Err(e) => Self::err(format!("{e:#}")) } }
}

/// Explicit, fail-closed capability boundary for each agent's loopback `AgentBridge`.
#[derive(Debug, Clone)]
pub enum BridgeRole {
    /// Owns one Probe folder: can `mochi probe check` + `mochi probe run` (baseline) + `mochi rust build -o` into ONLY its own `probe_dir` (+ scratchpads/tmp).
    Specifier { probe_dir: PathBuf },
    /// Read-only auditor of one Probe folder: can `mochi probe check` + `mochi probe run` (baseline); `mochi rust build -o` restricted to scratchpads/tmp.
    Exploiter { probe_dir: PathBuf },
    /// Workspace implementer: `mochi probe check` DENIED; can `mochi probe run` (live workspace) + `mochi rust build -o` into workspace/scratchpads/tmp.
    Executor,
    /// Non-probe helpers (`FastPathExecutor`, `SystemEnhancer`, `ProjectFactAgent`): extensions + optional workspace `rust build`, zero `probes_dir` access.
    Helper { workspace_writable: bool },
}

struct BridgeState {
    token: String,
    workspace_dir: PathBuf,
    cache_bin_dir: PathBuf,
    tool_outputs_dir: PathBuf,
    sandbox_enabled: bool,
    allow_probe_check: bool,
    specifier_probe_dir: Option<PathBuf>,
    allowed_probe_roots: Vec<PathBuf>,
    allowed_build_write_roots: Vec<PathBuf>,
    ext: Option<AgentExtensions>,
    probe_run_handler: Option<ProbeRunHandler>,
}

pub struct AgentBridge { addr: SocketAddr, token: String, task: JoinHandle<()> }

impl AgentBridge {
    pub async fn start(config: &MochiConfig, role: BridgeRole, ext: Option<AgentExtensions>, probe_run_handler: Option<ProbeRunHandler>) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await.context("bind loopback agent bridge")?;
        let (addr, token) = (listener.local_addr()?, generate_session_token()?);
        let mut allowed_probe_roots: Vec<PathBuf> = [
            config.workspace_dir.clone(),
            config.conv_scratchpad_dir(), config.project_scratchpad_dir(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp"),
        ].iter().map(|p| canonicalize_best_effort(p)).collect();
        let mut allowed_build_write_roots: Vec<PathBuf> = [
            config.conv_scratchpad_dir(), config.project_scratchpad_dir(), PathBuf::from("/tmp"), PathBuf::from("/private/tmp"),
        ].iter().map(|p| canonicalize_best_effort(p)).collect();
        let mut specifier_probe_dir = None;
        let allow_probe_check = match &role {
            BridgeRole::Specifier { probe_dir } => {
                let c = canonicalize_best_effort(probe_dir);
                specifier_probe_dir = Some(c.clone());
                allowed_probe_roots.insert(0, c.clone());
                allowed_build_write_roots.insert(0, c);
                true
            }
            BridgeRole::Exploiter { probe_dir } => {
                allowed_probe_roots.insert(0, canonicalize_best_effort(probe_dir));
                true
            }
            BridgeRole::Executor => {
                allowed_build_write_roots.push(canonicalize_best_effort(&config.workspace_dir));
                false
            }
            BridgeRole::Helper { workspace_writable } => {
                if *workspace_writable {
                    allowed_build_write_roots.push(canonicalize_best_effort(&config.workspace_dir));
                }
                false
            }
        };
        let state = Arc::new(BridgeState {
            token: token.clone(), workspace_dir: config.workspace_dir.clone(), cache_bin_dir: config.cache_dir.join("probe_bins"),
            tool_outputs_dir: config.tool_outputs_dir(), sandbox_enabled: config.sandbox_enabled,
            allow_probe_check, specifier_probe_dir, allowed_probe_roots, allowed_build_write_roots, ext, probe_run_handler,
        });
        let task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let st = Arc::clone(&state);
                tokio::spawn(async move { let _ = handle_conn(stream, st).await; });
            }
        });
        Ok(Self { addr, token, task })
    }

    pub fn addr_string(&self) -> String { self.addr.to_string() }
    pub fn port(&self) -> u16 { self.addr.port() }
    pub fn token(&self) -> &str { &self.token }
}

impl Drop for AgentBridge { fn drop(&mut self) { self.task.abort(); } }

fn generate_session_token() -> Result<String> {
    let mut seed = [0u8; 32];
    #[cfg(unix)]
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut seed))
            .context("read 32 bytes from /dev/urandom for session bridge token")?;
        Ok(blake3::hash(&seed).to_hex().to_string())
    }
    #[cfg(not(unix))]
    {
        bail!("OS CSPRNG unavailable for session bridge token on this platform")
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn handle_conn(mut stream: TcpStream, state: Arc<BridgeState>) -> Result<()> {
    let io_timeout = std::time::Duration::from_secs(30);
    let (read_half, mut write_half) = stream.split();
    let mut line = String::new();
    let n = tokio::time::timeout(io_timeout, BufReader::new(read_half.take(MAX_BRIDGE_LINE_BYTES)).read_line(&mut line))
        .await.map_err(|_| anyhow!("bridge read timed out"))??;
    if n == 0 { return Ok(()); }
    let resp = match serde_json::from_str::<BridgeEnvelope>(line.trim()) {
        Err(e) => BridgeResponse::err(format!("invalid bridge request: {e}")),
        Ok(env) if !constant_time_eq(env.token.as_bytes(), state.token.as_bytes()) => BridgeResponse::err("unauthorized bridge token"),
        Ok(env) => dispatch_op(&state, env.op).await,
    };
    let mut out = serde_json::to_string(&resp)?;
    out.push('\n');
    tokio::time::timeout(io_timeout, write_half.write_all(out.as_bytes())).await.map_err(|_| anyhow!("bridge write timed out"))??;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), write_half.shutdown()).await;
    Ok(())
}

async fn call_ext(state: &BridgeState, label: &str, tool: &str, args: Value) -> BridgeResponse {
    let Some(ext) = &state.ext else { return BridgeResponse::err(format!("{label} is not configured for this agent.")); };
    match ext.try_handle_call_typed(tool, &args.to_string()).await {
        Some((ok, output)) => BridgeResponse { ok, output },
        None => BridgeResponse::err(format!("{tool} failed")),
    }
}

fn resolve_abs(ws: &Path, p: PathBuf) -> PathBuf { if p.is_absolute() { p } else { ws.join(p) } }

async fn dispatch_op(state: &BridgeState, op: BridgeOp) -> BridgeResponse {
    match op {
        BridgeOp::ProbeCheck { probe_path, case_id, check_input_json, batch } => {
            if !state.allow_probe_check {
                return BridgeResponse::err("`mochi probe check` is only available to Specifier/Exploiter; use `mochi probe run` to verify your implementation.");
            }
            let resolved = resolve_abs(&state.workspace_dir, probe_path);
            let canon = match std::fs::canonicalize(&resolved) {
                Ok(p) => p,
                Err(e) => return BridgeResponse::err(format!("probe path not found ({}): {e}", resolved.display())),
            };
            if !state.allowed_probe_roots.iter().any(|r| canon.starts_with(r)) {
                return BridgeResponse::err(format!("probe path {} is outside allowed workspace/probe/scratchpad roots", canon.display()));
            }
            BridgeResponse::from_res(check_probe_locally_caged(&canon, &state.cache_bin_dir, case_id.as_deref(), check_input_json.as_deref(), batch, Some(&state.tool_outputs_dir), Some(&state.workspace_dir), state.sandbox_enabled).await)
        }
        BridgeOp::ProbeRun { probe_filter, json } => match &state.probe_run_handler {
            Some(handler) => BridgeResponse::from_res(handler(probe_filter, json).await),
            None => BridgeResponse::err("`mochi probe run` is not configured for this agent."),
        },
        BridgeOp::RustBuild { src_path, out_path } => {
            let res_src = resolve_abs(&state.workspace_dir, src_path);
            let canon_src = match std::fs::canonicalize(&res_src) {
                Ok(p) => p,
                Err(e) => return BridgeResponse::err(format!("source file not found ({}): {e}", res_src.display())),
            };
            if !state.allowed_probe_roots.iter().any(|r| canon_src.starts_with(r)) {
                return BridgeResponse::err(format!("source path {} is outside allowed readable roots", canon_src.display()));
            }
            let res_out = resolve_abs(&state.workspace_dir, out_path);
            if res_out.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return BridgeResponse::err("output path must not contain `..` traversal components");
            }
            let Some(out_parent_raw) = res_out.parent() else {
                return BridgeResponse::err(format!("invalid output parent directory for {}", res_out.display()));
            };
            let pre_parent = canonicalize_best_effort(out_parent_raw);
            if !state.allowed_build_write_roots.iter().any(|r| pre_parent.starts_with(r)) {
                return BridgeResponse::err(format!("output path {} is outside allowed writable roots ({})", res_out.display(), pre_parent.display()));
            }
            let Some(file_name) = res_out.file_name() else { return BridgeResponse::err("output path must include a filename"); };
            let probe_dir_guard = |parent: &Path| -> Option<BridgeResponse> {
                let pdir = state.specifier_probe_dir.as_ref()?;
                (parent.starts_with(pdir) && (parent != pdir.as_path() || file_name != "adapter")).then(|| {
                    BridgeResponse::err(format!(
                        "Do not build into `{}` — `mochi probe check` compiles `probe.rs` automatically into Mochi's cache. `mochi rust build -o {}/adapter` is only for compiling an optional `adapter.rs`.",
                        parent.join(file_name).display(), pdir.display()
                    ))
                })
            };
            if let Some(resp) = probe_dir_guard(&pre_parent) { return resp; }
            if !out_parent_raw.exists() && let Err(e) = std::fs::create_dir_all(out_parent_raw) {
                return BridgeResponse::err(format!("create output parent dir {}: {e}", out_parent_raw.display()));
            }
            let Some(out_parent) = std::fs::canonicalize(out_parent_raw).ok() else {
                return BridgeResponse::err(format!("invalid output parent directory for {}", res_out.display()));
            };
            if !state.allowed_build_write_roots.iter().any(|r| out_parent.starts_with(r)) {
                return BridgeResponse::err(format!("output parent {} is outside allowed writable roots", out_parent.display()));
            }
            if let Some(resp) = probe_dir_guard(&out_parent) { return resp; }
            BridgeResponse::from_res(build_rust_binary_locally_with_spill(&canon_src, &out_parent.join(file_name), &state.cache_bin_dir, Some(&state.tool_outputs_dir)).await)
        }
        BridgeOp::SkillRead { name, file } => call_ext(state, "Skills", "read_skill", json!({ "name": name, "file": file.unwrap_or_default() })).await,
        BridgeOp::ExtSearch { queries } => call_ext(state, "Extensions", "search_extensions", json!({ "queries": queries })).await,
        BridgeOp::McpCall { server, tool, arguments } => call_ext(state, "MCP", "mcp_call", json!({ "server": server, "tool": tool, "arguments_json": arguments.to_string() })).await,
        BridgeOp::McpReadResource { server, uri } => call_ext(state, "MCP", "mcp_read_resource", json!({ "server": server, "uri": uri })).await,
    }
}

pub async fn build_rust_binary_locally_with_spill(src_path: &Path, out_path: &Path, cache_bin_dir: &Path, spill_dir: Option<&Path>) -> Result<String> {
    if out_path.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        bail!("refusing to overwrite symlink at {}", out_path.display());
    }
    let (src_c, cache_c, spill_c) = (src_path.to_path_buf(), cache_bin_dir.to_path_buf(), spill_dir.map(Path::to_path_buf));
    let (bin_path, hash) = tokio::task::spawn_blocking(move || compile_rust_probe_with_spill(&src_c, &cache_c, spill_c.as_deref())).await.context("rust build task panicked")??;
    let parent = out_path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| format!("create parent dir for {}", out_path.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).with_context(|| format!("create temp binary in {}", parent.display()))?;
    let mut src_file = std::fs::File::open(&bin_path).with_context(|| format!("open compiled binary {}", bin_path.display()))?;
    std::io::copy(&mut src_file, &mut tmp)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file().set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    tmp.persist(out_path).map_err(|e| anyhow!("persist executable to {}: {}", out_path.display(), e.error))?;
    Ok(format!("ok: compiled {} (hash {})", out_path.display(), &hash[..hash.len().min(12)]))
}

const MAX_PROBE_CHECK_BATCH: usize = 128;

#[derive(Deserialize)]
struct BatchCheckItem {
    case_id: String,
    observed: Value,
    #[serde(default)]
    label: Option<String>,
}

fn parse_batch_check_items(raw: &str) -> Result<Vec<BatchCheckItem>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("`--batch` requires NDJSON lines or a JSON array of `{{\"case_id\": \"...\", \"observed\": <json>}}` on stdin (or `--input`).");
    }
    let items: Vec<BatchCheckItem> = if trimmed.starts_with('[') {
        serde_json::from_str(trimmed).context("parse `--batch` JSON array")?
    } else {
        let mut out = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() { continue; }
            let item: BatchCheckItem = serde_json::from_str(l)
                .with_context(|| format!("parse `--batch` NDJSON line {} (expected `{{\"case_id\":\"...\",\"observed\":...}}`)", idx + 1))?;
            out.push(item);
        }
        out
    };
    if items.is_empty() {
        bail!("`--batch` input contained zero check entries.");
    }
    if items.len() > MAX_PROBE_CHECK_BATCH {
        bail!("`--batch` received {} entries (max {MAX_PROBE_CHECK_BATCH} per call); split into smaller batches.", items.len());
    }
    Ok(items)
}

#[allow(clippy::too_many_arguments)]
pub async fn check_probe_locally_caged(probe_path: &Path, cache_bin_dir: &Path, case_id: Option<&str>, check_input_json: Option<&str>, batch: bool, spill_dir: Option<&Path>, workspace_dir: Option<&Path>, sandbox_enabled: bool) -> Result<String> {
    if batch && case_id.is_some() {
        bail!("do not pass both `--batch` and `--case`; `--batch` reads `case_id` + `observed` entries from stdin/input.");
    }
    let (probe_dir, rs_path) = crate::rust_probe::resolve_probe_dir_and_rs(probe_path)?;
    let src = std::fs::read_to_string(&rs_path).with_context(|| format!("read {}", rs_path.display()))?;
    let stem = probe_dir.file_name().and_then(|s| s.to_str()).unwrap_or("probe");
    let req_count = match load_probe_meta(&probe_dir) {
        Ok(Some(_)) => 1usize,
        Ok(None) => {
            let (reqs, meta_errs) = parse_probe_metadata_comments(&src, stem);
            if !meta_errs.is_empty() { bail!("Metadata header errors in {}:\n- {}", rs_path.display(), meta_errs.join("\n- ")); }
            reqs.len()
        }
        Err(e) => bail!("Invalid meta.json in {}: {e}", probe_dir.display()),
    };
    let (p_c, src_c, cache_c, spill_c) = (probe_dir.clone(), src.clone(), cache_bin_dir.to_path_buf(), spill_dir.map(Path::to_path_buf));
    let spec = tokio::task::spawn_blocking(move || load_rust_probe_from_src(&p_c, &src_c, &cache_c, spill_c.as_deref(), sandbox_enabled)).await.context("probe check panicked")??;
    if let Some(ws) = workspace_dir {
        crate::rust_probe::validate_adapter_portability(&probe_dir, ws)?;
    }
    let bin_path = spec.probe_binary.clone().ok_or_else(|| anyhow!("missing compiled binary for {}", rs_path.display()))?;
    let hash = spec.probe_source_hash.clone().unwrap_or_default();
    let short_hash = &hash[..hash.len().min(12)];

    let pub_ids: Vec<&str> = spec.requests.iter().filter(|r| !r.is_private()).map(|r| r.id.as_str()).collect();
    let priv_ids: Vec<&str> = spec.requests.iter().filter(|r| r.is_private()).map(|r| r.id.as_str()).collect();
    if batch {
        use futures::stream::{self, StreamExt};
        let items = parse_batch_check_items(check_input_json.unwrap_or(""))?;
        let mut jobs = Vec::with_capacity(items.len());
        for (idx, item) in items.into_iter().enumerate() {
            let Some(case_req) = spec.requests.iter().find(|r| r.id == item.case_id) else {
                bail!("batch item #{} case id `{}` not found (public: [{}], private: [{}])", idx + 1, item.case_id, pub_ids.join(", "), priv_ids.join(", "));
            };
            if matches!(case_req.check, crate::probe::CheckKind::Subjective { .. }) {
                bail!("batch item #{} case id `{}` is a `subjective` check (evaluated by Subjective Judge, not `probe.rs --check`).", idx + 1, item.case_id);
            }
            crate::rust_probe::reject_wrapped_probe_envelope(&item.observed, &format!("batch#{} ({})", idx + 1, item.case_id))?;
            jobs.push((idx, item.label, case_req.clone(), item.observed));
        }
        let total = jobs.len();
        let bin_owned = bin_path.clone();
        let mut results: Vec<(usize, Option<String>, String, Result<RustCheckOutcome>)> = stream::iter(jobs.into_iter().map(move |(idx, label, req, obs)| {
            let bin_c = bin_owned.clone();
            async move {
                let cid = req.id.clone();
                let res = run_rust_check_typed(&bin_c, &req, &obs, 30_000, sandbox_enabled).await;
                (idx, label, cid, res)
            }
        }))
        .buffer_unordered(8)
        .collect()
        .await;
        results.sort_by_key(|(idx, _, _, _)| *idx);
        let (mut passed, mut failed, mut lines) = (0usize, 0usize, Vec::with_capacity(total + 1));
        for (idx, label, cid, res) in results {
            let tag = match label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(l) => format!("#{} [{cid}] ({l})", idx + 1),
                None => format!("#{} [{cid}]", idx + 1),
            };
            match res? {
                RustCheckOutcome::Pass(detail) => {
                    passed += 1;
                    let d = detail.trim();
                    if d.is_empty() { lines.push(format!("{tag} PASS")); }
                    else { lines.push(format!("{tag} PASS: {}", d.chars().take(180).collect::<String>())); }
                }
                RustCheckOutcome::Fail { summary, exit_code, .. } => {
                    failed += 1;
                    let prefix = if summary.contains("panicked at") || exit_code == Some(101) {
                        format!("PANIC (exit {})", exit_code.unwrap_or(101))
                    } else {
                        "FAIL".into()
                    };
                    let one_line: String = summary.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" | ");
                    lines.push(format!("{tag} {prefix}: {}", one_line.chars().take(240).collect::<String>()));
                }
                RustCheckOutcome::PureViolation(msg) => {
                    bail!("PURE ORACLE VIOLATION on {tag}: {msg}");
                }
            }
        }
        lines.push(format!("Batch: {passed}/{total} passed, {failed} failed (hash {short_hash})"));
        return Ok(lines.join("\n"));
    }
    if let Some(cid) = case_id {
        let Some(case_req) = spec.requests.iter().find(|r| r.id == cid) else {
            bail!("case id `{cid}` not found (public: [{}], private: [{}])", pub_ids.join(", "), priv_ids.join(", "));
        };
        if matches!(case_req.check, crate::probe::CheckKind::Subjective { .. }) {
            bail!(
                "case id `{cid}` is a `subjective` check (evaluated by the Subjective Judge, not `probe.rs --check`); test deterministic `RustCheck` case IDs with `mochi probe check --case` or run `mochi probe run` to verify the Adapter."
            );
        }
        let parsed: Value = serde_json::from_str(check_input_json.unwrap_or("{}")).with_context(|| format!("invalid JSON for `--check {cid}` observed input"))?;
        crate::rust_probe::reject_wrapped_probe_envelope(&parsed, "--input")?;
        let (passed, detail) = run_rust_check_caged(&bin_path, case_req, &parsed, 30_000, sandbox_enabled).await?;
        if !passed { bail!("{}", format_file_error(&rs_path, &format!("check {cid} FAIL (hash {short_hash}): {}", detail.trim()), spill_dir, "probe_check")); }
        let mut msg = format!("check {cid}: PASS (hash {short_hash})");
        if !detail.trim().is_empty() { msg.push_str(&format!("\n{}", crate::tool_output::format_bounded_output(&detail, crate::tool_output::PROBE_INLINE_ERR_BYTES, 600, 600, spill_dir, "probe_check", 0))); }
        return Ok(msg);
    }
    let purity_errs = validate_rust_probe_purity_with_src(&bin_path, &spec, Some(&src), sandbox_enabled).await?;
    if !purity_errs.is_empty() { bail!("Probe purity/safety check failed for {}:\n- {}", rs_path.display(), purity_errs.join("\n- ")); }
    let desc_json = serde_json::to_string(&spec.public_contract_value()).unwrap_or_default();
    let bounded_desc = crate::tool_output::format_bounded_output(&desc_json, crate::tool_output::PROBE_INLINE_ERR_BYTES, 1200, 600, spill_dir, "probe_describe", 0);
    let priv_note = match crate::rust_probe::validate_probe_private_coverage(&spec, &probe_dir) {
        Ok(()) => String::new(),
        Err(e) => format!("\nNote: {e}"),
    };
    Ok(format!(
        "ok: compiled {} (hash {short_hash}, {} metadata req(s), {} public: [{}], {} private: [{}])\n{bounded_desc}{priv_note}",
        probe_dir.display(), req_count, pub_ids.len(), pub_ids.join(", "), priv_ids.len(), priv_ids.join(", ")
    ))
}

pub fn bridge_env() -> Option<(String, String)> {
    let (addr, token) = (std::env::var(BRIDGE_ADDR_ENV).ok()?, std::env::var(BRIDGE_TOKEN_ENV).ok()?);
    (!addr.trim().is_empty() && !token.trim().is_empty()).then_some((addr, token))
}

pub async fn call_bridge(addr: &str, token: &str, op: BridgeOp) -> Result<BridgeResponse> {
    let mut stream = tokio::time::timeout(std::time::Duration::from_secs(10), TcpStream::connect(addr))
        .await.map_err(|_| anyhow!("connect to Mochi session bridge at {addr} timed out"))?
        .with_context(|| format!("connect to Mochi session bridge at {addr}"))?;
    let mut payload = serde_json::to_string(&BridgeEnvelope { token: token.into(), op })?;
    payload.push('\n');
    tokio::time::timeout(std::time::Duration::from_secs(15), stream.write_all(payload.as_bytes()))
        .await.map_err(|_| anyhow!("write to Mochi session bridge timed out"))??;
    let _ = stream.shutdown().await;
    let mut line = String::new();
    let n = tokio::time::timeout(std::time::Duration::from_secs(600), BufReader::new(stream.take(MAX_BRIDGE_LINE_BYTES)).read_line(&mut line))
        .await.map_err(|_| anyhow!("Mochi session bridge response timed out"))??;
    if n == 0 {
        return Err(anyhow!("Mochi session bridge closed connection without response"));
    }
    serde_json::from_str::<BridgeResponse>(line.trim()).context("decode bridge response")
}
