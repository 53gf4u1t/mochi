use crate::config::MochiConfig;
use crate::ext_runtime::AgentExtensions;
use crate::ledger::parse_probe_metadata_comments;
use crate::rust_probe::{
    compile_rust_probe, load_rust_probe, run_rust_check, validate_rust_probe_purity,
};
use crate::sandbox::canonicalize_best_effort;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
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
pub struct BridgeEnvelope {
    pub token: String,
    pub op: BridgeOp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BridgeOp {
    ProbeCheck {
        probe_path: PathBuf,
        req_id: Option<String>,
        check_input_json: Option<String>,
    },
    ProbeRun {
        probe_filter: Option<String>,
        json: bool,
    },
    RustBuild {
        src_path: PathBuf,
        out_path: PathBuf,
    },
    SkillRead {
        name: String,
        file: Option<String>,
    },
    ExtSearch {
        queries: Vec<String>,
    },
    McpCall {
        server: String,
        tool: String,
        arguments: Value,
    },
    McpReadResource {
        server: String,
        uri: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeResponse {
    pub ok: bool,
    pub output: String,
}

struct BridgeState {
    token: String,
    workspace_dir: PathBuf,
    cache_bin_dir: PathBuf,
    allowed_probe_roots: Vec<PathBuf>,
    allowed_build_write_roots: Vec<PathBuf>,
    ext: Option<AgentExtensions>,
    probe_run_handler: Option<ProbeRunHandler>,
}

/// Ephemeral per-session authenticated loopback bridge (`127.0.0.1:<port>` + 256-bit bearer token).
/// Allows sandboxed agents with `Network::Loopback(Ports::List([port]))` to invoke host-side
/// unified `cargo` probe compilation, live `ProbeRunner` checks, and warm MCP/Skill extensions
/// without exposing outbound network or host filesystem writes to sandboxed `bash`.
pub struct AgentBridge {
    addr: SocketAddr,
    token: String,
    task: JoinHandle<()>,
}

impl AgentBridge {
    pub async fn start(
        config: &MochiConfig,
        ext: Option<AgentExtensions>,
        probe_run_handler: Option<ProbeRunHandler>,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind loopback agent bridge")?;
        let addr = listener.local_addr()?;
        let token = generate_session_token();
        let allowed_probe_roots = vec![
            canonicalize_best_effort(&config.probes_dir()),
            canonicalize_best_effort(&config.adapters_dir()),
            canonicalize_best_effort(&config.workspace_dir),
            canonicalize_best_effort(&config.conv_scratchpad_dir()),
            canonicalize_best_effort(&config.project_scratchpad_dir()),
            canonicalize_best_effort(Path::new("/tmp")),
            canonicalize_best_effort(Path::new("/private/tmp")),
        ];
        let mut allowed_build_write_roots = vec![
            canonicalize_best_effort(&config.conv_scratchpad_dir()),
            canonicalize_best_effort(&config.project_scratchpad_dir()),
            canonicalize_best_effort(Path::new("/tmp")),
            canonicalize_best_effort(Path::new("/private/tmp")),
        ];
        if probe_run_handler.is_some() {
            allowed_build_write_roots.push(canonicalize_best_effort(&config.adapters_dir()));
            allowed_build_write_roots.push(canonicalize_best_effort(&config.workspace_dir));
        }
        let state = Arc::new(BridgeState {
            token: token.clone(),
            workspace_dir: config.workspace_dir.clone(),
            cache_bin_dir: config.cache_dir.join("probe_bins"),
            allowed_probe_roots,
            allowed_build_write_roots,
            ext,
            probe_run_handler,
        });
        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let st = Arc::clone(&state);
                tokio::spawn(async move {
                    let _ = handle_conn(stream, st).await;
                });
            }
        });
        Ok(Self { addr, token, task })
    }

    pub fn addr_string(&self) -> String {
        self.addr.to_string()
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn token(&self) -> &str {
        &self.token
    }
}

impl Drop for AgentBridge {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn generate_session_token() -> String {
    let mut seed = [0u8; 32];
    #[cfg(unix)]
    let filled = {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut seed))
            .is_ok()
    };
    #[cfg(not(unix))]
    let filled = false;
    if !filled {
        for chunk in seed.as_chunks_mut::<8>().0 {
            *chunk = fastrand::u64(..).to_le_bytes();
        }
    }
    blake3::hash(&seed).to_hex().to_string()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn handle_conn(mut stream: TcpStream, state: Arc<BridgeState>) -> Result<()> {
    let (read_half, mut write_half) = stream.split();
    let mut reader = BufReader::new(read_half.take(MAX_BRIDGE_LINE_BYTES));
    let mut line = String::new();
    let n = reader.read_line(&mut line).await?;
    if n == 0 {
        return Ok(());
    }
    let resp = match serde_json::from_str::<BridgeEnvelope>(line.trim()) {
        Err(e) => BridgeResponse {
            ok: false,
            output: format!("invalid bridge request: {e}"),
        },
        Ok(env) if !constant_time_eq(env.token.as_bytes(), state.token.as_bytes()) => {
            BridgeResponse {
                ok: false,
                output: "unauthorized bridge token".into(),
            }
        }
        Ok(env) => dispatch_op(&state, env.op).await,
    };
    let mut out = serde_json::to_string(&resp)?;
    out.push('\n');
    write_half.write_all(out.as_bytes()).await?;
    write_half.shutdown().await?;
    Ok(())
}

async fn dispatch_op(state: &BridgeState, op: BridgeOp) -> BridgeResponse {
    match op {
        BridgeOp::ProbeCheck {
            probe_path,
            req_id,
            check_input_json,
        } => {
            let resolved = if probe_path.is_absolute() {
                probe_path
            } else {
                state.workspace_dir.join(&probe_path)
            };
            let canon = match std::fs::canonicalize(&resolved) {
                Ok(p) => p,
                Err(e) => {
                    return BridgeResponse {
                        ok: false,
                        output: format!("probe file not found ({}): {e}", resolved.display()),
                    };
                }
            };
            if !state
                .allowed_probe_roots
                .iter()
                .any(|root| canon.starts_with(root))
            {
                return BridgeResponse {
                    ok: false,
                    output: format!(
                        "probe path {} is outside allowed workspace/probes/scratchpad roots",
                        canon.display()
                    ),
                };
            }
            let ws = state.workspace_dir.clone();
            let cdir = state.cache_bin_dir.clone();
            match check_probe_locally(&canon, &ws, &cdir, req_id.as_deref(), check_input_json.as_deref()).await {
                Ok(out) => BridgeResponse { ok: true, output: out },
                Err(e) => BridgeResponse { ok: false, output: format!("{e:#}") },
            }
        }
        BridgeOp::ProbeRun { probe_filter, json } => {
            let Some(handler) = &state.probe_run_handler else {
                return BridgeResponse {
                    ok: false,
                    output: "`mochi probe run` is only available to Executor sessions.".into(),
                };
            };
            match handler(probe_filter, json).await {
                Ok(out) => BridgeResponse { ok: true, output: out },
                Err(e) => BridgeResponse { ok: false, output: format!("{e:#}") },
            }
        }
        BridgeOp::RustBuild { src_path, out_path } => {
            let res_src = if src_path.is_absolute() {
                src_path
            } else {
                state.workspace_dir.join(&src_path)
            };
            let canon_src = match std::fs::canonicalize(&res_src) {
                Ok(p) => p,
                Err(e) => {
                    return BridgeResponse {
                        ok: false,
                        output: format!("source file not found ({}): {e}", res_src.display()),
                    };
                }
            };
            if !state.allowed_probe_roots.iter().any(|r| canon_src.starts_with(r)) {
                return BridgeResponse {
                    ok: false,
                    output: format!("source path {} is outside allowed readable roots", canon_src.display()),
                };
            }
            let res_out = if out_path.is_absolute() {
                out_path
            } else {
                state.workspace_dir.join(&out_path)
            };
            if res_out.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return BridgeResponse {
                    ok: false,
                    output: "output path must not contain `..` traversal components".into(),
                };
            }
            let canon_out = canonicalize_best_effort(&res_out);
            if !state.allowed_build_write_roots.iter().any(|r| canon_out.starts_with(r)) {
                return BridgeResponse {
                    ok: false,
                    output: format!("output path {} is outside allowed writable roots for this agent", canon_out.display()),
                };
            }
            if let Some(parent) = res_out.parent()
                && !parent.exists()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                return BridgeResponse {
                    ok: false,
                    output: format!("create output parent dir {}: {e}", parent.display()),
                };
            }
            let Some(out_parent) = res_out.parent().and_then(|p| std::fs::canonicalize(p).ok()) else {
                return BridgeResponse {
                    ok: false,
                    output: format!("invalid output parent directory for {}", res_out.display()),
                };
            };
            if !state.allowed_build_write_roots.iter().any(|r| out_parent.starts_with(r)) {
                return BridgeResponse {
                    ok: false,
                    output: format!("output parent {} escapes allowed writable roots", out_parent.display()),
                };
            }
            let Some(file_name) = res_out.file_name() else {
                return BridgeResponse {
                    ok: false,
                    output: "output path must include a filename".into(),
                };
            };
            let safe_out = out_parent.join(file_name);
            match build_rust_binary_locally(&canon_src, &safe_out, &state.cache_bin_dir).await {
                Ok(out) => BridgeResponse { ok: true, output: out },
                Err(e) => BridgeResponse { ok: false, output: format!("{e:#}") },
            }
        }
        BridgeOp::SkillRead { name, file } => {
            let Some(ext) = &state.ext else {
                return BridgeResponse {
                    ok: false,
                    output: "Skills are not configured for this agent.".into(),
                };
            };
            let args = serde_json::json!({ "name": name, "file": file.unwrap_or_default() }).to_string();
            match ext.try_handle_call("read_skill", &args).await {
                Some(out) => BridgeResponse {
                    ok: !out.starts_with("Error:"),
                    output: out,
                },
                None => BridgeResponse {
                    ok: false,
                    output: "skill read failed".into(),
                },
            }
        }
        BridgeOp::ExtSearch { queries } => {
            let Some(ext) = &state.ext else {
                return BridgeResponse {
                    ok: false,
                    output: "Extensions are not configured for this agent.".into(),
                };
            };
            let args = serde_json::json!({ "queries": queries }).to_string();
            match ext.try_handle_call("search_extensions", &args).await {
                Some(out) => BridgeResponse { ok: true, output: out },
                None => BridgeResponse {
                    ok: false,
                    output: "extension search failed".into(),
                },
            }
        }
        BridgeOp::McpCall { server, tool, arguments } => {
            let Some(ext) = &state.ext else {
                return BridgeResponse {
                    ok: false,
                    output: "MCP is not configured for this agent.".into(),
                };
            };
            let args = serde_json::json!({
                "server": server,
                "tool": tool,
                "arguments_json": arguments.to_string(),
            })
            .to_string();
            match ext.try_handle_call("mcp_call", &args).await {
                Some(out) => BridgeResponse {
                    ok: !out.starts_with("Error:") && !out.starts_with("Error "),
                    output: out,
                },
                None => BridgeResponse {
                    ok: false,
                    output: "mcp_call failed".into(),
                },
            }
        }
        BridgeOp::McpReadResource { server, uri } => {
            let Some(ext) = &state.ext else {
                return BridgeResponse {
                    ok: false,
                    output: "MCP is not configured for this agent.".into(),
                };
            };
            let args = serde_json::json!({ "server": server, "uri": uri }).to_string();
            match ext.try_handle_call("mcp_read_resource", &args).await {
                Some(out) => BridgeResponse {
                    ok: !out.starts_with("Error:") && !out.starts_with("Error "),
                    output: out,
                },
                None => BridgeResponse {
                    ok: false,
                    output: "mcp_read_resource failed".into(),
                },
            }
        }
    }
}

/// Compiles a single-file Rust source (supporting `//! @deps:` crates.io dependencies) via
/// Mochi's warm shared Cargo pool and atomically writes an executable binary to `out_path`.
pub async fn build_rust_binary_locally(
    src_path: &Path,
    out_path: &Path,
    cache_bin_dir: &Path,
) -> Result<String> {
    if out_path.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        bail!("refusing to overwrite symlink at {}", out_path.display());
    }
    let src_c = src_path.to_path_buf();
    let cache_c = cache_bin_dir.to_path_buf();
    let (bin_path, hash) = tokio::task::spawn_blocking(move || compile_rust_probe(&src_c, &cache_c))
        .await
        .context("rust build task panicked")??;
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", out_path.display()))?;
    }
    let parent = out_path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("create temp binary in {}", parent.display()))?;
    let mut src_file = std::fs::File::open(&bin_path)
        .with_context(|| format!("open compiled binary {}", bin_path.display()))?;
    std::io::copy(&mut src_file, &mut tmp)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file().set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    tmp.persist(out_path)
        .map_err(|e| anyhow!("persist executable to {}: {}", out_path.display(), e.error))?;
    Ok(format!("ok: compiled {} (hash {})", out_path.display(), &hash[..hash.len().min(12)]))
}

/// Compiles a Rust Probe via Mochi's single unified `cargo` pipeline, validates its `//!` metadata
/// headers and `--describe` output, and optionally executes `--check <req_id>` against JSON input.
pub async fn check_probe_locally(
    probe_path: &Path,
    workspace_dir: &Path,
    cache_bin_dir: &Path,
    req_id: Option<&str>,
    check_input_json: Option<&str>,
) -> Result<String> {
    let src = std::fs::read_to_string(probe_path)
        .with_context(|| format!("read {}", probe_path.display()))?;
    let stem = probe_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("probe");
    let (reqs, meta_errs) = parse_probe_metadata_comments(&src, stem);
    if !meta_errs.is_empty() {
        bail!("Metadata header errors:\n- {}", meta_errs.join("\n- "));
    }

    let p_clone = probe_path.to_path_buf();
    let ws_clone = workspace_dir.to_path_buf();
    let cache_clone = cache_bin_dir.to_path_buf();
    let (bin_path, hash, spec) = tokio::task::spawn_blocking(move || -> Result<_> {
        let (bin, hash) = compile_rust_probe(&p_clone, &cache_clone)?;
        let spec = load_rust_probe(&p_clone, &ws_clone, &cache_clone)?;
        Ok((bin, hash, spec))
    })
    .await
    .context("probe check panicked")??;

    let req_ids: Vec<&str> = spec.requests.iter().map(|r| r.id.as_str()).collect();
    if let Some(rid) = req_id {
        if !req_ids.contains(&rid) {
            bail!(
                "request id `{rid}` not found in `--describe` (available: [{}])",
                req_ids.join(", ")
            );
        }
        let raw_json = check_input_json.unwrap_or("{}");
        let parsed: Value = serde_json::from_str(raw_json)
            .with_context(|| format!("invalid JSON for `--check {rid}` input"))?;
        let (passed, detail) = run_rust_check(&bin_path, rid, &parsed, 30_000).await?;
        let status = if passed { "PASS" } else { "FAIL" };
        let mut msg = format!(
            "check {rid}: {status} (hash {})",
            &hash[..12]
        );
        if !detail.trim().is_empty() {
            msg.push_str(&format!("\n{}", detail.trim()));
        }
        if !passed {
            bail!("{msg}");
        }
        return Ok(msg);
    }

    let purity_errs = validate_rust_probe_purity(&bin_path, &spec).await?;
    if !purity_errs.is_empty() {
        bail!(
            "Probe purity/safety check failed for {}:\n- {}",
            probe_path.display(),
            purity_errs.join("\n- ")
        );
    }

    Ok(format!(
        "ok: compiled {} (hash {}, {} metadata req(s), {} describe request(s): [{}])",
        probe_path.display(),
        &hash[..12],
        reqs.len(),
        req_ids.len(),
        req_ids.join(", ")
    ))
}

/// Returns `(addr, token)` if the current process is running inside a sandboxed agent with a live bridge.
pub fn bridge_env() -> Option<(String, String)> {
    let addr = std::env::var(BRIDGE_ADDR_ENV).ok()?;
    let token = std::env::var(BRIDGE_TOKEN_ENV).ok()?;
    if addr.trim().is_empty() || token.trim().is_empty() {
        return None;
    }
    Some((addr, token))
}

/// Sends a single authenticated request to the active session loopback bridge.
pub async fn call_bridge(addr: &str, token: &str, op: BridgeOp) -> Result<BridgeResponse> {
    let mut stream = TcpStream::connect(addr)
        .await
        .with_context(|| format!("connect to Mochi session bridge at {addr}"))?;
    let mut payload = serde_json::to_string(&BridgeEnvelope {
        token: token.to_string(),
        op,
    })?;
    payload.push('\n');
    stream.write_all(payload.as_bytes()).await?;
    stream.shutdown().await?;

    let mut reader = BufReader::new(stream.take(MAX_BRIDGE_LINE_BYTES));
    let mut line = String::new();
    let n = reader.read_line(&mut line).await?;
    if n == 0 {
        return Err(anyhow!("Mochi session bridge closed connection without response"));
    }
    serde_json::from_str::<BridgeResponse>(line.trim()).context("decode bridge response")
}
