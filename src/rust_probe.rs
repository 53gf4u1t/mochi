use crate::ledger::{probe_header_constraints, probe_header_stake};
use crate::probe::{CheckKind, DEFAULT_STAKE, ProbeSpec};
use crate::probe_crates::{compile_probe_with_deps, parse_probe_deps};
use anyhow::{Context, Result, anyhow};
use process_wrap::tokio::{CommandWrap, KillOnDrop};
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

const MAX_PROBE_IO_BYTES: usize = 256 * 1024;
const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Returns a fallback C linker (`gcc` or `clang`) on Unix when `cc` is absent from `PATH`.
pub(crate) fn fallback_c_linker() -> Option<&'static str> {
    #[cfg(unix)]
    {
        let has = |bin: &str| {
            std::env::var_os("PATH")
                .map(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
                .unwrap_or(false)
        };
        if has("cc") {
            return None;
        }
        if has("gcc") {
            return Some("gcc");
        }
        if has("clang") {
            return Some("clang");
        }
        None
    }
    #[cfg(not(unix))]
    {
        None
    }
}

pub fn compile_rust_probe(rs_path: &Path, cache_bin_dir: &Path) -> Result<(PathBuf, String)> {
    let bytes = fs::read(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let deps = parse_probe_deps(&String::from_utf8_lossy(&bytes))?;
    compile_probe_with_deps(rs_path, cache_bin_dir, &deps)
}

fn run_describe_bounded(bin_path: &Path, workspace: &Path) -> Result<(bool, Vec<u8>, Vec<u8>)> {
    let mut child = StdCommand::new(bin_path)
        .arg("--describe")
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn `{} --describe`", bin_path.display()))?;

    let mut out_pipe = child.stdout.take().expect("piped stdout");
    let mut err_pipe = child.stderr.take().expect("piped stderr");
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut out_pipe).take(MAX_PROBE_IO_BYTES as u64).read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut err_pipe).take(MAX_PROBE_IO_BYTES as u64).read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + DESCRIBE_TIMEOUT;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(anyhow!("probe `--describe` timed out after {}s for {}", DESCRIBE_TIMEOUT.as_secs(), bin_path.display()));
        }
        std::thread::sleep(Duration::from_millis(15));
    };
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok((status.success(), stdout, stderr))
}

pub fn load_rust_probe(rs_path: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<ProbeSpec> {
    if rs_path.extension().and_then(|e| e.to_str()) != Some("rs") {
        return Err(anyhow!("Probes must be Rust (.rs) modules, got {}", rs_path.display()));
    }
    let src = fs::read_to_string(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let default_stake = probe_header_stake(&src).unwrap_or(DEFAULT_STAKE);
    let header_constraints = probe_header_constraints(&src);
    let (bin_path, source_hash) = compile_rust_probe(rs_path, cache_bin_dir)?;
    let (ok, stdout, stderr) = run_describe_bounded(&bin_path, workspace)?;
    if !ok {
        let err = String::from_utf8_lossy(&stderr);
        return Err(anyhow!("probe `--describe` failed for {}: {err}", rs_path.display()));
    }
    let mut spec: ProbeSpec = serde_json::from_slice(&stdout)
        .with_context(|| format!("parse `--describe` JSON from {}", rs_path.display()))?;
    for c in header_constraints {
        if !spec.constraints.iter().any(|x| x.eq_ignore_ascii_case(&c)) {
            spec.constraints.push(c);
        }
    }
    for req in &mut spec.requests {
        if req.stake == 0 {
            req.stake = default_stake;
        } else if req.stake > 10 {
            return Err(anyhow!("probe '{}' request '{}' has invalid stake {} (expected 1..=10)", spec.name, req.id, req.stake));
        }
    }
    spec.probe_binary = Some(bin_path);
    spec.probe_source_hash = Some(source_hash);
    Ok(spec)
}

/// Async-safe wrapper that runs `rustc`/`cargo` and `--describe` on Tokio's blocking thread pool.
pub async fn load_rust_probe_async(rs_path: PathBuf, workspace: PathBuf, cache_bin_dir: PathBuf) -> Result<ProbeSpec> {
    tokio::task::spawn_blocking(move || load_rust_probe(&rs_path, &workspace, &cache_bin_dir))
        .await
        .context("probe compile task panicked")?
}

pub fn discover_probes_in_dir(probes_dir: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<Vec<(PathBuf, ProbeSpec)>> {
    if !probes_dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(probes_dir)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            files.push(p);
        }
    }
    files.sort();
    let mut out = Vec::with_capacity(files.len());
    for p in files {
        out.push((p.clone(), load_rust_probe(&p, workspace, cache_bin_dir)?));
    }
    Ok(out)
}

/// Resolves the canonical Adapter file for `probe_name` inside `adapters_dir` (or
/// `<workspace>/adapters` when standalone). Checks the exact path `<dir>/<probe_name>` first,
/// then any launchable (executable or `#!` shebang) file in `<dir>` whose stem matches
/// `probe_name`—with zero hardcoded language lists or extension denylists.
pub fn discover_adapter_path(
    adapters_dir: Option<&Path>,
    workspace: &Path,
    probe_name: &str,
) -> Option<PathBuf> {
    let ws_adapters = workspace.join("adapters");
    let dir = adapters_dir.unwrap_or(&ws_adapters);
    let exact = dir.join(probe_name);
    if exact.is_file() {
        return Some(exact);
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && !p.file_name().and_then(|s| s.to_str()).unwrap_or("").starts_with('.')
                && p.file_stem().and_then(|s| s.to_str()) == Some(probe_name)
                && (is_executable(p) || parse_shebang(p).is_some())
        })
        .collect();
    matches.sort();
    if let Some(pos) = matches.iter().position(|p| is_executable(p)) {
        return Some(matches.swap_remove(pos));
    }
    matches.into_iter().next()
}

/// Discovers and builds the OS-native launch command for `probe_name`'s Adapter.
/// Fails closed when the Adapter is missing or neither executable nor a `#!` script.
pub fn discover_adapter_in(
    adapters_dir: Option<&Path>,
    workspace: &Path,
    probe_name: &str,
) -> Result<Vec<String>> {
    let ws_adapters = workspace.join("adapters");
    let dir = adapters_dir.unwrap_or(&ws_adapters);
    let expected = dir.join(probe_name);
    let Some(path) = discover_adapter_path(adapters_dir, workspace, probe_name) else {
        return Err(anyhow!(
            "Probe '{probe_name}' has no executable Adapter at '{}'. Place a compiled binary (`mochi rust build <src.rs> -o {}`) or `#!` script there.",
            expected.display(),
            expected.display()
        ));
    };
    adapter_launch_cmd(&path)
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path).map(|m| m.permissions().mode() & 0o111 != 0).unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        matches!(path.extension().and_then(|e| e.to_str()), Some("exe" | "bat" | "cmd"))
    }
}

/// Reads at most 512 bytes of line 1 and parses the shebang with `shlex::split`.
fn parse_shebang(path: &Path) -> Option<Vec<String>> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file.take(512));
    let mut first = String::new();
    reader.read_line(&mut first).ok()?;
    let rest = first.trim().strip_prefix("#!")?.trim();
    let parts = shlex::split(rest)?;
    (!parts.is_empty()).then_some(parts)
}

/// Universal OS-native Adapter launch contract (zero hardcoded language tables):
/// 1. Executable file (`chmod +x` on Unix, `.exe`/`.bat`/`.cmd` on Windows) -> run directly.
/// 2. Any script starting with `#!<interpreter>` -> run via declared interpreter.
/// 3. Anything else -> fail closed with an actionable diagnostic.
pub fn adapter_launch_cmd(path: &Path) -> Result<Vec<String>> {
    let s = path.display().to_string();
    if is_executable(path) {
        return Ok(vec![s]);
    }
    if let Some(mut cmd) = parse_shebang(path) {
        cmd.push(s);
        return Ok(cmd);
    }
    Err(anyhow!(
        "Adapter '{}' is not executable and has no `#!` shebang. Either `chmod +x` a compiled binary (`mochi rust build <src.rs> -o {}`) or start line 1 with `#!<interpreter>`.",
        path.display(),
        path.display()
    ))
}

/// Returns the canonical adapter directory that must remain read-only for Specifier.
pub fn readonly_adapter_paths_in(adapters_dir: Option<&Path>, workspace: &Path) -> Vec<PathBuf> {
    vec![
        adapters_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| workspace.join("adapters")),
    ]
}

async fn read_capped_async<R: AsyncRead + Unpin>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&chunk[..take]);
                }
            }
        }
    }
    out
}

pub async fn run_rust_check(binary: &Path, request_id: &str, adapter_output: &Value, timeout_ms: u64) -> Result<(bool, String)> {
    // Isolate pure `--check` execution in a fresh empty temp dir with workspace env vars stripped
    // so Rust probes cannot accidentally rely on CWD or `MOCHI_*` workspace paths.
    let isolated_cwd = tempfile::tempdir().context("create isolated temp dir for rust check")?;
    let mut wrap = CommandWrap::with_new(binary, |cmd| {
        cmd.args(["--check", request_id])
            .current_dir(isolated_cwd.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, _) in std::env::vars_os() {
            if k.to_string_lossy().starts_with("MOCHI_") {
                cmd.env_remove(k);
            }
        }
    });
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);
    let mut child = wrap.spawn().with_context(|| format!("spawn probe check `{}`", binary.display()))?;

    let payload = serde_json::to_vec(adapter_output)?;
    if let Some(mut stdin) = child.stdin().take() {
        let _ = stdin.write_all(&payload).await;
    }
    let out_rx = child.stdout().take().expect("piped stdout");
    let err_rx = child.stderr().take().expect("piped stderr");

    let run_fut = async {
        let (stdout, stderr, status) = tokio::join!(
            read_capped_async(out_rx, MAX_PROBE_IO_BYTES),
            read_capped_async(err_rx, MAX_PROBE_IO_BYTES),
            child.wait(),
        );
        Ok::<_, anyhow::Error>((status?, stdout, stderr))
    };

    let (status, stdout, stderr) = match tokio::time::timeout(Duration::from_millis(timeout_ms.max(50)), run_fut).await {
        Ok(res) => res?,
        Err(_) => {
            let _ = Box::into_pin(child.kill()).await;
            return Err(anyhow!("rust probe check `{request_id}` timed out after {timeout_ms}ms"));
        }
    };
    let out_s = String::from_utf8_lossy(&stdout).trim().to_string();
    let err_s = String::from_utf8_lossy(&stderr).trim().to_string();
    let msg = if status.success() {
        if out_s.is_empty() { err_s } else { out_s }
    } else if err_s.is_empty() {
        out_s
    } else if out_s.is_empty() {
        err_s
    } else {
        format!("{err_s}\n{out_s}")
    };
    let summary = if msg.is_empty() {
        format!("rust check `{request_id}` exited {}", status.code().unwrap_or(-1))
    } else {
        msg
    };
    Ok((status.success(), summary))
}

/// Mechanical Stage-1 purity & panic gate for every `RustCheck` request in a Probe:
/// - `spec.name` and `spec.requests` must be non-empty.
/// - Every `RustCheck` MUST reject empty `{}` and bogus `{"__mochi_invalid_probe_input__": true}`
///   JSON cleanly (non-zero exit) without panicking (`panicked at`), proving `--check` validates
///   real Adapter JSON from stdin rather than passing vacuously or crashing on missing fields.
pub async fn validate_rust_probe_purity(binary: &Path, spec: &ProbeSpec) -> Result<Vec<String>> {
    let mut errs = Vec::new();
    if spec.name.trim().is_empty() {
        errs.push("`--describe` returned an empty `name`.".into());
    }
    if spec.requests.is_empty() {
        errs.push("`--describe` returned zero `requests`.".into());
        return Ok(errs);
    }
    let sentinel_inputs: [(&str, Value); 2] = [
        ("empty `{}`", serde_json::json!({})),
        ("bogus `{\"__mochi_invalid_probe_input__\":true}`", serde_json::json!({"__mochi_invalid_probe_input__": true})),
    ];
    for req in &spec.requests {
        if !matches!(req.check, CheckKind::RustCheck) {
            continue;
        }
        for (label, input) in &sentinel_inputs {
            match run_rust_check(binary, &req.id, input, 5_000).await {
                Ok((true, _)) => {
                    errs.push(format!(
                        "RustCheck `{}` exited 0 on {label} — `--check` must validate real Adapter JSON fields from stdin rather than ignoring stdin or passing vacuously.",
                        req.id
                    ));
                    break;
                }
                Ok((false, msg)) if msg.contains("panicked at") => {
                    let preview: String = msg.chars().take(180).collect();
                    errs.push(format!(
                        "RustCheck `{}` panicked on {label} ({preview}). Parse missing/malformed Adapter JSON safely without `.unwrap()` and exit 1 with a clear stderr message.",
                        req.id
                    ));
                    break;
                }
                Ok((false, _)) => {}
                Err(e) => {
                    errs.push(format!("RustCheck `{}` failed to run on {label}: {e:#}", req.id));
                    break;
                }
            }
        }
    }
    Ok(errs)
}
