use crate::ledger::probe_header_stake;
use crate::probe::{DEFAULT_STAKE, ProbeSpec};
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
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tempfile::NamedTempFile;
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
    if !deps.is_empty() {
        return compile_probe_with_deps(rs_path, cache_bin_dir, &deps);
    }
    let source_hash = blake3::hash(&bytes).to_hex().to_string();
    let short_hash = &source_hash[..12];
    let stem = rs_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
    fs::create_dir_all(cache_bin_dir)?;
    let bin_path = cache_bin_dir.join(format!("{stem}-{short_hash}"));
    if bin_path.exists() {
        return Ok((bin_path, source_hash));
    }

    let tmp = NamedTempFile::new_in(cache_bin_dir)
        .with_context(|| format!("create temp output in {}", cache_bin_dir.display()))?;
    let tmp_path = tmp.path().to_path_buf();
    let mut cmd = StdCommand::new("rustc");
    cmd.args(["--edition", "2024", "-C", "opt-level=0", "-C", "debuginfo=0"]);
    if let Some(linker) = fallback_c_linker() {
        cmd.args(["-C", &format!("linker={linker}")]);
    }
    let out = cmd
        .arg(rs_path)
        .arg("-o")
        .arg(&tmp_path)
        .output()
        .with_context(|| format!("spawn rustc for probe {}", rs_path.display()))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("rustc failed on {}:\n{stderr}", rs_path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755));
    }
    tmp.persist(&bin_path).map_err(|e| anyhow!("persist probe binary {}: {}", bin_path.display(), e.error))?;
    Ok((bin_path, source_hash))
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
    let (bin_path, source_hash) = compile_rust_probe(rs_path, cache_bin_dir)?;
    let (ok, stdout, stderr) = run_describe_bounded(&bin_path, workspace)?;
    if !ok {
        let err = String::from_utf8_lossy(&stderr);
        return Err(anyhow!("probe `--describe` failed for {}: {err}", rs_path.display()));
    }
    let mut spec: ProbeSpec = serde_json::from_slice(&stdout)
        .with_context(|| format!("parse `--describe` JSON from {}", rs_path.display()))?;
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

pub fn discover_adapter(workspace: &Path, probe_name: &str) -> Vec<String> {
    discover_adapter_in(None, workspace, probe_name)
}

pub fn discover_adapter_in(adapters_dir: Option<&Path>, workspace: &Path, probe_name: &str) -> Vec<String> {
    let exact_dir = workspace.join("adapters");
    let stem_alt = format!("adapter_{probe_name}");
    let found = adapters_dir.and_then(|d| find_matching_file(d, probe_name))
        .or_else(|| find_matching_file(&exact_dir, probe_name))
        .or_else(|| find_matching_file(workspace, &stem_alt))
        .or_else(|| find_matching_file(workspace, "adapter"));
    found.map(|p| adapter_launch_cmd(&p)).unwrap_or_default()
}

fn find_matching_file(dir: &Path, expected_stem: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with('.') { return false; }
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(ext, "pyc" | "pyo" | "o" | "obj" | "map" | "tmp" | "bak" | "md" | "txt") { return false; }
            name == expected_stem || p.file_stem().and_then(|s| s.to_str()) == Some(expected_stem)
        })
        .collect();
    matches.sort();
    if let Some(pos) = matches.iter().position(|p| is_executable(p)) {
        return Some(matches.swap_remove(pos));
    }
    matches.into_iter().next()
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

pub(crate) fn adapter_launch_cmd(path: &Path) -> Vec<String> {
    let s = path.display().to_string();
    if is_executable(path) {
        return vec![s];
    }
    if let Some(mut cmd) = parse_shebang(path) {
        cmd.push(s);
        return cmd;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some("py") => vec!["python3".into(), "-u".into(), s],
        Some("sh" | "bash") => vec!["bash".into(), s],
        Some("zsh") => vec!["zsh".into(), s],
        Some("js" | "mjs" | "cjs") => vec!["node".into(), s],
        Some("ts" | "mts") => ts_runner_cmd(s),
        Some("rb") => vec!["ruby".into(), s],
        Some("pl") => vec!["perl".into(), s],
        Some("php") => vec!["php".into(), s],
        Some("lua") => vec!["lua".into(), s],
        Some("go") => vec!["go".into(), "run".into(), s],
        _ => vec![s],
    }
}

fn ts_runner_cmd(script: String) -> Vec<String> {
    static TS_RUNNER: OnceLock<&'static str> = OnceLock::new();
    match *TS_RUNNER.get_or_init(|| {
        if which::which("bun").is_ok() { "bun" }
        else if which::which("tsx").is_ok() { "tsx" }
        else { "node" }
    }) {
        "bun" => vec!["bun".into(), "run".into(), script],
        "tsx" => vec!["tsx".into(), script],
        _ => vec!["node".into(), "--experimental-strip-types".into(), script],
    }
}

/// Returns adapter paths that must remain read-only for Specifier (`<adapters_dir>`, `workspace/adapters/`, and top-level `adapter*`).
pub fn readonly_adapter_paths(workspace: &Path) -> Vec<PathBuf> { readonly_adapter_paths_in(None, workspace) }

pub fn readonly_adapter_paths_in(adapters_dir: Option<&Path>, workspace: &Path) -> Vec<PathBuf> {
    let mut paths = vec![workspace.join("adapters")];
    if let Some(ad) = adapters_dir { paths.push(ad.to_path_buf()); }
    if let Ok(entries) = fs::read_dir(workspace) {
        for p in entries.flatten().map(|e| e.path()) {
            if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == "adapter" || n.starts_with("adapter.") || n.starts_with("adapter_")) {
                paths.push(p);
            }
        }
    }
    paths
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
    let mut wrap = CommandWrap::with_new(binary, |cmd| {
        cmd.args(["--check", request_id])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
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
    let msg = String::from_utf8_lossy(if stdout.is_empty() { &stderr } else { &stdout }).trim().to_string();
    let summary = if msg.is_empty() {
        format!("rust check `{request_id}` exited {}", status.code().unwrap_or(-1))
    } else {
        msg
    };
    Ok((status.success(), summary))
}
