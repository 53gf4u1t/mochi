use crate::ledger::{probe_header_constraints, probe_header_stake, probe_header_summary_and_context};
use crate::probe::{CheckKind, DEFAULT_STAKE, ProbeSpec};
use crate::probe_crates::{compile_probe_with_deps_spill, parse_probe_deps, probe_crates_dir};
use crate::config::UserSettings;
use crate::tool_output::format_file_error;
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

pub(crate) fn fallback_c_linker() -> Option<&'static str> {
    #[cfg(unix)]
    {
        let has = |bin: &str| std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()));
        if has("cc") { None } else if has("gcc") { Some("gcc") } else if has("clang") { Some("clang") } else { None }
    }
    #[cfg(not(unix))]
    { None }
}

pub fn compile_rust_probe(rs_path: &Path, cache_bin_dir: &Path) -> Result<(PathBuf, String)> {
    compile_rust_probe_with_spill(rs_path, cache_bin_dir, None)
}
pub fn compile_rust_probe_with_spill(rs_path: &Path, cache_bin_dir: &Path, spill_dir: Option<&Path>) -> Result<(PathBuf, String)> {
    let bytes = fs::read(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let deps = parse_probe_deps(&String::from_utf8_lossy(&bytes))?;
    compile_probe_with_deps_spill(rs_path, cache_bin_dir, &probe_crates_dir(&UserSettings::data_dir()), &deps, spill_dir)
}

fn run_describe_bounded(bin_path: &Path, workspace: &Path) -> Result<(bool, Vec<u8>, Vec<u8>)> {
    let mut child = StdCommand::new(bin_path).arg("--describe").current_dir(workspace)
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().with_context(|| format!("spawn `{} --describe`", bin_path.display()))?;
    let spawn_reader = |mut p: Box<dyn Read + Send>| std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut p).take(MAX_PROBE_IO_BYTES as u64).read_to_end(&mut buf);
        buf
    });
    let out_h = spawn_reader(Box::new(child.stdout.take().expect("piped stdout")));
    let err_h = spawn_reader(Box::new(child.stderr.take().expect("piped stderr")));
    let deadline = Instant::now() + DESCRIBE_TIMEOUT;
    let status = loop {
        if let Some(st) = child.try_wait()? { break st; }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(anyhow!("probe `--describe` timed out after {}s for {}", DESCRIBE_TIMEOUT.as_secs(), bin_path.display()));
        }
        std::thread::sleep(Duration::from_millis(15));
    };
    Ok((status.success(), out_h.join().unwrap_or_default(), err_h.join().unwrap_or_default()))
}

pub fn load_rust_probe(rs_path: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<ProbeSpec> {
    load_rust_probe_with_spill(rs_path, workspace, cache_bin_dir, None)
}
pub fn load_rust_probe_with_spill(rs_path: &Path, workspace: &Path, cache_bin_dir: &Path, spill_dir: Option<&Path>) -> Result<ProbeSpec> {
    if rs_path.extension().and_then(|e| e.to_str()) != Some("rs") {
        return Err(anyhow!("Probes must be Rust (.rs) modules, got {}", rs_path.display()));
    }
    let src = fs::read_to_string(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let default_stake = probe_header_stake(&src).unwrap_or(DEFAULT_STAKE);
    let (header_summary, header_context) = probe_header_summary_and_context(&src);
    let header_constraints = probe_header_constraints(&src);
    let (bin_path, source_hash) = compile_rust_probe_with_spill(rs_path, cache_bin_dir, spill_dir)?;
    let (ok, stdout, stderr) = run_describe_bounded(&bin_path, workspace)?;
    if !ok { return Err(anyhow!("{}", format_file_error(rs_path, &format!("--describe failed: {}", String::from_utf8_lossy(&stderr).trim()), spill_dir, "probe_describe"))); }
    let mut spec: ProbeSpec = serde_json::from_slice(&stdout).with_context(|| format!("parse `--describe` JSON from {}", rs_path.display()))?;
    if spec.summary.is_none() { spec.summary = header_summary; }
    if spec.context.is_none() { spec.context = header_context; }
    for c in header_constraints {
        if !spec.constraints.iter().any(|x| x.eq_ignore_ascii_case(&c)) { spec.constraints.push(c); }
    }
    for req in &mut spec.requests {
        if req.stake == 0 { req.stake = default_stake; }
        else if req.stake > 10 { return Err(anyhow!("probe '{}' request '{}' has invalid stake {} (expected 1..=10)", spec.name, req.id, req.stake)); }
    }
    spec.probe_source_path = Some(rs_path.to_path_buf());
    spec.probe_binary = Some(bin_path);
    spec.probe_source_hash = Some(source_hash);
    Ok(spec)
}

pub async fn load_rust_probe_async(rs_path: PathBuf, workspace: PathBuf, cache_bin_dir: PathBuf) -> Result<ProbeSpec> {
    load_rust_probe_async_with_spill(rs_path, workspace, cache_bin_dir, None).await
}
pub async fn load_rust_probe_async_with_spill(rs_path: PathBuf, workspace: PathBuf, cache_bin_dir: PathBuf, spill_dir: Option<PathBuf>) -> Result<ProbeSpec> {
    tokio::task::spawn_blocking(move || load_rust_probe_with_spill(&rs_path, &workspace, &cache_bin_dir, spill_dir.as_deref())).await.context("probe compile task panicked")?
}

pub fn discover_probes_in_dir(probes_dir: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<Vec<(PathBuf, ProbeSpec)>> {
    if !probes_dir.exists() { return Ok(Vec::new()); }
    let mut files: Vec<PathBuf> = fs::read_dir(probes_dir)?.filter_map(|e| e.ok().map(|x| x.path())).filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs")).collect();
    files.sort();
    files.into_iter().map(|p| Ok((p.clone(), load_rust_probe(&p, workspace, cache_bin_dir)?))).collect()
}

pub fn discover_adapter_path(adapters_dir: Option<&Path>, workspace: &Path, probe_name: &str) -> Option<PathBuf> {
    let ws_adapters = workspace.join("adapters");
    let dir = adapters_dir.unwrap_or(&ws_adapters);
    let exact = dir.join(probe_name);
    if exact.is_file() { return Some(exact); }
    let mut matches: Vec<PathBuf> = fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| {
        p.is_file()
            && !p.file_name().and_then(|s| s.to_str()).unwrap_or("").starts_with('.')
            && p.file_stem().and_then(|s| s.to_str()) == Some(probe_name)
            && (is_executable(p) || parse_shebang(p).is_some())
    }).collect();
    matches.sort();
    if let Some(pos) = matches.iter().position(|p| is_executable(p)) { return Some(matches.swap_remove(pos)); }
    matches.into_iter().next()
}

pub fn discover_adapter_in(adapters_dir: Option<&Path>, workspace: &Path, probe_name: &str) -> Result<Vec<String>> {
    let ws_adapters = workspace.join("adapters");
    let expected = adapters_dir.unwrap_or(&ws_adapters).join(probe_name);
    let path = discover_adapter_path(adapters_dir, workspace, probe_name).ok_or_else(|| {
        anyhow!("Probe '{probe_name}' has no executable Adapter at '{}'. Place a compiled binary (`mochi rust build <src.rs> -o {}`) or `#!` script there.", expected.display(), expected.display())
    })?;
    adapter_launch_cmd(&path)
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::metadata(path).map(|m| m.permissions().mode() & 0o111 != 0).unwrap_or(false) }
    #[cfg(not(unix))]
    { matches!(path.extension().and_then(|e| e.to_str()), Some("exe" | "bat" | "cmd")) }
}

fn parse_shebang(path: &Path) -> Option<Vec<String>> {
    let mut first = String::new();
    BufReader::new(File::open(path).ok()?.take(512)).read_line(&mut first).ok()?;
    let parts = shlex::split(first.trim().strip_prefix("#!")?.trim())?;
    (!parts.is_empty()).then_some(parts)
}

pub fn adapter_launch_cmd(path: &Path) -> Result<Vec<String>> {
    let s = path.display().to_string();
    if is_executable(path) { return Ok(vec![s]); }
    if let Some(mut cmd) = parse_shebang(path) { cmd.push(s); return Ok(cmd); }
    Err(anyhow!("Adapter '{}' is not executable and has no `#!` shebang. Either `chmod +x` a compiled binary (`mochi rust build <src.rs> -o {}`) or start line 1 with `#!<interpreter>`.", path.display(), path.display()))
}

pub fn readonly_adapter_paths_in(adapters_dir: Option<&Path>, workspace: &Path) -> Vec<PathBuf> {
    vec![adapters_dir.map(Path::to_path_buf).unwrap_or_else(|| workspace.join("adapters"))]
}

async fn read_capped_async<R: AsyncRead + Unpin>(mut reader: R, cap: usize) -> Vec<u8> {
    let (mut out, mut chunk) = (Vec::new(), [0u8; 4096]);
    while let Ok(n) = reader.read(&mut chunk).await {
        if n == 0 { break; }
        if out.len() < cap { out.extend_from_slice(&chunk[..(cap - out.len()).min(n)]); }
    }
    out
}

pub async fn run_rust_check(binary: &Path, request_id: &str, adapter_output: &Value, timeout_ms: u64) -> Result<(bool, String)> {
    let isolated_cwd = tempfile::tempdir().context("create isolated temp dir for rust check")?;
    let mut wrap = CommandWrap::with_new(binary, |cmd| {
        cmd.args(["--check", request_id]).current_dir(isolated_cwd.path()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for (k, _) in std::env::vars_os() { if k.to_string_lossy().starts_with("MOCHI_") { cmd.env_remove(k); } }
    });
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);
    let mut child = wrap.spawn().with_context(|| format!("spawn probe check `{}`", binary.display()))?;
    if let Some(mut stdin) = child.stdin().take() { let _ = stdin.write_all(&serde_json::to_vec(adapter_output)?).await; }
    let (out_rx, err_rx) = (child.stdout().take().expect("piped stdout"), child.stderr().take().expect("piped stderr"));
    let run_fut = async {
        let (stdout, stderr, status) = tokio::join!(read_capped_async(out_rx, MAX_PROBE_IO_BYTES), read_capped_async(err_rx, MAX_PROBE_IO_BYTES), child.wait());
        Ok::<_, anyhow::Error>((status?, stdout, stderr))
    };
    let (status, stdout, stderr) = match tokio::time::timeout(Duration::from_millis(timeout_ms.max(50)), run_fut).await {
        Ok(res) => res?,
        Err(_) => { let _ = Box::into_pin(child.kill()).await; return Err(anyhow!("rust probe check `{request_id}` timed out after {timeout_ms}ms")); }
    };
    let (out_s, err_s) = (String::from_utf8_lossy(&stdout).trim().to_string(), String::from_utf8_lossy(&stderr).trim().to_string());
    let msg = if status.success() { if out_s.is_empty() { err_s } else { out_s } }
        else if err_s.is_empty() { out_s } else if out_s.is_empty() { err_s } else { format!("{err_s}\n{out_s}") };
    let summary = if msg.is_empty() { format!("rust check `{request_id}` exited {}", status.code().unwrap_or(-1)) } else { msg };
    Ok((status.success(), summary))
}

pub async fn validate_rust_probe_purity(binary: &Path, spec: &ProbeSpec) -> Result<Vec<String>> {
    let mut errs = Vec::new();
    if spec.name.trim().is_empty() { errs.push("`--describe` returned an empty `name`.".into()); }
    if spec.requests.is_empty() { errs.push("`--describe` returned zero `requests`.".into()); return Ok(errs); }
    let sentinels = [("empty `{}`", serde_json::json!({})), ("bogus `{\"__mochi_invalid_probe_input__\":true}`", serde_json::json!({"__mochi_invalid_probe_input__": true}))];
    for req in spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)) {
        for (label, input) in &sentinels {
            match run_rust_check(binary, &req.id, input, 5_000).await {
                Ok((true, _)) => { errs.push(format!("RustCheck `{}` exited 0 on {label} — `--check` must validate real Adapter JSON fields from stdin rather than ignoring stdin or passing vacuously.", req.id)); break; }
                Ok((false, msg)) if msg.contains("panicked at") => { errs.push(format!("RustCheck `{}` panicked on {label} ({}). Parse missing/malformed Adapter JSON safely without `.unwrap()` and exit 1 with a clear stderr message.", req.id, msg.chars().take(180).collect::<String>())); break; }
                Ok((false, _)) => {}
                Err(e) => { errs.push(format!("RustCheck `{}` failed to run on {label}: {e:#}", req.id)); break; }
            }
        }
    }
    Ok(errs)
}
