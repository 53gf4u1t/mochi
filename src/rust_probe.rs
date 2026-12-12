use crate::ledger::probe_header_stake;
use crate::probe::{DEFAULT_STAKE, ProbeSpec};
use crate::probe_crates::{compile_probe_with_deps, parse_probe_deps};
use anyhow::{Context, Result, anyhow};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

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

    let tmp_bin = cache_bin_dir.join(format!("{stem}-{short_hash}.tmp.{}", std::process::id()));
    let out = StdCommand::new("rustc")
        .args(["--edition", "2024", "-C", "opt-level=0", "-C", "debuginfo=0"])
        .arg(rs_path)
        .arg("-o")
        .arg(&tmp_bin)
        .output()
        .with_context(|| format!("spawn rustc for probe {}", rs_path.display()))?;

    if !out.status.success() {
        let _ = fs::remove_file(&tmp_bin);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("rustc failed on {}:\n{stderr}", rs_path.display()));
    }
    fs::rename(&tmp_bin, &bin_path)?;
    Ok((bin_path, source_hash))
}

pub fn load_rust_probe(rs_path: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<ProbeSpec> {
    if rs_path.extension().and_then(|e| e.to_str()) != Some("rs") {
        return Err(anyhow!("Probes must be Rust (.rs) modules, got {}", rs_path.display()));
    }
    let src = fs::read_to_string(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let default_stake = probe_header_stake(&src).unwrap_or(DEFAULT_STAKE);
    let (bin_path, source_hash) = compile_rust_probe(rs_path, cache_bin_dir)?;
    let out = StdCommand::new(&bin_path)
        .arg("--describe")
        .current_dir(workspace)
        .output()
        .with_context(|| format!("run `{} --describe`", bin_path.display()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("probe `--describe` failed for {}: {err}", rs_path.display()));
    }
    let mut spec: ProbeSpec = serde_json::from_slice(&out.stdout)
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
    // Prefer an executable file (or exact stem match without extension) over interpreted scripts.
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

fn parse_shebang(path: &Path) -> Option<Vec<String>> {
    let raw = fs::read(path).ok()?;
    let first = raw.split(|&b| b == b'\n').next()?;
    let line = std::str::from_utf8(first).ok()?.trim();
    let rest = line.strip_prefix("#!")?.trim();
    let parts: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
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
    if StdCommand::new("bun").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success()) {
        return vec!["bun".into(), "run".into(), script];
    }
    vec!["npx".into(), "--yes".into(), "tsx".into(), script]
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

pub async fn run_rust_check(binary: &Path, request_id: &str, adapter_output: &Value, timeout_ms: u64) -> Result<(bool, String)> {
    let mut child = Command::new(binary)
        .args(["--check", request_id])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawn probe check `{}`", binary.display()))?;

    let payload = serde_json::to_vec(adapter_output)?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload).await;
    }

    let out = tokio::time::timeout(Duration::from_millis(timeout_ms.max(50)), child.wait_with_output())
        .await
        .map_err(|_| anyhow!("rust probe check `{request_id}` timed out after {timeout_ms}ms"))??;
    let msg = String::from_utf8_lossy(if out.stdout.is_empty() { &out.stderr } else { &out.stdout })
        .trim()
        .to_string();
    let summary = if msg.is_empty() {
        format!("rust check `{request_id}` exited {}", out.status.code().unwrap_or(-1))
    } else {
        msg
    };
    Ok((out.status.success(), summary))
}
