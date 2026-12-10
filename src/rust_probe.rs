use crate::probe::ProbeSpec;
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
        .args(["--edition", "2024", "-O"])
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
    spec.probe_binary = Some(bin_path);
    spec.probe_source_hash = Some(source_hash);
    if spec.adapter_cmd.is_empty() {
        spec.adapter_cmd = discover_adapter(workspace, &spec.name);
    }
    Ok(spec)
}

pub fn load_probe_spec(path: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<ProbeSpec> {
    if path.extension().and_then(|e| e.to_str()) == Some("rs") {
        return load_rust_probe(path, workspace, cache_bin_dir);
    }
    let raw = fs::read_to_string(path).with_context(|| format!("read probe spec {}", path.display()))?;
    let mut spec: ProbeSpec = serde_json::from_str(&raw).context("parse ProbeSpec JSON")?;
    if spec.adapter_cmd.is_empty() {
        spec.adapter_cmd = discover_adapter(workspace, &spec.name);
    }
    Ok(spec)
}

pub fn discover_probes_in_dir(probes_dir: &Path, workspace: &Path, cache_bin_dir: &Path) -> Result<Vec<(PathBuf, ProbeSpec)>> {
    if !probes_dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(probes_dir)? {
        let p = entry?.path();
        let ext = p.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("rs") | Some("json")) {
            files.push(p);
        }
    }
    files.sort();
    let mut out = Vec::with_capacity(files.len());
    for p in files {
        out.push((p.clone(), load_probe_spec(&p, workspace, cache_bin_dir)?));
    }
    Ok(out)
}

pub fn discover_adapter(workspace: &Path, probe_name: &str) -> Vec<String> {
    let candidates = [
        workspace.join("adapters").join(format!("{probe_name}.py")),
        workspace.join(format!("adapter_{probe_name}.py")),
        workspace.join("adapters").join(format!("{probe_name}.sh")),
        workspace.join("adapters").join(format!("{probe_name}.js")),
        workspace.join("adapters").join(probe_name),
        workspace.join("adapter.py"),
    ];
    for p in candidates {
        if !p.exists() {
            continue;
        }
        let s = p.display().to_string();
        return match p.extension().and_then(|e| e.to_str()) {
            Some("py") => vec!["python3".into(), "-u".into(), s],
            Some("sh") => vec!["bash".into(), s],
            Some("js") => vec!["node".into(), s],
            _ => vec![s],
        };
    }
    Vec::new()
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
