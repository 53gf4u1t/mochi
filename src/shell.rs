use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const BASH_HEAD_BYTES: usize = 4 * 1024;
const BASH_TAIL_BYTES: usize = 8 * 1024;
pub(crate) const MAX_BATCH_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String,
    pub timeout_ms: u64,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u128,
}

impl BashToolResult {
    pub fn format_compact(&self) -> String {
        let mut out = if self.timed_out {
            format!("BASH TIMEOUT ({}ms)", self.elapsed_ms)
        } else {
            format!(
                "BASH exit={} ({}ms)",
                self.exit_code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
                self.elapsed_ms
            )
        };
        let sout = self.stdout.trim_end();
        let serr = self.stderr.trim_end();
        if !sout.is_empty() {
            out.push_str("\nOUT:\n");
            out.push_str(sout);
        }
        if !serr.is_empty() {
            out.push_str("\nERR:\n");
            out.push_str(serr);
        }
        out
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BashBatchCmd {
    pub command: String,
    #[serde(default = "default_cmd_timeout")]
    pub timeout_sec: u64,
}

pub(crate) fn default_cmd_timeout() -> u64 {
    30
}

pub fn truncate_head_tail(input: &str, head_bytes: usize, tail_bytes: usize) -> String {
    if input.len() <= head_bytes + tail_bytes {
        return input.to_string();
    }
    let mut head_end = head_bytes.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = input.len().saturating_sub(tail_bytes);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if head_end >= tail_start {
        return input.to_string();
    }
    let dropped = tail_start - head_end;
    format!("{}\n... [truncated {dropped} bytes] ...\n{}", &input[..head_end], &input[tail_start..])
}

pub async fn run_bash_ms(
    workspace: impl AsRef<Path>,
    command: &str,
    timeout_ms: u64,
    max_timeout_sec: u64,
) -> Result<BashToolResult> {
    let clamped_ms = timeout_ms.clamp(50, max_timeout_sec.max(1).saturating_mul(1000));
    let started = Instant::now();
    let child = Command::new("bash")
        .arg("-c")
        .arg(command)
        .current_dir(workspace.as_ref())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawn bash command in {}", workspace.as_ref().display()))?;

    match tokio::time::timeout(Duration::from_millis(clamped_ms), child.wait_with_output()).await {
        Ok(res) => {
            let output = res?;
            Ok(BashToolResult {
                command: command.to_string(),
                timeout_ms: clamped_ms,
                exit_code: output.status.code(),
                timed_out: false,
                stdout: truncate_head_tail(&String::from_utf8_lossy(&output.stdout), BASH_HEAD_BYTES, BASH_TAIL_BYTES),
                stderr: truncate_head_tail(&String::from_utf8_lossy(&output.stderr), BASH_HEAD_BYTES, BASH_TAIL_BYTES),
                elapsed_ms: started.elapsed().as_millis(),
            })
        }
        Err(_) => Ok(BashToolResult {
            command: command.to_string(),
            timeout_ms: clamped_ms,
            exit_code: None,
            timed_out: true,
            stdout: String::new(),
            stderr: format!("command timed out after {clamped_ms}ms and was killed"),
            elapsed_ms: started.elapsed().as_millis(),
        }),
    }
}

pub async fn run_bash(
    workspace: impl AsRef<Path>,
    command: &str,
    timeout_sec: u64,
    max_timeout_sec: u64,
) -> Result<BashToolResult> {
    run_bash_ms(workspace, command, timeout_sec.saturating_mul(1000), max_timeout_sec).await
}

pub async fn run_bash_batch(
    workspace: &Path,
    commands: &[BashBatchCmd],
    max_timeout_sec: u64,
) -> Result<Vec<BashToolResult>> {
    let sem = Arc::new(Semaphore::new(MAX_BATCH_CONCURRENCY));
    let mut set: JoinSet<(usize, Result<BashToolResult>)> = JoinSet::new();
    for (idx, cmd) in commands.iter().take(MAX_BATCH_CONCURRENCY).enumerate() {
        let (ws, command, timeout_sec, permit_sem) =
            (workspace.to_path_buf(), cmd.command.clone(), cmd.timeout_sec, Arc::clone(&sem));
        set.spawn(async move {
            let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
            (idx, run_bash(&ws, &command, timeout_sec, max_timeout_sec).await)
        });
    }
    let mut ordered: Vec<Option<BashToolResult>> = vec![None; commands.len().min(MAX_BATCH_CONCURRENCY)];
    while let Some(joined) = set.join_next().await {
        let (idx, res) = joined.context("bash_batch task panicked")?;
        ordered[idx] = Some(res?);
    }
    Ok(ordered.into_iter().flatten().collect())
}

pub fn snapshot_probe_hashes(paths: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
    let mut map = HashMap::with_capacity(paths.len());
    for p in paths {
        let bytes = fs::read(p)
            .with_context(|| format!("read probe file {} for integrity check", p.display()))?;
        map.insert(p.clone(), blake3::hash(&bytes).to_hex().to_string());
    }
    Ok(map)
}

pub fn verify_probe_hashes(expected: &HashMap<PathBuf, String>) -> Result<()> {
    for (path, orig_hash) in expected {
        let bytes = fs::read(path)
            .with_context(|| format!("read-only probe missing after command: {}", path.display()))?;
        if blake3::hash(&bytes).to_hex().as_str() != orig_hash {
            return Err(anyhow!("Executor tampered with read-only probe file {}", path.display()));
        }
    }
    Ok(())
}
