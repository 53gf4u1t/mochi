use crate::fs_util::now_unix_secs;
use crate::llm::now_unix_ms;
use crate::session::sanitize_slug;
use crate::shell::truncate_head_tail_with_note;
use anyhow::Result;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

pub const TOOL_OUTPUT_TTL_SECS: u64 = 30 * 60;
pub const TOOL_OUTPUT_MAX_FILES: usize = 64;
pub const TOOL_OUTPUT_MAX_BYTES: u64 = 32 * 1024 * 1024;
pub const PROBE_INLINE_ERR_BYTES: usize = 1_500;
pub const EXTERNAL_INLINE_LIMIT_BYTES: usize = 12 * 1024;
pub const MAX_SUBPROCESS_CAPTURE_BYTES: usize = 4 * 1024 * 1024;

static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn tool_outputs_dir(conv_dir: &Path) -> PathBuf { conv_dir.join("tool_outputs") }

/// Deletes expired (>30m) logs, then oldest files until <=64 files and <=32 MiB remain.
pub fn sweep_tool_outputs(dir: &Path, now_secs: u64) -> usize {
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let (mut entries, mut removed) = (Vec::new(), 0usize);
    for ent in rd.flatten() {
        let path = ent.path();
        if !path.is_file() { continue; }
        let Ok(meta) = ent.metadata() else { continue };
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        if now_secs.saturating_sub(mtime) > TOOL_OUTPUT_TTL_SECS {
            if fs::remove_file(&path).is_ok() { removed += 1; }
        } else {
            entries.push((path, mtime, meta.len()));
        }
    }
    entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.file_name().cmp(&b.0.file_name())));
    let mut total_bytes: u64 = entries.iter().map(|(_, _, sz)| *sz).sum();
    let mut kept = entries.len();
    for (path, _, sz) in entries {
        if kept <= 1 || (kept <= TOOL_OUTPUT_MAX_FILES && total_bytes <= TOOL_OUTPUT_MAX_BYTES) { break; }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
            kept = kept.saturating_sub(1);
            total_bytes = total_bytes.saturating_sub(sz);
        }
    }
    removed
}

/// Writes `<dir>/<tag>_<unix_ms>_<seq>.log`, then sweeps expired and over-cap logs.
pub fn spill_text(dir: &Path, tool_tag: &str, data: &[u8]) -> Option<PathBuf> {
    if dir.as_os_str().is_empty() { return None; }
    fs::create_dir_all(dir).ok()?;
    let tag = if tool_tag.chars().any(|c| c.is_ascii_alphanumeric()) { sanitize_slug(tool_tag) } else { "tool".into() };
    let path = dir.join(format!("{tag}_{}_{:08}.log", now_unix_ms(), SPILL_SEQ.fetch_add(1, Ordering::Relaxed)));
    fs::write(&path, data).ok()?;
    sweep_tool_outputs(dir, now_unix_secs());
    Some(path)
}

pub fn expiry_notice(path: &Path, total_bytes: usize, total_lines: usize, extra: &str) -> String {
    format!(
        "Full output ({total_bytes} bytes, {total_lines} lines{extra}) saved to `{}` \
         (temporary log: expires in 30m or when pruned; inspect needed lines now via `bash` or copy durable excerpts to scratchpad).",
        path.display()
    )
}

/// Formats an external Type-B output: verbatim if <= `inline_limit`, else head+tail + spilled file + expiry notice.
pub fn format_bounded_output(
    raw: &str,
    inline_limit: usize,
    head_bytes: usize,
    tail_bytes: usize,
    spill_dir: Option<&Path>,
    tool_tag: &str,
    dropped_pipe_bytes: usize,
) -> String {
    let trimmed = raw.trim();
    if trimmed.len() <= inline_limit && dropped_pipe_bytes == 0 { return trimmed.to_string(); }
    let lines = trimmed.lines().count();
    let extra = if dropped_pipe_bytes > 0 { format!("; pipe cap dropped {dropped_pipe_bytes} additional bytes") } else { String::new() };
    let note = spill_dir
        .and_then(|d| spill_text(d, tool_tag, trimmed.as_bytes()))
        .map(|p| expiry_notice(&p, trimmed.len(), lines, &extra))
        .unwrap_or_else(|| format!("truncated from {} bytes ({lines} lines{extra})", trimmed.len()));
    truncate_head_tail_with_note(trimmed, head_bytes, tail_bytes, Some(&note))
}

/// Formats a file-attributed Probe/Adapter/Compiler error (`<file_path>: <concise_err>`).
pub fn format_file_error(file_path: &Path, raw_err: &str, spill_dir: Option<&Path>, tool_tag: &str) -> String {
    let body = format_bounded_output(raw_err, PROBE_INLINE_ERR_BYTES, 600, 600, spill_dir, tool_tag, 0);
    format!("{}: {body}", file_path.display())
}

pub struct CappedCmdOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stdout_dropped: usize,
    pub stderr: Vec<u8>,
    pub stderr_dropped: usize,
}

/// Runs a blocking `Command` in an owned process group with stream-capped stdout/stderr and optional timeout.
pub fn run_cmd_capped(cmd: &mut Command, cap_bytes: usize) -> Result<CappedCmdOutput> {
    run_cmd_capped_timeout(cmd, cap_bytes, Some(std::time::Duration::from_secs(300)))
}

pub fn run_cmd_capped_timeout(cmd: &mut Command, cap_bytes: usize, timeout: Option<std::time::Duration>) -> Result<CappedCmdOutput> {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn()?;
    let read_stream = |mut r: Box<dyn Read + Send>| std::thread::spawn(move || {
        let (mut out, mut dropped, mut buf) = (Vec::new(), 0usize, [0u8; 8192]);
        while let Ok(n) = r.read(&mut buf) {
            if n == 0 { break; }
            let take = cap_bytes.saturating_sub(out.len()).min(n);
            out.extend_from_slice(&buf[..take]);
            dropped = dropped.saturating_add(n - take);
        }
        (out, dropped)
    });
    let out_h = read_stream(Box::new(child.stdout.take().expect("piped stdout")));
    let err_h = read_stream(Box::new(child.stderr.take().expect("piped stderr")));
    let status = if let Some(limit) = timeout {
        let deadline = std::time::Instant::now() + limit;
        loop {
            if let Some(st) = child.try_wait()? { break st; }
            if std::time::Instant::now() >= deadline {
                #[cfg(unix)]
                unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL); }
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_h.join();
                let _ = err_h.join();
                anyhow::bail!("subprocess timed out after {}s", limit.as_secs());
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    } else {
        child.wait()?
    };
    let (stdout, stdout_dropped) = out_h.join().unwrap_or_default();
    let (stderr, stderr_dropped) = err_h.join().unwrap_or_default();
    Ok(CappedCmdOutput { status, stdout, stdout_dropped, stderr, stderr_dropped })
}
