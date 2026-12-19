use crate::cache::canonicalize_json;
use crate::config::UserSettings;
use crate::ledger::{PROBE_META_FILE, load_probe_meta, probe_header_stake, probe_header_summary_and_context};
use crate::probe::{CaseVisibility, CheckKind, CleanupCommand, DEFAULT_STAKE, ProbeRequest, ProbeSpec};
use crate::probe_crates::{compile_probe_with_deps_from_src, parse_probe_deps, probe_crates_dir};
use crate::sandbox::{CagedRunOutput, run_pure_probe_binary, run_pure_probe_binary_sync};
use crate::tool_output::format_file_error;
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

const DESCRIBE_TIMEOUT_MS: u64 = 10_000;

pub(crate) fn fallback_c_linker() -> Option<&'static str> {
    #[cfg(unix)]
    {
        if which::which("cc").is_ok() { None } else if which::which("gcc").is_ok() { Some("gcc") } else if which::which("clang").is_ok() { Some("clang") } else { None }
    }
    #[cfg(not(unix))]
    { None }
}

pub fn compile_rust_probe_from_src(rs_path: &Path, src: &str, cache_bin_dir: &Path, spill_dir: Option<&Path>) -> Result<(PathBuf, String)> {
    let deps = parse_probe_deps(src)?;
    compile_probe_with_deps_from_src(rs_path, src, cache_bin_dir, &probe_crates_dir(&UserSettings::data_dir()), &deps, spill_dir)
}
pub fn compile_rust_probe_with_spill(rs_path: &Path, cache_bin_dir: &Path, spill_dir: Option<&Path>) -> Result<(PathBuf, String)> {
    let src = fs::read_to_string(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    compile_rust_probe_from_src(rs_path, &src, cache_bin_dir, spill_dir)
}

fn pure_violation_message(out: &CagedRunOutput) -> Option<String> {
    if out.denied_paths.is_empty() && !out.denied_network { return None; }
    let mut parts = Vec::new();
    if !out.denied_paths.is_empty() {
        let ps: Vec<String> = out.denied_paths.iter().take(4).map(|p| p.display().to_string()).collect();
        parts.push(format!("paths: {}", ps.join(", ")));
    }
    if out.denied_network {
        let detail = if out.violation_notes.is_empty() { String::new() } else { format!(" [{}]", out.violation_notes.join(", ")) };
        parts.push(format!("network access{detail}"));
    }
    Some(format!(
        "PURE ORACLE VIOLATION: Probe attempted forbidden OS access ({}). Probes run in a zero-workspace, zero-network sandbox and must validate stdin JSON only (never read workspace files, spawn workspace commands, or access network).",
        parts.join("; ")
    ))
}

pub fn probe_dir_for(probes_dir: &Path, slug: &str) -> PathBuf { probes_dir.join(slug) }
pub fn probe_source_path_in(probe_dir: &Path) -> PathBuf { probe_dir.join("probe.rs") }
pub fn probe_adapter_path_in(probe_dir: &Path) -> PathBuf { probe_dir.join("adapter") }
pub fn probe_adapter_source_path_in(probe_dir: &Path) -> PathBuf { probe_dir.join("adapter.rs") }

/// Resolves either `probes/<slug>` or `probes/<slug>/probe.rs` to `(probe_dir, probe_rs_path)`.
pub fn resolve_probe_dir_and_rs(path: &Path) -> Result<(PathBuf, PathBuf)> {
    if path.is_dir() {
        return Ok((path.to_path_buf(), path.join("probe.rs")));
    }
    if path.file_name().and_then(|n| n.to_str()) == Some("probe.rs") {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| anyhow!("probe.rs has no parent probe folder: {}", path.display()))?;
        return Ok((dir.to_path_buf(), path.to_path_buf()));
    }
    Err(anyhow!("Probes must be folder-based (`probes/<slug>/probe.rs` with `public/` and `private/` case JSONs), got {}", path.display()))
}

/// Deterministically hashes a Probe folder (`probe.rs`, `adapter` + exec mode, optional `adapter.rs`,
/// `meta.json`, sorted `public/*.json`, sorted `private/*.json`) or a single file if `path` is a regular file.
pub fn hash_probe_tree(path: &Path) -> Result<String> {
    if path.is_file() {
        let bytes = fs::read(path).with_context(|| format!("read probe file {}", path.display()))?;
        return Ok(blake3::hash(&bytes).to_hex().to_string());
    }
    let (probe_dir, rs_path) = resolve_probe_dir_and_rs(path)?;
    let mut h = blake3::Hasher::new();
    let rs_bytes = fs::read(&rs_path).with_context(|| format!("read probe source {}", rs_path.display()))?;
    h.update(b"probe.rs\0");
    h.update(&(rs_bytes.len() as u64).to_le_bytes());
    h.update(&rs_bytes);
    let adapter_path = probe_adapter_path_in(&probe_dir);
    if let Ok(meta) = fs::symlink_metadata(&adapter_path) && meta.file_type().is_file() {
        let bytes = fs::read(&adapter_path).with_context(|| format!("read probe adapter {}", adapter_path.display()))?;
        h.update(b"adapter\0");
        h.update(&[u8::from(is_executable(&adapter_path))]);
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    let adapter_rs_path = probe_adapter_source_path_in(&probe_dir);
    if let Ok(meta) = fs::symlink_metadata(&adapter_rs_path) && meta.file_type().is_file()
        && let Ok(bytes) = fs::read(&adapter_rs_path)
    {
        h.update(b"adapter.rs\0");
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    let meta_path = probe_dir.join(PROBE_META_FILE);
    if meta_path.is_file() && let Ok(meta_bytes) = fs::read(&meta_path) {
        h.update(PROBE_META_FILE.as_bytes()); h.update(b"\0");
        h.update(&(meta_bytes.len() as u64).to_le_bytes());
        h.update(&meta_bytes);
    }
    for sub in ["public", "private"] {
        let dir = probe_dir.join(sub);
        if !dir.is_dir() { continue; }
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)?.flatten().map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json")).collect();
        files.sort();
        for f in files {
            let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let bytes = fs::read(&f).with_context(|| format!("read case file {}", f.display()))?;
            h.update(sub.as_bytes()); h.update(b"/"); h.update(fname.as_bytes()); h.update(b"\0");
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
    }
    // Include any unexpected top-level entries (e.g. stray Cargo.toml/src/target dropped under --no-sandbox).
    if let Ok(rd) = fs::read_dir(&probe_dir) {
        let mut extras: Vec<(String, u8, u64)> = rd.flatten().filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if matches!(name.as_str(), "probe.rs" | "adapter" | "adapter.rs" | "public" | "private") || name == PROBE_META_FILE {
                return None;
            }
            let meta = fs::symlink_metadata(e.path()).ok();
            let kind = meta.as_ref().map_or(0u8, |m| if m.file_type().is_symlink() { 3 } else if m.is_dir() { 2 } else { 1 });
            let len = meta.as_ref().map_or(0u64, |m| m.len());
            Some((name, kind, len))
        }).collect();
        extras.sort();
        for (name, kind, len) in extras {
            h.update(b"extra/"); h.update(name.as_bytes()); h.update(b"\0");
            h.update(&[kind]); h.update(&len.to_le_bytes());
        }
    }
    Ok(h.finalize().to_hex().to_string())
}

fn default_case_action() -> String { "run".into() }
fn default_case_timeout() -> u64 { 15 }

#[derive(Deserialize)]
struct CaseFileJson {
    #[serde(default)] id: Option<String>,
    #[serde(default)] spec_code: Option<String>,
    #[serde(default = "default_case_action")] action: String,
    #[serde(default)] payload: Value,
    #[serde(default)] expected: Value,
    #[serde(default)] intermediate_cleanup: Option<CleanupCommand>,
    #[serde(default = "default_case_timeout")] timeout_sec: u64,
    #[serde(default)] timeout_ms: Option<u64>,
    #[serde(default)] stake: u8,
    #[serde(default)] check: CheckKind,
}

fn is_valid_case_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn load_cases_from_subdir(
    probe_dir: &Path, sub: &str, visibility: CaseVisibility, probe_spec_code: &str, default_stake: u8,
) -> Result<Vec<ProbeRequest>> {
    let dir = probe_dir.join(sub);
    if !dir.is_dir() { return Ok(Vec::new()); }
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)?.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname.starts_with('.') { continue; }
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            return Err(anyhow!("non-JSON file '{}' inside `{}/{sub}/` (only `<case_id>.json` files belong here)", path.display(), probe_dir.display()));
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let raw = fs::read_to_string(&path).with_context(|| format!("read case file {}", path.display()))?;
        let cf: CaseFileJson = serde_json::from_str(&raw).map_err(|e| {
            let msg = e.to_string();
            if msg.contains("CheckKind") {
                anyhow!("parse case JSON {}: {msg} (omit `check` for normal Rust `--check` cases; only set `\"check\":{{\"kind\":\"subjective\",\"rubric\":\"...\"}}` for subjective checks)", path.display())
            } else {
                anyhow!("parse case JSON {}: {msg}", path.display())
            }
        })?;
        let id = cf.id.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(stem).to_string();
        if !is_valid_case_id(&id) {
            return Err(anyhow!("invalid case id `{id}` in {} (use 1..=64 ASCII [a-zA-Z0-9_-])", path.display()));
        }
        let action = cf.action.trim();
        if action.is_empty() { return Err(anyhow!("case `{id}` in {} has empty `action`", path.display())); }
        let stake = if cf.stake == 0 { default_stake } else if cf.stake <= 10 { cf.stake } else {
            return Err(anyhow!("case `{id}` in {} has invalid stake {} (expected 1..=10)", path.display(), cf.stake));
        };
        let spec_code = cf.spec_code.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| probe_spec_code.to_string());
        out.push(ProbeRequest {
            id, spec_code, action: action.to_string(), payload: cf.payload, expected: cf.expected, visibility,
            intermediate_cleanup: cf.intermediate_cleanup, timeout_sec: cf.timeout_sec, timeout_ms: cf.timeout_ms, stake, check: cf.check,
        });
    }
    Ok(out)
}

pub fn load_probe_cases(probe_dir: &Path, probe_spec_code: &str, default_stake: u8) -> Result<Vec<ProbeRequest>> {
    let public_cases = load_cases_from_subdir(probe_dir, "public", CaseVisibility::Public, probe_spec_code, default_stake)?;
    let private_cases = load_cases_from_subdir(probe_dir, "private", CaseVisibility::Private, probe_spec_code, default_stake)?;
    if public_cases.is_empty() && private_cases.is_empty() {
        return Err(anyhow!(
            "Probe folder `{}` has zero case files. Add at least one `<case_id>.json` file under `public/` (and distinct held-out edge cases under `private/` for deterministic checks).",
            probe_dir.display()
        ));
    }
    let mut seen_ids = HashSet::new();
    let mut pub_sigs = HashSet::new();
    for r in &public_cases {
        if !seen_ids.insert(r.id.clone()) { return Err(anyhow!("duplicate case id `{}` in `{}/public/`", r.id, probe_dir.display())); }
        pub_sigs.insert((r.action.clone(), canonicalize_json(&r.payload), canonicalize_json(&r.expected)));
    }
    let mut dup_private = Vec::new();
    for r in &private_cases {
        if !seen_ids.insert(r.id.clone()) { return Err(anyhow!("duplicate case id `{}` across `public/` and `private/` in `{}`", r.id, probe_dir.display())); }
        let sig = (r.action.clone(), canonicalize_json(&r.payload), canonicalize_json(&r.expected));
        if pub_sigs.contains(&sig) {
            dup_private.push(format!("`{}`", r.id));
        }
    }
    if !dup_private.is_empty() {
        return Err(anyhow!(
            "private case(s) {} in `{}/private/` are identical to a `public/` case — private cases must test distinct inputs or held-out edge cases.",
            dup_private.join(", "), probe_dir.display()
        ));
    }
    let mut all = public_cases;
    all.extend(private_cases);
    Ok(all)
}

/// Rejects deterministic Probes with 2+ cases and 0 `private/` cases so Executor cannot hardcode to `public/`.
pub fn validate_probe_private_coverage(spec: &ProbeSpec, probe_dir: &Path) -> Result<()> {
    let det_total = spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)).count();
    let priv_total = spec.requests.iter().filter(|r| r.is_private()).count();
    if det_total >= 2 && priv_total == 0 {
        return Err(anyhow!(
            "Probe folder `{}` has {det_total} deterministic cases in `public/` and 0 in `private/`. Move or add at least one distinct held-out edge case under `private/` so Executor cannot hardcode to `public/`.",
            probe_dir.display()
        ));
    }
    Ok(())
}

fn contains_path_literal(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = line[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let prev_ok = idx == 0 || {
            let b = bytes[idx - 1];
            !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
        };
        let next_ok = end == bytes.len() || {
            let b = bytes[end];
            b == b'/' || !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        };
        if prev_ok && next_ok { return true; }
        start = idx + 1;
    }
    false
}

/// Rejects Adapters that hardcode the absolute `workspace_dir` path (e.g. `sys.path.insert(0, '/app')`),
/// which silently tests the unmodified original repo instead of throwaway copies or git worktrees.
pub fn validate_adapter_portability(probe_dir: &Path, workspace_dir: &Path) -> Result<()> {
    let mut candidates: Vec<String> = Vec::new();
    for p in [workspace_dir.to_path_buf(), crate::sandbox::canonicalize_best_effort(workspace_dir)] {
        let s = p.to_string_lossy().trim_end_matches('/').to_string();
        if s.len() >= 2 && s.starts_with('/') && !candidates.contains(&s) {
            candidates.push(s);
        }
    }
    if candidates.is_empty() { return Ok(()); }
    for fname in ["adapter", "adapter.rs"] {
        let path = probe_dir.join(fname);
        let Ok(text) = fs::read_to_string(&path) else { continue };
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with('#') || trimmed.starts_with("//") { continue; }
            for ws in &candidates {
                if contains_path_literal(line, ws) {
                    return Err(anyhow!(
                        "Adapter `{}` hardcodes workspace path `{ws}` on line {}. Mochi runs `adapter` inside throwaway copies and git worktrees with `cwd` and `MOCHI_WORKSPACE` set to that copy—load repo files relative to `cwd` or `MOCHI_WORKSPACE` instead.",
                        path.display(), idx + 1
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn load_rust_probe_caged(path: &Path, cache_bin_dir: &Path, spill_dir: Option<&Path>, sandbox_enabled: bool) -> Result<ProbeSpec> {
    let (probe_dir, rs_path) = resolve_probe_dir_and_rs(path)?;
    let src = fs::read_to_string(&rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    load_rust_probe_from_src(&probe_dir, &src, cache_bin_dir, spill_dir, sandbox_enabled)
}
fn validate_probe_folder_clean(probe_dir: &Path) -> Result<()> {
    for ent in fs::read_dir(probe_dir).with_context(|| format!("read probe folder {}", probe_dir.display()))?.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.starts_with('.') { continue; }
        if matches!(s, "probe.rs" | "adapter" | "adapter.rs") {
            if ent.file_type().is_ok_and(|ft| ft.is_symlink()) {
                return Err(anyhow!("Probe folder `{}` contains symlink `{s}`; `{s}` must be a regular file inside the Probe folder.", probe_dir.display()));
            }
            continue;
        }
        if matches!(s, "public" | "private" | "meta.json") { continue; }
        if s.starts_with("adapter.") {
            return Err(anyhow!(
                "Probe folder `{}` contains unexpected entry `{s}`. Name the executable Adapter file strictly `adapter` (with `#!` shebang + `chmod +x`, or compile optional `adapter.rs` via `mochi rust build {}/adapter.rs -o {}/adapter`).",
                probe_dir.display(), probe_dir.display(), probe_dir.display()
            ));
        }
        return Err(anyhow!(
            "Probe folder `{}` contains unexpected entry `{s}`. A Probe folder is NOT a Cargo crate—only `probe.rs`, `adapter` (plus optional `adapter.rs`), `public/`, `private/`, and runtime `meta.json` belong here. Delete `{s}` and compile single-file Rust via `mochi probe check {}` or `mochi rust build`.",
            probe_dir.display(), probe_dir.display()
        ));
    }
    Ok(())
}

pub fn load_rust_probe_from_src(path: &Path, src: &str, cache_bin_dir: &Path, spill_dir: Option<&Path>, sandbox_enabled: bool) -> Result<ProbeSpec> {
    let (probe_dir, rs_path) = resolve_probe_dir_and_rs(path)?;
    validate_probe_folder_clean(&probe_dir)?;
    let meta = load_probe_meta(&probe_dir)?;
    let default_stake = meta.as_ref().map(|m| m.stake).filter(|&s| (1..=10).contains(&s))
        .or_else(|| probe_header_stake(src)).unwrap_or(DEFAULT_STAKE);
    let (header_summary, header_context) = probe_header_summary_and_context(src);
    let (bin_path, _) = compile_rust_probe_from_src(&rs_path, src, cache_bin_dir, spill_dir)?;
    let out = run_pure_probe_binary_sync(&bin_path, &["--describe"], None, DESCRIBE_TIMEOUT_MS, sandbox_enabled)?;
    if out.timed_out { return Err(anyhow!("probe `--describe` timed out after {}s for {}", DESCRIBE_TIMEOUT_MS / 1000, bin_path.display())); }
    if let Some(viol) = pure_violation_message(&out) {
        return Err(anyhow!("{}", format_file_error(&rs_path, &format!("--describe {viol}"), spill_dir, "probe_describe")));
    }
    if out.exit_code != Some(0) {
        let err_s = String::from_utf8_lossy(&out.stderr_bytes);
        return Err(anyhow!("{}", format_file_error(&rs_path, &format!("--describe failed: {}", err_s.trim()), spill_dir, "probe_describe")));
    }
    let mut spec: ProbeSpec = serde_json::from_slice(&out.stdout_bytes).with_context(|| format!("parse `--describe` JSON from {}", rs_path.display()))?;
    if !spec.requests.is_empty() {
        return Err(anyhow!("`--describe` in {} must not embed inline `requests`; place test cases as JSON files in `public/` and `private/` inside `{}`.", rs_path.display(), probe_dir.display()));
    }
    if spec.summary.is_none() {
        spec.summary = meta.as_ref().map(|m| m.summary.clone()).filter(|s| !s.trim().is_empty()).or(header_summary);
    }
    if spec.context.is_none() {
        spec.context = meta.as_ref().map(|m| m.context.clone()).filter(|s| !s.trim().is_empty()).or(header_context);
    }
    if let Some(m) = &meta {
        for c in &m.constraints {
            if !c.trim().is_empty() && !spec.constraints.iter().any(|x| x.eq_ignore_ascii_case(c)) { spec.constraints.push(c.clone()); }
        }
    }
    spec.requests = load_probe_cases(&probe_dir, &spec.spec_code, default_stake)?;
    let tree_hash = hash_probe_tree(&probe_dir)?;
    spec.probe_dir = Some(probe_dir);
    spec.probe_source_path = Some(rs_path);
    spec.probe_binary = Some(bin_path);
    spec.probe_source_hash = Some(tree_hash);
    Ok(spec)
}

pub async fn load_rust_probe_async_caged(probe_path: PathBuf, cache_bin_dir: PathBuf, spill_dir: Option<PathBuf>, sandbox_enabled: bool) -> Result<ProbeSpec> {
    tokio::task::spawn_blocking(move || load_rust_probe_caged(&probe_path, &cache_bin_dir, spill_dir.as_deref(), sandbox_enabled)).await.context("probe compile task panicked")?
}

pub fn discover_probes_in_dir_caged(probes_dir: &Path, cache_bin_dir: &Path, sandbox_enabled: bool) -> Result<Vec<(PathBuf, ProbeSpec)>> {
    if !probes_dir.exists() { return Ok(Vec::new()); }
    let mut dirs: Vec<PathBuf> = fs::read_dir(probes_dir)?.filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir() && p.join("probe.rs").is_file()).collect();
    dirs.sort();
    dirs.into_iter().map(|d| Ok((d.clone(), load_rust_probe_caged(&d, cache_bin_dir, None, sandbox_enabled)?))).collect()
}

/// Resolves the Specifier-owned executable Adapter at `probes/<slug>/adapter` (failing closed on symlinks or missing files).
pub fn resolve_probe_adapter_cmd(spec: &ProbeSpec) -> Result<(PathBuf, Vec<String>)> {
    let probe_dir = spec.probe_dir.as_deref()
        .ok_or_else(|| anyhow!("Probe '{}' has no probe_dir (Probes must be folder-based with `probes/<slug>/adapter`)", spec.name))?;
    let path = probe_adapter_path_in(probe_dir);
    let meta = fs::symlink_metadata(&path).map_err(|_| anyhow!(
        "Probe '{}' is missing executable Adapter at `{}`. Author an executable `#!` script there or compile optional `adapter.rs` via `mochi rust build {}/adapter.rs -o {}`.",
        spec.name, path.display(), probe_dir.display(), path.display()
    ))?;
    if meta.file_type().is_symlink() {
        return Err(anyhow!("Refusing symlink Adapter at `{}`; `adapter` must be a regular file inside `{}`.", path.display(), probe_dir.display()));
    }
    if !meta.file_type().is_file() {
        return Err(anyhow!("Adapter path `{}` is not a regular file (must be a single executable binary or `#!` script, never a directory).", path.display()));
    }
    Ok((path.clone(), adapter_launch_cmd(&path)?))
}

/// Reads `probes/<slug>/adapter.rs` (if present) or `probes/<slug>/adapter` as UTF-8 text
/// (bounded by a 64 KiB read cap so compiled binaries are never loaded into RAM).
pub fn read_adapter_source_text(probe_dir: &Path) -> String {
    const READ_CAP: u64 = 64 * 1024;
    let try_text = |p: &Path| -> Option<String> {
        let meta = fs::symlink_metadata(p).ok()?;
        if !meta.file_type().is_file() { return None; }
        let mut buf = Vec::new();
        File::open(p).ok()?.take(READ_CAP).read_to_end(&mut buf).ok()?;
        if buf.contains(&0) { return None; }
        String::from_utf8(buf).ok()
    };
    let rs = probe_adapter_source_path_in(probe_dir);
    if let Some(src) = try_text(&rs) { return src; }
    let ad = probe_adapter_path_in(probe_dir);
    if let Some(src) = try_text(&ad) { return src; }
    match fs::symlink_metadata(&ad) {
        Ok(m) if m.file_type().is_file() => format!("[compiled binary adapter: {} bytes]", m.len()),
        _ => "[missing adapter]".into(),
    }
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

/// Reject double-wrapped Probe stdin envelopes passed where raw `observed` Adapter output JSON is expected.
pub fn reject_wrapped_probe_envelope(val: &Value, param_name: &str) -> Result<()> {
    let Some(obj) = val.as_object() else { return Ok(()); };
    let has_observed = obj.contains_key("observed");
    let has_envelope_key = obj.contains_key("case_id") || obj.contains_key("payload") || obj.contains_key("expected");
    if has_observed && has_envelope_key {
        return Err(anyhow!(
            "`{param_name}` must be ONLY the raw Adapter output JSON for `observed` — do NOT wrap it in `{{\"case_id\",\"payload\",\"expected\",\"observed\"}}` (Mochi injects `case_id`, `payload`, and `expected` from the case file automatically)."
        ));
    }
    Ok(())
}

pub enum RustCheckOutcome {
    Pass(String),
    Fail(String),
    PureViolation(String),
}

pub async fn run_rust_check_typed(binary: &Path, req: &ProbeRequest, observed: &Value, timeout_ms: u64, sandbox_enabled: bool) -> Result<RustCheckOutcome> {
    let envelope = ProbeSpec::check_stdin_envelope(req, observed);
    let stdin_bytes = serde_json::to_vec(&envelope)?;
    let out = run_pure_probe_binary(binary, &["--check", &req.id], Some(&stdin_bytes), timeout_ms, sandbox_enabled).await?;
    if out.timed_out { return Err(anyhow!("rust probe check `{}` timed out after {timeout_ms}ms", req.id)); }
    let (out_s, err_s) = (String::from_utf8_lossy(&out.stdout_bytes).trim().to_string(), String::from_utf8_lossy(&out.stderr_bytes).trim().to_string());
    if let Some(viol) = pure_violation_message(&out) {
        let extra = if err_s.is_empty() { String::new() } else { format!("\n{err_s}") };
        return Ok(RustCheckOutcome::PureViolation(format!("{viol}{extra}")));
    }
    let ok = out.exit_code == Some(0);
    let msg = if ok { if out_s.is_empty() { err_s } else { out_s } }
        else if err_s.is_empty() { out_s } else if out_s.is_empty() { err_s } else { format!("{err_s}\n{out_s}") };
    let mut summary = if msg.is_empty() { format!("rust check `{}` exited {}", req.id, out.exit_code.unwrap_or(-1)) } else { msg };
    if !ok && is_cli_argv_mismatch(&summary) {
        summary.push_str("\nNote: Mochi invokes the Probe binary as `<bin> --check <case_id>` and pipes `{\"case_id\", \"payload\", \"expected\", \"observed\"}` JSON on stdin.");
    }
    Ok(if ok { RustCheckOutcome::Pass(summary) } else { RustCheckOutcome::Fail(summary) })
}

pub async fn run_rust_check_caged(binary: &Path, req: &ProbeRequest, observed: &Value, timeout_ms: u64, sandbox_enabled: bool) -> Result<(bool, String)> {
    match run_rust_check_typed(binary, req, observed, timeout_ms, sandbox_enabled).await? {
        RustCheckOutcome::Pass(s) => Ok((true, s)),
        RustCheckOutcome::Fail(s) | RustCheckOutcome::PureViolation(s) => Ok((false, s)),
    }
}

fn is_cli_argv_mismatch(msg: &str) -> bool {
    let lo = msg.to_ascii_lowercase();
    lo.contains("usage:") || lo.contains("unknown command") || lo.contains("--req") || lo.contains("--input")
}

fn strip_rust_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let (n, mut i, mut out) = (bytes.len(), 0usize, String::with_capacity(src.len()));
    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2; while i < n && bytes[i] != b'\n' { i += 1; } out.push(' ');
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2; let mut depth = 1usize;
            while i + 1 < n && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' { depth += 1; i += 2; }
                else if bytes[i] == b'*' && bytes[i + 1] == b'/' { depth -= 1; i += 2; }
                else { i += 1; }
            }
            out.push(' ');
        } else if (bytes[i] == b'r' || (i + 1 < n && matches!(bytes[i], b'b' | b'c') && bytes[i + 1] == b'r'))
            && !(i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let r_pos = if bytes[i] == b'r' { i } else { i + 1 };
            let mut j = r_pos + 1;
            while j < n && bytes[j] == b'#' { j += 1; }
            if j < n && bytes[j] == b'"' {
                let hashes = j - (r_pos + 1);
                i = j + 1;
                while i < n {
                    if bytes[i] == b'"' && i + hashes < n && bytes[i + 1..=i + hashes].iter().all(|&b| b == b'#') {
                        i += 1 + hashes; break;
                    }
                    i += 1;
                }
                out.push(' '); continue;
            }
            out.push(bytes[i] as char); i += 1;
        } else if bytes[i] == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' { i = (i + 2).min(n); }
                else if bytes[i] == b'"' { i += 1; break; }
                else { i += 1; }
            }
            out.push(' ');
        } else if bytes[i] == b'\'' {
            if i + 1 < n && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < n && bytes[j] != b'\'' && bytes[j] != b'\n' && j - i < 16 { j += 1; }
                if j < n && bytes[j] == b'\'' { i = j + 1; out.push(' '); continue; }
            } else if i + 2 < n && bytes[i + 1] != b'\'' && bytes[i + 2] == b'\'' {
                i += 3; out.push(' '); continue;
            }
            out.push('\''); i += 1;
        } else {
            let ch = src[i..].chars().next().unwrap_or(' ');
            out.push(ch); i += ch.len_utf8();
        }
    }
    out
}

fn contains_ident_token(hay: &str, needle: &str) -> bool {
    let (hb, nb) = (hay.as_bytes(), needle.as_bytes());
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = hay[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_id(hb[abs - 1]) || !is_id(nb[0]);
        let end = abs + nb.len();
        let right_ok = end == hb.len() || !is_id(hb[end]) || !is_id(nb[nb.len() - 1]);
        if left_ok && right_ok { return true; }
        start = abs + 1;
    }
    false
}

/// Deterministic Stage-1 static audit rejecting forbidden OS filesystem/subprocess/network APIs in pure stdin Probes
/// (ensures `--no-sandbox` enforces the same pure-oracle contract as kernel-caged runs).
pub fn audit_probe_source_purity(src: &str) -> Vec<String> {
    let stripped = strip_rust_comments_and_strings(src);
    let norm = stripped.replace(" :: ", "::").replace(":: ", "::").replace(" ::", "::");
    const FORBIDDEN: &[(&str, &str)] = &[
        ("std::fs", "filesystem (`std::fs`)"), ("::fs::", "filesystem (`::fs::`)"),
        ("fs::read", "filesystem (`fs::read*`)"), ("fs::write", "filesystem (`fs::write`)"),
        ("fs::File", "filesystem (`fs::File`)"), ("fs::metadata", "filesystem (`fs::metadata`)"),
        ("fs::read_dir", "filesystem (`fs::read_dir`)"), ("File::open", "filesystem (`File::open`)"),
        ("File::create", "filesystem (`File::create`)"), ("OpenOptions", "filesystem (`OpenOptions`)"),
        ("std::process::Command", "subprocess (`std::process::Command`)"), ("Command::new", "subprocess (`Command::new`)"),
        ("std::net", "network (`std::net`)"), ("TcpStream", "network (`TcpStream`)"),
        ("TcpListener", "network (`TcpListener`)"), ("UdpSocket", "network (`UdpSocket`)"),
    ];
    let hits: Vec<&str> = FORBIDDEN.iter().filter(|(tok, _)| contains_ident_token(&norm, tok)).map(|(_, lbl)| *lbl).collect();
    if hits.is_empty() { return Vec::new(); }
    vec![format!(
        "PURE ORACLE VIOLATION: Probe source uses forbidden OS I/O ({}). Probes run in a zero-workspace, zero-network cage and must validate Adapter stdin JSON only—have the Adapter read produced files or run commands and emit observed contents/rows in JSON instead of passing file paths or calling OS APIs inside `--check`.",
        hits.join(", ")
    )]
}

pub async fn validate_rust_probe_purity_caged(binary: &Path, spec: &ProbeSpec, sandbox_enabled: bool) -> Result<Vec<String>> {
    validate_rust_probe_purity_with_src(binary, spec, None, sandbox_enabled).await
}

pub async fn validate_rust_probe_purity_with_src(binary: &Path, spec: &ProbeSpec, preloaded_src: Option<&str>, sandbox_enabled: bool) -> Result<Vec<String>> {
    let mut errs = Vec::new();
    if let Some(src) = preloaded_src {
        errs.extend(audit_probe_source_purity(src));
    } else if let Some(src_path) = &spec.probe_source_path && let Ok(src) = fs::read_to_string(src_path) {
        errs.extend(audit_probe_source_purity(&src));
    }
    if spec.name.trim().is_empty() { errs.push("`--describe` returned an empty `name`.".into()); }
    if spec.requests.is_empty() { errs.push("Probe folder has zero case JSON files under `public/` or `private/`.".into()); return Ok(errs); }
    let sentinels = [("empty `{}`", serde_json::json!({})), ("bogus `{\"__mochi_invalid_probe_input__\":true}`", serde_json::json!({"__mochi_invalid_probe_input__": true}))];
    for req in spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)) {
        for (label, input) in &sentinels {
            match run_rust_check_typed(binary, req, input, 5_000, sandbox_enabled).await {
                Ok(RustCheckOutcome::Pass(_)) => { errs.push(format!("RustCheck `{}` exited 0 on {label} — `--check` must validate `observed` against `payload`/`expected` rather than ignoring stdin or passing vacuously.", req.id)); break; }
                Ok(RustCheckOutcome::PureViolation(msg)) => { errs.push(format!("RustCheck `{}` violated pure-oracle isolation on {label}: {msg}", req.id)); break; }
                Ok(RustCheckOutcome::Fail(msg)) if is_cli_argv_mismatch(&msg) => { errs.push(format!("RustCheck `{}` rejected Mochi's `<bin> --check {}` stdin invocation ({})", req.id, req.id, msg.chars().take(240).collect::<String>())); break; }
                Ok(RustCheckOutcome::Fail(msg)) if msg.contains("panicked at") => { errs.push(format!("RustCheck `{}` panicked on {label} ({}). Parse missing/malformed `observed` JSON safely without `.unwrap()` and exit 1 with a clear stderr message.", req.id, msg.chars().take(180).collect::<String>())); break; }
                Ok(RustCheckOutcome::Fail(_)) => {}
                Err(e) => { errs.push(format!("RustCheck `{}` failed to run on {label}: {e:#}", req.id)); break; }
            }
        }
    }
    Ok(errs)
}
