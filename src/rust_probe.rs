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
    if fs::symlink_metadata(&meta_path).is_ok_and(|m| m.file_type().is_file())
        && let Ok(meta_bytes) = fs::read(&meta_path)
    {
        h.update(PROBE_META_FILE.as_bytes()); h.update(b"\0");
        h.update(&(meta_bytes.len() as u64).to_le_bytes());
        h.update(&meta_bytes);
    }
    for sub in ["public", "private"] {
        let dir = probe_dir.join(sub);
        if !fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_dir()) { continue; }
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)?.flatten().map(|e| e.path())
            .filter(|p| {
                fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
                    && p.extension().and_then(|e| e.to_str()) == Some("json")
            })
            .collect();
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
    let dir_meta = match fs::symlink_metadata(&dir) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("inspect case directory {}", dir.display())),
    };
    if dir_meta.file_type().is_symlink() {
        return Err(anyhow!(
            "Probe folder `{}` contains symlink `{sub}`; `{sub}/` must be a real directory inside the Probe folder.",
            probe_dir.display()
        ));
    }
    if !dir_meta.file_type().is_dir() {
        return Err(anyhow!("Probe entry `{}` is not a directory.", dir.display()));
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&dir).with_context(|| format!("read case directory {}", dir.display()))? {
        let path = entry.with_context(|| format!("read entry in {}", dir.display()))?.path();
        let meta = fs::symlink_metadata(&path).with_context(|| format!("inspect case entry {}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(anyhow!(
                "Probe case entry `{}` is a symlink; symlinks are forbidden inside `{}/{sub}/`.",
                path.display(), probe_dir.display()
            ));
        }
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname.starts_with('.') { continue; }
        if !meta.file_type().is_file() {
            return Err(anyhow!(
                "unexpected non-file entry `{}` inside `{}/{sub}/` (only `<case_id>.json` files belong here)",
                path.display(), probe_dir.display()
            ));
        }
        files.push(path);
    }
    files.sort();
    let mut out = Vec::new();
    for path in files {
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
    if public_cases.is_empty() {
        return Err(anyhow!(
            "Probe folder `{}` has {} private case(s) and zero `public/` case files. Every Probe must provide at least one `<case_id>.json` under `public/` so Executor can see the contract and debug failures.",
            probe_dir.display(), private_cases.len()
        ));
    }
    let mut seen_ids = HashSet::new();
    let mut pub_sigs = HashSet::new();
    for r in &public_cases {
        if !seen_ids.insert(r.id.clone()) { return Err(anyhow!("duplicate case id `{}` in `{}/public/`", r.id, probe_dir.display())); }
        pub_sigs.insert((r.action.clone(), canonicalize_json(&r.payload), canonicalize_json(&r.expected), serde_json::to_string(&r.check).unwrap_or_default()));
    }
    let mut dup_private = Vec::new();
    for r in &private_cases {
        if !seen_ids.insert(r.id.clone()) { return Err(anyhow!("duplicate case id `{}` across `public/` and `private/` in `{}`", r.id, probe_dir.display())); }
        let sig = (r.action.clone(), canonicalize_json(&r.payload), canonicalize_json(&r.expected), serde_json::to_string(&r.check).unwrap_or_default());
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
        let entry_path = ent.path();
        let meta = fs::symlink_metadata(&entry_path).with_context(|| format!("inspect probe entry {}", entry_path.display()))?;
        if s.starts_with('.') {
            if meta.file_type().is_symlink() {
                return Err(anyhow!("Probe folder `{}` contains symlink `{s}`; symlinks are forbidden inside Probe folders.", probe_dir.display()));
            }
            continue;
        }
        if matches!(s, "probe.rs" | "adapter" | "adapter.rs" | "meta.json") {
            if meta.file_type().is_symlink() {
                return Err(anyhow!("Probe folder `{}` contains symlink `{s}`; `{s}` must be a regular file inside the Probe folder.", probe_dir.display()));
            }
            if !meta.file_type().is_file() {
                return Err(anyhow!("Probe folder `{}` entry `{s}` must be a regular file.", probe_dir.display()));
            }
            continue;
        }
        if matches!(s, "public" | "private") {
            if meta.file_type().is_symlink() {
                return Err(anyhow!("Probe folder `{}` contains symlink `{s}`; `{s}/` must be a real directory inside the Probe folder.", probe_dir.display()));
            }
            if !meta.file_type().is_dir() {
                return Err(anyhow!("Probe folder `{}` entry `{s}` must be a directory.", probe_dir.display()));
            }
            continue;
        }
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
        let code_str = out.exit_code.map_or_else(|| "signal/unknown".into(), |c| c.to_string());
        let err_s = String::from_utf8_lossy(&out.stderr_bytes);
        let out_s = String::from_utf8_lossy(&out.stdout_bytes);
        let mut detail = format!("--describe failed (exit {code_str})");
        if !err_s.trim().is_empty() { detail.push_str(&format!(": stderr: {}", err_s.trim())); }
        if !out_s.trim().is_empty() { detail.push_str(&format!(" | stdout: {}", out_s.trim())); }
        return Err(anyhow!("{}", format_file_error(&rs_path, &detail, spill_dir, "probe_describe")));
    }
    let mut spec: ProbeSpec = serde_json::from_slice(&out.stdout_bytes).with_context(|| format!("parse `--describe` JSON from {}", rs_path.display()))?;
    let spec_name = spec.name.trim().to_string();
    if spec_name.is_empty() {
        return Err(anyhow!("`--describe` in {} returned an empty `name`.", rs_path.display()));
    }
    if let Some(folder_slug) = probe_dir.file_name().and_then(|n| n.to_str())
        && spec_name != folder_slug
    {
        return Err(anyhow!(
            "`--describe` `name` (`{spec_name}`) in {} does not match its Probe folder slug (`{folder_slug}`). Set `\"name\": \"{folder_slug}\"` in `--describe`.",
            rs_path.display()
        ));
    }
    spec.name = spec_name;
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

/// Reject double-wrapped Probe stdin envelopes or Adapter NDJSON wire envelopes
/// passed where raw `observed` Adapter output JSON is expected.
pub fn reject_wrapped_probe_envelope(val: &Value, param_name: &str) -> Result<()> {
    let Some(obj) = val.as_object() else { return Ok(()); };
    let has_observed = obj.contains_key("observed");
    let has_envelope_key = obj.contains_key("case_id") || obj.contains_key("payload") || obj.contains_key("expected");
    if has_observed && has_envelope_key {
        return Err(anyhow!(
            "`{param_name}` must be ONLY the raw Adapter output JSON for `observed` — do NOT wrap it in `{{\"case_id\",\"payload\",\"expected\",\"observed\"}}` (Mochi injects `case_id`, `payload`, and `expected` from the case file automatically)."
        ));
    }
    // Reject Adapter NDJSON response envelopes: {"id": <str>, "ok": <bool>, "output": <any>, ...}
    let is_adapter_resp = obj.get("id").is_some_and(Value::is_string)
        && obj.get("ok").is_some_and(Value::is_boolean)
        && obj.contains_key("output")
        && obj.keys().all(|k| matches!(k.as_str(), "id" | "ok" | "output" | "error" | "metadata"));
    if is_adapter_resp {
        return Err(anyhow!(
            "`{param_name}` received an Adapter NDJSON response envelope. Pass ONLY the unwrapped `output` value from the Adapter response — Mochi strips `{{\"id\",\"ok\",\"output\"}}` automatically before piping `observed` into `probe.rs --check`."
        ));
    }
    // Reject Adapter NDJSON request envelopes: {"op": "request"|"cleanup"|"finalize", "id": <str>, "action": <str>, "payload": <any>, ...}
    let is_adapter_req = obj.get("op").and_then(Value::as_str).is_some_and(|op| matches!(op, "request" | "cleanup" | "finalize"))
        && obj.get("id").is_some_and(Value::is_string)
        && obj.get("action").is_some_and(Value::is_string)
        && obj.contains_key("payload");
    if is_adapter_req {
        return Err(anyhow!(
            "`{param_name}` received an Adapter NDJSON request envelope (`{{\"op\",\"id\",\"action\",\"payload\"}}`). Pass ONLY the unwrapped `output` value from the Adapter response — Mochi strips `{{\"id\",\"ok\",\"output\"}}` automatically before piping `observed` into `probe.rs --check`."
        ));
    }
    Ok(())
}

pub enum RustCheckOutcome {
    Pass(String),
    Fail { summary: String, exit_code: Option<i32>, silent: bool },
    PureViolation(String),
}

/// Checks whether a formatted `RequestOutcome::summary` came solely from a silent non-zero `rust check` exit
/// (i.e. `probe.rs --check` printed nothing to stdout or stderr before exiting).
pub fn is_synthesized_silent_check_summary(req_id: &str, summary: &str) -> bool {
    let trimmed = summary.trim();
    if trimmed.is_empty() { return true; }
    let needle = format!("rust check `{req_id}` exited ");
    let Some((_, rest)) = trimmed.split_once(&needle) else { return false; };
    rest.lines().next().unwrap_or("").trim().parse::<i32>().is_ok()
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
    let silent = out_s.is_empty() && err_s.is_empty();
    let msg = if ok { if out_s.is_empty() { err_s } else { out_s } }
        else if err_s.is_empty() { out_s } else if out_s.is_empty() { err_s } else { format!("{err_s}\n{out_s}") };
    let mut summary = if msg.is_empty() { format!("rust check `{}` exited {}", req.id, out.exit_code.unwrap_or(-1)) } else { msg };
    if !ok && is_cli_argv_mismatch(&summary) {
        summary.push_str("\nNote: Mochi invokes the Probe binary as `<bin> --check <case_id>` and pipes `{\"case_id\", \"payload\", \"expected\", \"observed\"}` JSON on stdin.");
    }
    Ok(if ok {
        RustCheckOutcome::Pass(summary)
    } else {
        RustCheckOutcome::Fail { summary, exit_code: out.exit_code, silent }
    })
}

pub async fn run_rust_check_caged(binary: &Path, req: &ProbeRequest, observed: &Value, timeout_ms: u64, sandbox_enabled: bool) -> Result<(bool, String)> {
    match run_rust_check_typed(binary, req, observed, timeout_ms, sandbox_enabled).await? {
        RustCheckOutcome::Pass(s) => Ok((true, s)),
        RustCheckOutcome::Fail { summary, .. } | RustCheckOutcome::PureViolation(summary) => Ok((false, summary)),
    }
}

fn is_cli_argv_mismatch(msg: &str) -> bool {
    msg.lines().any(|line| {
        let t = line.trim().to_ascii_lowercase();
        t.starts_with("usage:")
            || t.starts_with("error: unexpected argument '--check'")
            || t.starts_with("error: unrecognized option '--check'")
            || (t.starts_with("unknown ") && (t.contains("--check") || t.contains("command") || t.contains("subcommand") || t.contains("flag") || t.contains("option")))
    })
}

fn is_unhandled_case_dispatch(msg: &str) -> bool {
    msg.lines().any(|line| {
        let t = line.trim().to_ascii_lowercase();
        t.starts_with("unknown case")
            || t.starts_with("unhandled case")
            || t.starts_with("unsupported case")
            || t.starts_with("error: unknown case")
            || t.starts_with("error: unhandled case")
    })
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

fn contains_ident(hay: &str, needle: &str, require_right_boundary: bool) -> bool {
    let (hb, nb) = (hay.as_bytes(), needle.as_bytes());
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = hay[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_id(hb[abs - 1]) || !is_id(nb[0]);
        let end = abs + nb.len();
        let right_ok = !require_right_boundary || end == hb.len() || !is_id(hb[end]) || !is_id(nb[nb.len() - 1]);
        if left_ok && right_ok { return true; }
        start = abs + 1;
    }
    false
}

fn contains_method_call(hay: &str, method: &str) -> bool {
    let (hb, mb) = (hay.as_bytes(), method.as_bytes());
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < hb.len() {
        if hb[i] == b'.' && (i == 0 || hb[i - 1] != b'.') {
            let mut j = i + 1;
            while j < hb.len() && hb[j].is_ascii_whitespace() { j += 1; }
            if hb[j..].starts_with(mb) {
                let after = j + mb.len();
                if after == hb.len() || !is_id(hb[after]) {
                    let mut k = after;
                    while k < hb.len() && hb[k].is_ascii_whitespace() { k += 1; }
                    if k < hb.len() && hb[k] == b'(' { return true; }
                }
            }
        }
        i += 1;
    }
    false
}

fn audit_grouped_std_imports(norm: &str, push_hit: &mut impl FnMut(&'static str)) {
    let hb = norm.as_bytes();
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = norm[start..].find("std::") {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_id(hb[abs - 1]);
        let mut j = abs + "std::".len();
        while j < hb.len() && hb[j].is_ascii_whitespace() { j += 1; }
        if left_ok && j < hb.len() && hb[j] == b'{' {
            let mut depth = 1usize;
            let body_start = j + 1;
            let mut k = body_start;
            while k < hb.len() && depth > 0 {
                match hb[k] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                k += 1;
            }
            if depth == 0 {
                let body = &norm[body_start..k - 1];
                let mut item_start = 0usize;
                let mut inner_depth = 0usize;
                let bb = body.as_bytes();
                let mut check_item = |raw_item: &str| {
                    let item = raw_item.trim();
                    let lead: String = item.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                    match lead.as_str() {
                        "fs" => push_hit("filesystem (`std::{...fs...}`)"),
                        "net" => push_hit("network (`std::{...net...}`)"),
                        "process" => {
                            let rest = item["process".len()..].trim();
                            let only_exit = rest.strip_prefix("::exit").is_some_and(|tail| {
                                tail.is_empty()
                                    || (tail.as_bytes()[0].is_ascii_whitespace()
                                        && tail.trim_start().strip_prefix("as").is_some_and(|after| {
                                            after.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
                                        }))
                            });
                            if !only_exit {
                                push_hit("subprocess (`std::{...process...}`)");
                            }
                        }
                        _ => {}
                    }
                };
                for idx in 0..bb.len() {
                    match bb[idx] {
                        b'{' => inner_depth += 1,
                        b'}' => inner_depth = inner_depth.saturating_sub(1),
                        b',' if inner_depth == 0 => {
                            check_item(&body[item_start..idx]);
                            item_start = idx + 1;
                        }
                        _ => {}
                    }
                }
                check_item(&body[item_start..]);
            }
        }
        start = abs + "std::".len();
    }
}

/// Deterministic Stage-1 static audit rejecting forbidden OS filesystem/subprocess/network APIs in pure stdin Probes
/// (ensures `--no-sandbox` enforces the same pure-oracle contract as kernel-caged runs).
pub fn audit_probe_source_purity(src: &str) -> Vec<String> {
    let stripped = strip_rust_comments_and_strings(src);
    let mut norm = stripped;
    loop {
        let next = norm.replace(" :: ", "::").replace(":: ", "::").replace(" ::", "::");
        if next.len() == norm.len() { break; }
        norm = next;
    }
    const FORBIDDEN_EXACT: &[(&str, &str)] = &[
        ("std::fs", "filesystem (`std::fs`)"), ("::fs::", "filesystem (`::fs::`)"),
        ("fs::write", "filesystem (`fs::write`)"), ("fs::copy", "filesystem (`fs::copy`)"),
        ("fs::rename", "filesystem (`fs::rename`)"), ("fs::File", "filesystem (`fs::File`)"),
        ("fs::metadata", "filesystem (`fs::metadata`)"), ("fs::symlink_metadata", "filesystem (`fs::symlink_metadata`)"),
        ("fs::canonicalize", "filesystem (`fs::canonicalize`)"), ("File::open", "filesystem (`File::open`)"),
        ("File::create", "filesystem (`File::create`)"), ("OpenOptions", "filesystem (`OpenOptions`)"),
        ("std::process::Command", "subprocess (`std::process::Command`)"),
        ("process::Command", "subprocess (`process::Command`)"), ("Command::new", "subprocess (`Command::new`)"),
        ("std::net", "network (`std::net`)"), ("TcpStream", "network (`TcpStream`)"),
        ("TcpListener", "network (`TcpListener`)"), ("UdpSocket", "network (`UdpSocket`)"),
        ("Path::exists", "filesystem (`Path::exists`)"), ("Path::try_exists", "filesystem (`Path::try_exists`)"),
        ("Path::is_file", "filesystem (`Path::is_file`)"), ("Path::is_dir", "filesystem (`Path::is_dir`)"),
        ("Path::metadata", "filesystem (`Path::metadata`)"), ("Path::symlink_metadata", "filesystem (`Path::symlink_metadata`)"),
        ("Path::canonicalize", "filesystem (`Path::canonicalize`)"), ("Path::read_dir", "filesystem (`Path::read_dir`)"),
        ("PathBuf::exists", "filesystem (`PathBuf::exists`)"), ("PathBuf::try_exists", "filesystem (`PathBuf::try_exists`)"),
        ("PathBuf::is_file", "filesystem (`PathBuf::is_file`)"), ("PathBuf::is_dir", "filesystem (`PathBuf::is_dir`)"),
        ("PathBuf::metadata", "filesystem (`PathBuf::metadata`)"), ("PathBuf::symlink_metadata", "filesystem (`PathBuf::symlink_metadata`)"),
        ("PathBuf::canonicalize", "filesystem (`PathBuf::canonicalize`)"), ("PathBuf::read_dir", "filesystem (`PathBuf::read_dir`)"),
    ];
    const FORBIDDEN_PREFIX: &[(&str, &str)] = &[
        ("fs::read", "filesystem (`fs::read*`)"),
        ("fs::remove_", "filesystem (`fs::remove_*`)"),
        ("fs::create_dir", "filesystem (`fs::create_dir*`)"),
    ];
    const FORBIDDEN_PATH_METHODS: &[(&str, &str)] = &[
        ("exists", "filesystem (`.exists()`)"),
        ("try_exists", "filesystem (`.try_exists()`)"),
        ("is_file", "filesystem (`.is_file()`)"),
        ("is_dir", "filesystem (`.is_dir()`)"),
        ("metadata", "filesystem (`.metadata()`)"),
        ("symlink_metadata", "filesystem (`.symlink_metadata()`)"),
        ("canonicalize", "filesystem (`.canonicalize()`)"),
        ("read_dir", "filesystem (`.read_dir()`)"),
    ];
    let mut hits: Vec<&'static str> = Vec::new();
    let mut push_hit = |lbl: &'static str| {
        if !hits.contains(&lbl) { hits.push(lbl); }
    };
    for (tok, lbl) in FORBIDDEN_EXACT {
        if contains_ident(&norm, tok, true) { push_hit(lbl); }
    }
    for (pfx, lbl) in FORBIDDEN_PREFIX {
        if contains_ident(&norm, pfx, false) { push_hit(lbl); }
    }
    audit_grouped_std_imports(&norm, &mut push_hit);
    for (method, lbl) in FORBIDDEN_PATH_METHODS {
        if contains_method_call(&norm, method) { push_hit(lbl); }
    }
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
    use futures::stream::{self, StreamExt};
    let det_reqs: Vec<ProbeRequest> = spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)).cloned().collect();
    let bin_owned = binary.to_path_buf();
    let per_case_errs: Vec<Option<String>> = stream::iter(det_reqs.into_iter().map(move |req| {
        let bin_c = bin_owned.clone();
        async move {
            let sentinels = [
                ("empty `{}`", serde_json::json!({})),
                ("bogus `{\"__mochi_invalid_probe_input__\":true}`", serde_json::json!({"__mochi_invalid_probe_input__": true})),
                ("`null`", serde_json::Value::Null),
            ];
            for (label, input) in &sentinels {
                match run_rust_check_typed(&bin_c, &req, input, 5_000, sandbox_enabled).await {
                    Ok(RustCheckOutcome::Pass(_)) => return Some(format!("RustCheck `{}` exited 0 on {label} — `--check` must validate `observed` against `payload`/`expected` rather than ignoring stdin or passing vacuously.", req.id)),
                    Ok(RustCheckOutcome::PureViolation(msg)) => return Some(format!("RustCheck `{}` violated pure-oracle isolation on {label}: {msg}", req.id)),
                    Ok(RustCheckOutcome::Fail { summary, .. }) if is_cli_argv_mismatch(&summary) => return Some(format!("RustCheck `{}` rejected Mochi's `<bin> --check {}` stdin invocation ({})", req.id, req.id, summary.chars().take(240).collect::<String>())),
                    Ok(RustCheckOutcome::Fail { summary, .. }) if summary.contains("panicked at") => return Some(format!("RustCheck `{}` panicked on {label} ({}). Parse missing/malformed `observed` JSON safely without `.unwrap()` and exit 1 with a clear stderr message.", req.id, summary.chars().take(180).collect::<String>())),
                    Ok(RustCheckOutcome::Fail { summary, exit_code, .. }) if exit_code != Some(1) => {
                        let code_str = exit_code.map_or_else(|| "signal/unknown".into(), |c| c.to_string());
                        return Some(format!("RustCheck `{}` exited with unexpected status {code_str} (expected exit code 1) on {label} ({}) — handle malformed/missing `observed` safely and exit 1 with a clear stderr message.", req.id, summary.chars().take(180).collect::<String>()));
                    }
                    Ok(RustCheckOutcome::Fail { silent: true, .. }) => return Some(format!("RustCheck `{}` exited 1 silently (empty stdout and stderr) on {label} — `--check` must print the exact failing check/field to stderr before calling `std::process::exit(1)`.", req.id)),
                    Ok(RustCheckOutcome::Fail { summary, .. }) if is_unhandled_case_dispatch(&summary) => return Some(format!("RustCheck `{}` failed case dispatch on {label} ({}) — `--check` must handle every case JSON in `public/` and `private/`.", req.id, summary.chars().take(180).collect::<String>())),
                    Ok(RustCheckOutcome::Fail { .. }) => {}
                    Err(e) => return Some(format!("RustCheck `{}` failed to run on {label}: {e:#}", req.id)),
                }
            }
            None
        }
    }))
    .buffered(8)
    .collect()
    .await;
    errs.extend(per_case_errs.into_iter().flatten());
    Ok(errs)
}

/// Positive-path mechanical verification before publishing or updating a Probe:
/// verifies `smoke_observed` covers >=1 deterministic case per distinct `action` and that
/// `probe.rs --check <case_id>` exits 0 cleanly (catching runtime panics, regex compile errors,
/// and impossible `probe.rs` vs `expected` contradictions before shipping to Executor).
/// Evaluated purely in memory—never written to `public/`.
pub async fn validate_probe_smoke_observed(
    binary: &Path,
    spec: &ProbeSpec,
    smoke_observed: Option<&Value>,
    sandbox_enabled: bool,
) -> Result<Vec<String>> {
    use futures::stream::{self, StreamExt};
    let det_reqs: Vec<&ProbeRequest> = spec.requests.iter().filter(|r| matches!(r.check, CheckKind::RustCheck)).collect();
    if det_reqs.is_empty() {
        return Ok(Vec::new());
    }
    let mut actions_order: Vec<&str> = Vec::new();
    let mut action_example_id: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
    for r in &det_reqs {
        if !action_example_id.contains_key(r.action.as_str()) {
            actions_order.push(r.action.as_str());
            action_example_id.insert(r.action.as_str(), r.id.as_str());
        }
    }
    let Some(map) = smoke_observed.and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        let examples: Vec<String> = actions_order.iter().map(|a| format!("\"{}\" (action `{a}`)", action_example_id[a])).collect();
        return Ok(vec![format!(
            "`smoke_observed` is required for Probes with deterministic cases: pass a JSON object mapping `<case_id>` -> raw valid Adapter `output` JSON covering >=1 case per action (e.g. {}).",
            examples.join(", ")
        )]);
    };
    let mut errs = Vec::new();
    let mut covered_actions: HashSet<&str> = HashSet::new();
    let mut jobs: Vec<(ProbeRequest, Value)> = Vec::new();
    let pub_ids: Vec<&str> = det_reqs.iter().filter(|r| !r.is_private()).map(|r| r.id.as_str()).collect();
    let priv_ids: Vec<&str> = det_reqs.iter().filter(|r| r.is_private()).map(|r| r.id.as_str()).collect();
    for (cid, obs_val) in map {
        let Some(req) = spec.requests.iter().find(|r| r.id == *cid) else {
            errs.push(format!("`smoke_observed` key `{cid}` does not match any case ID (public: [{}], private: [{}]).", pub_ids.join(", "), priv_ids.join(", ")));
            continue;
        };
        if !matches!(req.check, CheckKind::RustCheck) {
            errs.push(format!("`smoke_observed` key `{cid}` is a `subjective` case; provide deterministic `RustCheck` case IDs only."));
            continue;
        }
        if let Err(e) = reject_wrapped_probe_envelope(obs_val, &format!("smoke_observed.{cid}")) {
            errs.push(format!("{e:#}"));
            continue;
        }
        covered_actions.insert(req.action.as_str());
        jobs.push((req.clone(), obs_val.clone()));
    }
    for action in &actions_order {
        if !covered_actions.contains(action) {
            errs.push(format!(
                "`smoke_observed` is missing coverage for deterministic action `{action}` (e.g. include case `{}`).",
                action_example_id[action]
            ));
        }
    }
    if !errs.is_empty() {
        return Ok(errs);
    }
    let bin_owned = binary.to_path_buf();
    let results: Vec<(String, Result<RustCheckOutcome>)> = stream::iter(jobs.into_iter().map(move |(req, obs)| {
        let bin_c = bin_owned.clone();
        async move {
            let cid = req.id.clone();
            let res = run_rust_check_typed(&bin_c, &req, &obs, 5_000, sandbox_enabled).await;
            (cid, res)
        }
    }))
    .buffer_unordered(8)
    .collect()
    .await;
    for (cid, res) in results {
        match res {
            Ok(RustCheckOutcome::Pass(_)) => {}
            Ok(RustCheckOutcome::PureViolation(msg)) => {
                errs.push(format!("`smoke_observed[{cid}]` triggered a pure-oracle violation: {msg}"));
            }
            Ok(RustCheckOutcome::Fail { summary, exit_code, .. }) => {
                let code_str = exit_code.map_or_else(|| "signal/unknown".into(), |c| c.to_string());
                let panic_hint = if summary.contains("panicked at") || exit_code == Some(101) {
                    " — `probe.rs` PANICKED on a valid-shaped input; fix the panic (e.g. invalid regex syntax or `.unwrap()`) before publishing"
                } else {
                    " — either `probe.rs` over-constrains valid output or your `smoke_observed` sample does not satisfy the case contract"
                };
                errs.push(format!(
                    "`smoke_observed[{cid}]` failed `--check {cid}` (exit {code_str}): {}{panic_hint}",
                    summary.chars().take(320).collect::<String>()
                ));
            }
            Err(e) => {
                errs.push(format!("`smoke_observed[{cid}]` failed to execute: {e:#}"));
            }
        }
    }
    Ok(errs)
}
