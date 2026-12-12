use crate::config::UserSettings;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::time::{SystemTime, UNIX_EPOCH};

pub const PROBE_CRATE_PRUNE_SECS: u64 = 30 * 24 * 3600;
pub const PROBE_CRATE_MAX_TARGET_BYTES: u64 = 1_500_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateUsage {
    pub spec: String,
    pub last_used_unix: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct UsageRegistry {
    crates: BTreeMap<String, CrateUsage>,
}

pub fn probe_crates_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("resources").join("probe_crates")
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Parses optional crate dependencies from a Probe `.rs` file header.
/// Supports `//! @deps: serde_json = "1", csv = "1"` (and inline tables `{ version = "1", features = [...] }`)
/// as well as `//! ```cargo` `[dependencies]` fenced blocks.
pub fn parse_probe_deps(src: &str) -> Result<Vec<(String, String)>> {
    let mut deps: BTreeMap<String, String> = BTreeMap::new();
    let mut in_cargo_block = false;
    let mut in_deps_section = false;

    for raw in src.lines() {
        let trimmed = raw.trim();
        let Some(comment) = trimmed.strip_prefix("//!") else {
            if !trimmed.is_empty() { break; }
            continue;
        };
        let body = comment.trim();
        if body.starts_with("```cargo") {
            in_cargo_block = true;
            in_deps_section = false;
            continue;
        }
        if in_cargo_block {
            if body.starts_with("```") {
                in_cargo_block = false;
                in_deps_section = false;
                continue;
            }
            if body.starts_with('[') {
                in_deps_section = body == "[dependencies]";
                continue;
            }
            if in_deps_section && !body.is_empty() && !body.starts_with('#') {
                let (k, v) = parse_dep_pair(body)?;
                deps.insert(k, v);
            }
            continue;
        }
        if let Some(rest) = body.strip_prefix("@deps:") {
            for item in split_top_level_commas(rest) {
                if !item.is_empty() {
                    let (k, v) = parse_dep_pair(&item)?;
                    deps.insert(k, v);
                }
            }
        }
    }
    Ok(deps.into_iter().collect())
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth, mut in_str, mut esc) = (Vec::new(), String::new(), 0usize, false, false);
    for ch in s.chars() {
        if in_str {
            cur.push(ch);
            if esc { esc = false; } else if ch == '\\' { esc = true; } else if ch == '"' { in_str = false; }
            continue;
        }
        match ch {
            '"' => { in_str = true; cur.push(ch); }
            '{' | '[' => { depth += 1; cur.push(ch); }
            '}' | ']' => { depth = depth.saturating_sub(1); cur.push(ch); }
            ',' if depth == 0 => { out.push(cur.trim().to_string()); cur.clear(); }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
    out
}

fn parse_dep_pair(item: &str) -> Result<(String, String)> {
    let (name, spec) = item.split_once('=').ok_or_else(|| anyhow!("invalid @deps entry `{item}` (expected `crate = \"version\"`)"))?;
    let (name, spec) = (name.trim(), spec.trim());
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return Err(anyhow!("invalid crate name `{name}` in @deps"));
    }
    if spec.is_empty() {
        return Err(anyhow!("empty version spec for crate `{name}` in @deps"));
    }
    Ok((name.to_string(), spec.to_string()))
}

pub fn compile_probe_with_deps(rs_path: &Path, cache_bin_dir: &Path, deps: &[(String, String)]) -> Result<(PathBuf, String)> {
    let pool_dir = probe_crates_dir(&UserSettings::data_dir());
    compile_probe_with_deps_in(rs_path, cache_bin_dir, &pool_dir, deps)
}

pub fn compile_probe_with_deps_in(rs_path: &Path, cache_bin_dir: &Path, pool_dir: &Path, deps: &[(String, String)]) -> Result<(PathBuf, String)> {
    let bytes = fs::read(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    let source_hash = blake3::hash(&bytes).to_hex().to_string();
    let short_hash = &source_hash[..12];
    let stem = rs_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
    fs::create_dir_all(cache_bin_dir)?;
    let bin_path = cache_bin_dir.join(format!("{stem}-{short_hash}"));
    if bin_path.exists() {
        return Ok((bin_path, source_hash));
    }

    fs::create_dir_all(pool_dir.join("src"))?;
    let lock_file = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(pool_dir.join("probe_crates.lock"))?;
    lock_file.lock().with_context(|| format!("lock {}", pool_dir.display()))?;

    let now = now_unix();
    let mut reg = load_usage(pool_dir);
    let mut pruned_any = false;
    let active_names: Vec<&str> = deps.iter().map(|(k, _)| k.as_str()).collect();
    reg.crates.retain(|k, v| {
        let keep = active_names.contains(&k.as_str()) || now.saturating_sub(v.last_used_unix) <= PROBE_CRATE_PRUNE_SECS;
        if !keep { pruned_any = true; }
        keep
    });
    for (name, spec) in deps {
        reg.crates.insert(name.clone(), CrateUsage { spec: spec.clone(), last_used_unix: now });
    }
    write_pool_manifest(pool_dir, &reg)?;
    fs::write(pool_dir.join("src/main.rs"), &bytes)?;

    let target_dir = pool_dir.join("target");
    if pruned_any && dir_size_bytes(&target_dir) > PROBE_CRATE_MAX_TARGET_BYTES {
        let _ = fs::remove_dir_all(&target_dir);
    }
    let out = StdCommand::new("cargo")
        .args(["build", "--quiet", "--manifest-path"])
        .arg(pool_dir.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&target_dir)
        .env("RUSTFLAGS", "-C debuginfo=0")
        .output()
        .with_context(|| format!("spawn cargo for probe {}", rs_path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("cargo build failed on {}:\n{stderr}", rs_path.display()));
    }

    let built = target_dir.join("debug").join(if cfg!(windows) { "mochi_probe_bin.exe" } else { "mochi_probe_bin" });
    let tmp_bin = cache_bin_dir.join(format!("{stem}-{short_hash}.tmp.{}", std::process::id()));
    fs::copy(&built, &tmp_bin).with_context(|| format!("copy built probe {}", built.display()))?;
    fs::rename(&tmp_bin, &bin_path)?;
    save_usage(pool_dir, &reg)?;
    Ok((bin_path, source_hash))
}

pub fn prune_unused_crates(pool_dir: &Path, now: u64, max_age_secs: u64) -> Result<Vec<String>> {
    if !pool_dir.exists() { return Ok(Vec::new()); }
    let lock_file = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(pool_dir.join("probe_crates.lock"))?;
    lock_file.lock()?;
    let mut reg = load_usage(pool_dir);
    let mut removed = Vec::new();
    reg.crates.retain(|k, v| {
        if now.saturating_sub(v.last_used_unix) > max_age_secs {
            removed.push(k.clone());
            false
        } else { true }
    });
    if !removed.is_empty() {
        write_pool_manifest(pool_dir, &reg)?;
        save_usage(pool_dir, &reg)?;
        if reg.crates.is_empty() || dir_size_bytes(&pool_dir.join("target")) > PROBE_CRATE_MAX_TARGET_BYTES {
            let _ = fs::remove_dir_all(pool_dir.join("target"));
        }
    }
    Ok(removed)
}

fn write_pool_manifest(pool_dir: &Path, reg: &UsageRegistry) -> Result<()> {
    let mut toml = String::from("[package]\nname = \"mochi_probe_bin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.dev]\nopt-level = 0\ndebug = false\n\n[dependencies]\n");
    for (name, u) in &reg.crates {
        toml.push_str(&format!("{name} = {}\n", u.spec));
    }
    fs::write(pool_dir.join("Cargo.toml"), toml)?;
    Ok(())
}

fn load_usage(pool_dir: &Path) -> UsageRegistry {
    fs::read_to_string(pool_dir.join("usage.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn save_usage(pool_dir: &Path, reg: &UsageRegistry) -> Result<()> {
    fs::write(pool_dir.join("usage.json"), serde_json::to_string_pretty(reg)?)?;
    Ok(())
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else { return 0; };
    rd.flatten().map(|e| {
        let p = e.path();
        if p.is_dir() { dir_size_bytes(&p) } else { fs::metadata(&p).map(|m| m.len()).unwrap_or(0) }
    }).sum()
}
