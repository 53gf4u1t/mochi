use crate::config::UserSettings;
use crate::fs_util::dir_size_bytes;
use anyhow::{Context, Result, anyhow, bail};
use semver::VersionReq;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::time::{SystemTime, UNIX_EPOCH};
use tempfile::NamedTempFile;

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

/// Parses & strictly validates optional crate dependencies from a Probe `.rs` file header.
/// Supports `//! @deps: serde_json = "1", csv = { version = "1", features = ["serde"] }`
/// and `//! ```cargo` `[dependencies]` fenced blocks using standard `toml` + `semver`.
/// Rejects path/git/registry/package overrides and any TOML injection.
pub fn parse_probe_deps(src: &str) -> Result<Vec<(String, String)>> {
    let mut deps: BTreeMap<String, String> = BTreeMap::new();
    let mut in_cargo_block = false;
    let mut cargo_buf = String::new();

    for raw in src.lines() {
        let trimmed = raw.trim();
        let Some(comment) = trimmed.strip_prefix("//!") else {
            if !trimmed.is_empty() && !trimmed.starts_with("//") { break; }
            continue;
        };
        let body = comment.trim();
        if body.starts_with("```cargo") {
            in_cargo_block = true;
            cargo_buf.clear();
            continue;
        }
        if in_cargo_block {
            if body.starts_with("```") {
                in_cargo_block = false;
                let doc: toml::Table = toml::from_str(&cargo_buf)
                    .context("invalid TOML in probe ```cargo block")?;
                if let Some(dep_val) = doc.get("dependencies") {
                    let dep_tbl = dep_val.as_table()
                        .ok_or_else(|| anyhow!("[dependencies] in probe ```cargo block must be a table"))?;
                    for (name, val) in dep_tbl {
                        deps.insert(validate_crate_name(name)?, validate_dep_value(name, val)?);
                    }
                }
                for key in doc.keys() {
                    if key != "dependencies" {
                        bail!("disallowed section `[{key}]` in probe ```cargo block (only [dependencies] is allowed)");
                    }
                }
                continue;
            }
            cargo_buf.push_str(body);
            cargo_buf.push('\n');
            continue;
        }
        if let Some(rest) = body.strip_prefix("@deps:") {
            let trimmed_rest = rest.trim();
            if trimmed_rest.is_empty() { continue; }
            let wrapped = format!("deps = {{ {trimmed_rest} }}\n");
            let doc: toml::Table = toml::from_str(&wrapped)
                .with_context(|| format!("invalid @deps TOML: `{trimmed_rest}`"))?;
            let dep_tbl = doc.get("deps").and_then(toml::Value::as_table)
                .ok_or_else(|| anyhow!("failed to parse @deps inline table"))?;
            for (name, val) in dep_tbl {
                deps.insert(validate_crate_name(name)?, validate_dep_value(name, val)?);
            }
        }
    }
    if in_cargo_block {
        bail!("unclosed ```cargo block in probe header");
    }
    Ok(deps.into_iter().collect())
}

fn validate_crate_name(name: &str) -> Result<String> {
    if name.is_empty() || name.len() > 64 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        bail!("invalid crate name `{name}` in probe @deps");
    }
    Ok(name.to_string())
}

fn validate_dep_value(name: &str, val: &toml::Value) -> Result<String> {
    match val {
        toml::Value::String(ver) => {
            validate_semver_req(name, ver)?;
            Ok(format!("\"{ver}\""))
        }
        toml::Value::Table(tbl) => {
            let mut version: Option<String> = None;
            let mut features: Option<Vec<String>> = None;
            let mut default_features: Option<bool> = None;
            for (k, v) in tbl {
                match k.as_str() {
                    "version" => {
                        let ver = v.as_str().ok_or_else(|| anyhow!("crate `{name}` version must be a string"))?;
                        validate_semver_req(name, ver)?;
                        version = Some(ver.to_string());
                    }
                    "features" => {
                        let arr = v.as_array().ok_or_else(|| anyhow!("crate `{name}` features must be an array"))?;
                        let mut clean_arr = Vec::with_capacity(arr.len());
                        for item in arr {
                            let f = item.as_str().ok_or_else(|| anyhow!("crate `{name}` feature must be a string"))?;
                            if f.is_empty() || f.len() > 64 || !f.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/' | b'.')) {
                                bail!("invalid feature `{f}` for crate `{name}`");
                            }
                            clean_arr.push(format!("\"{f}\""));
                        }
                        features = Some(clean_arr);
                    }
                    "default-features" => {
                        let b = v.as_bool().ok_or_else(|| anyhow!("crate `{name}` default-features must be a boolean"))?;
                        default_features = Some(b);
                    }
                    other => {
                        bail!("disallowed dependency field `{other}` for crate `{name}` (allowed: version, features, default-features)");
                    }
                }
            }
            let ver = version.ok_or_else(|| anyhow!("crate `{name}` dependency table must specify `version`"))?;
            let mut parts = vec![format!("version = \"{ver}\"")];
            if let Some(feats) = features {
                parts.push(format!("features = [{}]", feats.join(", ")));
            }
            if let Some(df) = default_features {
                parts.push(format!("default-features = {df}"));
            }
            Ok(format!("{{ {} }}", parts.join(", ")))
        }
        _ => bail!("invalid dependency spec for crate `{name}` (expected version string or inline table)"),
    }
}

fn validate_semver_req(name: &str, ver: &str) -> Result<()> {
    if ver.is_empty() || ver.len() > 64 || ver.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("invalid version spec `{ver}` for crate `{name}`");
    }
    VersionReq::parse(ver).with_context(|| format!("invalid semver requirement `{ver}` for crate `{name}`"))?;
    Ok(())
}

pub fn compile_probe_with_deps(rs_path: &Path, cache_bin_dir: &Path, deps: &[(String, String)]) -> Result<(PathBuf, String)> {
    let pool_dir = probe_crates_dir(&UserSettings::data_dir());
    compile_probe_with_deps_in(rs_path, cache_bin_dir, &pool_dir, deps)
}

struct LockGuard(File);
impl Drop for LockGuard { fn drop(&mut self) { let _ = self.0.unlock(); } }
fn acquire_pool_lock(pool_dir: &Path) -> Result<LockGuard> {
    fs::create_dir_all(pool_dir)?;
    let f = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(pool_dir.join("probe_crates.lock"))?;
    f.lock().with_context(|| format!("lock {}", pool_dir.display()))?;
    Ok(LockGuard(f))
}

/// Compiles a Rust probe with ONLY its own validated dependencies (preventing one broken crate
/// from poisoning other probes), while sharing a single `CARGO_TARGET_DIR` for fast `.rlib` reuse.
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

    // Re-validate every dep even if callers construct tuples directly.
    let mut validated = BTreeMap::new();
    for (name, spec) in deps {
        let clean_name = validate_crate_name(name)?;
        let doc: toml::Table = toml::from_str(&format!("v = {spec}\n"))
            .with_context(|| format!("invalid dep spec for `{clean_name}`"))?;
        let clean_spec = validate_dep_value(&clean_name, doc.get("v").unwrap())?;
        validated.insert(clean_name, clean_spec);
    }

    let mut dep_hasher = blake3::Hasher::new();
    for (k, v) in &validated {
        dep_hasher.update(k.as_bytes());
        dep_hasher.update(b"=");
        dep_hasher.update(v.as_bytes());
        dep_hasher.update(b"\n");
    }
    let dep_set_id = &dep_hasher.finalize().to_hex()[..12];

    let _lock = acquire_pool_lock(pool_dir)?;
    let now = now_unix();
    let mut reg = load_usage(pool_dir);
    let mut pruned_any = false;
    reg.crates.retain(|k, v| {
        let keep = validated.contains_key(k) || now.saturating_sub(v.last_used_unix) <= PROBE_CRATE_PRUNE_SECS;
        if !keep { pruned_any = true; }
        keep
    });

    let target_dir = pool_dir.join("target");
    if pruned_any && dir_size_bytes(&target_dir) > PROBE_CRATE_MAX_TARGET_BYTES {
        let _ = fs::remove_dir_all(&target_dir);
    }

    let work_dir = pool_dir.join("manifests").join(dep_set_id);
    fs::create_dir_all(work_dir.join("src"))?;
    write_manifest(&work_dir.join("Cargo.toml"), &validated)?;
    fs::write(work_dir.join("src/main.rs"), &bytes)?;

    let mut cmd = StdCommand::new("cargo");
    cmd.args(["build", "--quiet", "--manifest-path"])
        .arg(work_dir.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&target_dir);
    if let Some(linker) = crate::rust_probe::fallback_c_linker() {
        cmd.env("CC", linker)
            .env("RUSTFLAGS", format!("-C debuginfo=0 -C linker={linker}"));
    } else {
        cmd.env("RUSTFLAGS", "-C debuginfo=0");
    }
    let out = cmd
        .output()
        .with_context(|| format!("spawn cargo for probe {}", rs_path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("cargo build failed on {}:\n{stderr}", rs_path.display()));
    }

    let built = target_dir.join("debug").join(if cfg!(windows) { "mochi_probe_bin.exe" } else { "mochi_probe_bin" });
    let tmp = NamedTempFile::new_in(cache_bin_dir).with_context(|| format!("create temp in {}", cache_bin_dir.display()))?;
    fs::copy(&built, tmp.path()).with_context(|| format!("copy built probe {}", built.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o755));
    }
    tmp.persist(&bin_path).map_err(|e| anyhow!("persist probe binary {}: {}", bin_path.display(), e.error))?;

    // Only persist usage metadata AFTER a successful build so broken deps never pollute the pool.
    for (name, spec) in validated {
        reg.crates.insert(name, CrateUsage { spec, last_used_unix: now });
    }
    save_usage(pool_dir, &reg)?;
    Ok((bin_path, source_hash))
}

pub fn prune_unused_crates(pool_dir: &Path, now: u64, max_age_secs: u64) -> Result<Vec<String>> {
    if !pool_dir.exists() { return Ok(Vec::new()); }
    let _lock = acquire_pool_lock(pool_dir)?;
    let mut reg = load_usage(pool_dir);
    let mut removed = Vec::new();
    reg.crates.retain(|k, v| {
        if now.saturating_sub(v.last_used_unix) > max_age_secs {
            removed.push(k.clone());
            false
        } else { true }
    });
    if !removed.is_empty() {
        save_usage(pool_dir, &reg)?;
        if reg.crates.is_empty() || dir_size_bytes(&pool_dir.join("target")) > PROBE_CRATE_MAX_TARGET_BYTES {
            let _ = fs::remove_dir_all(pool_dir.join("target"));
            let _ = fs::remove_dir_all(pool_dir.join("manifests"));
        }
    }
    Ok(removed)
}

fn write_manifest(path: &Path, deps: &BTreeMap<String, String>) -> Result<()> {
    let mut toml = String::from("[package]\nname = \"mochi_probe_bin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.dev]\nopt-level = 0\ndebug = false\n\n[dependencies]\n");
    for (name, spec) in deps {
        let _ = writeln!(toml, "{name} = {spec}");
    }
    crate::fs_util::atomic_write(path, toml)
}

fn load_usage(pool_dir: &Path) -> UsageRegistry {
    fs::read_to_string(pool_dir.join("usage.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn save_usage(pool_dir: &Path, reg: &UsageRegistry) -> Result<()> {
    crate::fs_util::atomic_write(pool_dir.join("usage.json"), serde_json::to_string_pretty(reg)?)
}
