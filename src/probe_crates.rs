use crate::{fs_util::{atomic_write, dir_size_bytes, load_json_or_default, lock_file, now_unix_secs, save_json_atomic}, ledger::doc_header_lines};
use anyhow::{Context, Result, anyhow, bail};
use semver::VersionReq;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::{Path, PathBuf}, process::Command as StdCommand};
use tempfile::NamedTempFile;

pub const PROBE_CRATE_PRUNE_SECS: u64 = 30 * 24 * 3600;
pub const PROBE_CRATE_MAX_TARGET_BYTES: u64 = 1_500_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateUsage { pub spec: String, pub last_used_unix: u64 }
#[derive(Debug, Default, Serialize, Deserialize)]
struct UsageRegistry { crates: BTreeMap<String, CrateUsage> }
pub fn probe_crates_dir(data_dir: &Path) -> PathBuf { data_dir.join("resources").join("probe_crates") }

pub fn parse_probe_deps(src: &str) -> Result<Vec<(String, String)>> {
    let (mut deps, mut in_cargo, mut cargo_buf) = (BTreeMap::new(), false, String::new());
    for (_, body) in doc_header_lines(src) {
        if body.starts_with("```cargo") { in_cargo = true; cargo_buf.clear(); continue; }
        if in_cargo {
            if body.starts_with("```") {
                in_cargo = false;
                let doc: toml::Table = toml::from_str(&cargo_buf).context("invalid TOML in probe ```cargo block")?;
                if let Some(v) = doc.get("dependencies") { insert_dep_table(&mut deps, v.as_table().ok_or_else(|| anyhow!("[dependencies] in probe ```cargo block must be a table"))?)?; }
                if let Some(key) = doc.keys().find(|k| k.as_str() != "dependencies") { bail!("disallowed section `[{key}]` in probe ```cargo block (only [dependencies] is allowed)"); }
            } else { cargo_buf.push_str(body); cargo_buf.push('\n'); }
            continue;
        }
        if let Some(rest) = body.strip_prefix("@deps:").map(str::trim).filter(|s| !s.is_empty()) {
            let doc: toml::Table = toml::from_str(&format!("deps = {{ {rest} }}\n")).with_context(|| format!("invalid @deps TOML: `{rest}`"))?;
            insert_dep_table(&mut deps, doc.get("deps").and_then(toml::Value::as_table).ok_or_else(|| anyhow!("failed to parse @deps inline table"))?)?;
        }
    }
    if in_cargo { bail!("unclosed ```cargo block in probe header"); }
    Ok(deps.into_iter().collect())
}

fn insert_dep_table(deps: &mut BTreeMap<String, String>, tbl: &toml::Table) -> Result<()> {
    for (name, val) in tbl { deps.insert(validate_crate_name(name)?, validate_dep_value(name, val)?); }
    Ok(())
}
fn validate_crate_name(name: &str) -> Result<String> {
    if name.is_empty() || name.len() > 64 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') { bail!("invalid crate name `{name}` in probe @deps"); }
    Ok(name.to_string())
}
fn validate_semver_req(name: &str, ver: &str) -> Result<()> {
    if ver.is_empty() || ver.len() > 64 || ver.bytes().any(|b| b < 0x20 || b == 0x7f) { bail!("invalid version spec `{ver}` for crate `{name}`"); }
    VersionReq::parse(ver).with_context(|| format!("invalid semver requirement `{ver}` for crate `{name}`"))?; Ok(())
}
fn validate_dep_value(name: &str, val: &toml::Value) -> Result<String> {
    match val {
        toml::Value::String(ver) => { validate_semver_req(name, ver)?; Ok(format!("\"{ver}\"")) }
        toml::Value::Table(tbl) => {
            let (mut version, mut features, mut default_features) = (None, None, None);
            for (k, v) in tbl {
                match k.as_str() {
                    "version" => { let ver = v.as_str().ok_or_else(|| anyhow!("crate `{name}` version must be a string"))?; validate_semver_req(name, ver)?; version = Some(ver.to_string()); }
                    "features" => {
                        let arr = v.as_array().ok_or_else(|| anyhow!("crate `{name}` features must be an array"))?;
                        let mut clean = Vec::with_capacity(arr.len());
                        for item in arr {
                            let f = item.as_str().ok_or_else(|| anyhow!("crate `{name}` feature must be a string"))?;
                            if f.is_empty() || f.len() > 64 || !f.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/' | b'.')) { bail!("invalid feature `{f}` for crate `{name}`"); }
                            clean.push(format!("\"{f}\""));
                        }
                        features = Some(clean);
                    }
                    "default-features" => default_features = Some(v.as_bool().ok_or_else(|| anyhow!("crate `{name}` default-features must be a boolean"))?),
                    other => bail!("disallowed dependency field `{other}` for crate `{name}` (allowed: version, features, default-features)"),
                }
            }
            let mut parts = vec![format!("version = \"{}\"", version.ok_or_else(|| anyhow!("crate `{name}` dependency table must specify `version`"))?)];
            if let Some(feats) = features { parts.push(format!("features = [{}]", feats.join(", "))); }
            if let Some(df) = default_features { parts.push(format!("default-features = {df}")); }
            Ok(format!("{{ {} }}", parts.join(", ")))
        }
        _ => bail!("invalid dependency spec for crate `{name}` (expected version string or inline table)"),
    }
}

fn is_cargo_home_writable(dir: &Path) -> bool {
    if dir.is_dir() {
        if NamedTempFile::new_in(dir).is_err() { return false; }
        let pkg_cache = dir.join(".package-cache");
        !pkg_cache.exists() || fs::OpenOptions::new().write(true).open(&pkg_cache).is_ok()
    } else if dir.exists() {
        false
    } else {
        dir.parent().is_some_and(|p| p.is_dir() && NamedTempFile::new_in(p).is_ok())
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn compile_probe_with_deps_in(rs_path: &Path, cache_bin_dir: &Path, pool_dir: &Path, deps: &[(String, String)]) -> Result<(PathBuf, String)> {
    let src = fs::read_to_string(rs_path).with_context(|| format!("read Rust probe {}", rs_path.display()))?;
    compile_probe_with_deps_from_src(rs_path, &src, cache_bin_dir, pool_dir, deps, None)
}
pub fn compile_probe_with_deps_from_src(rs_path: &Path, src: &str, cache_bin_dir: &Path, pool_dir: &Path, deps: &[(String, String)], spill_dir: Option<&Path>) -> Result<(PathBuf, String)> {
    let bytes = src.as_bytes();
    let source_hash = blake3::hash(bytes).to_hex().to_string();
    let stem = rs_path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
    fs::create_dir_all(cache_bin_dir)?;
    let bin_path = cache_bin_dir.join(format!("{stem}-{}", &source_hash[..12]));
    if bin_path.exists() { return Ok((bin_path, source_hash)); }
    let mut validated = BTreeMap::new();
    for (name, spec) in deps {
        let clean = validate_crate_name(name)?;
        let doc: toml::Table = toml::from_str(&format!("v = {spec}\n")).with_context(|| format!("invalid dep spec for `{clean}`"))?;
        let val = doc.get("v").ok_or_else(|| anyhow!("invalid dep spec for `{clean}`"))?;
        validated.insert(clean.clone(), validate_dep_value(&clean, val)?);
    }
    let mut dep_hasher = blake3::Hasher::new();
    for (k, v) in &validated { for part in [k.as_bytes(), b"=".as_slice(), v.as_bytes(), b"\n".as_slice()] { dep_hasher.update(part); } }
    let _lock = lock_file(&pool_dir.join("probe_crates.lock"))?;
    let (now, usage_path, target_dir) = (now_unix_secs(), pool_dir.join("usage.json"), pool_dir.join("target"));
    let (mut reg, mut pruned_any): (UsageRegistry, bool) = (load_json_or_default(&usage_path), false);
    reg.crates.retain(|k, v| { let keep = validated.contains_key(k) || now.saturating_sub(v.last_used_unix) <= PROBE_CRATE_PRUNE_SECS; if !keep { pruned_any = true; } keep });
    if pruned_any && dir_size_bytes(&target_dir) > PROBE_CRATE_MAX_TARGET_BYTES { let _ = fs::remove_dir_all(&target_dir); }
    let work_dir = pool_dir.join("manifests").join(&dep_hasher.finalize().to_hex()[..12]);
    fs::create_dir_all(work_dir.join("src"))?;
    let mut toml = String::from("[package]\nname = \"mochi_probe_bin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.dev]\nopt-level = 0\ndebug = false\n\n[dependencies]\n");
    for (name, spec) in &validated { let _ = writeln!(toml, "{name} = {spec}"); }
    atomic_write(work_dir.join("Cargo.toml"), toml)?;
    fs::write(work_dir.join("src/main.rs"), bytes)?;
    let mut cmd = StdCommand::new("cargo");
    cmd.args(["build", "--quiet", "--manifest-path"]).arg(work_dir.join("Cargo.toml")).arg("--target-dir").arg(&target_dir);
    let inherited_cargo = std::env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".cargo")));
    if !inherited_cargo.as_deref().is_some_and(is_cargo_home_writable) {
        let fallback_cargo = pool_dir.join("cargo_home");
        fs::create_dir_all(&fallback_cargo)?;
        cmd.env("CARGO_HOME", &fallback_cargo);
    }
    if validated.is_empty() { cmd.arg("--offline"); }
    if let Some(linker) = crate::rust_probe::fallback_c_linker() { cmd.env("CC", linker).env("RUSTFLAGS", format!("-C debuginfo=0 -C linker={linker}")); } else { cmd.env("RUSTFLAGS", "-C debuginfo=0"); }
    let out = crate::tool_output::run_cmd_capped(&mut cmd, crate::tool_output::MAX_SUBPROCESS_CAPTURE_BYTES)
        .with_context(|| format!("spawn cargo for {}", rs_path.display()))?;
    if !out.status.success() {
        let raw = String::from_utf8_lossy(&out.stderr);
        let body = crate::tool_output::format_bounded_output(&raw, crate::tool_output::PROBE_INLINE_ERR_BYTES, 600, 600, spill_dir, "probe_build", out.stderr_dropped);
        return Err(anyhow!("{}: {body}", rs_path.display()));
    }
    let built = target_dir.join("debug").join(if cfg!(windows) { "mochi_probe_bin.exe" } else { "mochi_probe_bin" });
    let tmp = NamedTempFile::new_in(cache_bin_dir).with_context(|| format!("create temp in {}", cache_bin_dir.display()))?;
    fs::copy(&built, tmp.path()).with_context(|| format!("copy built probe {}", built.display()))?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; let _ = fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o755)); }
    tmp.persist(&bin_path).map_err(|e| anyhow!("persist probe binary {}: {}", bin_path.display(), e.error))?;
    if !validated.is_empty() {
        for (name, spec) in validated { reg.crates.insert(name, CrateUsage { spec, last_used_unix: now }); }
        save_json_atomic(&usage_path, &reg)?;
    }
    Ok((bin_path, source_hash))
}

pub fn prune_unused_crates(pool_dir: &Path, now: u64, max_age_secs: u64) -> Result<Vec<String>> {
    if !pool_dir.exists() { return Ok(Vec::new()); }
    let _lock = lock_file(&pool_dir.join("probe_crates.lock"))?;
    let usage_path = pool_dir.join("usage.json");
    let (mut reg, mut removed): (UsageRegistry, Vec<String>) = (load_json_or_default(&usage_path), Vec::new());
    reg.crates.retain(|k, v| { let stale = now.saturating_sub(v.last_used_unix) > max_age_secs; if stale { removed.push(k.clone()); } !stale });
    if !removed.is_empty() {
        save_json_atomic(&usage_path, &reg)?;
        if reg.crates.is_empty() || dir_size_bytes(&pool_dir.join("target")) > PROBE_CRATE_MAX_TARGET_BYTES {
            let _ = fs::remove_dir_all(pool_dir.join("target")); let _ = fs::remove_dir_all(pool_dir.join("manifests"));
        }
    }
    Ok(removed)
}
