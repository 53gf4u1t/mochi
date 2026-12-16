pub use crate::probe::HIGH_STAKE_THRESHOLD;
use crate::probe::ProbeReport;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementStatus { Pending, Pass, Fail, Appeal, Escalated }

impl RequirementStatus {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Pending => "PENDING", Self::Pass => "PASS", Self::Fail => "FAIL",
            Self::Appeal => "APPEAL", Self::Escalated => "ESCALATED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Requirement {
    pub id: String,
    pub summary: String,
    pub rationale: String,
    pub context: String,
    /// Gravity/importance scale 1..=10 (1 = minor cosmetic, 7..=10 = high-stake).
    pub stake: u8,
    pub status: RequirementStatus,
    #[serde(default)]
    pub probe_name: Option<String>,
}

impl Requirement {
    pub fn is_high_stake(&self) -> bool { self.stake >= HIGH_STAKE_THRESHOLD }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequestSnapshot { pub passed: bool, pub summary: String }

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProbeRunSnapshot { pub passed: bool, #[serde(default)] pub requests: BTreeMap<String, RequestSnapshot> }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LivingLedger {
    pub requirements: Vec<Requirement>,
    #[serde(default)]
    pub probe_results: BTreeMap<String, ProbeRunSnapshot>,
}

impl LivingLedger {
    pub fn new() -> Self { Self::default() }

    pub fn upsert(&mut self, req: Requirement) {
        if let Some(slot) = self.requirements.iter_mut().find(|r| r.id == req.id) { *slot = req; }
        else { self.requirements.push(req); }
    }

    pub fn set_probe_status(&mut self, probe_name: &str, status: RequirementStatus) {
        for req in &mut self.requirements {
            if req.probe_name.as_deref() == Some(probe_name) { req.status = status; }
        }
    }

    pub fn record_probe_report(&mut self, report: &ProbeReport) {
        let escalated = report.outcomes.iter().any(|o| o.escalated);
        let status = if escalated { RequirementStatus::Escalated } else if report.all_passed() { RequirementStatus::Pass } else { RequirementStatus::Fail };
        self.set_probe_status(&report.probe_name, status);
        let requests = report.outcomes.iter().map(|o| (o.request_id.clone(), RequestSnapshot { passed: o.passed && !o.escalated, summary: o.summary.chars().take(240).collect() })).collect();
        self.probe_results.insert(report.probe_name.clone(), ProbeRunSnapshot { passed: report.all_passed() && !escalated, requests });
    }

    pub fn record_reports_to_file(ledger_path: &Path, probes_dir: &Path, reports: &[ProbeReport]) -> Result<()> {
        if reports.is_empty() { return Ok(()); }
        Self::update_locked(ledger_path, |prev| {
            let (mut ledger, _) = Self::reconcile_from_probes_dir(probes_dir, &prev).unwrap_or((prev, Vec::new()));
            for r in reports { ledger.record_probe_report(r); }
            Ok(ledger)
        })?;
        Ok(())
    }

    /// Serializes read-modify-write updates to `ledger.json` under `ledger.lock`.
    pub fn update_locked<F>(ledger_path: &Path, f: F) -> Result<Self>
    where
        F: FnOnce(Self) -> Result<Self>,
    {
        if let Some(parent) = ledger_path.parent() { fs::create_dir_all(parent)?; }
        let lock_file = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(ledger_path.with_extension("lock"))?;
        lock_file.lock()?;
        let prev = Self::load(ledger_path).unwrap_or_default();
        let next = f(prev);
        let res = match next {
            Ok(ledger) => ledger.save(ledger_path).map(|()| ledger),
            Err(e) => Err(e),
        };
        let _ = lock_file.unlock();
        res
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::fs_util::atomic_write(path, serde_json::to_string_pretty(self)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() { return Ok(Self::default()); }
        let raw = fs::read_to_string(path).with_context(|| format!("read ledger {}", path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Programmatically compiles & strictly validates `LivingLedger` from Probe files in `probes_dir`.
    /// Returns `(reconciled_ledger, validation_errors)` so Specifier gets exact diagnostics for any
    /// missing keys, unknown keys, duplicate IDs, or out-of-range values.
    pub fn reconcile_from_probes_dir(probes_dir: &Path, existing: &LivingLedger) -> Result<(Self, Vec<String>)> {
        let prev_status: HashMap<&str, RequirementStatus> =
            existing.requirements.iter().map(|r| (r.id.as_str(), r.status)).collect();
        let mut next = LivingLedger::new();
        let mut errors = Vec::new();
        let mut seen_ids: HashMap<String, String> = HashMap::new();
        if !probes_dir.is_dir() { return Ok((next, errors)); }

        let mut entries: Vec<_> = fs::read_dir(probes_dir)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        let mut active_probes: HashSet<String> = HashSet::new();
        for path in entries {
            if path.extension().and_then(|e| e.to_str()) != Some("rs") { continue; }
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
            active_probes.insert(stem.to_string());
            let file_label = path.file_name().and_then(|s| s.to_str()).unwrap_or(stem);
            let src = fs::read_to_string(&path).with_context(|| format!("read probe {}", path.display()))?;
            let (parsed, file_errs) = parse_probe_metadata_comments(&src, stem);
            errors.extend(file_errs);
            for mut req in parsed {
                if let Some(prev_file) = seen_ids.insert(req.id.clone(), file_label.to_string()) {
                    errors.push(format!("probe '{file_label}': duplicate @id '{}' (already defined in '{prev_file}')", req.id));
                    continue;
                }
                if let Some(&st) = prev_status.get(req.id.as_str()) { req.status = st; }
                next.upsert(req);
            }
        }
        for (name, snap) in &existing.probe_results {
            if active_probes.contains(name) { next.probe_results.insert(name.clone(), snap.clone()); }
        }
        Ok((next, errors))
    }
}

/// Extracts the highest valid `@stake` (1..=10) declared in a Rust Probe's `//!` metadata header.
pub fn probe_header_stake(src: &str) -> Option<u8> {
    let (reqs, _) = parse_probe_metadata_comments(src, "probe");
    reqs.into_iter().map(|r| r.stake).max()
}

/// Extracts optional `//! @constraints:` lines declared in a Rust Probe header (propagated to Executor).
pub fn probe_header_constraints(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(body) = trimmed.strip_prefix("//!").map(str::trim) else {
            if !trimmed.is_empty() && !trimmed.starts_with("//") { break; }
            continue;
        };
        if let Some(after_at) = body.strip_prefix('@')
            && let Some((k, v)) = after_at.split_once(':')
            && k.trim().eq_ignore_ascii_case("constraints")
        {
            for part in v.split(';') {
                let t = part.trim();
                if !t.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(t)) {
                    out.push(t.to_string());
                }
            }
        }
    }
    out
}

#[derive(Default)]
struct DraftBlock { start_line: usize, id: Option<String>, summary: Option<String>, rationale: Option<String>, context: Option<String>, stake_raw: Option<String>, seen_keys: HashSet<String> }

/// Strictly parses & validates `//! @id / @summary / @rationale / @context / @stake (1..=10)` headers.
pub fn parse_probe_metadata_comments(source: &str, probe_name: &str) -> (Vec<Requirement>, Vec<String>) {
    let mut blocks: Vec<DraftBlock> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut current: Option<DraftBlock> = None;
    let mut in_cargo_block = false;

    for (idx, line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        let Some(body) = trimmed.strip_prefix("//!").map(str::trim) else {
            if !trimmed.is_empty() && !trimmed.starts_with("//") { break; }
            continue;
        };
        if body.starts_with("```cargo") {
            in_cargo_block = true;
            continue;
        }
        if in_cargo_block {
            if body.starts_with("```") { in_cargo_block = false; }
            continue;
        }
        let Some(after_at) = body.strip_prefix('@') else { continue; };
        let Some((raw_key, raw_val)) = after_at.split_once(':') else {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: malformed metadata tag '{body}' (expected `//! @key: value`)"));
            continue;
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let val = raw_val.trim();
        if key == "deps" || key == "constraints" {
            // Optional Rust crate dependencies (`//! @deps:`) and Executor constraints (`//! @constraints:`).
            continue;
        }
        if key == "id" {
            if let Some(prev) = current.take() { blocks.push(prev); }
            let mut b = DraftBlock { start_line: line_no, id: Some(val.to_string()), ..Default::default() };
            b.seen_keys.insert("id".into());
            current = Some(b);
            continue;
        }
        if !matches!(key.as_str(), "summary" | "rationale" | "context" | "stake") {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: unknown metadata key '@{key}' (allowed: @id, @summary, @rationale, @context, @stake, @deps, @constraints)"));
            continue;
        }
        let slot = current.get_or_insert_with(|| DraftBlock { start_line: line_no, ..Default::default() });
        if !slot.seen_keys.insert(key.clone()) {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: duplicate '@{key}' in same block"));
            continue;
        }
        match key.as_str() { "summary" => slot.summary = Some(val.into()), "rationale" => slot.rationale = Some(val.into()), "context" => slot.context = Some(val.into()), "stake" => slot.stake_raw = Some(val.into()), _ => {} }
    }
    if let Some(last) = current { blocks.push(last); }
    if blocks.is_empty() { errors.push(format!("probe '{probe_name}.rs': missing required //! metadata header (@id, @summary, @rationale, @context, @stake 1-10)")); return (Vec::new(), errors); }

    let mut reqs = Vec::new();
    for b in blocks {
        let mut block_ok = true;
        let id = match b.id.as_deref() {
            Some(s) if valid_id(s) => s.to_string(),
            Some(s) => { errors.push(format!("probe '{probe_name}.rs' line {}: invalid @id '{s}' (must be 2..=64 ASCII [a-zA-Z0-9_-])", b.start_line)); block_ok = false; String::new() }
            None => { errors.push(format!("probe '{probe_name}.rs' line {}: missing required '@id'", b.start_line)); block_ok = false; String::new() }
        };
        let label = if id.is_empty() { format!("line {}", b.start_line) } else { format!("@id '{id}'") };
        let summary = check_text(&b.summary, "summary", 5, 1000, probe_name, &label, &mut errors, &mut block_ok);
        let rationale = check_text(&b.rationale, "rationale", 3, 1000, probe_name, &label, &mut errors, &mut block_ok);
        let context = check_text(&b.context, "context", 3, 1000, probe_name, &label, &mut errors, &mut block_ok);
        let stake = match b.stake_raw.as_deref() {
            Some(raw) => match raw.parse::<u8>() {
                Ok(n) if (1..=10).contains(&n) => n,
                _ => { errors.push(format!("probe '{probe_name}.rs' ({label}): @stake must be an integer 1..=10, got '{raw}'")); block_ok = false; 0 }
            },
            None => { errors.push(format!("probe '{probe_name}.rs' ({label}): missing required '@stake' (integer 1..=10)")); block_ok = false; 0 }
        };
        if block_ok { reqs.push(Requirement { id, summary, rationale, context, stake, status: RequirementStatus::Pending, probe_name: Some(probe_name.into()) }); }
    }
    (reqs, errors)
}

fn valid_id(s: &str) -> bool { (2..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') }

#[allow(clippy::too_many_arguments)]
fn check_text(val: &Option<String>, key: &str, min: usize, max: usize, probe: &str, label: &str, errors: &mut Vec<String>, ok: &mut bool) -> String {
    match val.as_deref() {
        Some(s) if (min..=max).contains(&s.chars().count()) => s.to_string(),
        Some(s) => { errors.push(format!("probe '{probe}.rs' ({label}): @{key} length must be {min}..={max} chars (got {})", s.chars().count())); *ok = false; String::new() }
        None => { errors.push(format!("probe '{probe}.rs' ({label}): missing required '@{key}'")); *ok = false; String::new() }
    }
}
