use crate::probe::ProbeSpec;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const HIGH_STAKE_THRESHOLD: u8 = 7;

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LivingLedger {
    pub project_goal: String,
    pub requirements: Vec<Requirement>,
}

impl LivingLedger {
    pub fn new(project_goal: impl Into<String>) -> Self {
        Self { project_goal: project_goal.into(), requirements: Vec::new() }
    }

    pub fn upsert(&mut self, req: Requirement) {
        if let Some(slot) = self.requirements.iter_mut().find(|r| r.id == req.id) { *slot = req; }
        else { self.requirements.push(req); }
    }

    pub fn set_probe_status(&mut self, probe_name: &str, status: RequirementStatus) {
        for req in &mut self.requirements {
            if req.probe_name.as_deref() == Some(probe_name) { req.status = status; }
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, json).with_context(|| format!("write temp ledger {}", tmp.display()))?;
        fs::rename(&tmp, path).with_context(|| format!("commit ledger {}", path.display()))?;
        Ok(())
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
        let mut next = LivingLedger::new(existing.project_goal.clone());
        let mut errors = Vec::new();
        let mut seen_ids: HashMap<String, String> = HashMap::new();
        if !probes_dir.is_dir() { return Ok((next, errors)); }

        let mut entries: Vec<_> = fs::read_dir(probes_dir)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for path in entries {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
            let file_label = path.file_name().and_then(|s| s.to_str()).unwrap_or(stem);
            if ext == "rs" {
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
            } else if ext == "json" {
                let raw = fs::read_to_string(&path)?;
                let spec: ProbeSpec = match serde_json::from_str(&raw) {
                    Ok(s) => s,
                    Err(e) => { errors.push(format!("probe '{file_label}': invalid ProbeSpec JSON ({e})")); continue; }
                };
                for r in spec.requests {
                    let id = format!("{}/{}", spec.name, r.id);
                    let status = prev_status.get(id.as_str()).copied().unwrap_or(RequirementStatus::Pending);
                    next.upsert(Requirement {
                        id, summary: r.spec_code, rationale: String::new(), context: r.action,
                        stake: if r.high_stake { 8 } else { 4 }, status, probe_name: Some(spec.name.clone()),
                    });
                }
            }
        }
        Ok((next, errors))
    }
}

#[derive(Default)]
struct DraftBlock {
    start_line: usize,
    id: Option<String>,
    summary: Option<String>,
    rationale: Option<String>,
    context: Option<String>,
    stake_raw: Option<String>,
    seen_keys: HashSet<String>,
}

/// Strictly parses & validates `//! @id / @summary / @rationale / @context / @stake (1..=10)` headers.
pub fn parse_probe_metadata_comments(source: &str, probe_name: &str) -> (Vec<Requirement>, Vec<String>) {
    let mut blocks: Vec<DraftBlock> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut current: Option<DraftBlock> = None;

    for (idx, line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        let Some(body) = trimmed.strip_prefix("//!").map(str::trim) else {
            if !trimmed.is_empty() && !trimmed.starts_with("//") { break; }
            continue;
        };
        let Some(after_at) = body.strip_prefix('@') else { continue; };
        let Some((raw_key, raw_val)) = after_at.split_once(':') else {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: malformed metadata tag '{body}' (expected `//! @key: value`)"));
            continue;
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let val = raw_val.trim();
        if key == "id" {
            if let Some(prev) = current.take() { blocks.push(prev); }
            let mut b = DraftBlock { start_line: line_no, id: Some(val.to_string()), ..Default::default() };
            b.seen_keys.insert("id".into());
            current = Some(b);
            continue;
        }
        if !matches!(key.as_str(), "summary" | "rationale" | "context" | "stake") {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: unknown metadata key '@{key}' (allowed: @id, @summary, @rationale, @context, @stake)"));
            continue;
        }
        let slot = current.get_or_insert_with(|| DraftBlock { start_line: line_no, ..Default::default() });
        if !slot.seen_keys.insert(key.clone()) {
            errors.push(format!("probe '{probe_name}.rs' line {line_no}: duplicate '@{key}' in same block"));
            continue;
        }
        match key.as_str() {
            "summary" => slot.summary = Some(val.to_string()),
            "rationale" => slot.rationale = Some(val.to_string()),
            "context" => slot.context = Some(val.to_string()),
            "stake" => slot.stake_raw = Some(val.to_string()),
            _ => {}
        }
    }
    if let Some(last) = current { blocks.push(last); }
    if blocks.is_empty() {
        errors.push(format!("probe '{probe_name}.rs': missing required //! metadata header (@id, @summary, @rationale, @context, @stake 1-10)"));
        return (Vec::new(), errors);
    }

    let mut reqs = Vec::new();
    for b in blocks {
        let mut block_ok = true;
        let id = match b.id.as_deref() {
            Some(s) if valid_id(s) => s.to_string(),
            Some(s) => { errors.push(format!("probe '{probe_name}.rs' line {}: invalid @id '{s}' (must be 2..=64 ASCII [a-zA-Z0-9_-])", b.start_line)); block_ok = false; String::new() }
            None => { errors.push(format!("probe '{probe_name}.rs' line {}: missing required '@id'", b.start_line)); block_ok = false; String::new() }
        };
        let label = if id.is_empty() { format!("line {}", b.start_line) } else { format!("@id '{id}'") };
        let summary = check_text(&b.summary, "summary", 5, 300, probe_name, &label, &mut errors, &mut block_ok);
        let rationale = check_text(&b.rationale, "rationale", 3, 500, probe_name, &label, &mut errors, &mut block_ok);
        let context = check_text(&b.context, "context", 3, 500, probe_name, &label, &mut errors, &mut block_ok);
        let stake = match b.stake_raw.as_deref() {
            Some(raw) => match raw.parse::<u8>() {
                Ok(n) if (1..=10).contains(&n) => n,
                _ => { errors.push(format!("probe '{probe_name}.rs' ({label}): @stake must be an integer 1..=10, got '{raw}'")); block_ok = false; 0 }
            },
            None => { errors.push(format!("probe '{probe_name}.rs' ({label}): missing required '@stake' (integer 1..=10)")); block_ok = false; 0 }
        };
        if block_ok {
            reqs.push(Requirement { id, summary, rationale, context, stake, status: RequirementStatus::Pending, probe_name: Some(probe_name.into()) });
        }
    }
    (reqs, errors)
}

fn valid_id(s: &str) -> bool {
    (2..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

#[allow(clippy::too_many_arguments)]
fn check_text(val: &Option<String>, key: &str, min: usize, max: usize, probe: &str, label: &str, errors: &mut Vec<String>, ok: &mut bool) -> String {
    match val.as_deref() {
        Some(s) if (min..=max).contains(&s.chars().count()) => s.to_string(),
        Some(s) => { errors.push(format!("probe '{probe}.rs' ({label}): @{key} length must be {min}..={max} chars (got {})", s.chars().count())); *ok = false; String::new() }
        None => { errors.push(format!("probe '{probe}.rs' ({label}): missing required '@{key}'")); *ok = false; String::new() }
    }
}
