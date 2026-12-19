pub use crate::probe::HIGH_STAKE_THRESHOLD;
use crate::{fs_util::{lock_file, save_json_atomic}, probe::{DEFAULT_STAKE, ProbeReport}};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, HashMap, HashSet}, fs, path::{Path, PathBuf}};

pub const PROBE_META_FILE: &str = "meta.json";

fn default_meta_stake() -> u8 { DEFAULT_STAKE }
fn is_false(b: &bool) -> bool { !*b }

/// Runtime-managed Probe folder metadata (`probes/<slug>/meta.json`), auto-populated from
/// Companion's plan so Specifier never copy-pastes `@id`/`@stake`/`@constraints` comments.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProbeMeta {
    pub id: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub rationale: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub context: String,
    #[serde(default = "default_meta_stake")] pub stake: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")] pub baseline_already_passing: bool,
}
impl Default for ProbeMeta {
    fn default() -> Self {
        Self { id: String::new(), summary: String::new(), rationale: String::new(), context: String::new(), stake: DEFAULT_STAKE, constraints: Vec::new(), baseline_already_passing: false }
    }
}

pub fn probe_meta_path(probe_dir: &Path) -> PathBuf { probe_dir.join(PROBE_META_FILE) }

pub fn load_probe_meta(probe_dir: &Path) -> Result<Option<ProbeMeta>> {
    let p = probe_meta_path(probe_dir);
    if !p.is_file() { return Ok(None); }
    let raw = fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
    let meta: ProbeMeta = serde_json::from_str(&raw).with_context(|| format!("parse {}", p.display()))?;
    Ok(Some(meta))
}

pub fn save_probe_meta(probe_dir: &Path, meta: &ProbeMeta) -> Result<()> {
    fs::create_dir_all(probe_dir)?;
    save_json_atomic(&probe_meta_path(probe_dir), meta)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementStatus { Pending, Pass, Fail, Appeal, Escalated }
impl RequirementStatus {
    pub fn badge(self) -> &'static str { match self { Self::Pending => "PENDING", Self::Pass => "PASS", Self::Fail => "FAIL", Self::Appeal => "APPEAL", Self::Escalated => "ESCALATED" } }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Requirement { pub id: String, pub summary: String, pub rationale: String, pub context: String, pub stake: u8, pub status: RequirementStatus, #[serde(default)] pub probe_name: Option<String> }
impl Requirement { pub fn is_high_stake(&self) -> bool { self.stake >= HIGH_STAKE_THRESHOLD } }

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequestSnapshot { pub passed: bool, pub summary: String }
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProbeRunSnapshot { pub passed: bool, #[serde(default)] pub requests: BTreeMap<String, RequestSnapshot> }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LivingLedger { pub requirements: Vec<Requirement>, #[serde(default)] pub probe_results: BTreeMap<String, ProbeRunSnapshot> }

impl LivingLedger {
    pub fn new() -> Self { Self::default() }
    pub fn upsert(&mut self, req: Requirement) { if let Some(slot) = self.requirements.iter_mut().find(|r| r.id == req.id) { *slot = req; } else { self.requirements.push(req); } }
    pub fn set_probe_status(&mut self, probe_name: &str, status: RequirementStatus) { for req in &mut self.requirements { if req.probe_name.as_deref() == Some(probe_name) { req.status = status; } } }
    pub fn record_probe_report(&mut self, report: &ProbeReport) {
        let escalated = report.outcomes.iter().any(|o| o.escalated);
        self.set_probe_status(&report.probe_name, if escalated { RequirementStatus::Escalated } else if report.all_passed() { RequirementStatus::Pass } else { RequirementStatus::Fail });
        let requests = report.outcomes.iter().map(|o| (o.request_id.clone(), RequestSnapshot { passed: o.passed && !o.escalated, summary: o.summary.chars().take(240).collect() })).collect();
        self.probe_results.insert(report.probe_name.clone(), ProbeRunSnapshot { passed: report.all_passed() && !escalated, requests });
    }
    pub fn record_reports_to_file(ledger_path: &Path, probes_dir: &Path, reports: &[ProbeReport]) -> Result<()> {
        if reports.is_empty() { return Ok(()); }
        Self::update_locked(ledger_path, |prev| { let (mut l, _) = Self::reconcile_from_probes_dir(probes_dir, &prev).unwrap_or((prev, Vec::new())); for r in reports { l.record_probe_report(r); } Ok(l) })?;
        Ok(())
    }
    pub fn update_locked<F: FnOnce(Self) -> Result<Self>>(ledger_path: &Path, f: F) -> Result<Self> {
        let _lock = lock_file(&ledger_path.with_extension("lock"))?;
        let ledger = f(Self::load(ledger_path)?)?;
        ledger.save(ledger_path)?; Ok(ledger)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> { save_json_atomic(path.as_ref(), self) }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() { return Ok(Self::default()); }
        Ok(serde_json::from_str(&fs::read_to_string(path).with_context(|| format!("read ledger {}", path.display()))?)?)
    }
    pub fn reconcile_from_probes_dir(probes_dir: &Path, existing: &LivingLedger) -> Result<(Self, Vec<String>)> {
        let prev_status: HashMap<&str, RequirementStatus> = existing.requirements.iter().map(|r| (r.id.as_str(), r.status)).collect();
        let (mut next, mut errors, mut seen_ids, mut active_probes) = (LivingLedger::new(), Vec::new(), HashMap::new(), HashSet::new());
        if !probes_dir.is_dir() { return Ok((next, errors)); }
        let mut entries: Vec<_> = fs::read_dir(probes_dir)?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for path in entries {
            if !path.is_dir() { continue; }
            let rs_path = path.join("probe.rs");
            if !rs_path.is_file() { continue; }
            let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("probe");
            active_probes.insert(stem.to_string());
            let file_label = format!("{stem}/probe.rs");
            let (parsed, file_errs) = match load_probe_meta(&path) {
                Ok(Some(meta)) => {
                    let id = if meta.id.trim().is_empty() { stem.to_string() } else { meta.id.trim().to_string() };
                    let stake = if (1..=10).contains(&meta.stake) { meta.stake } else { DEFAULT_STAKE };
                    (vec![Requirement { id, summary: meta.summary, rationale: meta.rationale, context: meta.context, stake, status: RequirementStatus::Pending, probe_name: Some(stem.into()) }], Vec::new())
                }
                Ok(None) => parse_probe_metadata_comments(&fs::read_to_string(&rs_path).with_context(|| format!("read probe {}", rs_path.display()))?, stem),
                Err(e) => (Vec::new(), vec![format!("probe '{stem}/meta.json': {e}")]),
            };
            errors.extend(file_errs);
            for mut req in parsed {
                if let Some(prev_file) = seen_ids.insert(req.id.clone(), file_label.clone()) { errors.push(format!("probe '{file_label}': duplicate @id '{}' (already defined in '{prev_file}')", req.id)); continue; }
                if let Some(&st) = prev_status.get(req.id.as_str()) { req.status = st; }
                next.upsert(req);
            }
        }
        for (name, snap) in &existing.probe_results { if active_probes.contains(name) { next.probe_results.insert(name.clone(), snap.clone()); } }
        Ok((next, errors))
    }
}

pub(crate) fn doc_header_lines(src: &str) -> impl Iterator<Item = (usize, &str)> {
    src.lines().enumerate().take_while(|(_, l)| { let t = l.trim(); t.is_empty() || t.starts_with("//") }).filter_map(|(i, l)| l.trim().strip_prefix("//!").map(|b| (i + 1, b.trim())))
}
pub fn probe_header_stake(src: &str) -> Option<u8> { parse_probe_metadata_comments(src, "probe").0.into_iter().map(|r| r.stake).max() }
pub fn probe_header_summary_and_context(src: &str) -> (Option<String>, Option<String>) {
    let (reqs, _) = parse_probe_metadata_comments(src, "probe");
    let join_unique = |vals: Vec<String>| -> Option<String> {
        let mut out: Vec<String> = Vec::new();
        for t in vals.iter().map(|v| v.trim()).filter(|t| !t.is_empty()) { if !out.iter().any(|x| x.eq_ignore_ascii_case(t)) { out.push(t.to_string()); } }
        (!out.is_empty()).then(|| out.join(" | "))
    };
    (join_unique(reqs.iter().map(|r| r.summary.clone()).collect()), join_unique(reqs.iter().map(|r| r.context.clone()).collect()))
}

#[derive(Default)]
struct DraftBlock { start_line: usize, id: Option<String>, summary: Option<String>, rationale: Option<String>, context: Option<String>, stake_raw: Option<String>, seen_keys: HashSet<String> }

pub fn parse_probe_metadata_comments(source: &str, probe_name: &str) -> (Vec<Requirement>, Vec<String>) {
    let (mut blocks, mut errors, mut current, mut in_cargo) = (Vec::new(), Vec::new(), None::<DraftBlock>, false);
    for (line_no, body) in doc_header_lines(source) {
        if body.starts_with("```cargo") { in_cargo = true; continue; }
        if in_cargo { if body.starts_with("```") { in_cargo = false; } continue; }
        let Some(after_at) = body.strip_prefix('@') else { continue; };
        let Some((raw_key, raw_val)) = after_at.split_once(':') else { errors.push(format!("probe '{probe_name}.rs' line {line_no}: malformed metadata tag '{body}' (expected `//! @key: value`)")); continue; };
        let (key, val) = (raw_key.trim().to_ascii_lowercase(), raw_val.trim());
        if key == "deps" { continue; }
        if key == "id" {
            if let Some(prev) = current.take() { blocks.push(prev); }
            let mut b = DraftBlock { start_line: line_no, id: Some(val.to_string()), ..Default::default() }; b.seen_keys.insert("id".into()); current = Some(b); continue;
        }
        if !matches!(key.as_str(), "summary" | "rationale" | "context" | "stake") { errors.push(format!("probe '{probe_name}.rs' line {line_no}: unknown metadata key '@{key}' (allowed: @id, @summary, @rationale, @context, @stake, @deps)")); continue; }
        let slot = current.get_or_insert_with(|| DraftBlock { start_line: line_no, ..Default::default() });
        if !slot.seen_keys.insert(key.clone()) { errors.push(format!("probe '{probe_name}.rs' line {line_no}: duplicate '@{key}' in same block")); continue; }
        match key.as_str() { "summary" => slot.summary = Some(val.into()), "rationale" => slot.rationale = Some(val.into()), "context" => slot.context = Some(val.into()), "stake" => slot.stake_raw = Some(val.into()), _ => {} }
    }
    if let Some(last) = current { blocks.push(last); }
    if blocks.is_empty() { errors.push(format!("probe '{probe_name}.rs': missing meta.json or //! metadata header (@id, @summary)")); return (Vec::new(), errors); }
    let mut reqs = Vec::new();
    for b in blocks {
        let mut ok = true;
        let id = match b.id.as_deref() {
            Some(s) if (2..=64).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_') => s.to_string(),
            Some(s) => { errors.push(format!("probe '{probe_name}.rs' line {}: invalid @id '{s}' (must be 2..=64 ASCII [a-zA-Z0-9_-])", b.start_line)); ok = false; String::new() }
            None => { errors.push(format!("probe '{probe_name}.rs' line {}: missing required '@id'", b.start_line)); ok = false; String::new() }
        };
        let label = if id.is_empty() { format!("line {}", b.start_line) } else { format!("@id '{id}'") };
        let summary = match b.summary.as_deref() {
            Some(s) if (5..=1000).contains(&s.chars().count()) => s.to_string(),
            Some(s) => { errors.push(format!("probe '{probe_name}.rs' ({label}): @summary length must be 5..=1000 chars (got {})", s.chars().count())); ok = false; String::new() }
            None => { errors.push(format!("probe '{probe_name}.rs' ({label}): missing required '@summary'")); ok = false; String::new() }
        };
        let mut check_opt = |val: &Option<String>, key: &str| match val.as_deref() {
            Some(s) if s.chars().count() <= 1000 => s.to_string(),
            Some(s) => { errors.push(format!("probe '{probe_name}.rs' ({label}): @{key} length must be <= 1000 chars (got {})", s.chars().count())); ok = false; String::new() }
            None => String::new(),
        };
        let (rationale, context) = (check_opt(&b.rationale, "rationale"), check_opt(&b.context, "context"));
        let stake = match b.stake_raw.as_deref() {
            Some(raw) => match raw.parse::<u8>() { Ok(n) if (1..=10).contains(&n) => n, _ => { errors.push(format!("probe '{probe_name}.rs' ({label}): @stake must be an integer 1..=10, got '{raw}'")); ok = false; 0 } }
            None => DEFAULT_STAKE,
        };
        if ok { reqs.push(Requirement { id, summary, rationale, context, stake, status: RequirementStatus::Pending, probe_name: Some(probe_name.into()) }); }
    }
    (reqs, errors)
}
