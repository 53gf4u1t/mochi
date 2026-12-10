use crate::probe::ProbeSpec;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    pub high_stake: bool,
    pub status: RequirementStatus,
    pub probe_name: Option<String>,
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
        if let Some(existing) = self.requirements.iter_mut().find(|r| r.id == req.id) { *existing = req; }
        else { self.requirements.push(req); }
    }

    pub fn set_status(&mut self, id: &str, status: RequirementStatus) -> bool {
        if let Some(req) = self.requirements.iter_mut().find(|r| r.id == id) { req.status = status; true } else { false }
    }

    pub fn set_probe_status(&mut self, probe_name: &str, status: RequirementStatus) {
        for req in self.requirements.iter_mut().filter(|r| r.probe_name.as_deref() == Some(probe_name)) {
            req.status = status;
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("create ledger dir {}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() { return Ok(Self::default()); }
        let raw = fs::read_to_string(path).with_context(|| format!("read ledger {}", path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Programmatically reconciles the LivingLedger from Probe files in `probes_dir`
    /// (`//! @id/@summary/@rationale/@context/@high_stake` metadata comments in `.rs` Probes
    /// and fallback `.json` ProbeSpecs), preserving prior pass/fail/appeal statuses.
    pub fn reconcile_from_probes_dir(probes_dir: &Path, existing: &LivingLedger) -> Result<Self> {
        let prev_status: HashMap<&str, RequirementStatus> = existing.requirements.iter().map(|r| (r.id.as_str(), r.status)).collect();
        let mut next = Self::new(existing.project_goal.clone());
        if !probes_dir.is_dir() { return Ok(next); }

        let mut paths: Vec<_> = fs::read_dir(probes_dir)?.filter_map(|e| e.ok().map(|x| x.path())).collect();
        paths.sort();
        for p in paths {
            let ext = p.extension().and_then(|s| s.to_str());
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("probe");
            if ext == Some("rs") && let Ok(src) = fs::read_to_string(&p) {
                let mut parsed = parse_probe_metadata_comments(&src, stem);
                if parsed.is_empty() {
                    parsed.push(Requirement {
                        id: stem.into(), summary: format!("Probe {stem}"), rationale: String::new(),
                        context: String::new(), high_stake: false, status: RequirementStatus::Pending, probe_name: Some(stem.into()),
                    });
                }
                for mut req in parsed {
                    if let Some(&st) = prev_status.get(req.id.as_str()) { req.status = st; }
                    next.upsert(req);
                }
            } else if ext == Some("json") && let Ok(raw) = fs::read_to_string(&p) && let Ok(spec) = serde_json::from_str::<ProbeSpec>(&raw) {
                for r in spec.requests {
                    let id = format!("{}/{}", spec.name, r.id);
                    let status = prev_status.get(id.as_str()).copied().unwrap_or(RequirementStatus::Pending);
                    next.upsert(Requirement {
                        id, summary: r.spec_code, rationale: String::new(), context: spec.name.clone(),
                        high_stake: r.high_stake, status, probe_name: Some(spec.name.clone()),
                    });
                }
            }
        }
        Ok(next)
    }

    pub fn to_specifier_prompt(&self) -> String {
        let mut out = format!("Project Goal: {}\nRequirements:\n", self.project_goal);
        for req in &self.requirements {
            out.push_str(&format!(
                "- [{}] {} ({}) | stake={} | reason: {} | context: {}\n",
                req.status.badge(), req.id, req.summary,
                if req.high_stake { "high" } else { "low" }, req.rationale, req.context
            ));
        }
        out
    }
}

/// Parses structured `//! @id / @summary / @rationale / @context / @high_stake` header comments
/// from a Rust Probe source file into Requirements. Multiple `@id:` blocks per file are supported.
pub fn parse_probe_metadata_comments(source: &str, probe_name: &str) -> Vec<Requirement> {
    let mut out = Vec::new();
    let mut cur: Option<Requirement> = None;
    let flush = |cur: &mut Option<Requirement>, out: &mut Vec<Requirement>| {
        if let Some(mut r) = cur.take() {
            if r.id.is_empty() { r.id = format!("{probe_name}-{}", out.len() + 1); }
            if !r.summary.is_empty() || r.id != probe_name { out.push(r); }
        }
    };
    let fresh = |probe_name: &str| Requirement {
        id: String::new(), summary: String::new(), rationale: String::new(),
        context: String::new(), high_stake: false, status: RequirementStatus::Pending, probe_name: Some(probe_name.into()),
    };
    for line in source.lines() {
        let tr = line.trim();
        let Some(body) = tr.strip_prefix("//!").or_else(|| tr.strip_prefix("//")).map(str::trim) else {
            if !tr.is_empty() && cur.is_some() { break; }
            continue;
        };
        let Some(rest) = body.strip_prefix('@') else { continue; };
        let Some((k, v)) = rest.split_once(':') else { continue; };
        let (key, val) = (k.trim().to_ascii_lowercase(), v.trim());
        if key == "id" {
            if cur.as_ref().is_some_and(|r| !r.id.is_empty() || !r.summary.is_empty()) { flush(&mut cur, &mut out); }
            let slot = cur.get_or_insert_with(|| fresh(probe_name));
            slot.id = val.to_string();
        } else {
            let slot = cur.get_or_insert_with(|| fresh(probe_name));
            match key.as_str() {
                "summary" | "requirement" => slot.summary = val.to_string(),
                "rationale" | "reason" => slot.rationale = val.to_string(),
                "context" => slot.context = val.to_string(),
                "high_stake" | "high-stake" => slot.high_stake = matches!(val.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "high"),
                _ => {}
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}
