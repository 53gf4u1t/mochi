use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequirementStatus {
    Pending,
    Pass,
    Fail,
    Appeal,
    Escalated,
}

impl RequirementStatus {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Pending => "PENDING",
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Appeal => "APPEAL",
            Self::Escalated => "ESCALATED",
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
        Self {
            project_goal: project_goal.into(),
            requirements: Vec::new(),
        }
    }

    pub fn upsert(&mut self, req: Requirement) {
        if let Some(existing) = self.requirements.iter_mut().find(|r| r.id == req.id) {
            *existing = req;
        } else {
            self.requirements.push(req);
        }
    }

    pub fn set_status(&mut self, id: &str, status: RequirementStatus) -> bool {
        if let Some(req) = self.requirements.iter_mut().find(|r| r.id == id) {
            req.status = status;
            true
        } else {
            false
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create ledger dir {}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&tmp, json)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read ledger {}", path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn to_specifier_prompt(&self) -> String {
        let mut out = format!("Project Goal: {}\nRequirements:\n", self.project_goal);
        for req in &self.requirements {
            out.push_str(&format!(
                "- [{}] {} ({}) | stake={} | reason: {} | context: {}\n",
                req.status.badge(),
                req.id,
                req.summary,
                if req.high_stake { "high" } else { "low" },
                req.rationale,
                req.context
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn ledger_roundtrip_and_status_updates() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("ledger.json");
        let mut ledger = LivingLedger::new("Minimal habit tracker");
        ledger.upsert(Requirement {
            id: "req-1".into(),
            summary: "Check off daily habits".into(),
            rationale: "Core user workflow".into(),
            context: "No bloated modals".into(),
            high_stake: true,
            status: RequirementStatus::Pending,
            probe_name: Some("habit_core".into()),
        });
        assert!(ledger.set_status("req-1", RequirementStatus::Pass));
        ledger.save(&path)?;

        let loaded = LivingLedger::load(&path)?;
        assert_eq!(loaded.project_goal, "Minimal habit tracker");
        assert_eq!(loaded.requirements.len(), 1);
        assert_eq!(loaded.requirements[0].status, RequirementStatus::Pass);
        Ok(())
    }
}
