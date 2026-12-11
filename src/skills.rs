use std::{collections::{BTreeMap, HashSet}, fs, path::{Component, Path, PathBuf}, process::Command};
use anyhow::{Context, Result, bail};
use serde_json::json;
use crate::{ext_router::{AgentRole, ExtensionKind, ExtensionsStore, RouteSubject}, openai_types::ToolDefinition};

const MAX_READ_SKILL_CHARS: usize = 12_000;

#[derive(Debug, Clone)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub compatibility: Option<String>,
    pub allowed_tools: Vec<String>,
    pub mochi_agents: Option<Vec<AgentRole>>,
    pub dir: PathBuf,
    pub source: String,
    pub has_scripts: bool,
}

impl SkillEntry {
    pub fn to_route_subject(&self) -> RouteSubject {
        let lower = format!("{} {} {}", self.name, self.description, self.allowed_tools.join(" ")).to_ascii_lowercase();
        let write_tools = ["write", "edit", "bash", "shell", "run", "exec", "create", "delete", "commit", "deploy", "apply"];
        let code_words = ["rust", "python", "typescript", "javascript", "cargo", "npm", "git", "docker", "bash", "shell", "code", "refactor", "compile", "sql", "migration"];
        let allows_write = self.has_scripts
            || self.allowed_tools.iter().any(|t| write_tools.iter().any(|w| t.to_ascii_lowercase().contains(w)))
            || ["implement", "refactor", "write code", "edit file", "run command", "commit", "deploy"].iter().any(|w| lower.contains(w));
        let has_code_or_shell = allows_write || !self.allowed_tools.is_empty() || code_words.iter().any(|w| lower.contains(w));
        RouteSubject {
            name: self.name.clone(), description: self.description.clone(), kind: ExtensionKind::Skill,
            manifest_agents: self.mochi_agents.clone(), allows_write, has_code_or_shell, is_read_only_mcp: None,
            tool_summary: if !self.allowed_tools.is_empty() { format!("allowed-tools: {}", self.allowed_tools.join(", ")) }
                else if self.has_scripts { "has scripts/".into() } else { "instructions only".into() },
        }
    }
}

pub fn validate_skill_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 { bail!("skill name must be 1..=64 chars: '{name}'"); }
    if name.starts_with('-') || name.ends_with('-') || name.contains("--") { bail!("invalid hyphen placement in skill name '{name}'"); }
    if !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') { bail!("skill name must use lowercase [a-z0-9-]: '{name}'"); }
    Ok(())
}

/// Parses an agentskills.io / openskills `SKILL.md` file (strict YAML frontmatter).
pub fn parse_skill_md(skill_dir: &Path, source: &str) -> Result<SkillEntry> {
    let md_path = skill_dir.join("SKILL.md");
    let raw = fs::read_to_string(&md_path).with_context(|| format!("reading {}", md_path.display()))?;
    let (fm, _) = split_frontmatter(&raw).ok_or_else(|| anyhow::anyhow!("{} missing YAML frontmatter (---)", md_path.display()))?;
    let (top, meta) = parse_yaml_frontmatter(fm);
    let name = top.get("name").cloned().unwrap_or_default();
    let description = top.get("description").cloned().unwrap_or_default();
    validate_skill_name(&name)?;
    if let Some(folder) = skill_dir.file_name().and_then(|s| s.to_str()) && folder != name {
        bail!("skill name '{name}' must match folder '{folder}'");
    }
    if description.is_empty() || description.len() > 1024 { bail!("skill '{name}' description must be 1..=1024 chars"); }
    let allowed_tools = top.get("allowed-tools").map(|s| {
        s.split(|c: char| c.is_whitespace() || c == ',')
            .map(|t| t.trim_matches(|c| matches!(c, '[' | ']' | '"' | '\'')))
            .filter(|t| !t.is_empty()).map(String::from).collect()
    }).unwrap_or_default();
    let mochi_agents = meta.get("mochi_agents").and_then(|v| AgentRole::parse_csv(v).ok()).filter(|v| !v.is_empty());
    let has_scripts = skill_dir.join("scripts").is_dir() && fs::read_dir(skill_dir.join("scripts")).ok().is_some_and(|mut d| d.next().is_some());
    Ok(SkillEntry {
        name, description, license: top.get("license").cloned(), compatibility: top.get("compatibility").cloned(),
        allowed_tools, mochi_agents, dir: skill_dir.to_path_buf(), source: source.into(), has_scripts,
    })
}

fn split_frontmatter(raw: &str) -> Option<(&str, &str)> {
    let rest = raw.strip_prefix("---\n").or_else(|| raw.strip_prefix("---\r\n"))?;
    let end = rest.find("\n---")?;
    Some((&rest[..end], rest.get(end + 4..).unwrap_or("").trim_start_matches(['\r', '\n'])))
}

fn parse_yaml_frontmatter(fm: &str) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let (mut top, mut meta): (BTreeMap<String, String>, BTreeMap<String, String>) = (BTreeMap::new(), BTreeMap::new());
    let (mut in_meta, mut block_key): (bool, Option<String>) = (false, None);
    for line in fm.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        let indented = line.starts_with(' ') || line.starts_with('\t');
        if let Some(ref k) = block_key {
            if indented {
                let entry = top.entry(k.clone()).or_default();
                if !entry.is_empty() { entry.push(' '); }
                entry.push_str(trimmed);
                continue;
            }
            block_key = None;
        }
        if indented && in_meta {
            if let Some((k, v)) = trimmed.split_once(':') { meta.insert(k.trim().into(), unquote(v)); }
            continue;
        }
        in_meta = false;
        if let Some((k, v)) = line.split_once(':') {
            let (key, val) = (k.trim().to_string(), v.trim());
            if key == "metadata" && val.is_empty() { in_meta = true; continue; }
            if matches!(val, ">" | "|" | ">-" | "|-") { top.insert(key.clone(), String::new()); block_key = Some(key); }
            else { top.insert(key, unquote(val)); }
        }
    }
    (top, meta)
}

fn unquote(v: &str) -> String {
    let s = v.trim();
    if s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\''))) {
        return s[1..s.len() - 1].to_string();
    }
    s.to_string()
}

pub fn discover_skills(workspace: &Path, data_dir: &Path, store: &ExtensionsStore) -> Vec<SkillEntry> {
    let mut dirs: Vec<(PathBuf, String)> = vec![
        (workspace.join(".mochi/skills"), "project".into()),
        (workspace.join(".agents/skills"), "project".into()),
        (workspace.join(".claude/skills"), "project".into()),
        (data_dir.join("skills"), "user".into()),
    ];
    if std::env::var_os("MOCHI_DATA_DIR").is_none() && let Ok(home) = std::env::var("HOME") {
        dirs.push((PathBuf::from(home).join(".agents/skills"), "user".into()));
    }
    for p in store.plugins.values().filter(|p| p.enabled) {
        dirs.push((data_dir.join("plugins").join(&p.name).join("skills"), format!("plugin:{}", p.name)));
    }
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for (root, source) in dirs {
        let Ok(entries) = fs::read_dir(&root) else { continue; };
        for ent in entries.flatten() {
            let path = ent.path();
            if path.is_dir() && path.join("SKILL.md").is_file()
                && let Ok(skill) = parse_skill_md(&path, &source)
                && seen.insert(skill.name.clone())
            { out.push(skill); }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn install_skill(source: &str, data_dir: &Path) -> Result<Vec<SkillEntry>> {
    let src_path = PathBuf::from(source);
    let (search_root, tmp_guard) = if src_path.exists() {
        (src_path, None)
    } else if source.starts_with("http://") || source.starts_with("https://") || source.starts_with("git@") {
        let tmp = std::env::temp_dir().join(format!("mochi-skill-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let status = Command::new("git").args(["clone", "--depth", "1", source]).arg(&tmp).status().context("git clone skill")?;
        if !status.success() { bail!("git clone failed for {source}"); }
        (tmp.clone(), Some(tmp))
    } else { bail!("skill source not found: {source}"); };
    let mut found = Vec::new();
    collect_skill_dirs(&search_root, &mut found, 0);
    if found.is_empty() {
        if let Some(t) = tmp_guard { let _ = fs::remove_dir_all(t); }
        bail!("no valid SKILL.md found in {source}");
    }
    let dest_root = data_dir.join("skills");
    fs::create_dir_all(&dest_root)?;
    let mut installed = Vec::new();
    for dir in found {
        let parsed = parse_skill_md(&dir, "user")?;
        let target = dest_root.join(&parsed.name);
        if target.exists() { fs::remove_dir_all(&target)?; }
        copy_dir_all(&dir, &target)?;
        installed.push(parse_skill_md(&target, "user")?);
    }
    if let Some(t) = tmp_guard { let _ = fs::remove_dir_all(t); }
    Ok(installed)
}

fn collect_skill_dirs(root: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 4 { return; }
    if root.join("SKILL.md").is_file() { out.push(root.to_path_buf()); return; }
    let Ok(entries) = fs::read_dir(root) else { return; };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() && ent.file_name().to_str().is_none_or(|n| !n.starts_with('.')) { collect_skill_dirs(&p, out, depth + 1); }
    }
}

pub fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        if ent.file_name() == ".git" { continue; }
        let (sp, dp) = (ent.path(), dst.join(ent.file_name()));
        if sp.is_dir() { copy_dir_all(&sp, &dp)?; } else { fs::copy(&sp, &dp)?; }
    }
    Ok(())
}

pub fn remove_skill(name: &str, data_dir: &Path) -> Result<bool> {
    validate_skill_name(name)?;
    let target = data_dir.join("skills").join(name);
    if target.exists() { fs::remove_dir_all(&target)?; return Ok(true); }
    Ok(false)
}

pub fn read_skill_tool_def() -> ToolDefinition {
    ToolDefinition::function(
        "read_skill",
        "Load the full SKILL.md instructions (or a referenced file inside scripts/, references/, or assets/) for an available skill.",
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "Exact skill name from Available Skills" },
                "file": { "type": "string", "description": "Optional relative path inside skill dir (empty for SKILL.md)" }
            },
            "required": ["name", "file"],
            "additionalProperties": false
        }),
    )
}

pub fn exec_read_skill(skills: &[SkillEntry], name: &str, file: Option<&str>) -> String {
    let Some(skill) = skills.iter().find(|s| s.name == name) else { return format!("Error: skill '{name}' is not available to this agent."); };
    let rel = file.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("SKILL.md");
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() || rel_path.components().any(|c| matches!(c, Component::ParentDir)) {
        return "Error: path must stay inside the skill directory.".into();
    }
    match fs::read_to_string(skill.dir.join(rel_path)) {
        Ok(text) if text.chars().count() > MAX_READ_SKILL_CHARS =>
            format!("{}\n...[truncated at {MAX_READ_SKILL_CHARS} chars]", text.chars().take(MAX_READ_SKILL_CHARS).collect::<String>()),
        Ok(text) => text,
        Err(e) => format!("Error reading {rel} in skill '{name}': {e}"),
    }
}

pub fn format_skills_index(skills: &[SkillEntry], store: &ExtensionsStore, role: AgentRole) -> String {
    let allowed: Vec<&SkillEntry> = skills.iter().filter(|s| store.is_enabled_for(ExtensionKind::Skill, &s.name, role)).collect();
    if allowed.is_empty() { return String::new(); }
    let mut out = String::from("\n\nAvailable Skills (call `read_skill(name, \"\")` when relevant):\n");
    for s in allowed { out.push_str(&format!("- `{}`: {}\n", s.name, s.description)); }
    out
}
