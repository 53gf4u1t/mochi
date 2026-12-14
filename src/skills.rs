use std::{collections::{BTreeMap, HashSet}, fs, io::Read, path::{Component, Path, PathBuf}, process::Command};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::json;
use walkdir::WalkDir;
use crate::{ext_router::{AgentRole, ExtensionKind, ExtensionsStore, RouteSubject}, openai_types::ToolDefinition};

const MAX_READ_SKILL_CHARS: usize = 12_000;
const MAX_READ_SKILL_BYTES: u64 = 128 * 1024;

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
            || self.allowed_tools.iter().any(|t| write_tools.iter().any(|w| has_word(&t.to_ascii_lowercase(), w)))
            || ["implement", "refactor", "write code", "edit file", "run command", "commit", "deploy"].iter().any(|w| has_word(&lower, w));
        let has_code_or_shell = allows_write || !self.allowed_tools.is_empty() || code_words.iter().any(|w| has_word(&lower, w));
        RouteSubject {
            name: self.name.clone(), description: self.description.clone(), kind: ExtensionKind::Skill,
            manifest_agents: self.mochi_agents.clone(), allows_write, has_code_or_shell, is_read_only_mcp: None,
            tool_summary: if !self.allowed_tools.is_empty() { format!("allowed-tools: {}", self.allowed_tools.join(", ")) }
                else if self.has_scripts { "has scripts/".into() } else { "instructions only".into() },
        }
    }
}

fn has_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok { return true; }
        start = abs + 1;
    }
    false
}

pub fn validate_skill_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 { bail!("skill name must be 1..=64 chars: '{name}'"); }
    if name.starts_with('-') || name.ends_with('-') || name.contains("--") { bail!("invalid hyphen placement in skill name '{name}'"); }
    if !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') { bail!("skill name must use lowercase [a-z0-9-]: '{name}'"); }
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AllowedToolsField {
    List(Vec<String>),
    Str(String),
}

#[derive(Debug, Deserialize)]
struct SkillFrontmatter {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    compatibility: Option<String>,
    #[serde(default, rename = "allowed-tools")]
    allowed_tools: Option<AllowedToolsField>,
    #[serde(default)]
    metadata: BTreeMap<String, serde_yml::Value>,
}

/// Parses an agentskills.io / openskills `SKILL.md` file via `serde_yml` (full YAML frontmatter).
pub fn parse_skill_md(skill_dir: &Path, source: &str) -> Result<SkillEntry> {
    let md_path = skill_dir.join("SKILL.md");
    let raw = fs::read_to_string(&md_path).with_context(|| format!("reading {}", md_path.display()))?;
    let (fm, _) = split_frontmatter(&raw).ok_or_else(|| anyhow::anyhow!("{} missing YAML frontmatter (---)", md_path.display()))?;
    let parsed: SkillFrontmatter = serde_yml::from_str(fm)
        .with_context(|| format!("invalid YAML frontmatter in {}", md_path.display()))?;
    let name = parsed.name.trim().to_string();
    let description = parsed.description.trim().to_string();
    validate_skill_name(&name)?;
    if let Some(folder) = skill_dir.file_name().and_then(|s| s.to_str()) && folder != name {
        bail!("skill name '{name}' must match folder '{folder}'");
    }
    if description.is_empty() || description.len() > 1024 { bail!("skill '{name}' description must be 1..=1024 chars"); }
    let allowed_tools = match parsed.allowed_tools {
        Some(AllowedToolsField::List(v)) => v.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        Some(AllowedToolsField::Str(s)) => s.split(|c: char| c.is_whitespace() || c == ',')
            .map(|t| t.trim_matches(|c| matches!(c, '[' | ']' | '"' | '\'')))
            .filter(|t| !t.is_empty()).map(String::from).collect(),
        None => Vec::new(),
    };
    let mochi_agents = parsed.metadata.get("mochi_agents").and_then(|v| match v {
        serde_yml::Value::String(s) => AgentRole::parse_csv(s).ok(),
        serde_yml::Value::Sequence(seq) => {
            let csv = seq.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(",");
            AgentRole::parse_csv(&csv).ok()
        }
        _ => None,
    }).filter(|v| !v.is_empty());
    let has_scripts = skill_dir.join("scripts").is_dir() && fs::read_dir(skill_dir.join("scripts")).ok().is_some_and(|mut d| d.next().is_some());
    Ok(SkillEntry {
        name, description, license: parsed.license, compatibility: parsed.compatibility,
        allowed_tools, mochi_agents, dir: skill_dir.to_path_buf(), source: source.into(), has_scripts,
    })
}

fn split_frontmatter(raw: &str) -> Option<(&str, &str)> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let rest = raw.strip_prefix("---\n").or_else(|| raw.strip_prefix("---\r\n"))?;
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "---" || trimmed == "..." {
            let fm = &rest[..offset];
            let body = rest.get(offset + line.len()..).unwrap_or("").trim_start_matches(['\r', '\n']);
            return Some((fm, body));
        }
        offset += line.len();
    }
    None
}

pub fn discover_skills(workspace: &Path, data_dir: &Path, store: &ExtensionsStore) -> Vec<SkillEntry> {
    let mut dirs: Vec<(PathBuf, String)> = vec![
        (workspace.join(".mochi/skills"), "project".into()),
        (workspace.join(".agents/skills"), "project".into()),
        (workspace.join(".claude/skills"), "project".into()),
        (data_dir.join("skills"), "user".into()),
    ];
    if std::env::var_os("MOCHI_DATA_DIR").is_none()
        && let Some(base) = directories::BaseDirs::new()
    {
        dirs.push((base.home_dir().join(".agents/skills"), "user".into()));
    }
    for p in store.plugins.values().filter(|p| p.enabled) {
        if validate_skill_name(&p.name).is_ok() {
            dirs.push((data_dir.join("plugins").join(&p.name).join("skills"), format!("plugin:{}", p.name)));
        }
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
    let (search_root, _tmp_guard) = if src_path.exists() {
        (src_path, None)
    } else if source.starts_with("http://") || source.starts_with("https://") || source.starts_with("git@") {
        let tmp = tempfile::tempdir().context("create temp dir for skill clone")?;
        let status = Command::new("git").args(["clone", "--depth", "1", source]).arg(tmp.path()).status().context("git clone skill")?;
        if !status.success() { bail!("git clone failed for {source}"); }
        let p = tmp.path().to_path_buf();
        (p, Some(tmp))
    } else { bail!("skill source not found: {source}"); };
    let mut found = Vec::new();
    collect_skill_dirs(&search_root, &mut found);
    if found.is_empty() {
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
    Ok(installed)
}

fn collect_skill_dirs(root: &Path, out: &mut Vec<PathBuf>) {
    for entry in WalkDir::new(root)
        .max_depth(5)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'))
        .flatten()
    {
        if entry.file_type().is_dir() && entry.path().join("SKILL.md").is_file() {
            out.push(entry.path().to_path_buf());
        }
    }
}

/// Recursively copies regular files and directories via `WalkDir` without following symlinks (prevents symlink escape/loops).
pub fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in WalkDir::new(src)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || e.file_name() != ".git")
    {
        let entry = entry?;
        if entry.file_type().is_symlink() {
            continue;
        }
        let rel = entry.path().strip_prefix(src).unwrap_or(Path::new(""));
        if rel.as_os_str().is_empty() { continue; }
        let target = dst.join(rel);
        if entry.file_type().is_dir() {
            fs::create_dir_all(&target)?;
        } else if entry.file_type().is_file() {
            if let Some(p) = target.parent() { fs::create_dir_all(p)?; }
            fs::copy(entry.path(), &target)?;
        }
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
    let Ok(canon_root) = fs::canonicalize(&skill.dir) else {
        return format!("Error: skill directory unavailable for '{name}'.");
    };
    let candidate = skill.dir.join(rel_path);
    let Ok(canon_target) = fs::canonicalize(&candidate) else {
        return format!("Error reading {rel} in skill '{name}': file not found");
    };
    if !canon_target.starts_with(&canon_root) {
        return "Error: path must stay inside the skill directory (symlink escape blocked).".into();
    }
    let Ok(f) = fs::File::open(&canon_target) else {
        return format!("Error reading {rel} in skill '{name}': failed to open file");
    };
    let mut buf = String::new();
    if let Err(e) = f.take(MAX_READ_SKILL_BYTES).read_to_string(&mut buf) {
        return format!("Error reading {rel} in skill '{name}': {e}");
    }
    match buf.char_indices().nth(MAX_READ_SKILL_CHARS) {
        Some((idx, _)) => format!("{}\n...[truncated at {MAX_READ_SKILL_CHARS} chars]", &buf[..idx]),
        None => buf,
    }
}

pub fn format_skills_index(skills: &[SkillEntry], store: &ExtensionsStore, role: AgentRole) -> String {
    format_skills_index_for(skills, store, role, false)
}

pub fn format_skills_index_for(skills: &[SkillEntry], store: &ExtensionsStore, role: AgentRole, via_cli: bool) -> String {
    let allowed: Vec<&SkillEntry> = skills.iter().filter(|s| store.is_enabled_for(ExtensionKind::Skill, &s.name, role)).collect();
    if allowed.is_empty() { return String::new(); }
    let header = if via_cli {
        "\n\nAvailable Skills (run `mochi skill read <name> [--file <rel>]` in `bash` when relevant):\n"
    } else {
        "\n\nAvailable Skills (call `read_skill(name, \"\")` when relevant):\n"
    };
    let mut out = String::from(header);
    for s in allowed { out.push_str(&format!("- `{}`: {}\n", s.name, s.description)); }
    out
}
