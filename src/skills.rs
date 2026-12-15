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
    pub mochi_native: bool,
    pub role_files: BTreeMap<AgentRole, PathBuf>,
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
    let mochi_native = parsed
        .metadata
        .get("mochi_native")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut role_files = BTreeMap::new();
    let roles_dir = skill_dir.join("roles");
    if roles_dir.is_dir() {
        for role in AgentRole::ALL {
            let p = roles_dir.join(format!("{}.md", role.key()));
            if p.is_file() {
                role_files.insert(role, p);
            }
        }
    }
    let mochi_native = mochi_native || !role_files.is_empty();
    let has_scripts = skill_dir.join("scripts").is_dir() && fs::read_dir(skill_dir.join("scripts")).ok().is_some_and(|mut d| d.next().is_some());
    Ok(SkillEntry {
        name, description, license: parsed.license, compatibility: parsed.compatibility,
        allowed_tools, mochi_agents, mochi_native, role_files, dir: skill_dir.to_path_buf(), source: source.into(), has_scripts,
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

/// Discovers skills ONLY inside Mochi's own isolated hierarchy (never auto-scans external
/// shared folders like `~/.agents/skills`, `.agents/skills`, or `.claude/skills` — opt-in
/// external folders are synced cleanly into `<data_dir>/extensions/` via `ext_store::sync_shared_extensions`).
pub fn discover_skills(workspace: &Path, data_dir: &Path, store: &ExtensionsStore) -> Vec<SkillEntry> {
    discover_skills_in(workspace, data_dir, None, store)
}

pub fn discover_skills_in(
    workspace: &Path,
    data_dir: &Path,
    conv_ephemeral: Option<&Path>,
    store: &ExtensionsStore,
) -> Vec<SkillEntry> {
    let mut dirs: Vec<(PathBuf, String)> = Vec::new();
    if let Some(eph) = conv_ephemeral {
        dirs.push((eph.join("skills"), "ephemeral".into()));
    }
    dirs.push((workspace.join(".mochi/skills"), "project".into()));
    let sync_manifest = crate::ext_store::load_sync_manifest(data_dir);
    let ext_skills = crate::ext_store::extensions_skills_dir(data_dir);
    dirs.push((ext_skills, "mochi".into()));
    // Legacy pre-migration fallback (still strictly inside Mochi's own data_dir).
    dirs.push((data_dir.join("skills"), "mochi".into()));
    for p in store.plugins.values().filter(|p| p.enabled) {
        if validate_skill_name(&p.name).is_ok() {
            dirs.push((crate::ext_store::extensions_plugins_dir(data_dir).join(&p.name).join("skills"), format!("plugin:{}", p.name)));
            dirs.push((data_dir.join("plugins").join(&p.name).join("skills"), format!("plugin:{}", p.name)));
        }
    }
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for (root, base_source) in dirs {
        let Ok(entries) = fs::read_dir(&root) else { continue; };
        for ent in entries.flatten() {
            let path = ent.path();
            if path.is_dir() && path.join("SKILL.md").is_file()
                && let Ok(mut skill) = parse_skill_md(&path, &base_source)
                && seen.insert(skill.name.clone())
            {
                if base_source == "mochi"
                    && let Some(rec) = sync_manifest.entries.get(&format!("skill:{}", skill.name))
                {
                    skill.source = if rec.customized { "adapted".into() } else { "synced".into() };
                }
                out.push(skill);
            }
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
    let ext_dir = crate::ext_store::ensure_extensions_repo(data_dir, None)?;
    let dest_root = ext_dir.join("skills");
    fs::create_dir_all(&dest_root)?;
    let mut installed = Vec::new();
    for dir in found {
        let parsed = parse_skill_md(&dir, "mochi")?;
        let target = dest_root.join(&parsed.name);
        if target.exists() { fs::remove_dir_all(&target)?; }
        copy_dir_all(&dir, &target)?;
        installed.push(parse_skill_md(&target, "mochi")?);
    }
    let names: Vec<&str> = installed.iter().map(|s| s.name.as_str()).collect();
    let _ = crate::ext_store::git_commit_if_dirty(&ext_dir, &format!("feat(skill): install {}", names.join(", ")));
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
    let ext_dir = crate::ext_store::extensions_root(data_dir);
    let target = ext_dir.join("skills").join(name);
    let mut removed = false;
    if target.exists() {
        fs::remove_dir_all(&target)?;
        let _ = crate::ext_store::git_commit_if_dirty(&ext_dir, &format!("chore(skill/{name}): remove skill"));
        removed = true;
    }
    let legacy = data_dir.join("skills").join(name);
    if legacy.exists() {
        fs::remove_dir_all(&legacy)?;
        removed = true;
    }
    Ok(removed)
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
    exec_read_skill_for_role(skills, None, name, file)
}

/// Reads a skill file jailed strictly inside the skill dir; when reading `SKILL.md` for a specific
/// `AgentRole` on a Mochi-native role-sliced skill, appends ONLY that role's `roles/<role>.md`
/// slice plus a concise listing of available `scripts/` and `references/`.
pub fn exec_read_skill_for_role(
    skills: &[SkillEntry],
    role: Option<AgentRole>,
    name: &str,
    file: Option<&str>,
) -> String {
    let Some(skill) = skills.iter().find(|s| s.name == name) else { return format!("Error: skill '{name}' is not available to this agent."); };
    let explicit_file = file.map(str::trim).filter(|s| !s.is_empty());
    let rel = explicit_file.unwrap_or("SKILL.md");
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
    if explicit_file.is_none() {
        if let Some(r) = role
            && let Some(role_path) = skill.role_files.get(&r)
            && let Ok(canon_role) = fs::canonicalize(role_path)
            && canon_role.starts_with(&canon_root)
            && let Ok(rf) = fs::File::open(&canon_role)
        {
            let mut rbuf = String::new();
            let _ = rf.take(MAX_READ_SKILL_BYTES / 2).read_to_string(&mut rbuf);
            if !rbuf.trim().is_empty() {
                buf.push_str(&format!("\n\n---\n## Role Guidance ({})\n{}", r.key(), rbuf.trim()));
            }
        }
        let mut extras = Vec::new();
        for sub in ["scripts", "references"] {
            let sub_dir = skill.dir.join(sub);
            if let Ok(rd) = fs::read_dir(&sub_dir) {
                for ent in rd.flatten() {
                    if ent.file_type().is_ok_and(|ft| ft.is_file()) {
                        extras.push(format!("{sub}/{}", ent.file_name().to_string_lossy()));
                    }
                }
            }
        }
        if !extras.is_empty() {
            extras.sort();
            buf.push_str(&format!("\n\n[Bundled files: {}]", extras.join(", ")));
        }
    }
    match buf.char_indices().nth(MAX_READ_SKILL_CHARS) {
        Some((idx, _)) => format!("{}\n...[truncated at {MAX_READ_SKILL_CHARS} chars]", &buf[..idx]),
        None => buf,
    }
}

/// Static, KV-cache-safe prompt clause for single-path FTS5 extension discovery (zero fluctuating
/// skill dumps in system prompts regardless of library size).
pub fn format_skills_index_for(_skills: &[SkillEntry], _store: &ExtensionsStore, _role: AgentRole, via_cli: bool) -> String {
    if via_cli {
        "\n\nExtensions (FTS5): run `mochi ext search \"<q1>\" [\"<q2>\" ...]` in `bash` when an installed extension may help (skip if `[Extensions: 0 installed]`); read matched skills via `mochi skill read <name> [--file <rel>]`.".into()
    } else {
        "\n\nExtensions (FTS5): call `search_extensions(queries)` once with all relevant terms when an installed extension may help (skip if `[Extensions: 0 installed]`); read matched skills via `read_skill(name, \"\")`.".into()
    }
}

pub fn search_extensions_tool_def() -> ToolDefinition {
    ToolDefinition::function(
        "search_extensions",
        "Batch-search Mochi's FTS5 index of enabled Skills, MCPs, and Plugins for your role. Pass all queries in one call (use `[\"\"]` to list installed extensions).",
        json!({
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "One or more keyword or topic queries to search in a single call (empty string `\"\"` lists top installed extensions)."
                }
            },
            "required": ["queries"],
            "additionalProperties": false
        }),
    )
}
