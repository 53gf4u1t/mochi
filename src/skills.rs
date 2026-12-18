use crate::ext_router::{AgentRole, ExtensionKind, ExtensionsStore, RouteSubject};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::{collections::{BTreeMap, HashSet}, fs, io::Read, path::{Component, Path, PathBuf}, process::Command};
use walkdir::WalkDir;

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
    let (bytes, mut start) = (haystack.as_bytes(), 0);
    while let Some(pos) = haystack[start..].find(needle) {
        let (abs, end) = (start + pos, start + pos + needle.len());
        if (abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric()) && (end == bytes.len() || !bytes[end].is_ascii_alphanumeric()) { return true; }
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
enum AllowedToolsField { List(Vec<String>), Str(String) }

#[derive(Debug, Deserialize)]
struct SkillFrontmatter {
    #[serde(default)] name: String,
    #[serde(default)] description: String,
    #[serde(default)] license: Option<String>,
    #[serde(default)] compatibility: Option<String>,
    #[serde(default, rename = "allowed-tools")] allowed_tools: Option<AllowedToolsField>,
    #[serde(default)] metadata: BTreeMap<String, serde_yml::Value>,
}

pub fn parse_skill_md(skill_dir: &Path, source: &str) -> Result<SkillEntry> {
    let md_path = skill_dir.join("SKILL.md");
    let raw = fs::read_to_string(&md_path).with_context(|| format!("reading {}", md_path.display()))?;
    let (fm, _) = split_frontmatter(&raw).ok_or_else(|| anyhow::anyhow!("{} missing YAML frontmatter (---)", md_path.display()))?;
    let parsed: SkillFrontmatter = serde_yml::from_str(fm).with_context(|| format!("invalid YAML frontmatter in {}", md_path.display()))?;
    let (name, description) = (parsed.name.trim().to_string(), parsed.description.trim().to_string());
    validate_skill_name(&name)?;
    if let Some(folder) = skill_dir.file_name().and_then(|s| s.to_str()) && folder != name {
        bail!("skill name '{name}' must match folder '{folder}'");
    }
    if description.is_empty() || description.chars().count() > 1024 { bail!("skill '{name}' description must be 1..=1024 chars"); }
    let allowed_tools = match parsed.allowed_tools {
        Some(AllowedToolsField::List(v)) => v.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        Some(AllowedToolsField::Str(s)) => s.split(|c: char| c.is_whitespace() || c == ',')
            .map(|t| t.trim_matches(|c| matches!(c, '[' | ']' | '"' | '\''))).filter(|t| !t.is_empty()).map(String::from).collect(),
        None => Vec::new(),
    };
    let mochi_agents = parsed.metadata.get("mochi_agents").and_then(|v| match v {
        serde_yml::Value::String(s) => AgentRole::parse_csv(s).ok(),
        serde_yml::Value::Sequence(seq) => AgentRole::parse_csv(&seq.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(",")).ok(),
        _ => None,
    }).filter(|v| !v.is_empty());
    let mut role_files = BTreeMap::new();
    let roles_dir = skill_dir.join("roles");
    if roles_dir.is_dir() {
        for role in AgentRole::ALL {
            let p = roles_dir.join(format!("{}.md", role.key()));
            if p.is_file() { role_files.insert(role, p); }
        }
    }
    let mochi_native = parsed.metadata.get("mochi_native").and_then(|v| v.as_bool()).unwrap_or(false) || !role_files.is_empty();
    let has_scripts = skill_dir.join("scripts").is_dir() && fs::read_dir(skill_dir.join("scripts")).ok().is_some_and(|mut d| d.next().is_some());
    Ok(SkillEntry {
        name, description, license: parsed.license, compatibility: parsed.compatibility,
        allowed_tools, mochi_agents, mochi_native, role_files, dir: skill_dir.to_path_buf(), source: source.into(), has_scripts,
    })
}

fn split_frontmatter(raw: &str) -> Option<(&str, &str)> {
    let rest = raw.strip_prefix('\u{feff}').unwrap_or(raw).strip_prefix("---\n").or_else(|| raw.strip_prefix('\u{feff}').unwrap_or(raw).strip_prefix("---\r\n"))?;
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "---" || trimmed == "..." {
            return Some((&rest[..offset], rest.get(offset + line.len()..).unwrap_or("").trim_start_matches(['\r', '\n'])));
        }
        offset += line.len();
    }
    None
}

pub fn discover_skills(workspace: &Path, data_dir: &Path, store: &ExtensionsStore) -> Vec<SkillEntry> {
    discover_skills_in(workspace, data_dir, None, store)
}

pub fn discover_skills_in(workspace: &Path, data_dir: &Path, conv_ephemeral: Option<&Path>, store: &ExtensionsStore) -> Vec<SkillEntry> {
    let mut dirs: Vec<(PathBuf, String)> = Vec::new();
    if let Some(eph) = conv_ephemeral { dirs.push((eph.join("skills"), "ephemeral".into())); }
    dirs.push((workspace.join(".mochi/skills"), "project".into()));
    let sync_manifest = crate::ext_store::load_sync_manifest(data_dir);
    dirs.push((crate::ext_store::extensions_skills_dir(data_dir), "mochi".into()));
    for p in store.plugins.values().filter(|p| p.enabled && crate::plugins::validate_plugin_name(&p.name).is_ok()) {
        let tag = format!("plugin:{}", p.name);
        dirs.push((crate::ext_store::extensions_plugins_dir(data_dir).join(&p.name).join("skills"), tag));
    }
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for (root, base_source) in dirs {
        let Ok(entries) = fs::read_dir(&root) else { continue };
        for ent in entries.flatten() {
            let path = ent.path();
            if path.is_dir() && path.join("SKILL.md").is_file() && let Ok(mut skill) = parse_skill_md(&path, &base_source) && seen.insert(skill.name.clone()) {
                if base_source == "mochi" && let Some(rec) = sync_manifest.entries.get(&format!("skill:{}", skill.name)) {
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
        if !Command::new("git").args(["clone", "--depth", "1", source]).arg(tmp.path()).status().context("git clone skill")?.success() {
            bail!("git clone failed for {source}");
        }
        (tmp.path().to_path_buf(), Some(tmp))
    } else { bail!("skill source not found: {source}"); };
    let found: Vec<PathBuf> = WalkDir::new(&search_root).max_depth(5).follow_links(false).into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.')).flatten()
        .filter(|e| e.file_type().is_dir() && e.path().join("SKILL.md").is_file()).map(|e| e.into_path()).collect();
    if found.is_empty() { bail!("no valid SKILL.md found in {source}"); }
    let ext_dir = crate::ext_store::ensure_extensions_repo(data_dir)?;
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

pub fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in WalkDir::new(src).follow_links(false).into_iter().filter_entry(|e| e.depth() == 0 || e.file_name() != ".git") {
        let entry = entry?;
        if entry.file_type().is_symlink() { continue; }
        let rel = entry.path().strip_prefix(src).unwrap_or(Path::new(""));
        if rel.as_os_str().is_empty() { continue; }
        let target = dst.join(rel);
        if entry.file_type().is_dir() { fs::create_dir_all(&target)?; }
        else if entry.file_type().is_file() {
            if let Some(p) = target.parent() { fs::create_dir_all(p)?; }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

pub fn remove_skill(name: &str, data_dir: &Path) -> Result<bool> {
    validate_skill_name(name)?;
    let ext_dir = crate::ext_store::extensions_root(data_dir);
    let mut removed = false;
    let target = ext_dir.join("skills").join(name);
    if target.exists() {
        fs::remove_dir_all(&target)?;
        let _ = crate::ext_store::git_commit_if_dirty(&ext_dir, &format!("chore(skill/{name}): remove skill"));
        removed = true;
    }
    Ok(removed)
}

pub fn exec_read_skill(skills: &[SkillEntry], name: &str, file: Option<&str>) -> String {
    exec_read_skill_for_role(skills, None, name, file)
}

pub fn exec_read_skill_for_role(skills: &[SkillEntry], role: Option<AgentRole>, name: &str, file: Option<&str>) -> String {
    exec_read_skill_for_role_typed(skills, role, name, file).1
}

pub fn exec_read_skill_for_role_typed(skills: &[SkillEntry], role: Option<AgentRole>, name: &str, file: Option<&str>) -> (bool, String) {
    let Some(skill) = skills.iter().find(|s| s.name == name) else { return (false, format!("Error: skill '{name}' is not available to this agent.")); };
    let explicit_file = file.map(str::trim).filter(|s| !s.is_empty());
    let rel = explicit_file.unwrap_or("SKILL.md");
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() || rel_path.components().any(|c| matches!(c, Component::ParentDir)) {
        return (false, "Error: path must stay inside the skill directory.".into());
    }
    let Ok(canon_root) = fs::canonicalize(&skill.dir) else { return (false, format!("Error: skill directory unavailable for '{name}'.")); };
    let Ok(canon_target) = fs::canonicalize(skill.dir.join(rel_path)) else { return (false, format!("Error reading {rel} in skill '{name}': file not found")); };
    if !canon_target.starts_with(&canon_root) { return (false, "Error: path must stay inside the skill directory (symlink escape blocked).".into()); }
    let Ok(f) = fs::File::open(&canon_target) else { return (false, format!("Error reading {rel} in skill '{name}': failed to open file")); };
    let mut buf = String::new();
    if let Err(e) = f.take(MAX_READ_SKILL_BYTES).read_to_string(&mut buf) { return (false, format!("Error reading {rel} in skill '{name}': {e}")); }
    if explicit_file.is_none() {
        if let Some(r) = role && let Some(rp) = skill.role_files.get(&r) && let Ok(cr) = fs::canonicalize(rp)
            && cr.starts_with(&canon_root) && let Ok(rf) = fs::File::open(&cr)
        {
            let mut rbuf = String::new();
            let _ = rf.take(MAX_READ_SKILL_BYTES / 2).read_to_string(&mut rbuf);
            if !rbuf.trim().is_empty() { buf.push_str(&format!("\n\n---\n## Role Guidance ({})\n{}", r.key(), rbuf.trim())); }
        }
        let mut extras: Vec<String> = ["scripts", "references"].into_iter().flat_map(|sub| {
            fs::read_dir(skill.dir.join(sub)).into_iter().flatten().flatten()
                .filter(|e| e.file_type().is_ok_and(|ft| ft.is_file()))
                .map(move |e| format!("{sub}/{}", e.file_name().to_string_lossy()))
        }).collect();
        if !extras.is_empty() { extras.sort(); buf.push_str(&format!("\n\n[Bundled files: {}]", extras.join(", "))); }
    }
    let out = match buf.char_indices().nth(MAX_READ_SKILL_CHARS) {
        Some((idx, _)) => format!("{}\n...[truncated at {MAX_READ_SKILL_CHARS} chars]", &buf[..idx]),
        None => buf,
    };
    (true, out)
}

pub fn format_skills_index_cli() -> &'static str {
    "\n\nExtensions: run `mochi ext search \"<q1>\" [\"<q2>\" ...]` in `bash` (skip if `[Extensions: 0 installed]`); read matched skills via `mochi skill read <name> [--file <rel>]`."
}
