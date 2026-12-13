use crate::config::{MochiConfig, UserSettings};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::prompts::extract_json_value;
use crate::sandbox::SandboxPolicy;
use crate::shell::{default_cmd_timeout, run_bash_sandboxed};
use crate::web_research::{WebResearchManager, WebToolkit, handle_web_research_call, parent_web_research_tools};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

pub const FACT_TOOL_PREFIX: &str = "[ProjectFact]: ";
const MAX_FACT_STEPS: usize = 5;
const SKIP_DIRS: [&str; 7] = [".git", "target", "node_modules", ".venv", "__pycache__", ".spec_cache", "worktrees"];

pub fn research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "bash",
            "Run a sandboxed local shell command (cwd = project workspace) for inspecting files, git status/log, counts, or running quick Python/CLI analysis. Workspace, probes, and project data are kernel-enforced READ-ONLY; only the hidden project/conversation scratchpads and `/tmp` are writable (no network—use `web_research_spawn` for web lookups).",
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to execute (read-only over workspace/probes; writable only in scratchpads & /tmp)." },
                    "timeout_sec": { "type": "integer", "minimum": 1, "maximum": 120, "description": "Command timeout in seconds (typically 10-30)." }
                },
                "required": ["command", "timeout_sec"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function("list_files", "List project files (read-only) under a relative directory.", json!({
            "type": "object", "properties": { "dir": { "type": "string", "description": "Relative directory ('.' for project root)." }, "max_depth": { "type": "integer", "minimum": 1, "maximum": 6 } },
            "required": ["dir", "max_depth"], "additionalProperties": false
        })),
        ToolDefinition::function("search_text", "Case-insensitive read-only text search across project files.", json!({
            "type": "object", "properties": { "pattern": { "type": "string" }, "dir": { "type": "string", "description": "Relative directory ('.' for root)." } },
            "required": ["pattern", "dir"], "additionalProperties": false
        })),
        ToolDefinition::function("read_file_slice", "Read a bounded line range (max 120 lines) from a project file (read-only).", json!({
            "type": "object", "properties": { "path": { "type": "string" }, "start_line": { "type": "integer", "minimum": 1 }, "end_line": { "type": "integer", "minimum": 1 } },
            "required": ["path", "start_line", "end_line"], "additionalProperties": false
        })),
    ]
}

/// Factual Q&A subagent queried back-and-forth by the code-blind Companion.
/// Runs local inspection/analysis commands in a kernel sandbox where workspace & probes are strictly
/// read-only and ONLY the hidden project/conversation scratchpads (and `/tmp`) are writable, plus async WebResearchAgent.
pub struct ProjectFactAgent {
    workspace: PathBuf, probes_dir: PathBuf, ledger_path: PathBuf, model: String, session_id: String,
    max_timeout_sec: u64, policy: SandboxPolicy,
    llm: Arc<dyn LlmClient>, history: Vec<ResponseItem>, web: WebResearchManager, ext: AgentExtensions,
}

impl ProjectFactAgent {
    pub fn new(config: &MochiConfig, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
            .with_session_prefix(config.session_id("web_research", "fact"));
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        let policy = SandboxPolicy::from_config(config).with_workspace_readonly(true).with_scratchpad_only_writes(true);
        Self {
            workspace: config.workspace_dir.clone(), probes_dir: config.probes_dir(), ledger_path: config.ledger_path(),
            model: config.companion_model.clone(), session_id: config.session_id("project_fact", "main"),
            max_timeout_sec: config.max_timeout_sec.min(120), policy, llm, history: Vec::new(), web, ext,
        }
    }

    pub async fn ask(&mut self, question: &str) -> Result<String> {
        let ledger_hint = LivingLedger::load(&self.ledger_path).ok().filter(|l| !l.requirements.is_empty())
            .map(|l| l.requirements.iter().map(|r| format!("- [{}] {} (stake={}): {}", r.status.badge(), r.id, r.stake, r.summary)).collect::<Vec<_>>().join("\n"))
            .unwrap_or_else(|| "(no requirements yet)".into());
        let instructions = format!(
            "You are Mochi's factual project & web analyst talking to a code-blind Companion.\n\
             Use `list_files`, `search_text`, `read_file_slice`, or `bash` (cwd=`{}`, probes=`{}`) to gather verified local facts, git state, counts, or run quick Python/CLI calculations—never guess numbers or facts. Workspace, probes, and project metadata are kernel-enforced READ-ONLY; only Mochi's hidden scratchpads (invisible to the user unless asked) are writable: `{}` for temporary files scoped to this conversation, `{}` for reusable project-wide analysis/notes across conversations, and `/tmp`.\n\
             Use `web_research_spawn`/`web_research_send`/`web_research_kill` for live external/docs/pricing lookups (split broad queries into small focused tasks; reports arrive automatically).\n\
             Explain findings in plain, friendly, non-technical human language—drop ALL internal code jargon and symbol names.\n\
             {}",
            self.workspace.display(), self.probes_dir.display(), self.policy.conv_scratchpad.display(), self.policy.project_scratchpad.display(),
            crate::prompts::STE100_AGENT_STYLE,
        );
        self.history.push(ResponseItem::user(format!("LivingLedger snapshot:\n{ledger_hint}\n\nQuestion: {question}")));
        let mut base_tools = research_tools();
        base_tools.extend(parent_web_research_tools());
        let (instructions, tools) = self.ext.augment(instructions, base_tools).await;

        for _ in 0..(MAX_FACT_STEPS + 3) {
            for n in self.web.drain_completed() {
                self.history.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)));
            }
            let resp = self.llm.respond(
                ResponseRequest::new(&self.model, &self.history).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(&self.session_id),
            ).await?;
            self.history.extend(resp.output.clone());
            let calls: Vec<(String, String, String)> = resp.function_calls().into_iter()
                .map(|(id, name, args)| (id.to_string(), name.to_string(), args.to_string())).collect();
            if calls.is_empty() {
                if self.web.active_count() > 0 && let Some(n) = self.web.wait_for_next().await {
                    self.history.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)));
                    continue;
                }
                let ans = resp.output_text().trim().to_string();
                return Ok(if ans.is_empty() { "No matching facts found in the project yet.".into() } else { ans });
            }
            for (cid, name, args) in calls {
                let out = match self.ext.try_handle_call(&name, &args).await { Some(o) => o, None => self.exec_tool(&name, &args).await };
                self.history.push(ResponseItem::function_call_output(cid, out));
            }
        }
        Ok("Reached inspection step limit; summarize what is known so far.".into())
    }

    async fn exec_tool(&mut self, name: &str, args: &str) -> String {
        if let Some(out) = handle_web_research_call(&mut self.web, name, args) { return out; }
        let val = match extract_json_value(args) { Ok(v) => v, Err(e) => return format!("Invalid tool args: {e}") };
        if name == "bash" {
            let cmd = val.get("command").and_then(Value::as_str).unwrap_or("");
            let tsec = val.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
            return match run_bash_sandboxed(&self.workspace, cmd, tsec, self.max_timeout_sec, &self.policy, None).await {
                Ok(r) => r.format_compact(),
                Err(e) => format!("bash error: {e}"),
            };
        }
        self.exec_readonly_tool(name, &val)
    }

    fn exec_readonly_tool(&self, name: &str, val: &Value) -> String {
        match name {
            "list_files" => {
                let rel = val.get("dir").and_then(Value::as_str).unwrap_or(".");
                let depth = val.get("max_depth").and_then(Value::as_u64).unwrap_or(3).clamp(1, 6) as usize;
                match self.resolve_safe(rel) {
                    Ok(root) => list_files_bounded(&self.workspace, &root, depth, 120),
                    Err(e) => format!("Access denied: {e}"),
                }
            }
            "search_text" => {
                let pat = val.get("pattern").and_then(Value::as_str).unwrap_or("");
                let rel = val.get("dir").and_then(Value::as_str).unwrap_or(".");
                if pat.trim().is_empty() { return "Empty search pattern.".into(); }
                match self.resolve_safe(rel) {
                    Ok(root) => search_text_bounded(&self.workspace, &root, pat, 40),
                    Err(e) => format!("Access denied: {e}"),
                }
            }
            "read_file_slice" => {
                let rel = val.get("path").and_then(Value::as_str).unwrap_or("");
                let start = val.get("start_line").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
                let end = val.get("end_line").and_then(Value::as_u64).unwrap_or(start as u64 + 60).max(start as u64) as usize;
                match self.resolve_safe(rel) {
                    Ok(p) => read_slice_bounded(&p, start, end.min(start + 119)),
                    Err(e) => format!("Access denied: {e}"),
                }
            }
            other => format!("Unknown read-only tool '{other}'"),
        }
    }

    fn resolve_safe(&self, rel: &str) -> Result<PathBuf> {
        let trimmed = rel.trim();
        if let Some(rest) = trimmed.strip_prefix("probes/") {
            let probes_canon = fs::canonicalize(&self.probes_dir).unwrap_or_else(|_| self.probes_dir.clone());
            let p = self.probes_dir.join(clean_rel(rest)?);
            let cand = fs::canonicalize(&p).unwrap_or(p);
            if !cand.starts_with(&probes_canon) { return Err(anyhow!("path escapes probes directory")); }
            return Ok(cand);
        }
        if trimmed == "probes" { return Ok(fs::canonicalize(&self.probes_dir).unwrap_or_else(|_| self.probes_dir.clone())); }
        let p = self.workspace.join(clean_rel(trimmed)?);
        let ws = fs::canonicalize(&self.workspace).unwrap_or_else(|_| self.workspace.clone());
        let cand = fs::canonicalize(&p).unwrap_or(p);
        if !cand.starts_with(&ws) { return Err(anyhow!("path escapes project workspace")); }
        Ok(cand)
    }
}

fn clean_rel(raw: &str) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for c in Path::new(raw).components() {
        match c {
            Component::CurDir => {}
            Component::Normal(part) => out.push(part),
            _ => return Err(anyhow!("path traversal not allowed: {raw}")),
        }
    }
    Ok(out)
}

fn list_files_bounded(ws: &Path, root: &Path, max_depth: usize, limit: usize) -> String {
    let mut out = Vec::new();
    walk_files(ws, root, max_depth, &mut out, limit);
    if out.is_empty() { "(no files found)".into() } else { out.join("\n") }
}

fn walk_files(ws: &Path, dir: &Path, depth: usize, out: &mut Vec<String>, limit: usize) {
    if depth == 0 || !dir.is_dir() { return; }
    for ent in walkdir::WalkDir::new(dir)
        .max_depth(depth)
        .follow_links(false)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| {
            e.depth() == 0
                || !e.file_type().is_dir()
                || e.file_name().to_str().is_none_or(|n| !SKIP_DIRS.contains(&n))
        })
        .flatten()
    {
        if out.len() >= limit { break; }
        if ent.file_type().is_file() {
            let rel = ent.path().strip_prefix(ws).unwrap_or(ent.path());
            out.push(rel.display().to_string());
        }
    }
}

fn search_text_bounded(ws: &Path, root: &Path, pattern: &str, limit: usize) -> String {
    let Ok(ac) = aho_corasick::AhoCorasickBuilder::new().ascii_case_insensitive(true).build([pattern]) else {
        return format!("No matches for '{pattern}'.");
    };
    let mut files = Vec::new();
    walk_files(ws, root, 5, &mut files, 300);
    let mut hits = Vec::new();
    for rel in files {
        if hits.len() >= limit { break; }
        let full = ws.join(&rel);
        if fs::metadata(&full).map(|m| m.len()).unwrap_or(u64::MAX) > 256 * 1024 { continue; }
        let Ok(file) = fs::File::open(&full) else { continue; };
        for (i, line_res) in std::io::BufRead::lines(std::io::BufReader::new(file)).enumerate() {
            let Ok(line) = line_res else { break; };
            if ac.is_match(&line) {
                hits.push(format!("{rel}:{}: {}", i + 1, line.trim().chars().take(120).collect::<String>()));
                if hits.len() >= limit { break; }
            }
        }
    }
    if hits.is_empty() { format!("No matches for '{pattern}'.") } else { hits.join("\n") }
}

fn read_slice_bounded(path: &Path, start: usize, end: usize) -> String {
    let Ok(file) = fs::File::open(path) else { return format!("Cannot read {}", path.display()); };
    let lines: Vec<String> = std::io::BufRead::lines(std::io::BufReader::new(file))
        .enumerate()
        .skip(start.saturating_sub(1))
        .take(end.saturating_sub(start) + 1)
        .filter_map(|(i, l)| l.ok().map(|s| format!("{}: {s}", i + 1)))
        .collect();
    if lines.is_empty() { "(empty range)".into() } else { lines.join("\n") }
}
