use crate::config::{MochiConfig, UserSettings};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::prompts::extract_json_value;
use crate::web_research::{WebResearchManager, WebToolkit, parent_web_research_tools};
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
            "list_files",
            "List project files (read-only) under a relative directory.",
            json!({
                "type": "object",
                "properties": {
                    "dir": { "type": "string", "description": "Relative directory ('.' for project root)." },
                    "max_depth": { "type": "integer", "minimum": 1, "maximum": 6 }
                },
                "required": ["dir", "max_depth"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "search_text",
            "Case-insensitive read-only text search across project files.",
            json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "dir": { "type": "string", "description": "Relative directory ('.' for root)." }
                },
                "required": ["pattern", "dir"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "read_file_slice",
            "Read a bounded line range (max 120 lines) from a project file (read-only).",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_line": { "type": "integer", "minimum": 1 },
                    "end_line": { "type": "integer", "minimum": 1 }
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": false
            }),
        ),
    ]
}

/// Strictly read-only factual Q&A subagent queried back-and-forth by the code-blind Orchestrator.
/// Can inspect local workspace/probes (read-only) AND dispatch cheap async WebResearchAgent tasks.
pub struct ProjectFactAgent {
    workspace: PathBuf, probes_dir: PathBuf, ledger_path: PathBuf, model: String, session_id: String,
    llm: Arc<dyn LlmClient>, history: Vec<ResponseItem>, web: WebResearchManager, ext: AgentExtensions,
}

impl ProjectFactAgent {
    pub fn new(config: &MochiConfig, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
            .with_session_prefix(config.session_id("web_research", Some("fact")));
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        Self { workspace: config.workspace_dir.clone(), probes_dir: config.probes_dir(), ledger_path: config.ledger_path(), model: config.orchestrator_model.clone(), session_id: config.session_id("project_fact", None), llm, history: Vec::new(), web, ext }
    }

    pub async fn ask(&mut self, question: &str) -> Result<String> {
        let ledger_hint = LivingLedger::load(&self.ledger_path).ok().filter(|l| !l.requirements.is_empty())
            .map(|l| l.requirements.iter().map(|r| format!("- [{}] {} (stake={}): {}", r.status.badge(), r.id, r.stake, r.summary)).collect::<Vec<_>>().join("\n"))
            .unwrap_or_else(|| "(no requirements yet)".into());
        let instructions = "You are Mochi's strictly READ-ONLY project & web fact subagent talking to a code-blind Orchestrator.\n\
             Use `list_files`, `search_text`, `read_file_slice` for local workspace/probes facts, and `web_research_spawn`/`web_research_send`/`web_research_kill` for live external/docs facts (split broad queries into small focused tasks; reports arrive automatically).\n\
             Explain findings in plain, friendly, non-technical human language—drop ALL internal code jargon and symbol names.".to_string();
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
                let out = match self.ext.try_handle_call(&name, &args).await { Some(o) => o, None => self.exec_tool(&name, &args) };
                self.history.push(ResponseItem::function_call_output(cid, out));
            }
        }
        Ok("Reached read-only inspection step limit; summarize what is known so far.".into())
    }

    fn exec_tool(&mut self, name: &str, args: &str) -> String {
        let val = match extract_json_value(args) { Ok(v) => v, Err(e) => return format!("Invalid tool args: {e}") };
        match name {
            "web_research_spawn" => {
                let plan = val.get("plan").and_then(Value::as_str).unwrap_or("");
                let fmt = val.get("report_format").and_then(Value::as_str).unwrap_or("Concise factual bullets with source URLs.");
                match self.web.spawn(plan, fmt) { Ok(id) => format!("Spawned background web research '{id}'. Report will be delivered automatically when done."), Err(e) => format!("spawn error: {e}") }
            }
            "web_research_send" => {
                let id = val.get("research_id").and_then(Value::as_str).unwrap_or("");
                let msg = val.get("message").and_then(Value::as_str).unwrap_or("");
                self.web.send(id, msg).unwrap_or_else(|e| format!("send error: {e}"))
            }
            "web_research_kill" => self.web.kill(val.get("research_id").and_then(Value::as_str).unwrap_or("")),
            _ => self.exec_readonly_tool(name, &val),
        }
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
            let p = self.probes_dir.join(clean_rel(rest)?);
            if p.starts_with(&self.probes_dir) { return Ok(p); }
        }
        if trimmed == "probes" { return Ok(self.probes_dir.clone()); }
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
    if depth == 0 || out.len() >= limit || !dir.is_dir() { return; }
    let Ok(rd) = fs::read_dir(dir) else { return; };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if out.len() >= limit { break; }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p.is_dir() {
            if !SKIP_DIRS.contains(&name) { walk_files(ws, &p, depth - 1, out, limit); }
        } else {
            let rel = p.strip_prefix(ws).unwrap_or(&p);
            out.push(rel.display().to_string());
        }
    }
}

fn search_text_bounded(ws: &Path, root: &Path, pattern: &str, limit: usize) -> String {
    let needle = pattern.to_ascii_lowercase();
    let mut files = Vec::new();
    walk_files(ws, root, 5, &mut files, 300);
    let mut hits = Vec::new();
    for rel in files {
        if hits.len() >= limit { break; }
        let full = ws.join(&rel);
        if fs::metadata(&full).map(|m| m.len()).unwrap_or(u64::MAX) > 256 * 1024 { continue; }
        let Ok(txt) = fs::read_to_string(&full) else { continue; };
        for (i, line) in txt.lines().enumerate() {
            if line.to_ascii_lowercase().contains(&needle) {
                hits.push(format!("{rel}:{}: {}", i + 1, line.trim().chars().take(120).collect::<String>()));
                if hits.len() >= limit { break; }
            }
        }
    }
    if hits.is_empty() { format!("No matches for '{pattern}'.") } else { hits.join("\n") }
}

fn read_slice_bounded(path: &Path, start: usize, end: usize) -> String {
    let Ok(txt) = fs::read_to_string(path) else { return format!("Cannot read {}", path.display()); };
    let lines: Vec<String> = txt.lines().enumerate().skip(start - 1).take(end - start + 1)
        .map(|(i, l)| format!("{}: {l}", i + 1)).collect();
    if lines.is_empty() { "(empty range)".into() } else { lines.join("\n") }
}
