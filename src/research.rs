use crate::config::{MochiConfig, UserSettings};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::freehand::{FreehandDriver, normalize_tool_calls};
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::prompts::{REACTIVE_PARALLEL_TOOL_RULE, WEB_RESEARCH_POLICY, extract_json_value};
use crate::sandbox::SandboxPolicy;
use crate::shell::default_cmd_timeout;
use crate::tools::mark_prunable_tool;
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
    parent_web_research_tools, sleep_until_next_result,
};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

pub const FACT_TOOL_PREFIX: &str = "[ProjectFact]: ";
const MAX_FACT_STEPS: usize = 12;
const SKIP_DIRS: [&str; 7] = [".git", "target", "node_modules", ".venv", "__pycache__", ".spec_cache", "worktrees"];

pub fn research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "bash",
            "Run a sandboxed local shell command (cwd = project workspace) for inspecting files, git status/log, counts, or running quick Python/CLI analysis. Multiple `bash` calls in one turn run in parallel (up to 4). Workspace, probes, and project data are kernel-enforced READ-ONLY; only the hidden project/conversation scratchpads and `/tmp` are writable (no network—use `web_research_spawn` for web lookups).",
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
        mark_prunable_tool(),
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

/// Persistent Freehand factual Q&A subagent queried by the code-blind Companion.
/// Persists its transcript to disk (`project_fact.jsonl`), manages its own context via
/// `FreehandDriver` (`mark_prunable` + KV-cache-optimal GC + emergency compaction), runs
/// parallel sandboxed local inspection commands where workspace & probes are strictly read-only,
/// and spawns async `WebResearchAgent`s for live external lookups.
pub struct ProjectFactAgent {
    config: MochiConfig,
    workspace: PathBuf,
    probes_dir: PathBuf,
    ledger_path: PathBuf,
    model: String,
    session_id: String,
    max_timeout_sec: u64,
    context_limit: usize,
    compaction_ratio: f32,
    custom_compaction: bool,
    policy: SandboxPolicy,
    llm: Arc<dyn LlmClient>,
    transcript: Transcript,
    meter: ResourceMeter,
    web: WebResearchManager,
    ext: AgentExtensions,
}

impl ProjectFactAgent {
    pub fn new(config: &MochiConfig, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
        let project_research_dir = if config.project_id.is_some() {
            config.project_data_dir.join("research")
        } else {
            config.research_dir()
        };
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(project_research_dir))
            .with_session_prefix(config.project_session_id("web_research", "fact"));
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        let policy = SandboxPolicy::from_config(config).with_workspace_readonly(true).with_scratchpad_only_writes(true);
        let transcript_path = config.fact_agent_transcript_path();
        if let Some(parent) = transcript_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::create_dir_all(&policy.project_scratchpad);
        // Project-scoped static instructions (zero per-conversation paths so KV-cache stays hot across conversations!).
        let static_instructions = format!(
            "You are Mochi's persistent project-wide factual workspace, data & web analyst talking to a jargon-free Companion.\n\
             You serve ALL conversations in this project across any domain (documents, spreadsheets, financial data, configs, research, or code)—reuse what you already discovered earlier in your transcript instead of re-exploring unchanged files from scratch, and verify anything that may have changed.\n\
             Use `list_files`, `search_text`, `read_file_slice`, or `bash` (cwd=`{}`, probes=`{}`; up to 4 `bash` calls run in parallel) to gather verified local facts, git state, counts, or run quick Python/CLI calculations—never guess numbers or facts. Workspace, probes, and project metadata are kernel-enforced READ-ONLY; only Mochi's hidden project scratchpad (`{}`) and `/tmp` are writable.\n\
             Use `web_research_spawn`/`web_research_send`/`web_research_kill` for live external/docs/pricing lookups (split broad queries into small focused tasks; reports arrive automatically).\n\
             Manage your own persistent context in Freehand style by calling `mark_prunable(call_ids, note)` on finished noisy outputs rather than editing `{}`.\n\
             Explain findings in plain, friendly, non-technical human language—drop ALL internal code jargon and symbol names.\n\
             {WEB_RESEARCH_POLICY}\n\
             {REACTIVE_PARALLEL_TOOL_RULE}\n\
             {}",
            config.workspace_dir.display(),
            config.probes_dir().display(),
            policy.project_scratchpad.display(),
            transcript_path.display(),
            crate::prompts::STE100_AGENT_STYLE,
        );
        let transcript = Transcript::load_or_new(static_instructions.clone(), Some(transcript_path))
            .unwrap_or_else(|_| Transcript::new(static_instructions, None).expect("in-memory transcript"));
        let context_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(256, context_limit);
        meter.context_tokens = transcript.estimated_tokens();
        Self {
            workspace: config.workspace_dir.clone(),
            probes_dir: config.probes_dir(),
            ledger_path: config.ledger_path(),
            model: config.companion_model.clone(),
            session_id: config.project_session_id("project_fact", "main"),
            max_timeout_sec: config.max_timeout_sec.min(120),
            context_limit,
            compaction_ratio: 0.75,
            custom_compaction: false,
            policy,
            llm,
            transcript,
            meter,
            web,
            ext,
            config: config.clone(),
        }
    }

    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self
    }

    pub fn self_prune_count(&self) -> usize {
        self.transcript.self_prune_count
    }

    pub fn transcript_len(&self) -> usize {
        self.transcript.input_items().len()
    }

    pub async fn ask(&mut self, question: &str) -> Result<String> {
        let ledger_hint = LivingLedger::load(&self.ledger_path).ok().filter(|l| !l.requirements.is_empty())
            .map(|l| l.requirements.iter().map(|r| format!("- [{}] {} (stake={}): {}", r.status.badge(), r.id, r.stake, r.summary)).collect::<Vec<_>>().join("\n"))
            .unwrap_or_else(|| "(no requirements yet)".into());
        let mut drv = FreehandDriver::new(
            &self.workspace,
            self.max_timeout_sec,
            self.context_limit,
            self.compaction_ratio,
            self.policy.clone(),
            None,
            None,
        );
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &self.model, self.custom_compaction, &mut self.meter).await;
        self.context_limit = drv.context_limit;

        let mut base_tools = research_tools();
        if self.config.web_research_enabled {
            base_tools.extend(parent_web_research_tools());
        }
        let (instructions, tools) = self.ext.augment(self.transcript.instructions().to_string(), base_tools).await;

        self.transcript.push(ResponseItem::user(format!("LivingLedger snapshot:\n{ledger_hint}\n\nQuestion: {question}")))?;

        for step in 0..MAX_FACT_STEPS {
            for n in self.web.drain_completed() {
                self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
            }
            self.meter.turn = self.meter.turn.saturating_add(1);
            let _ = drv.maybe_gc_or_compact(&mut self.transcript, &self.meter)?;
            self.meter.context_tokens = self.transcript.estimated_tokens();
            let resp = self.llm.respond(
                ResponseRequest::new(&self.model, self.transcript.input_items())
                    .with_instructions(&instructions)
                    .with_tools(&tools, ToolChoice::Auto)
                    .with_session_id(&self.session_id),
            ).await?;
            self.meter.add_cost(resp.cost_usd);
            self.meter.add_cached_tokens(resp.cached_tokens);
            let (out_items, calls) = normalize_tool_calls(&resp, "fact", step);
            self.transcript.extend(out_items)?;
            if calls.is_empty() {
                if self.web.active_count() > 0 && let Some(n) = self.web.wait_for_next().await {
                    self.transcript.push(ResponseItem::user(format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report)))?;
                    continue;
                }
                let ans = resp.output_text().trim().to_string();
                return Ok(if ans.is_empty() { "No matching facts found in the project yet.".into() } else { ans });
            }

            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
            let mut idx = 0usize;
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let start = idx;
                    let mut cmds = Vec::new();
                    while idx < calls.len() && calls[idx].1 == "bash" {
                        let val = extract_json_value(&calls[idx].2).unwrap_or_else(|_| json!({}));
                        let cmd = val.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                        let tsec = val.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                        cmds.push((cmd, tsec));
                        idx += 1;
                    }
                    match drv.exec_bash_parallel(&cmds).await {
                        Ok(results) => {
                            for ((cid, _, _), (_, formatted)) in calls[start..idx].iter().zip(results) {
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("{formatted}\n{}", self.meter.format()),
                                ))?;
                            }
                        }
                        Err(e) => {
                            for (cid, _, _) in &calls[start..idx] {
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("bash error: {e}\n{}", self.meter.format()),
                                ))?;
                            }
                        }
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                let out = if name == "mark_prunable" {
                    let val = extract_json_value(args).unwrap_or_else(|_| json!({}));
                    let call_ids: Vec<String> = val.get("call_ids").and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                        .unwrap_or_default();
                    let note = val.get("note").and_then(Value::as_str).map(str::to_string);
                    let n = self.transcript.mark_prunable(cid, &call_ids, note);
                    format!("Marked {n} output(s) for KV-optimal GC (pending={}).\n{}", self.transcript.pending_marked_count(), self.meter.format())
                } else if let Some(ext_out) = self.ext.try_handle_call(name, args).await {
                    format!("{ext_out}\n{}", self.meter.format())
                } else if let Some(web_out) = handle_web_research_call(&mut self.web, name, args) {
                    format!("{web_out}\n{}", self.meter.format())
                } else {
                    let val = match extract_json_value(args) {
                        Ok(v) => v,
                        Err(e) => {
                            self.transcript.push(ResponseItem::function_call_output(cid, format!("Invalid tool args: {e}")))?;
                            idx += 1;
                            continue;
                        }
                    };
                    format!("{}\n{}", self.exec_readonly_tool(name, &val), self.meter.format())
                };
                self.transcript.push(ResponseItem::function_call_output(cid, out))?;
                idx += 1;
            }
            if only_async_calls
                && self.web.active_count() > 0
                && let Some(n) = sleep_until_next_result(&mut self.web).await
            {
                self.transcript.push(ResponseItem::user(format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                )))?;
            }
        }
        Ok("Reached inspection step limit; summarize what is known so far.".into())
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
