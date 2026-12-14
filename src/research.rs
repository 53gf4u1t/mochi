use crate::config::{MochiConfig, UserSettings};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::freehand::{FreehandDriver, normalize_tool_calls};
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::prompts::{
    extract_json_value, freehand_pruning_rule, reactive_tool_execution_rule, ste100_style_rule,
};
use crate::sandbox::SandboxPolicy;
use crate::shell::default_cmd_timeout;
use crate::tools::mark_prunable_tool;
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, handle_web_research_call, is_web_research_tool,
    parent_web_research_tools, sleep_until_next_result,
};
use anyhow::Result;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

pub const FACT_TOOL_PREFIX: &str = "[ProjectFact]: ";
const MAX_FACT_STEPS: usize = 24;

pub fn research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "bash",
            "Run a sandboxed shell command (cwd = project workspace) to inspect files, search text, check git state, or run quick Python/CLI analysis. Batch independent commands in one turn to run them concurrently. Workspace, probes, and project metadata are kernel-enforced read-only; only hidden scratchpads and `/tmp` are writable (no network; use `web_research_spawn` for web lookups).",
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to execute (read-only over workspace/probes; writable only in scratchpads & /tmp)." },
                    "timeout_sec": { "type": "integer", "minimum": 1, "maximum": 120, "description": "Command timeout in seconds." }
                },
                "required": ["command", "timeout_sec"],
                "additionalProperties": false
            }),
        ),
        mark_prunable_tool(),
    ]
}

/// Persistent Freehand factual Q&A subagent queried by the code-blind Companion.
/// Persists its transcript to disk (`project_fact.jsonl`), manages its own context via
/// `FreehandDriver` (`mark_prunable` + KV-cache-optimal GC + emergency compaction), runs
/// parallel sandboxed local `bash` commands where workspace & probes are strictly read-only,
/// and spawns async `WebResearchAgent`s for live external lookups.
pub struct ProjectFactAgent {
    config: MochiConfig,
    workspace: PathBuf,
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
    last_ledger_digest: Option<String>,
}

impl ProjectFactAgent {
    pub fn new(config: &MochiConfig, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(
            UserSettings::data_dir(),
            config.web_search_port,
            config.web_search_url.clone(),
        );
        let project_research_dir = if config.project_id.is_some() {
            config.project_data_dir.join("research")
        } else {
            config.research_dir()
        };
        let web = WebResearchManager::new(
            Arc::clone(&llm),
            config.research_model.clone(),
            tk,
            Some(project_research_dir),
        )
        .with_session_prefix(config.project_session_id("web_research", "fact"));
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        let policy = SandboxPolicy::from_config(config)
            .with_workspace_readonly(true)
            .with_scratchpad_only_writes(true);
        let transcript_path = config.fact_agent_transcript_path();
        if let Some(parent) = transcript_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::create_dir_all(&policy.project_scratchpad);
        let exec_rule = reactive_tool_execution_rule(true, config.web_research_enabled);
        let prune_rule = freehand_pruning_rule(true, Some(&transcript_path.display().to_string()));
        let style = ste100_style_rule(80, None);
        // Project-scoped static instructions (zero per-conversation paths so KV-cache stays hot across conversations).
        let static_instructions = format!(
            "You are Mochi's persistent project-wide factual analyst serving Companion across all conversations in this project.\n\
             Reuse facts you already verified earlier in your transcript instead of re-exploring unchanged files. When Companion asks you to confirm a hypothesis from earlier turns, verify only what might have changed and confirm or correct it fast.\n\
             Use `bash` (cwd=`{}`, probes=`{}`) to inspect files, search with `rg`/`grep`, check git state, or run quick Python/CLI checks. Never guess numbers or facts. Workspace, probes, and project metadata are kernel-enforced read-only; only hidden scratchpad (`{}`) and `/tmp` are writable.\n\
             Use `web_research_spawn`/`web_research_send`/`web_research_kill` for live external web or documentation lookups; reports arrive automatically when workers finish.\n\
             Audience rule: Companion CANNOT read code or inspect workspace files. Any explanation that depends on knowing code symbols, file internals, or unstated implementation details will confuse Companion. Give self-contained, direct answers in plain human language with all relevant facts included so Companion can answer the user accurately in one pass.\n\
             {prune_rule}\n\
             {exec_rule}\n\
             {style}",
            config.workspace_dir.display(),
            config.probes_dir().display(),
            policy.project_scratchpad.display(),
        );
        let transcript = Transcript::load_or_new(static_instructions.clone(), Some(transcript_path))
            .unwrap_or_else(|_| {
                Transcript::new(static_instructions, None).expect("in-memory transcript")
            });
        let context_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(MAX_FACT_STEPS, context_limit);
        meter.context_tokens = transcript.estimated_tokens();
        Self {
            workspace: config.workspace_dir.clone(),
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
            last_ledger_digest: None,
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
        let mut drv = FreehandDriver::new(
            &self.workspace,
            self.max_timeout_sec,
            self.context_limit,
            self.compaction_ratio,
            self.policy.clone(),
            None,
            None,
        );
        drv.resolve_dynamic_context(
            &self.config,
            self.llm.as_ref(),
            &self.model,
            self.custom_compaction,
            &mut self.meter,
        )
        .await;
        self.context_limit = drv.context_limit;
        self.meter.max_turns = MAX_FACT_STEPS;
        self.meter.turn = 0;

        let mut base_tools = research_tools();
        if self.config.web_research_enabled {
            base_tools.extend(parent_web_research_tools());
        }
        let (instructions, tools) = self
            .ext
            .augment(self.transcript.instructions().to_string(), base_tools)
            .await;

        let ledger_block = LivingLedger::load(&self.ledger_path)
            .ok()
            .filter(|l| !l.requirements.is_empty())
            .map(|l| {
                l.requirements
                    .iter()
                    .map(|r| {
                        format!(
                            "- [{}] {} (stake={}): {}",
                            r.status.badge(),
                            r.id,
                            r.stake,
                            r.summary
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            });
        let ledger_prefix = match ledger_block {
            Some(ref snap) if self.last_ledger_digest.as_deref() != Some(snap.as_str()) => {
                self.last_ledger_digest = Some(snap.clone());
                format!("LivingLedger update:\n{snap}\n\n")
            }
            _ => String::new(),
        };

        self.meter.context_tokens = self.transcript.estimated_tokens();
        self.transcript.push(ResponseItem::user(format!(
            "{ledger_prefix}Question: {question}\n{}",
            self.meter.format()
        )))?;

        for step in 1..=MAX_FACT_STEPS {
            for n in self.web.drain_completed() {
                self.transcript.push(ResponseItem::user(format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                )))?;
            }
            self.meter.turn = step;
            let _ = drv.maybe_gc_or_compact(&mut self.transcript, &self.meter)?;
            self.meter.context_tokens = self.transcript.estimated_tokens();
            let resp = self
                .llm
                .respond(
                    ResponseRequest::new(&self.model, self.transcript.input_items())
                        .with_instructions(&instructions)
                        .with_tools(&tools, ToolChoice::Auto)
                        .with_session_id(&self.session_id),
                )
                .await?;
            self.meter.add_cost(resp.cost_usd);
            self.meter.add_cached_tokens(resp.cached_tokens);
            let (out_items, calls) = normalize_tool_calls(&resp, "fact", step);
            self.transcript.extend(out_items)?;
            if calls.is_empty() {
                if self.web.active_count() > 0
                    && let Some(n) = self.web.wait_for_next().await
                {
                    self.transcript.push(ResponseItem::user(format!(
                        "[WebResearch {} {}]:\n{}",
                        n.research_id,
                        if n.ok { "done" } else { "error" },
                        n.report
                    )))?;
                    continue;
                }
                let ans = resp.output_text().trim().to_string();
                return Ok(if ans.is_empty() {
                    "No matching facts found in the project yet.".into()
                } else {
                    ans
                });
            }

            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name));
            let mut idx = 0usize;
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let start = idx;
                    let mut cmds = Vec::new();
                    while idx < calls.len() && calls[idx].1 == "bash" {
                        let val = extract_json_value(&calls[idx].2).unwrap_or_else(|_| json!({}));
                        let cmd = val
                            .get("command")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let tsec = val
                            .get("timeout_sec")
                            .and_then(Value::as_u64)
                            .unwrap_or_else(default_cmd_timeout);
                        cmds.push((cmd, tsec));
                        idx += 1;
                    }
                    match drv.exec_bash_parallel(&cmds).await {
                        Ok(results) => {
                            for ((cid, _, _), (_, formatted)) in
                                calls[start..idx].iter().zip(results)
                            {
                                self.meter.context_tokens = self.transcript.estimated_tokens();
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("[call_id={cid}] {formatted}\n{}", self.meter.format()),
                                ))?;
                            }
                        }
                        Err(e) => {
                            for (cid, _, _) in &calls[start..idx] {
                                self.meter.context_tokens = self.transcript.estimated_tokens();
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
                self.meter.context_tokens = self.transcript.estimated_tokens();
                let out = if name == "mark_prunable" {
                    let val = extract_json_value(args).unwrap_or_else(|_| json!({}));
                    let call_ids: Vec<String> = val
                        .get("call_ids")
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let note = val.get("note").and_then(Value::as_str).map(str::to_string);
                    let n = self.transcript.mark_prunable(cid, &call_ids, note);
                    format!(
                        "Marked {n} output(s) for KV-optimal GC (pending={}).\n{}",
                        self.transcript.pending_marked_count(),
                        self.meter.format()
                    )
                } else if let Some(ext_out) = self.ext.try_handle_call(name, args).await {
                    format!("{ext_out}\n{}", self.meter.format())
                } else if let Some(web_out) = handle_web_research_call(&mut self.web, name, args) {
                    format!("{web_out}\n{}", self.meter.format())
                } else {
                    format!(
                        "Unknown tool '{name}'. Use `bash`, `mark_prunable`, or `web_research_*`.\n{}",
                        self.meter.format()
                    )
                };
                self.transcript
                    .push(ResponseItem::function_call_output(cid, out))?;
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
}
