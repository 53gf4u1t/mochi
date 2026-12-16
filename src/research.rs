use crate::config::{MochiConfig, UserSettings};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::freehand::{FreehandDriver, apply_guarded_mark_prunable, normalize_tool_calls};
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice};
use crate::openai_types::ToolDefinition;
use crate::prompts::{
    agent_isolation_rule, extract_json_value, freehand_pruning_rule, iterative_pacing_rule,
    reactive_tool_execution_rule, ste100_style_rule,
};
use crate::protocol::DelegationPacket;
use crate::sandbox::SandboxPolicy;
use crate::scheduler::{ScheduleManager, is_schedule_tool, schedule_tool_def};
use crate::shell::default_cmd_timeout;
use crate::system_log::{self, SystemEventKind};
use crate::tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_schedule};
use crate::tools::{bash_tool_with_reason, mark_prunable_tool};
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, handle_web_research_call_guarded, is_web_research_tool,
    parent_web_research_tools, sleep_until_next_result,
};
use anyhow::Result;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

pub const FACT_TOOL_PREFIX: &str = "[ProjectFact]: ";

pub fn research_tools() -> Vec<ToolDefinition> {
    vec![
        bash_tool_with_reason(
            "Run a sandboxed read-only bash command to verify facts for the delegated question.",
            "Exact fact, file, symbol, or hypothesis this read verifies for mission.objective.",
        ),
        mark_prunable_tool(),
        schedule_tool_def(false),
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
    approver: Option<Arc<dyn crate::sandbox::PermissionApprover>>,
    llm: Arc<dyn LlmClient>,
    transcript: Transcript,
    meter: ResourceMeter,
    web: WebResearchManager,
    sched: ScheduleManager,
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
        .with_config(config.clone())
        .with_session_prefix(config.project_session_id("web_research", "fact"))
        .with_max_steps(config.max_specifier_turns);
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        let transcript_path = config.fact_agent_transcript_path();
        if let Some(parent) = transcript_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let full_log_path = Transcript::full_log_path_for(&transcript_path);
        let full_log_str = full_log_path.to_string_lossy().into_owned();
        let exec_rule = reactive_tool_execution_rule(true, config.web_research_enabled);
        let prune_rule = freehand_pruning_rule(Some(&full_log_str));
        let isolation_rule = agent_isolation_rule();
        let pacing_rule = iterative_pacing_rule();
        let style = ste100_style_rule(80, None);
        let net_note = if config.web_research_enabled {
            "Outbound network is enabled in read-only `bash` and `web_research_*` for external docs or live service checks."
        } else {
            "Offline mode: stay local to workspace files and installed tools."
        };
        // Project-scoped static instructions (lean progressive disclosure; ToolGuard handles detailed rejections).
        let static_instructions = format!(
            "You are Mochi's persistent project-wide read-only factual analyst serving Companion across all conversations.\n\
             Workspace (`{}`), probes (`{}`), and metadata are read-only; writable: `{}` and `/tmp`. {net_note}\n\
             Tools: `bash` (local files/git/quick checks; design commands to stay token-efficient—return only matching lines or derived facts), `web_research_*` (external docs/live web facts), `schedule` (async waits), `mark_prunable` (permanently drop finished `[cN]` outputs).\n\
             Reuse verified facts from your transcript and verify Companion's stated hypotheses first. Companion cannot read code—return self-contained plain-language facts.\n\
             {prune_rule}\n\
             {exec_rule}\n\
             {isolation_rule}\n\
             {pacing_rule}\n\
             {style}",
            config.workspace_dir.display(),
            config.probes_dir().display(),
            config.project_scratchpad_dir().display(),
        );
        let transcript = Transcript::load_or_new(static_instructions.clone(), Some(transcript_path))
            .unwrap_or_else(|_| {
                Transcript::new(static_instructions, None).expect("in-memory transcript")
            });
        let mut policy = SandboxPolicy::from_config(config)
            .with_workspace_readonly(true)
            .with_scratchpad_only_writes(true)
            .with_extensions_from_config(config, false);
        policy.set_allow_network(config.web_research_enabled);
        if let Some(ro) = transcript.full_log_path() {
            policy = policy.with_extra_readonly_paths([ro.to_path_buf()]);
        }
        let _ = fs::create_dir_all(&policy.project_scratchpad);
        let context_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, context_limit)
            .with_compaction_ratio(0.75);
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
            approver: None,
            llm,
            transcript,
            meter,
            web,
            sched: ScheduleManager::new(
                config.resolved_data_dir(),
                "project_fact",
                config.conversation_id.clone(),
                Some(config.workspace_dir.display().to_string()),
                false,
            ),
            ext,
            config: config.clone(),
            last_ledger_digest: None,
        }
    }

    pub fn with_approver(mut self, approver: Arc<dyn crate::sandbox::PermissionApprover>) -> Self {
        self.approver = Some(approver);
        self
    }

    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self.meter.compaction_ratio = compaction_ratio;
        self
    }

    pub fn self_prune_count(&self) -> usize {
        self.transcript.self_prune_count
    }

    pub fn transcript_len(&self) -> usize {
        self.transcript.input_items().len()
    }

    pub async fn ask(&mut self, question: &str) -> Result<String> {
        self.ask_at(question, "companion", crate::llm::now_unix_ms()).await
    }

    pub async fn ask_packet(&mut self, packet: &DelegationPacket, from: &str, sent_ms: u64) -> Result<String> {
        let toml_text = packet.to_toml_string()?;
        self.ask_at(&format!("DELEGATION PACKET (TOML):\n```toml\n{toml_text}```"), from, sent_ms).await
    }

    pub async fn ask_at(&mut self, question: &str, from: &str, sent_ms: u64) -> Result<String> {
        let bridge = crate::agent_bridge::AgentBridge::start(
            &self.config,
            Some(self.ext.clone()),
            None,
        )
        .await
        .ok();
        let mut policy = self.policy.clone();
        if let Some(b) = &bridge {
            policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string());
        }
        let mut drv = FreehandDriver::new(
            &self.workspace,
            self.max_timeout_sec,
            self.context_limit,
            self.compaction_ratio,
            policy,
            self.approver.clone(),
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
        self.meter.max_turns = self.config.max_specifier_turns;
        self.meter.turn = 0;

        let mut tools = research_tools();
        if self.config.web_research_enabled {
            tools.extend(parent_web_research_tools());
        }
        let instructions = self
            .ext
            .augment_for_bash(self.transcript.instructions().to_string())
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
        let ext_hints = self.ext.task_hints(question);
        let ask_body = format!("{ledger_prefix}Question: {question}{ext_hints}\n{}", self.meter.format());
        self.transcript
            .push_user_stamped(&ask_body, from, sent_ms)?;

        let max_steps = if self.config.max_specifier_turns == 0 {
            usize::MAX
        } else {
            self.config.max_specifier_turns
        };
        let mut receipt = AgentReceipt::default();
        let full_tx_str = self.transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();
        for step in 1..=max_steps {
            for n in self.web.drain_completed() {
                let _ = self.sched.notify_event("web_research");
                let wr_body = format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                );
                self.transcript
                    .push_user_stamped(&wr_body, "web_research", crate::llm::now_unix_ms())?;
            }
            for s in self.sched.drain_fired() {
                self.transcript
                    .push_user_stamped(&s.format_message(), "schedule", crate::llm::now_unix_ms())?;
            }
            self.meter.turn = step;
            let _ = drv.maybe_gc_or_compact(&mut self.transcript, &self.meter, self.llm.as_ref())?;
            self.meter.context_tokens = self.transcript.estimated_tokens();
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: GuardAgent::ProjectFactAgent.as_str().into(),
                session_id: self.session_id.clone(),
                turn: step,
                context_tokens: self.meter.context_tokens,
                context_limit: self.meter.context_limit,
            });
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
            let eff_model = resp.effective_model(&self.model);
            let (out_items, calls) = normalize_tool_calls(&resp, "fact", step);
            self.transcript
                .extend_assistant_output(out_items, "project_fact", &eff_model)?;
            if calls.is_empty() {
                let web_active = self.web.active_count() > 0;
                let sched_active = self.sched.active_count() > 0;
                if web_active || sched_active {
                    let woke = match (web_active, sched_active) {
                        (true, true) => tokio::select! {
                            w = sleep_until_next_result(&mut self.web) => w.map(|n| {
                                let _ = self.sched.notify_event("web_research");
                                ("web_research", format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report))
                            }),
                            s = self.sched.wait_for_next() => s.map(|s| ("schedule", s.format_message())),
                        },
                        (true, false) => sleep_until_next_result(&mut self.web).await.map(|n| {
                            let _ = self.sched.notify_event("web_research");
                            ("web_research", format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report))
                        }),
                        (false, true) => self.sched.wait_for_next().await.map(|s| ("schedule", s.format_message())),
                        _ => None,
                    };
                    if let Some((from_tag, body)) = woke {
                        self.transcript
                            .push_user_stamped(&body, from_tag, crate::llm::now_unix_ms())?;
                        continue;
                    }
                }
                let ans = resp.output_text().trim().to_string();
                return Ok(if ans.is_empty() {
                    "No matching facts found in the project yet.".into()
                } else {
                    ans
                });
            }

            let only_async_calls = calls.iter().all(|(_, name, _)| is_web_research_tool(name) || is_schedule_tool(name));
            let mut async_dispatched = false;
            let mut idx = 0usize;
            while idx < calls.len() {
                let gctx = GuardContext {
                    agent: GuardAgent::ProjectFactAgent.as_str().into(),
                    contract_toml: question.to_string(),
                    full_transcript_path: full_tx_str.clone(),
                    receipt: Some(receipt.clone()),
                    ..Default::default()
                };
                if calls[idx].1 == "bash" {
                    let start = idx;
                    let mut batch = Vec::new();
                    while idx < calls.len() && calls[idx].1 == "bash" {
                        let val = extract_json_value(&calls[idx].2).unwrap_or_else(|_| json!({}));
                        let cmd = val.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                        let tsec = val.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                        let reason = val.get("reason").and_then(Value::as_str).unwrap_or("").to_string();
                        batch.push((calls[idx].0.clone(), cmd, tsec, reason));
                        idx += 1;
                    }
                    match drv.exec_guarded_bash_batch(GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, &mut receipt, &batch).await {
                        Ok(results) => {
                            for ((cid, _, _), (_, formatted)) in calls[start..idx].iter().zip(results) {
                                self.meter.context_tokens = self.transcript.estimated_tokens();
                                self.transcript.push_tagged_tool_output(cid, &formatted, Some(&self.meter))?;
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
                    let msg = apply_guarded_mark_prunable(GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, &mut self.transcript, cid, args).await;
                    format!("{msg}\n{}", self.meter.format())
                } else if is_schedule_tool(name) {
                    let v = extract_json_value(args).unwrap_or_else(|_| json!({}));
                    let gv = guard_schedule(GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, &v).await;
                    let s_out = if gv.passed {
                        let o = self.sched.handle_tool_call(args);
                        async_dispatched |= o.starts_with("ok");
                        o
                    } else {
                        gv.feedback
                    };
                    self.transcript.push_tagged_tool_output(cid, &s_out, Some(&self.meter))?;
                    idx += 1;
                    continue;
                } else if let Some((dispatched, web_out)) = handle_web_research_call_guarded(GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, &mut self.web, name, args).await {
                    if dispatched { receipt.web_spawns += 1; }
                    async_dispatched |= dispatched;
                    self.transcript.push_tagged_tool_output(cid, &web_out, Some(&self.meter))?;
                    idx += 1;
                    continue;
                } else {
                    format!(
                        "Unknown tool '{name}'. Use `bash`, `mark_prunable`, `schedule`, or `web_research_*`.\n{}",
                        self.meter.format()
                    )
                };
                self.transcript.push(ResponseItem::function_call_output(cid, out))?;
                idx += 1;
            }
            if only_async_calls && async_dispatched {
                let web_active = self.web.active_count() > 0;
                let sched_active = self.sched.active_count() > 0;
                let woke = match (web_active, sched_active) {
                    (true, true) => tokio::select! {
                        w = sleep_until_next_result(&mut self.web) => w.map(|n| {
                            let _ = self.sched.notify_event("web_research");
                            ("web_research", format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report))
                        }),
                        s = self.sched.wait_for_next() => s.map(|s| ("schedule", s.format_message())),
                    },
                    (true, false) => sleep_until_next_result(&mut self.web).await.map(|n| {
                        let _ = self.sched.notify_event("web_research");
                        ("web_research", format!("[WebResearch {} {}]:\n{}", n.research_id, if n.ok { "done" } else { "error" }, n.report))
                    }),
                    (false, true) => self.sched.wait_for_next().await.map(|s| ("schedule", s.format_message())),
                    _ => None,
                };
                if let Some((from_tag, body)) = woke {
                    self.transcript
                        .push_user_stamped(&body, from_tag, crate::llm::now_unix_ms())?;
                }
            }
        }
        Ok("Reached inspection step limit; summarize what is known so far.".into())
    }
}
