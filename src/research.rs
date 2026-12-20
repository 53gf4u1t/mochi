use crate::agent_runtime::{
    CommonToolOutcome, ContextGate, RejectedCallBreaker, close_skipped_calls, collect_bash_batch,
    dispatch_common_tool, flush_breaker_redirect, push_async_wake_event, push_web_notification,
    record_bash_batch_results, run_llm_turn, sleep_until_async_event,
};
use crate::config::MochiConfig;
use crate::envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel};
use crate::ext_router::AgentRole;
use crate::ext_runtime::AgentExtensions;
use crate::freehand::FreehandDriver;
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ResourceMeter, ResponseItem, ToolChoice, now_unix_ms};
use crate::openai_types::ToolDefinition;
use crate::prompts::{
    agent_isolation_rule, envelope_protocol_rule, freehand_pruning_rule, iterative_pacing_rule,
    peers_legend, reactive_tool_execution_rule, ste100_style_rule,
};
use crate::protocol::DelegationPacket;
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::scheduler::{ScheduleManager, is_schedule_tool, schedule_tool_def};
use crate::system_log::{self, SystemEventKind};
use crate::tool_guard::{AgentReceipt, GuardAgent, GuardContext};
use crate::tools::{bash_tool_desc, mark_prunable_tool};
use crate::transcript::Transcript;
use crate::web_research::{
    WebResearchManager, WebToolkit, is_web_research_tool, parent_web_research_tools,
};
use anyhow::{Result, anyhow};
use std::{fs, path::PathBuf, sync::Arc};

pub const FACT_TOOL_PREFIX: &str = "[ProjectFact]: ";

pub fn research_tools() -> Vec<ToolDefinition> {
    vec![
        bash_tool_desc("Run a sandboxed read-only bash command to verify facts for the delegated question."),
        mark_prunable_tool(),
        schedule_tool_def(false),
    ]
}

/// Persistent Freehand factual Q&A subagent queried by the code-blind Companion.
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
    approver: Option<Arc<dyn PermissionApprover>>,
    llm: Arc<dyn LlmClient>,
    transcript: Transcript,
    meter: ResourceMeter,
    context_gate: ContextGate,
    web: WebResearchManager,
    sched: ScheduleManager,
    ext: AgentExtensions,
    last_ledger_digest: Option<String>,
}

impl ProjectFactAgent {
    pub fn new(config: &MochiConfig, llm: Arc<dyn LlmClient>) -> Self {
        let tk = WebToolkit::new(config.resolved_data_dir(), config.web_search_port, config.web_search_url.clone());
        let project_research_dir = if config.project_id.is_some() { config.project_data_dir.join("research") } else { config.research_dir() };
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(project_research_dir))
            .with_config(config.clone())
            .with_session_prefix(config.project_session_id("web_research", "fact"))
            .with_max_steps(config.max_specifier_turns);
        let ext = AgentExtensions::load_for_config(config, AgentRole::FactAgent);
        let transcript_path = config.fact_agent_transcript_path();
        if let Some(p) = transcript_path.parent() { let _ = fs::create_dir_all(p); }
        let full_log_str = Transcript::full_log_path_for(&transcript_path).to_string_lossy().into_owned();
        let net_note = if config.web_research_enabled {
            "Outbound network is enabled in read-only `bash` and `web_research_*` for external docs or live service checks."
        } else {
            "Offline mode: stay local to workspace files and installed tools."
        };
        let reply_ch = ReplyChannel::ReportToSender { recipient: Entity::ProjectFactAgent };
        let tools_line = if config.web_research_enabled {
            "Tools: `bash` (local files/git/quick checks; design commands to stay token-efficient—return only matching lines or derived facts), `web_research_*` (external docs/live web facts), `schedule` (async waits), `mark_prunable` (lazily tag finished `[cN]` outputs)."
        } else {
            "Tools: `bash` (local files/git/quick checks; design commands to stay token-efficient—return only matching lines or derived facts), `schedule` (async waits), `mark_prunable` (lazily tag finished `[cN]` outputs)."
        };
        let static_instructions = format!(
            "You are Mochi's persistent project-wide read-only factual analyst serving Companion across all conversations.\n\
             {}\n{}\n\
             Workspace (`{}`), probes (`{}`), and metadata are read-only; writable: `{}` and `/tmp`. {net_note}\n\
             {tools_line}\n\
             Reuse verified facts from your transcript and verify Companion's stated hypotheses first. Companion cannot read code—return self-contained plain-language facts.\n\
             {}\n{}\n{}\n{}\n{}",
            peers_legend(Entity::ProjectFactAgent), envelope_protocol_rule(reply_ch),
            config.workspace_dir.display(), config.probes_dir().display(), config.project_scratchpad_dir().display(),
            freehand_pruning_rule(Some(&full_log_str)),
            reactive_tool_execution_rule(true, config.web_research_enabled),
            agent_isolation_rule(), iterative_pacing_rule(), ste100_style_rule(80, None),
        );
        let transcript = Transcript::load_or_new(static_instructions.clone(), Some(transcript_path))
            .unwrap_or_else(|_| Transcript::new(static_instructions, None).expect("in-memory transcript"))
            .with_reply_channel(reply_ch);
        let mut policy = SandboxPolicy::from_config(config)
            .with_workspace_readonly(true)
            .with_protected_probe_dir(config.probes_dir())
            .with_extensions_from_config(config, false);
        policy.set_allow_network(config.web_research_enabled);
        let mut ro_paths = vec![config.probes_dir(), config.ledger_path()];
        if let Some(ro) = transcript.full_log_path() { ro_paths.push(ro.to_path_buf()); }
        policy = policy.with_extra_readonly_paths(ro_paths);
        let _ = fs::create_dir_all(&policy.project_scratchpad);
        let context_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, context_limit).with_compaction_ratio(0.75);
        transcript.sync_meter(&mut meter);
        Self {
            workspace: config.workspace_dir.clone(), ledger_path: config.ledger_path(),
            model: config.companion_model.clone(), session_id: config.project_session_id("project_fact", "main"),
            max_timeout_sec: config.max_timeout_sec.min(120), context_limit, compaction_ratio: 0.75,
            custom_compaction: false, policy, approver: None, llm, transcript, meter,
            context_gate: ContextGate::new(GuardAgent::ProjectFactAgent), web,
            sched: ScheduleManager::new(config.resolved_data_dir(), "project_fact", config.conversation_id.clone(), Some(config.workspace_dir.display().to_string()), false),
            ext, config: config.clone(), last_ledger_digest: None,
        }
    }

    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self.meter.compaction_ratio = compaction_ratio;
        self
    }
    pub fn self_prune_count(&self) -> usize { self.transcript.self_prune_count }
    #[cfg(any(test, feature = "test-support"))]
    pub fn transcript_len(&self) -> usize { self.transcript.input_items().len() }
    pub async fn ask(&mut self, question: &str) -> Result<String> { self.ask_at(question, Entity::Companion, now_unix_ms()).await }
    pub async fn ask_packet(&mut self, packet: &DelegationPacket, from: Entity, sent_ms: u64) -> Result<String> {
        let raw_toml = packet.to_toml_string()?;
        let body = format!("DELEGATION PACKET (TOML):\n```toml\n{raw_toml}```");
        self.ask_internal(&body, raw_toml, packet.boundaries.prohibitions.clone(), from, sent_ms).await
    }

    pub async fn ask_at(&mut self, question: &str, from: Entity, sent_ms: u64) -> Result<String> {
        let raw_toml = extract_raw_toml(question);
        let prohibitions = DelegationPacket::from_toml_str(&raw_toml)
            .map(|p| p.boundaries.prohibitions)
            .unwrap_or_default();
        self.ask_internal(question, raw_toml, prohibitions, from, sent_ms).await
    }

    async fn ask_internal(&mut self, question: &str, contract_toml: String, prohibitions: Vec<String>, from: Entity, sent_ms: u64) -> Result<String> {
        let bridge = crate::agent_bridge::AgentBridge::start(&self.config, crate::agent_bridge::BridgeRole::Helper { workspace_writable: false }, Some(self.ext.clone()), None).await.ok();
        let mut policy = self.policy.clone();
        if let Some(b) = &bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }
        let mut drv = FreehandDriver::new(&self.workspace, self.max_timeout_sec, self.context_limit, self.compaction_ratio, policy, self.approver.clone(), None);
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &self.model, self.custom_compaction, &mut self.meter).await;
        self.context_limit = drv.context_limit;
        self.meter.max_turns = self.config.max_specifier_turns;
        self.meter.turn = 0;

        let active_prohibs = GuardContext {
            contract_toml: contract_toml.clone(),
            prohibitions,
            ..Default::default()
        }.active_prohibitions();
        self.web.set_prohibitions(active_prohibs.clone());

        let mut tools = research_tools();
        if self.config.web_research_enabled { tools.extend(parent_web_research_tools(false)); }
        let instructions = self.ext.augment_for_bash(self.transcript.instructions().to_string()).await;
        let ledger_prefix = LivingLedger::load(&self.ledger_path).ok().filter(|l| !l.requirements.is_empty()).map(|l| {
            l.requirements.iter().map(|r| format!("- [{}] {} (stake={}): {}", r.status.badge(), r.id, r.stake, r.summary)).collect::<Vec<_>>().join("\n")
        }).and_then(|snap| {
            if self.last_ledger_digest.as_deref() != Some(snap.as_str()) {
                self.last_ledger_digest = Some(snap.clone());
                Some(format!("LivingLedger update:\n{snap}\n\n"))
            } else { None }
        }).unwrap_or_default();

        self.transcript.sync_meter(&mut self.meter);
        let hints = self.ext.task_hints(question);
        let ask_body = format!("{ledger_prefix}{question}");
        let env_meta = EnvelopeMeta {
            delta_note: (!hints.trim().is_empty()).then_some(hints),
            meter: Some(self.meter.format()),
            ..Default::default()
        };
        self.transcript.push_envelope(from, EnvelopeEvent::Delegation, &ask_body, env_meta, sent_ms)?;

        let max_steps = crate::config::effective_step_limit(self.config.max_specifier_turns);
        let mut receipt = AgentReceipt::default();
        let mut breaker = RejectedCallBreaker::default();
        let mut parse_errs = 0usize;
        let full_tx_str = self.transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();

        let spill_dir = self.config.tool_outputs_dir();
        for step in 1..=max_steps {
            for n in self.web.drain_completed() {
                let _ = self.sched.notify_event("web_research");
                push_web_notification(&mut self.transcript, &n, "", Some(&spill_dir))?;
            }
            for s in self.sched.drain_fired() {
                self.transcript.push_runtime_notice(EnvelopeEvent::ScheduleFired, &s.format_message(), None)?;
            }
            let turn = run_llm_turn(&drv, &mut self.transcript, &mut self.meter, Some(&mut self.context_gate), self.llm.as_ref(), &self.model, &instructions, &tools, ToolChoice::Auto, &self.session_id, "project_fact", step, None).await?;
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: GuardAgent::ProjectFactAgent.as_str().into(), session_id: self.session_id.clone(), turn: step,
                context_tokens: self.meter.context_tokens, context_limit: self.meter.context_limit,
            });
            let (resp, mut calls) = (turn.resp, turn.calls);
            if calls.is_empty() {
                if resp.incomplete_reason.is_some() {
                    parse_errs += 1;
                    if parse_errs > 5 {
                        return Err(anyhow!("ProjectFactAgent exceeded truncated/empty response retry limit"));
                    }
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push_runtime_notice(
                        EnvelopeEvent::RuntimeNotice,
                        "Previous response was truncated mid-output; keep reasoning concise and emit a tool call or your concise factual answer now.",
                        Some(self.meter.format()),
                    )?;
                    continue;
                }
                if (self.web.active_count() > 0 || self.sched.active_count() > 0)
                    && let Some(ev) = sleep_until_async_event(Some(&mut self.web), &mut self.sched).await
                {
                    push_async_wake_event(ev, &mut self.sched, &mut self.transcript, Some(&spill_dir))?;
                    continue;
                }
                let ans = resp.output_text().trim().to_string();
                if ans.is_empty() {
                    parse_errs += 1;
                    if parse_errs > 5 {
                        return Err(anyhow!("ProjectFactAgent exceeded empty response retry limit"));
                    }
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push_runtime_notice(
                        EnvelopeEvent::RuntimeNotice,
                        "Empty response received; run `bash` to inspect facts or reply directly with your concise plain-language answer.",
                        Some(self.meter.format()),
                    )?;
                    continue;
                }
                return Ok(ans);
            }
            parse_errs = 0;
            calls.sort_by_key(|(_, n, _)| if n == "mark_prunable" { 0u8 } else { 1u8 });

            let only_async = calls.iter().all(|(_, n, _)| is_web_research_tool(n) || is_schedule_tool(n));
            let mut async_dispatched = false;
            let mut pending_redirect: Option<String> = None;
            let budget = self.meter.format();
            let mut idx = 0usize;
            while idx < calls.len() {
                let gctx = GuardContext {
                    contract_toml: contract_toml.clone(),
                    prohibitions: active_prohibs.clone(),
                    full_transcript_path: full_tx_str.clone(),
                    receipt: Some(receipt.clone()),
                    ..Default::default()
                };
                if calls[idx].1 == "bash" {
                    let col = match collect_bash_batch(&calls, &mut idx, self.llm.as_ref(), None, Some(&self.context_gate), &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget) {
                        Ok(c) => c,
                        Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut self.transcript); return Err(e); }
                    };
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Ok(format!("ProjectFactAgent {msg}")); }
                    if !col.batch.is_empty() {
                        let res = drv.exec_guarded_bash_batch(GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, &mut receipt, &col.batch).await;
                        match record_bash_batch_results(col.batch, col.raw_args, res, None, &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget, |_, _, o| o) {
                            Ok(Some(msg)) => {
                                close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                                return Ok(format!("ProjectFactAgent {msg}"));
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut self.transcript);
                                return Err(e);
                            }
                        }
                    }
                    continue;
                }
                let (cid, name, args) = &calls[idx];
                idx += 1;
                match dispatch_common_tool(
                    GuardAgent::ProjectFactAgent, &self.config, self.llm.as_ref(), &gctx, cid, name, args,
                    None, Some(&mut self.context_gate), &mut breaker, &mut pending_redirect,
                    Some(&mut self.web), Some(&mut self.sched), &mut self.transcript, &mut self.meter,
                ).await {
                    Ok(CommonToolOutcome::Aborted(msg)) => { close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?; return Ok(format!("ProjectFactAgent {msg}")); }
                    Ok(CommonToolOutcome::Handled { async_dispatched: d }) => { async_dispatched |= d; continue; }
                    Ok(CommonToolOutcome::NotHandled) => {
                        self.transcript.sync_meter(&mut self.meter);
                        let hint = if self.config.web_research_enabled {
                            format!("Unknown tool '{name}'. Use `bash`, `mark_prunable`, `schedule`, or `web_research_*`.\n{}", self.meter.format())
                        } else {
                            format!("Unknown tool '{name}'. Use `bash`, `mark_prunable`, or `schedule`.\n{}", self.meter.format())
                        };
                        self.transcript.push(ResponseItem::function_call_output(cid, hint))?;
                        if let Some(msg) = breaker.track_rejection(name, args, &mut pending_redirect) {
                            close_skipped_calls(&calls[idx..], &msg, &mut self.transcript)?;
                            return Ok(format!("ProjectFactAgent {msg}"));
                        }
                    }
                    Err(e) => {
                        let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut self.transcript);
                        return Err(e);
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;
            if only_async && async_dispatched && let Some(ev) = sleep_until_async_event(Some(&mut self.web), &mut self.sched).await {
                push_async_wake_event(ev, &mut self.sched, &mut self.transcript, Some(&spill_dir))?;
            }
        }
        Ok("Reached inspection step limit; summarize what is known so far.".into())
    }
}

fn extract_raw_toml(text: &str) -> String {
    if let Some(start) = text.find("```toml") {
        let rest = &text[start + "```toml".len()..];
        let rest = rest.strip_prefix('\r').unwrap_or(rest);
        let rest = rest.strip_prefix('\n').unwrap_or(rest);
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
    }
    text.to_string()
}
