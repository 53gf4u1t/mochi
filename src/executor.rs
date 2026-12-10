use crate::cache::SpecCache;
use crate::circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, ElaborationRequest, SpecifierAdjudicator};
use crate::config::{MochiConfig, load_persona};
use crate::llm::{ChatMessage, LlmClient, ResourceMeter};
use crate::probe::{ProbeReport, ProbeSpec, SubjectiveEvaluator};
use crate::probe_runner::ProbeRunner;
use crate::prompts::{executor_system_prompt_with_paths, extract_json_value};
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::session::SessionStore;
use crate::shell::{
    BashBatchCmd, MAX_BATCH_CONCURRENCY, default_cmd_timeout, run_bash_batch_sandboxed, run_bash_sandboxed,
    snapshot_probe_hashes, verify_probe_hashes,
};
use crate::transcript::Transcript;
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash { command: String, #[serde(default = "default_cmd_timeout")] timeout_sec: u64 },
    BashBatch { commands: Vec<BashBatchCmd> },
    RunProbes,
    SubmitAppeal { appeal: Appeal },
    DemandElaboration { probe_name: String, request_id: String, question: String },
    Done { summary: String },
}

pub fn parse_executor_action(raw: &str) -> Result<ExecutorAction> {
    serde_json::from_value(extract_json_value(raw)?).context("decode ExecutorAction JSON")
}

#[derive(Debug, Clone)]
pub enum ExecutorEvent {
    TurnStarted { turn: usize, meter: String },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    ProbeFinished { probe_name: String, passed: bool, cache_hits: usize },
    CircuitTripped { probe_name: String, request_id: String, streak: usize },
    AppealResolved { summary: String },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize, edit_number: usize },
    Compacted { count: usize },
    ParseError { turn: usize, error: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorOutcome {
    Done { summary: String, turns: usize, compactions: usize, self_prunes: usize, tokens_self_pruned: usize },
    EscalatedToUser { question: String, contradiction: String, turns: usize },
    MaxTurnsReached { turns: usize },
}

pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig,
    llm: &'a dyn LlmClient,
    probes: Vec<ProbeSpec>,
    readonly_probe_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: &'a dyn SpecifierAdjudicator,
    approver: Option<Arc<dyn PermissionApprover>>,
    context_limit: usize,
    compaction_ratio: f32,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(
        config: &'a MochiConfig, llm: &'a dyn LlmClient, probes: Vec<ProbeSpec>,
        evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: &'a dyn SpecifierAdjudicator,
    ) -> Self {
        Self { config, llm, probes, readonly_probe_paths: Vec::new(), evaluator, specifier, approver: None, context_limit: 1_000_000, compaction_ratio: 0.75 }
    }

    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_probe_paths = paths; self }

    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self
    }

    pub async fn run(&mut self, initial_goal: &str, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let persona = load_persona(&self.config.persona_path);
        let contracts = serde_json::to_string(&self.probes)?;
        let exec_tpath = self.config.transcript_path();
        if self.config.conversation_id.is_some() {
            for d in [self.config.project_scratchpad_dir(), self.config.conv_scratchpad_dir(), self.config.conv_assets_dir()] { let _ = std::fs::create_dir_all(d); }
            if self.config.executor_transcript_override.is_none() && let Some(pid) = &self.config.project_id && let Some(cid) = &self.config.conversation_id
                && let Some(store) = SessionStore::from_project_data_dir(&self.config.project_data_dir)
            { let _ = store.register_subconversation(pid, cid, "executor:default", "executor", "subconversations/executors/default.jsonl"); }
        }
        let sys = executor_system_prompt_with_paths(
            &persona, &contracts, &exec_tpath.display().to_string(),
            &self.config.project_scratchpad_dir().display().to_string(), &self.config.conv_scratchpad_dir().display().to_string(),
            &self.config.conv_assets_dir().display().to_string(),
        );
        let mut transcript = Transcript::load_or_new(sys, Some(exec_tpath.clone()))?;
        let policy = SandboxPolicy::from_config(self.config).with_readonly_paths(self.readonly_probe_paths.clone());
        let mut meter = ResourceMeter::new(self.config.max_executor_turns, self.context_limit);
        meter.context_tokens = transcript.estimated_tokens();
        transcript.push(ChatMessage::user(format!("Goal: {initial_goal}\nWorkspace: {}\n{}", self.config.workspace_dir.display(), meter.format())))?;

        let baseline_hashes = snapshot_probe_hashes(&self.readonly_probe_paths)?;
        let runner = ProbeRunner::new(SpecCache::open(&self.config.cache_dir)?);
        let mut cb = CircuitBreaker::new(self.config.circuit_breaker_threshold);
        let (mut parse_errs, mut compaction_demanded) = (0usize, false);

        for turn in 1..=self.config.max_executor_turns {
            if transcript.should_compact(self.context_limit, self.compaction_ratio) {
                if compaction_demanded {
                    if transcript.emergency_compact(self.context_limit, self.compaction_ratio)? {
                        on_event(ExecutorEvent::Compacted { count: transcript.compactions });
                    }
                    compaction_demanded = false;
                } else {
                    compaction_demanded = true;
                    meter.context_tokens = transcript.estimated_tokens();
                    transcript.push(ChatMessage::user(format!(
                        "MANDATORY COMPACTION: Context {} >= {:.0}% limit. Use `bash` THIS TURN to prune verbose lines in `{}` keeping lines 1-2, a work summary, and your latest Probe result.\n{}",
                        meter.context_tokens, self.compaction_ratio * 100.0, exec_tpath.display(), meter.format()
                    )))?;
                }
            } else { compaction_demanded = false; }

            meter.turn = turn;
            meter.context_tokens = transcript.estimated_tokens();
            on_event(ExecutorEvent::TurnStarted { turn, meter: meter.format() });
            let reply = self.llm.chat(&self.config.executor_model, &transcript.messages, Some(4096)).await?;
            meter.add_cost(reply.cost_usd);
            transcript.push(ChatMessage::assistant(&reply.content))?;

            let action = match parse_executor_action(&reply.content) {
                Ok(act) => { parse_errs = 0; act }
                Err(err) => {
                    parse_errs += 1;
                    on_event(ExecutorEvent::ParseError { turn, error: err.to_string() });
                    if parse_errs > 2 { return Err(anyhow!("Executor exceeded parse retry limit: {err}")); }
                    meter.context_tokens = transcript.estimated_tokens();
                    let hint = if reply.content.trim().is_empty() { "Empty reply. Output ONE concise JSON action immediately." } else { "Invalid action JSON. Output ONLY one valid JSON action." };
                    transcript.push(ChatMessage::user(format!("{hint} ({err})\n{}", meter.format())))?;
                    continue;
                }
            };

            let feedback = match action {
                ExecutorAction::Bash { command, timeout_sec } => {
                    let res = run_bash_sandboxed(&self.config.workspace_dir, &command, timeout_sec, self.config.max_timeout_sec, &policy, self.approver.as_deref()).await?;
                    verify_probe_hashes(&baseline_hashes)?;
                    on_event(ExecutorEvent::BashExecuted { command: res.command.clone(), exit_code: res.exit_code, timed_out: res.timed_out });
                    let mut out = res.format_compact();
                    append_transcript_sync(&mut transcript, turn, &mut compaction_demanded, on_event, &mut out);
                    out
                }
                ExecutorAction::BashBatch { commands } => {
                    let results = run_bash_batch_sandboxed(&self.config.workspace_dir, &commands, self.config.max_timeout_sec, &policy, self.approver.clone()).await?;
                    verify_probe_hashes(&baseline_hashes)?;
                    let mut out = format!("BATCH ({} cmds)", results.len());
                    for (idx, r) in results.into_iter().enumerate() {
                        on_event(ExecutorEvent::BashExecuted { command: r.command.clone(), exit_code: r.exit_code, timed_out: r.timed_out });
                        out.push_str(&format!("\n#{idx} {}", r.format_compact()));
                    }
                    append_transcript_sync(&mut transcript, turn, &mut compaction_demanded, on_event, &mut out);
                    out
                }
                ExecutorAction::RunProbes => self.execute_probes_turn(&runner, &mut cb, on_event).await?,
                ExecutorAction::DemandElaboration { probe_name, request_id, question } => {
                    format!("Specifier Elaboration: {}", self.specifier.elaborate(&ElaborationRequest { probe_name, request_id, question }).await?.clarification)
                }
                ExecutorAction::SubmitAppeal { appeal } => {
                    let res = cb.adjudicate_appeal(&appeal, self.specifier).await?;
                    if let AppealResolution::EscalateToUser { question, contradiction } = &res {
                        on_event(ExecutorEvent::AppealResolved { summary: format!("Escalated to user: {question}") });
                        return Ok(ExecutorOutcome::EscalatedToUser { question: question.clone(), contradiction: contradiction.clone(), turns: turn });
                    }
                    format_appeal_feedback(&mut self.probes, &appeal, &res, on_event)
                }
                ExecutorAction::Done { summary } => return Ok(ExecutorOutcome::Done {
                    summary, turns: turn, compactions: transcript.compactions,
                    self_prunes: transcript.self_prune_count, tokens_self_pruned: transcript.tokens_self_pruned,
                }),
            };
            meter.context_tokens = transcript.estimated_tokens();
            transcript.push(ChatMessage::user(format!("{feedback}\n{}", meter.format())))?;
        }
        Ok(ExecutorOutcome::MaxTurnsReached { turns: self.config.max_executor_turns })
    }

    async fn execute_probes_turn(&self, runner: &ProbeRunner, cb: &mut CircuitBreaker, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> Result<String> {
        let reports: Vec<ProbeReport> = runner.run_many(&self.probes, self.evaluator.clone(), MAX_BATCH_CONCURRENCY).await?;
        let (mut all_text, mut tripped) = (String::new(), Vec::new());
        for report in reports {
            on_event(ExecutorEvent::ProbeFinished { probe_name: report.probe_name.clone(), passed: report.all_passed(), cache_hits: report.cache_hits });
            all_text.push_str(&report.format_summary());
            for o in &report.outcomes {
                if let CircuitState::Tripped { streak, history } = cb.record_outcome(&report.probe_name, &o.request_id, o.passed && !o.escalated && report.cleanup_ok, &o.summary) {
                    on_event(ExecutorEvent::CircuitTripped { probe_name: report.probe_name.clone(), request_id: o.request_id.clone(), streak });
                    tripped.push(format!("CIRCUIT_BREAKER_TRIPPED on '{}/{}' after {streak} consecutive failures ({}). Fix code or submit `submit_appeal`.", report.probe_name, o.request_id, history.join("; ")));
                }
            }
        }
        for msg in tripped { all_text.push_str(&msg); all_text.push('\n'); }
        Ok(all_text)
    }
}

fn format_appeal_feedback(probes: &mut [ProbeSpec], appeal: &Appeal, res: &AppealResolution, on_event: &mut (dyn FnMut(ExecutorEvent) + Send)) -> String {
    match res {
        AppealResolution::RejectedExecutorFault { reason } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Rejected (executor fault): {reason}") });
            format!("Appeal REJECTED (executor fault): {reason}")
        }
        AppealResolution::ProbeFixed { updated_spec_code, explanation, updated_check } => {
            for probe in probes.iter_mut().filter(|p| p.name == appeal.probe_name) {
                for req in probe.requests.iter_mut().filter(|r| r.id == appeal.request_id) {
                    req.spec_code = updated_spec_code.to_string();
                    if let Some(cv) = updated_check && let Ok(parsed) = serde_json::from_value(cv.clone()) { req.check = parsed; }
                }
                probe.resource_version = format!("{}-fixed", probe.resource_version);
            }
            on_event(ExecutorEvent::AppealResolved { summary: format!("ProbeFixed: {explanation}") });
            format!("Appeal ACCEPTED (ProbeFixed): {explanation}. Re-run probes.")
        }
        AppealResolution::RejectedBySpecifier { guidance } => {
            on_event(ExecutorEvent::AppealResolved { summary: format!("Rejected by Specifier: {guidance}") });
            format!("Appeal REJECTED by Specifier: {guidance}")
        }
        AppealResolution::EscalateToUser { .. } => unreachable!(),
    }
}

fn append_transcript_sync(transcript: &mut Transcript, turn: usize, compaction_demanded: &mut bool, on_event: &mut (dyn FnMut(ExecutorEvent) + Send), out: &mut String) {
    match transcript.sync_from_disk() {
        Ok(Some(stats)) => {
            *compaction_demanded = false;
            on_event(ExecutorEvent::SelfPruned { turn, before_tokens: stats.before_tokens, after_tokens: stats.after_tokens, edit_number: stats.edit_number });
            out.push_str(&format!("\n[transcript self-pruned #{}: {} -> {} tok (-{})]", stats.edit_number, stats.before_tokens, stats.after_tokens, stats.tokens_saved));
        }
        Ok(None) => {}
        Err(err) => out.push_str(&format!("\n[transcript sync warning: {err}]")),
    }
}
