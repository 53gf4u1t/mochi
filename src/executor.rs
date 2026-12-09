use crate::cache::SpecCache;
use crate::circuit::{
    Appeal, AppealResolution, CircuitBreaker, CircuitState, ElaborationRequest,
    SpecifierAdjudicator,
};
use crate::config::{MochiConfig, load_persona};
use crate::llm::{ChatMessage, LlmClient, ResourceMeter, Role};
use crate::probe::{ProbeReport, ProbeRunner, ProbeSpec, SubjectiveEvaluator};
use crate::prompts::{executor_system_prompt, extract_json_value};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const BASH_HEAD_BYTES: usize = 4 * 1024;
const BASH_TAIL_BYTES: usize = 8 * 1024;
const MAX_BATCH_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String,
    pub timeout_ms: u64,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u128,
}

impl BashToolResult {
    pub fn format_compact(&self) -> String {
        let mut out = if self.timed_out {
            format!("BASH TIMEOUT ({}ms)", self.elapsed_ms)
        } else {
            format!(
                "BASH exit={} ({}ms)",
                self.exit_code
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "?".into()),
                self.elapsed_ms
            )
        };
        let sout = self.stdout.trim_end();
        let serr = self.stderr.trim_end();
        if !sout.is_empty() {
            out.push_str("\nOUT:\n");
            out.push_str(sout);
        }
        if !serr.is_empty() {
            out.push_str("\nERR:\n");
            out.push_str(serr);
        }
        out
    }
}

/// Truncates large command output safely on UTF-8 char boundaries while keeping head + tail.
pub fn truncate_head_tail(input: &str, head_bytes: usize, tail_bytes: usize) -> String {
    if input.len() <= head_bytes + tail_bytes {
        return input.to_string();
    }
    let mut head_end = head_bytes.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = input.len().saturating_sub(tail_bytes);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if head_end >= tail_start {
        return input.to_string();
    }
    let dropped = tail_start - head_end;
    format!(
        "{}\n... [truncated {dropped} bytes] ...\n{}",
        &input[..head_end],
        &input[tail_start..]
    )
}

/// Executes a raw Freehand bash command in `workspace` with millisecond-precision bounded timeout.
pub async fn run_bash_ms(
    workspace: impl AsRef<Path>,
    command: &str,
    timeout_ms: u64,
    max_timeout_sec: u64,
) -> Result<BashToolResult> {
    let clamped_ms = timeout_ms.clamp(50, max_timeout_sec.max(1).saturating_mul(1000));
    let started = Instant::now();

    let child = Command::new("bash")
        .arg("-c")
        .arg(command)
        .current_dir(workspace.as_ref())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawn bash command in {}", workspace.as_ref().display()))?;

    match tokio::time::timeout(Duration::from_millis(clamped_ms), child.wait_with_output()).await {
        Ok(res) => {
            let output = res?;
            Ok(BashToolResult {
                command: command.to_string(),
                timeout_ms: clamped_ms,
                exit_code: output.status.code(),
                timed_out: false,
                stdout: truncate_head_tail(
                    &String::from_utf8_lossy(&output.stdout),
                    BASH_HEAD_BYTES,
                    BASH_TAIL_BYTES,
                ),
                stderr: truncate_head_tail(
                    &String::from_utf8_lossy(&output.stderr),
                    BASH_HEAD_BYTES,
                    BASH_TAIL_BYTES,
                ),
                elapsed_ms: started.elapsed().as_millis(),
            })
        }
        Err(_) => Ok(BashToolResult {
            command: command.to_string(),
            timeout_ms: clamped_ms,
            exit_code: None,
            timed_out: true,
            stdout: String::new(),
            stderr: format!("command timed out after {clamped_ms}ms and was killed"),
            elapsed_ms: started.elapsed().as_millis(),
        }),
    }
}

pub async fn run_bash(
    workspace: impl AsRef<Path>,
    command: &str,
    timeout_sec: u64,
    max_timeout_sec: u64,
) -> Result<BashToolResult> {
    run_bash_ms(
        workspace,
        command,
        timeout_sec.saturating_mul(1000),
        max_timeout_sec,
    )
    .await
}

#[derive(Debug, Clone, Deserialize)]
pub struct BashBatchCmd {
    pub command: String,
    #[serde(default = "default_cmd_timeout")]
    pub timeout_sec: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash {
        command: String,
        #[serde(default = "default_cmd_timeout")]
        timeout_sec: u64,
    },
    BashBatch {
        commands: Vec<BashBatchCmd>,
    },
    RunProbes,
    SubmitAppeal {
        appeal: Appeal,
    },
    DemandElaboration {
        probe_name: String,
        request_id: String,
        question: String,
    },
    Done {
        summary: String,
    },
}

fn default_cmd_timeout() -> u64 {
    30
}

pub fn parse_executor_action(raw: &str) -> Result<ExecutorAction> {
    let val = extract_json_value(raw)?;
    serde_json::from_value(val).context("decode ExecutorAction JSON")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfPruneStats {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub tokens_saved: usize,
    pub edit_number: usize,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub messages: Vec<ChatMessage>,
    original_system: ChatMessage,
    path: Option<PathBuf>,
    last_disk_hash: Option<String>,
    pub compactions: usize,
    pub self_prune_count: usize,
    pub tokens_self_pruned: usize,
}

impl Transcript {
    pub fn new(system_prompt: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let sys = ChatMessage::system(system_prompt);
        let mut t = Self {
            messages: vec![sys.clone()],
            original_system: sys,
            path,
            last_disk_hash: None,
            compactions: 0,
            self_prune_count: 0,
            tokens_self_pruned: 0,
        };
        t.flush_to_disk()?;
        Ok(t)
    }

    pub fn push(&mut self, msg: ChatMessage) -> Result<()> {
        self.messages.push(msg);
        self.flush_to_disk()
    }

    /// Writes the current transcript atomically to `.mochi/transcript.jsonl` and records its hash.
    pub fn flush_to_disk(&mut self) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut buf = String::new();
        for msg in &self.messages {
            buf.push_str(&serde_json::to_string(msg)?);
            buf.push('\n');
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, buf.as_bytes())?;
        fs::rename(&tmp, path)?;
        self.last_disk_hash = Some(blake3::hash(buf.as_bytes()).to_hex().to_string());
        Ok(())
    }

    /// Detects if the Executor edited `.mochi/transcript.jsonl` via shell commands.
    /// Validates JSONL, preserves the system prompt at index 0, rolls back corrupt edits,
    /// and syncs live `messages` back into memory.
    pub fn sync_from_disk(&mut self) -> Result<Option<SelfPruneStats>> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        if !path.exists() {
            self.flush_to_disk()?;
            return Err(anyhow!(
                ".mochi/transcript.jsonl was deleted; restored previous snapshot."
            ));
        }
        let bytes = fs::read(path)?;
        let current_hash = blake3::hash(&bytes).to_hex().to_string();
        if self.last_disk_hash.as_deref() == Some(current_hash.as_str()) {
            return Ok(None);
        }

        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                self.flush_to_disk()?;
                return Err(anyhow!(
                    "Invalid UTF-8 written to .mochi/transcript.jsonl; restored previous snapshot."
                ));
            }
        };

        let mut parsed = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<ChatMessage>(trimmed) {
                Ok(msg) => parsed.push(msg),
                Err(err) => {
                    self.flush_to_disk()?;
                    return Err(anyhow!(
                        "Invalid JSONL at .mochi/transcript.jsonl line {}: {err}; restored previous snapshot.",
                        line_no + 1
                    ));
                }
            }
        }

        if parsed.is_empty() {
            self.flush_to_disk()?;
            return Err(anyhow!(
                ".mochi/transcript.jsonl was emptied; restored previous snapshot."
            ));
        }

        // Protect line 0 system prompt so the model cannot delete its own harness rules.
        let mut system_restored = false;
        if parsed[0] != self.original_system {
            if parsed[0].role == Role::System {
                parsed[0] = self.original_system.clone();
            } else {
                parsed.insert(0, self.original_system.clone());
            }
            system_restored = true;
        }

        let before_tokens = self.estimated_tokens();
        self.messages = parsed;
        let after_tokens = self.estimated_tokens();
        let tokens_saved = before_tokens.saturating_sub(after_tokens);

        if system_restored {
            self.flush_to_disk()?;
        } else {
            self.last_disk_hash = Some(current_hash);
        }

        self.self_prune_count += 1;
        self.tokens_self_pruned += tokens_saved;

        Ok(Some(SelfPruneStats {
            before_tokens,
            after_tokens,
            tokens_saved,
            edit_number: self.self_prune_count,
        }))
    }

    pub fn estimated_tokens(&self) -> usize {
        self.messages
            .iter()
            .map(|m| m.content.len().div_ceil(4) + 8)
            .sum()
    }

    pub fn should_compact(&self, context_limit: usize, threshold_ratio: f32) -> bool {
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        self.estimated_tokens() >= limit && self.messages.len() > 5
    }

    /// Safety fallback compaction used ONLY if the model failed to self-prune after `MANDATORY COMPACTION`.
    pub fn emergency_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> Result<bool> {
        if !self.should_compact(context_limit, threshold_ratio) {
            return Ok(false);
        }
        let tail_start = self.messages.len().saturating_sub(4);
        let latest_probe_idx = self.messages[2..tail_start]
            .iter()
            .rposition(|m| m.role == Role::User && m.content.starts_with("Probe '"))
            .map(|rel| rel + 2);

        let mut kept = Vec::with_capacity(self.messages.len());
        kept.push(self.original_system.clone());
        if self.messages.len() > 1 {
            kept.push(self.messages[1].clone());
        }

        let mut digest = String::from("[EMERGENCY COMPACTED HISTORY]\n");
        let mut important_middle = Vec::new();
        for (idx, m) in self.messages.iter().enumerate().take(tail_start).skip(2) {
            let is_latest_probe = Some(idx) == latest_probe_idx;
            let is_ruling = m.role == Role::User
                && (m.content.starts_with("Appeal ") || m.content.starts_with("Specifier "));
            if is_latest_probe || is_ruling {
                important_middle.push(m.clone());
            } else {
                let role = match m.role {
                    Role::System => "sys",
                    Role::User => "obs",
                    Role::Assistant => "act",
                };
                let snippet: String = m.content.chars().take(90).collect();
                digest.push_str(&format!("- {role}: {snippet}\n"));
            }
        }

        kept.push(ChatMessage::user(digest));
        kept.extend(important_middle);
        kept.extend(self.messages[tail_start..].iter().cloned());
        self.messages = kept;
        self.compactions += 1;
        self.flush_to_disk()?;
        Ok(true)
    }
}

/// Captures `blake3` hashes of read-only Probe files to verify the Executor never mutates them.
pub fn snapshot_probe_hashes(paths: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
    let mut map = HashMap::with_capacity(paths.len());
    for p in paths {
        let bytes = fs::read(p)
            .with_context(|| format!("read probe file {} for integrity check", p.display()))?;
        map.insert(p.clone(), blake3::hash(&bytes).to_hex().to_string());
    }
    Ok(map)
}

pub fn verify_probe_hashes(expected: &HashMap<PathBuf, String>) -> Result<()> {
    for (path, orig_hash) in expected {
        let bytes = fs::read(path)
            .with_context(|| format!("read-only probe missing after command: {}", path.display()))?;
        let current = blake3::hash(&bytes).to_hex().to_string();
        if &current != orig_hash {
            return Err(anyhow!(
                "Executor tampered with read-only probe file {}",
                path.display()
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub enum ExecutorEvent {
    TurnStarted { turn: usize, meter: String },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    ProbeFinished { probe_name: String, passed: bool, cache_hits: usize },
    CircuitTripped { probe_name: String, request_id: String, streak: usize },
    AppealResolved { summary: String },
    SelfPruned {
        turn: usize,
        before_tokens: usize,
        after_tokens: usize,
        edit_number: usize,
    },
    Compacted { count: usize },
    ParseError { turn: usize, error: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorOutcome {
    Done {
        summary: String,
        turns: usize,
        compactions: usize,
        self_prunes: usize,
        tokens_self_pruned: usize,
    },
    EscalatedToUser {
        question: String,
        contradiction: String,
        turns: usize,
    },
    MaxTurnsReached {
        turns: usize,
    },
}

pub struct ExecutorLoop<'a> {
    config: &'a MochiConfig,
    llm: &'a dyn LlmClient,
    probes: Vec<ProbeSpec>,
    readonly_probe_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: &'a dyn SpecifierAdjudicator,
    context_limit: usize,
    compaction_ratio: f32,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(
        config: &'a MochiConfig,
        llm: &'a dyn LlmClient,
        probes: Vec<ProbeSpec>,
        evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
        specifier: &'a dyn SpecifierAdjudicator,
    ) -> Self {
        Self {
            config,
            llm,
            probes,
            readonly_probe_paths: Vec::new(),
            evaluator,
            specifier,
            context_limit: 1_000_000,
            compaction_ratio: 0.75,
        }
    }

    pub fn with_readonly_probe_paths(mut self, paths: Vec<PathBuf>) -> Self {
        self.readonly_probe_paths = paths;
        self
    }

    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self
    }

    pub async fn run(
        &mut self,
        initial_goal: &str,
        on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
    ) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let persona = load_persona(&self.config.persona_path);
        let contracts = serde_json::to_string(&self.probes)?;
        let sys_prompt = executor_system_prompt(&persona, &contracts);

        let mut transcript = Transcript::new(sys_prompt, Some(self.config.transcript_path()))?;
        let mut meter = ResourceMeter::new(self.config.max_executor_turns, self.context_limit);
        meter.context_tokens = transcript.estimated_tokens();
        transcript.push(ChatMessage::user(format!(
            "Goal: {initial_goal}\nWorkspace: {}\n{}",
            self.config.workspace_dir.display(),
            meter.format()
        )))?;

        let baseline_hashes = snapshot_probe_hashes(&self.readonly_probe_paths)?;
        let cache = SpecCache::open(&self.config.cache_dir)?;
        let runner = ProbeRunner::new(cache);
        let mut cb = CircuitBreaker::new(self.config.circuit_breaker_threshold);
        let mut consecutive_parse_errors = 0usize;
        let mut compaction_demanded = false;

        for turn in 1..=self.config.max_executor_turns {
            if transcript.should_compact(self.context_limit, self.compaction_ratio) {
                if compaction_demanded {
                    // Pass 2: safety fallback if model ignored MANDATORY COMPACTION on previous turn.
                    if transcript.emergency_compact(self.context_limit, self.compaction_ratio)? {
                        on_event(ExecutorEvent::Compacted {
                            count: transcript.compactions,
                        });
                    }
                    compaction_demanded = false;
                } else {
                    // Pass 1: blueprint-faithful model-driven MANDATORY COMPACTION via bash edit.
                    compaction_demanded = true;
                    meter.context_tokens = transcript.estimated_tokens();
                    transcript.push(ChatMessage::user(format!(
                        "MANDATORY COMPACTION: Context {} >= {:.0}% limit. Use `bash` THIS TURN to prune old verbose lines in `.mochi/transcript.jsonl` while keeping lines 1-2 (system+goal), a 1-line summary of completed work (never `head -n 2` alone!), and your latest Probe result.\n{}",
                        meter.context_tokens,
                        self.compaction_ratio * 100.0,
                        meter.format()
                    )))?;
                }
            } else {
                compaction_demanded = false;
            }

            meter.turn = turn;
            meter.context_tokens = transcript.estimated_tokens();
            on_event(ExecutorEvent::TurnStarted {
                turn,
                meter: meter.format(),
            });

            let reply = self
                .llm
                .chat(&self.config.executor_model, &transcript.messages, Some(4096))
                .await?;
            transcript.push(ChatMessage::assistant(&reply.content))?;

            let action = match parse_executor_action(&reply.content) {
                Ok(act) => {
                    consecutive_parse_errors = 0;
                    act
                }
                Err(err) => {
                    consecutive_parse_errors += 1;
                    on_event(ExecutorEvent::ParseError {
                        turn,
                        error: err.to_string(),
                    });
                    if consecutive_parse_errors > 2 {
                        return Err(anyhow!("Executor exceeded parse retry limit: {err}"));
                    }
                    meter.context_tokens = transcript.estimated_tokens();
                    let hint = if reply.content.trim().is_empty() {
                        "Empty reply (reasoning exhausted tokens). Output ONE concise JSON action immediately."
                    } else {
                        "Invalid action JSON. Output ONLY one valid JSON action."
                    };
                    transcript.push(ChatMessage::user(format!(
                        "{hint} ({err})\n{}",
                        meter.format()
                    )))?;
                    continue;
                }
            };

            let feedback = match action {
                ExecutorAction::Bash {
                    command,
                    timeout_sec,
                } => {
                    let res = run_bash(
                        &self.config.workspace_dir,
                        &command,
                        timeout_sec,
                        self.config.max_timeout_sec,
                    )
                    .await?;
                    verify_probe_hashes(&baseline_hashes)?;
                    on_event(ExecutorEvent::BashExecuted {
                        command: res.command.clone(),
                        exit_code: res.exit_code,
                        timed_out: res.timed_out,
                    });
                    let mut out = res.format_compact();
                    append_transcript_sync(
                        &mut transcript,
                        turn,
                        &mut compaction_demanded,
                        on_event,
                        &mut out,
                    );
                    out
                }
                ExecutorAction::BashBatch { commands } => {
                    let mut out = self
                        .run_bash_batch(&commands, &baseline_hashes, on_event)
                        .await?;
                    append_transcript_sync(
                        &mut transcript,
                        turn,
                        &mut compaction_demanded,
                        on_event,
                        &mut out,
                    );
                    out
                }
                ExecutorAction::RunProbes => {
                    self.execute_probes_turn(&runner, &mut cb, on_event).await?
                }
                ExecutorAction::DemandElaboration {
                    probe_name,
                    request_id,
                    question,
                } => {
                    let resp = self
                        .specifier
                        .elaborate(&ElaborationRequest {
                            probe_name,
                            request_id,
                            question,
                        })
                        .await?;
                    format!("Specifier Elaboration: {}", resp.clarification)
                }
                ExecutorAction::SubmitAppeal { appeal } => {
                    let resolution = cb.adjudicate_appeal(&appeal, self.specifier).await?;
                    match &resolution {
                        AppealResolution::RejectedExecutorFault { reason } => {
                            on_event(ExecutorEvent::AppealResolved {
                                summary: format!("Rejected (executor fault): {reason}"),
                            });
                            format!("Appeal REJECTED (executor fault): {reason}")
                        }
                        AppealResolution::ProbeFixed {
                            updated_spec_code,
                            explanation,
                            updated_check,
                        } => {
                            apply_probe_fix(
                                &mut self.probes,
                                &appeal,
                                updated_spec_code,
                                updated_check.as_ref(),
                            );
                            on_event(ExecutorEvent::AppealResolved {
                                summary: format!("ProbeFixed: {explanation}"),
                            });
                            format!("Appeal ACCEPTED (ProbeFixed): {explanation}. Re-run probes.")
                        }
                        AppealResolution::EscalateToUser {
                            question,
                            contradiction,
                        } => {
                            on_event(ExecutorEvent::AppealResolved {
                                summary: format!("Escalated to user: {question}"),
                            });
                            return Ok(ExecutorOutcome::EscalatedToUser {
                                question: question.clone(),
                                contradiction: contradiction.clone(),
                                turns: turn,
                            });
                        }
                        AppealResolution::RejectedBySpecifier { guidance } => {
                            on_event(ExecutorEvent::AppealResolved {
                                summary: format!("Rejected by Specifier: {guidance}"),
                            });
                            format!("Appeal REJECTED by Specifier: {guidance}")
                        }
                    }
                }
                ExecutorAction::Done { summary } => {
                    return Ok(ExecutorOutcome::Done {
                        summary,
                        turns: turn,
                        compactions: transcript.compactions,
                        self_prunes: transcript.self_prune_count,
                        tokens_self_pruned: transcript.tokens_self_pruned,
                    });
                }
            };

            meter.context_tokens = transcript.estimated_tokens();
            transcript.push(ChatMessage::user(format!("{feedback}\n{}", meter.format())))?;
        }

        Ok(ExecutorOutcome::MaxTurnsReached {
            turns: self.config.max_executor_turns,
        })
    }

    async fn run_bash_batch(
        &self,
        commands: &[BashBatchCmd],
        baseline_hashes: &HashMap<PathBuf, String>,
        on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
    ) -> Result<String> {
        let sem = Arc::new(Semaphore::new(MAX_BATCH_CONCURRENCY));
        let mut set: JoinSet<(usize, Result<BashToolResult>)> = JoinSet::new();
        for (idx, cmd) in commands.iter().take(MAX_BATCH_CONCURRENCY).enumerate() {
            let ws = self.config.workspace_dir.clone();
            let command = cmd.command.clone();
            let timeout_sec = cmd.timeout_sec;
            let max_t = self.config.max_timeout_sec;
            let permit_sem = Arc::clone(&sem);
            set.spawn(async move {
                let _permit = permit_sem.acquire_owned().await.expect("semaphore open");
                let res = run_bash(&ws, &command, timeout_sec, max_t).await;
                (idx, res)
            });
        }

        let mut ordered: Vec<Option<BashToolResult>> =
            vec![None; commands.len().min(MAX_BATCH_CONCURRENCY)];
        while let Some(joined) = set.join_next().await {
            let (idx, res) = joined.context("bash_batch task panicked")?;
            ordered[idx] = Some(res?);
        }
        verify_probe_hashes(baseline_hashes)?;

        let mut out = format!("BATCH ({} cmds)", ordered.len());
        for (idx, r) in ordered.into_iter().flatten().enumerate() {
            on_event(ExecutorEvent::BashExecuted {
                command: r.command.clone(),
                exit_code: r.exit_code,
                timed_out: r.timed_out,
            });
            out.push_str(&format!("\n#{idx} {}", r.format_compact()));
        }
        Ok(out)
    }

    async fn execute_probes_turn(
        &self,
        runner: &ProbeRunner,
        cb: &mut CircuitBreaker,
        on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
    ) -> Result<String> {
        let reports: Vec<ProbeReport> = runner
            .run_many(&self.probes, self.evaluator.clone(), MAX_BATCH_CONCURRENCY)
            .await?;
        let mut all_text = String::new();
        let mut tripped_msgs = Vec::new();

        for report in reports {
            on_event(ExecutorEvent::ProbeFinished {
                probe_name: report.probe_name.clone(),
                passed: report.all_passed(),
                cache_hits: report.cache_hits,
            });
            all_text.push_str(&report.format_summary());

            for outcome in &report.outcomes {
                let passed = outcome.passed && !outcome.escalated && report.cleanup_ok;
                if let CircuitState::Tripped { streak, history } = cb.record_outcome(
                    &report.probe_name,
                    &outcome.request_id,
                    passed,
                    &outcome.summary,
                ) {
                    on_event(ExecutorEvent::CircuitTripped {
                        probe_name: report.probe_name.clone(),
                        request_id: outcome.request_id.clone(),
                        streak,
                    });
                    tripped_msgs.push(format!(
                        "CIRCUIT_BREAKER_TRIPPED on '{}/{}' after {streak} consecutive failures ({}). Fix your code or submit a logical `submit_appeal`.",
                        report.probe_name,
                        outcome.request_id,
                        history.join("; ")
                    ));
                }
            }
        }

        for msg in tripped_msgs {
            all_text.push_str(&msg);
            all_text.push('\n');
        }
        Ok(all_text)
    }
}

fn append_transcript_sync(
    transcript: &mut Transcript,
    turn: usize,
    compaction_demanded: &mut bool,
    on_event: &mut (dyn FnMut(ExecutorEvent) + Send),
    out: &mut String,
) {
    match transcript.sync_from_disk() {
        Ok(Some(stats)) => {
            *compaction_demanded = false;
            on_event(ExecutorEvent::SelfPruned {
                turn,
                before_tokens: stats.before_tokens,
                after_tokens: stats.after_tokens,
                edit_number: stats.edit_number,
            });
            out.push_str(&format!(
                "\n[transcript self-pruned #{}: {} -> {} tok (-{})]",
                stats.edit_number, stats.before_tokens, stats.after_tokens, stats.tokens_saved
            ));
        }
        Ok(None) => {}
        Err(err) => {
            out.push_str(&format!("\n[transcript sync warning: {err}]"));
        }
    }
}

fn apply_probe_fix(
    probes: &mut [ProbeSpec],
    appeal: &Appeal,
    updated_spec_code: &str,
    updated_check: Option<&serde_json::Value>,
) {
    for probe in probes.iter_mut().filter(|p| p.name == appeal.probe_name) {
        for req in probe
            .requests
            .iter_mut()
            .filter(|r| r.id == appeal.request_id)
        {
            req.spec_code = updated_spec_code.to_string();
            if let Some(check_val) = updated_check
                && let Ok(parsed_check) = serde_json::from_value(check_val.clone())
            {
                req.check = parsed_check;
            }
        }
        probe.resource_version = format!("{}-fixed", probe.resource_version);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::ElaborationResponse;
    use crate::llm::MockLlmClient;
    use crate::probe::{CheckKind, DeterministicRule, ProbeRequest};
    use async_trait::async_trait;
    use serde_json::Value;
    use tempfile::tempdir;

    struct FixingSpecifier;

    #[async_trait]
    impl SpecifierAdjudicator for FixingSpecifier {
        async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
            Ok(AppealResolution::ProbeFixed {
                updated_spec_code: "assert output['count'] == 1".into(),
                explanation: "Updated probe expectation to match added item".into(),
                updated_check: None,
            })
        }

        async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
            Ok(ElaborationResponse {
                clarification: format!("Clarified {}", req.request_id),
            })
        }
    }

    #[test]
    fn utf8_safe_head_tail_truncation() {
        let s = "😀".repeat(40);
        let truncated = truncate_head_tail(&s, 10, 10);
        assert!(truncated.contains("[truncated"));
        assert!(truncated.is_char_boundary(0));
    }

    #[tokio::test]
    async fn run_bash_executes_and_enforces_subsecond_timeout() -> Result<()> {
        let dir = tempdir()?;
        let ok = run_bash(dir.path(), "echo hello_mochi", 5, 60).await?;
        assert!(!ok.timed_out);
        assert_eq!(ok.exit_code, Some(0));
        assert_eq!(ok.stdout.trim(), "hello_mochi");

        let slow = run_bash_ms(dir.path(), "sleep 2", 150, 60).await?;
        assert!(slow.timed_out);
        assert!(slow.exit_code.is_none());
        Ok(())
    }

    #[test]
    fn disk_synced_self_editing_transcript_protects_system_and_rolls_back_corruption() -> Result<()>
    {
        let dir = tempdir()?;
        let path = dir.path().join(".mochi/transcript.jsonl");
        let mut t = Transcript::new("PROTECTED_SYSTEM", Some(path.clone()))?;
        t.push(ChatMessage::user("Goal: Habit tracker"))?;
        for i in 0..4 {
            t.push(ChatMessage::user(format!("noisy-{i}: {}", "x".repeat(400))))?;
        }
        assert!(t.sync_from_disk()?.is_none());

        // Simulate model deleting line 0 + middle noisy lines via bash.
        let lines: Vec<String> = fs::read_to_string(&path)?
            .lines()
            .map(str::to_string)
            .collect();
        let edited = format!("{}\n{}\n", lines[1], lines.last().unwrap());
        fs::write(&path, edited)?;

        let stats = t.sync_from_disk()?.expect("should detect self-edit");
        assert!(stats.after_tokens < stats.before_tokens);
        assert_eq!(stats.edit_number, 1);
        assert_eq!(t.messages[0].content, "PROTECTED_SYSTEM");
        assert_eq!(t.messages.len(), 3); // system restored + goal + last line

        // Corrupting the file rolls back cleanly without losing valid state.
        fs::write(&path, "{not valid json\n")?;
        assert!(t.sync_from_disk().is_err());
        assert_eq!(t.messages[0].content, "PROTECTED_SYSTEM");
        assert_eq!(t.messages.len(), 3);
        Ok(())
    }

    #[test]
    fn emergency_compaction_preserves_goal_latest_probe_and_rulings() -> Result<()> {
        let mut t = Transcript::new("SYSTEM_RULES", None)?;
        t.push(ChatMessage::user("Goal: Build habit CLI"))?;
        t.push(ChatMessage::assistant("step1"))?;
        t.push(ChatMessage::user(format!(
            "BASH exit=0 (12ms)\nOUT:\n{}",
            "a".repeat(600)
        )))?;
        t.push(ChatMessage::user(
            "Probe 'old' | all_passed=false\n  - [FAIL] r1: bad",
        ))?;
        t.push(ChatMessage::user(
            "Appeal ACCEPTED (ProbeFixed): updated check",
        ))?;
        t.push(ChatMessage::user(
            "Probe 'latest' | all_passed=true\n  - [PASS] r1: good",
        ))?;
        for i in 0..4 {
            t.push(ChatMessage::user(format!("recent-{i}")))?;
        }

        let before = t.estimated_tokens();
        assert!(t.emergency_compact(120, 0.5)?);
        let after = t.estimated_tokens();
        assert!(after < before);
        assert_eq!(t.messages[0].content, "SYSTEM_RULES");
        assert_eq!(t.messages[1].content, "Goal: Build habit CLI");
        let joined: String = t
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("Probe 'latest'"));
        assert!(joined.contains("Appeal ACCEPTED"));
        Ok(())
    }

    #[tokio::test]
    async fn readonly_probe_tamper_detection_catches_edits() -> Result<()> {
        let dir = tempdir()?;
        let probe_file = dir.path().join("readonly_probe.json");
        fs::write(&probe_file, "{\"v\":1}")?;
        let snap = snapshot_probe_hashes(std::slice::from_ref(&probe_file))?;
        verify_probe_hashes(&snap)?;

        fs::write(&probe_file, "{\"v\":999}")?;
        assert!(verify_probe_hashes(&snap).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn executor_loop_model_self_prunes_on_mandatory_compaction_without_emergency_fallback()
    -> Result<()> {
        let dir = tempdir()?;
        let mut cfg = MochiConfig::for_workspace(dir.path());
        cfg.max_executor_turns = 8;

        let mock = MockLlmClient::new([
            // Turn 1: produce verbose output so context crosses tiny 260-token limit.
            r#"{"action":"bash","command":"python3 -c 'print(\"NOISY_\" * 150)'","timeout_sec":5}"#,
            // Turn 2: MANDATORY COMPACTION fires; model uses bash to prune `.mochi/transcript.jsonl` to system+goal!
            r#"{"action":"bash","command":"python3 -c 'p=\".mochi/transcript.jsonl\"; lines=open(p).read().splitlines(); open(p,\"w\").write(\"\\n\".join(lines[:2])+\"\\n\")'","timeout_sec":5}"#,
            // Turn 3: done!
            r#"{"action":"done","summary":"Self-pruned transcript cleanly"}"#,
        ]);
        let specifier = FixingSpecifier;
        let mut events = Vec::new();
        let mut loop_runner =
            ExecutorLoop::new(&cfg, &mock, Vec::new(), None, &specifier).with_compaction(260, 0.70);
        let outcome = loop_runner
            .run("Test self pruning", &mut |e| events.push(e))
            .await?;

        match outcome {
            ExecutorOutcome::Done {
                compactions,
                self_prunes,
                tokens_self_pruned,
                ..
            } => {
                assert_eq!(compactions, 0, "model self-pruned so no emergency fallback needed");
                assert_eq!(self_prunes, 1);
                assert!(tokens_self_pruned > 50);
            }
            other => panic!("expected Done, got {other:?}"),
        }
        assert!(
            mock.recorded_calls()[1]
                .messages
                .iter()
                .any(|m| m.content.contains("MANDATORY COMPACTION"))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ExecutorEvent::SelfPruned { edit_number: 1, .. }))
        );
        Ok(())
    }

    #[tokio::test]
    async fn executor_loop_falls_back_to_emergency_compact_if_model_ignores_mandate() -> Result<()> {
        let dir = tempdir()?;
        let mut cfg = MochiConfig::for_workspace(dir.path());
        cfg.max_executor_turns = 6;

        let mock = MockLlmClient::new([
            r#"{"action":"bash","command":"python3 -c 'print(\"FILL_\" * 150)'","timeout_sec":5}"#,
            r#"{"action":"bash","command":"echo step2","timeout_sec":5}"#,
            // Turn 3 gets MANDATORY COMPACTION and ignores it -> Turn 4 triggers emergency fallback.
            r#"{"action":"bash","command":"echo ignored_mandate","timeout_sec":5}"#,
            r#"{"action":"done","summary":"Done after emergency compaction"}"#,
        ]);
        let specifier = FixingSpecifier;
        let mut events = Vec::new();
        let mut loop_runner =
            ExecutorLoop::new(&cfg, &mock, Vec::new(), None, &specifier).with_compaction(260, 0.70);
        let outcome = loop_runner
            .run("Test emergency fallback", &mut |e| events.push(e))
            .await?;

        assert!(matches!(
            outcome,
            ExecutorOutcome::Done {
                compactions: 1,
                self_prunes: 0,
                ..
            }
        ));
        assert!(events.iter().any(|e| matches!(e, ExecutorEvent::Compacted { count: 1 })));
        Ok(())
    }

    #[tokio::test]
    async fn executor_loop_supports_parallel_bash_batch_and_recovers_json() -> Result<()> {
        let dir = tempdir()?;
        let cfg = MochiConfig::for_workspace(dir.path());
        let adapter_script = r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"id": req["id"], "ok": True, "output": {"status": "ready"}, "metadata": {}}), flush=True)
    if req.get("op") == "finalize":
        break
"#;
        let probe = ProbeSpec {
            name: "hello_probe".into(),
            adapter_cmd: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                adapter_script.into(),
            ],
            resource_version: "v1".into(),
            requests: vec![ProbeRequest {
                id: "r1".into(),
                spec_code: "status == ready".into(),
                action: "ping".into(),
                payload: Value::Null,
                intermediate_cleanup: None,
                timeout_sec: 5,
                timeout_ms: None,
                high_stake: false,
                check: CheckKind::Deterministic {
                    rule: DeterministicRule::FieldEquals {
                        pointer: "/status".into(),
                        expected: serde_json::json!("ready"),
                    },
                },
            }],
        };

        let mock = MockLlmClient::new([
            "not valid json oops",
            r#"{"action":"bash_batch","commands":[{"command":"touch a.txt","timeout_sec":5},{"command":"touch b.txt","timeout_sec":5}]}"#,
            r#"{"action":"run_probes"}"#,
            r#"{"action":"done","summary":"Built deliverable via bash_batch and passed hello_probe"}"#,
        ]);
        let specifier = FixingSpecifier;
        let mut events = Vec::new();
        let mut loop_runner = ExecutorLoop::new(&cfg, &mock, vec![probe], None, &specifier);
        let outcome = loop_runner
            .run("Build minimal hello tool", &mut |e| events.push(e))
            .await?;

        assert!(matches!(outcome, ExecutorOutcome::Done { turns: 4, .. }));
        assert!(dir.path().join("a.txt").exists());
        assert!(dir.path().join("b.txt").exists());
        assert!(cfg.transcript_path().exists());

        let calls = mock.recorded_calls();
        assert!(calls[2].messages.last().unwrap().content.contains("[Turn "));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ExecutorEvent::ProbeFinished { passed: true, .. }))
        );
        Ok(())
    }
}
