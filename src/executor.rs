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
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const BASH_HEAD_BYTES: usize = 4 * 1024;
const BASH_TAIL_BYTES: usize = 8 * 1024;
const SOFT_PRUNE_THRESHOLD: usize = 400;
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

#[derive(Debug, Clone)]
pub struct Transcript {
    pub messages: Vec<ChatMessage>,
    path: Option<PathBuf>,
    pub compactions: usize,
    pub soft_pruned: usize,
}

impl Transcript {
    pub fn new(system_prompt: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let mut t = Self {
            messages: Vec::new(),
            path,
            compactions: 0,
            soft_pruned: 0,
        };
        t.push(ChatMessage::system(system_prompt))?;
        Ok(t)
    }

    pub fn push(&mut self, msg: ChatMessage) -> Result<()> {
        if let Some(path) = &self.path {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{}", serde_json::to_string(&msg)?)?;
        }
        self.messages.push(msg);
        Ok(())
    }

    pub fn estimated_tokens(&self) -> usize {
        self.messages
            .iter()
            .map(|m| m.content.len().div_ceil(4) + 8)
            .sum()
    }

    /// Stage 1 smart pruning: continuously collapses noisy stale `BASH` observations older
    /// than the most recent 4 messages so context stays tiny without waiting for compaction.
    pub fn soft_prune_old_bash(&mut self) -> usize {
        if self.messages.len() <= 6 {
            return 0;
        }
        let cutoff = self.messages.len() - 4;
        let mut count = 0;
        for msg in &mut self.messages[2..cutoff] {
            if msg.role == Role::User
                && (msg.content.starts_with("BASH ") || msg.content.starts_with("BATCH "))
                && msg.content.len() > SOFT_PRUNE_THRESHOLD
            {
                let first_line = msg.content.lines().next().unwrap_or("BASH");
                let meter_line = msg
                    .content
                    .lines()
                    .rfind(|l| l.starts_with("[Turn "))
                    .unwrap_or("");
                let bytes = msg.content.len();
                msg.content = if meter_line.is_empty() {
                    format!("[pruned {first_line}, {bytes}B]")
                } else {
                    format!("[pruned {first_line}, {bytes}B]\n{meter_line}")
                };
                count += 1;
            }
        }
        self.soft_pruned += count;
        count
    }

    /// Stage 2 priority-aware compaction: preserves System `[0]`, Goal `[1]`, the **latest**
    /// Probe Report, Appeal/Elaboration rulings, and the last 4 turns while summarizing older noise.
    pub fn maybe_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> bool {
        self.soft_prune_old_bash();
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        if self.estimated_tokens() < limit || self.messages.len() <= 6 {
            return false;
        }

        let tail_start = self.messages.len().saturating_sub(4);
        let latest_probe_idx = self.messages[2..tail_start]
            .iter()
            .rposition(|m| m.role == Role::User && m.content.starts_with("Probe '"))
            .map(|rel| rel + 2);

        let mut kept = Vec::with_capacity(self.messages.len());
        kept.push(self.messages[0].clone()); // System prompt
        if self.messages.len() > 1 {
            kept.push(self.messages[1].clone()); // Initial goal
        }

        let mut digest = String::from("[COMPACTED HISTORY]\n");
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
                let snippet: String = m.content.chars().take(100).collect();
                digest.push_str(&format!("- {role}: {snippet}\n"));
            }
        }

        kept.push(ChatMessage::user(digest));
        kept.extend(important_middle);
        kept.extend(self.messages[tail_start..].iter().cloned());
        self.messages = kept;
        self.compactions += 1;
        true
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
    Compacted { count: usize },
    ParseError { turn: usize, error: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorOutcome {
    Done {
        summary: String,
        turns: usize,
        compactions: usize,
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
        on_event: &mut dyn FnMut(ExecutorEvent),
    ) -> Result<ExecutorOutcome> {
        self.config.validate()?;
        let persona = load_persona(&self.config.persona_path);
        // Minified JSON cuts probe contract prompt overhead significantly vs pretty-printing.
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

        for turn in 1..=self.config.max_executor_turns {
            if transcript.maybe_compact(self.context_limit, self.compaction_ratio) {
                on_event(ExecutorEvent::Compacted {
                    count: transcript.compactions,
                });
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
                    res.format_compact()
                }
                ExecutorAction::BashBatch { commands } => {
                    self.run_bash_batch(&commands, &baseline_hashes, on_event)
                        .await?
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
        on_event: &mut dyn FnMut(ExecutorEvent),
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
        on_event: &mut dyn FnMut(ExecutorEvent),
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
    fn smart_two_stage_pruning_preserves_goal_latest_probe_and_rulings() -> Result<()> {
        let mut t = Transcript::new("SYSTEM_RULES", None)?;
        t.push(ChatMessage::user("Goal: Build habit CLI"))?;
        t.push(ChatMessage::assistant("step1"))?;
        t.push(ChatMessage::user(format!("BASH exit=0 (12ms)\nOUT:\n{}", "a".repeat(600))))?;
        t.push(ChatMessage::user("Probe 'old' | all_passed=false\n  - [FAIL] r1: bad"))?;
        t.push(ChatMessage::user("Appeal ACCEPTED (ProbeFixed): updated check"))?;
        t.push(ChatMessage::user("Probe 'latest' | all_passed=true\n  - [PASS] r1: good"))?;
        for i in 0..4 {
            t.push(ChatMessage::user(format!("recent-{i}")))?;
        }

        let before = t.estimated_tokens();
        assert!(t.maybe_compact(120, 0.5));
        let after = t.estimated_tokens();
        assert!(after < before);
        assert_eq!(t.messages[0].content, "SYSTEM_RULES");
        assert_eq!(t.messages[1].content, "Goal: Build habit CLI");
        let joined: String = t.messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n");
        assert!(joined.contains("Probe 'latest'"));
        assert!(joined.contains("Appeal ACCEPTED"));
        assert!(!joined.contains(&"a".repeat(500)));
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
            adapter_cmd: vec!["python3".into(), "-u".into(), "-c".into(), adapter_script.into()],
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
