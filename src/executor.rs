use crate::cache::SpecCache;
use crate::circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, ElaborationRequest, SpecifierAdjudicator};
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
use std::time::{Duration, Instant};
use tokio::process::Command;

const BASH_HEAD_BYTES: usize = 4 * 1024;
const BASH_TAIL_BYTES: usize = 8 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BashToolResult {
    pub command: String,
    pub timeout_sec: u64,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u128,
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

/// Executes a raw Freehand bash command in `workspace` with model-chosen bounded timeout.
pub async fn run_bash(
    workspace: impl AsRef<Path>,
    command: &str,
    timeout_sec: u64,
    max_timeout_sec: u64,
) -> Result<BashToolResult> {
    let clamped_timeout = timeout_sec.clamp(1, max_timeout_sec.max(1));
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

    match tokio::time::timeout(
        Duration::from_secs(clamped_timeout),
        child.wait_with_output(),
    )
    .await
    {
        Ok(res) => {
            let output = res?;
            Ok(BashToolResult {
                command: command.to_string(),
                timeout_sec: clamped_timeout,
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
            timeout_sec: clamped_timeout,
            exit_code: None,
            timed_out: true,
            stdout: String::new(),
            stderr: format!("command timed out after {clamped_timeout}s and was killed"),
            elapsed_ms: started.elapsed().as_millis(),
        }),
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExecutorAction {
    Bash {
        command: String,
        #[serde(default = "default_cmd_timeout")]
        timeout_sec: u64,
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
}

impl Transcript {
    pub fn new(system_prompt: impl Into<String>, path: Option<PathBuf>) -> Result<Self> {
        let mut t = Self {
            messages: Vec::new(),
            path,
            compactions: 0,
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

    /// Mandatory compaction: prunes older middle turns when context approaches limit,
    /// preserving the system prompt and the most recent 4 turns.
    pub fn maybe_compact(&mut self, context_limit: usize, threshold_ratio: f32) -> bool {
        let limit = ((context_limit as f32) * threshold_ratio).max(1.0) as usize;
        if self.estimated_tokens() < limit || self.messages.len() <= 6 {
            return false;
        }
        let system = self.messages[0].clone();
        let keep_tail_start = self.messages.len().saturating_sub(4);
        let middle = &self.messages[1..keep_tail_start];
        let mut digest = String::from("[COMPACTED HISTORY]\n");
        for m in middle {
            let role = match m.role {
                Role::System => "sys",
                Role::User => "obs",
                Role::Assistant => "act",
            };
            let snippet: String = m.content.chars().take(120).collect();
            digest.push_str(&format!("- {role}: {snippet}\n"));
        }
        let tail = self.messages[keep_tail_start..].to_vec();
        self.messages.clear();
        self.messages.push(system);
        self.messages.push(ChatMessage::user(digest));
        self.messages.extend(tail);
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
    evaluator: Option<&'a dyn SubjectiveEvaluator>,
    specifier: &'a dyn SpecifierAdjudicator,
    context_limit: usize,
    compaction_ratio: f32,
}

impl<'a> ExecutorLoop<'a> {
    pub fn new(
        config: &'a MochiConfig,
        llm: &'a dyn LlmClient,
        probes: Vec<ProbeSpec>,
        evaluator: Option<&'a dyn SubjectiveEvaluator>,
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
        let contracts = serde_json::to_string_pretty(&self.probes)?;
        let sys_prompt = executor_system_prompt(&persona, &contracts);

        let mut transcript =
            Transcript::new(sys_prompt, Some(self.config.transcript_path()))?;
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
                .chat(&self.config.executor_model, &transcript.messages, Some(1024))
                .await?;
            transcript.push(ChatMessage::assistant(&reply.content))?;

            let action = match parse_executor_action(&reply.content) {
                Ok(act) => {
                    consecutive_parse_errors = 0;
                    act
                }
                Err(err) => {
                    consecutive_parse_errors += 1;
                    if consecutive_parse_errors > 2 {
                        return Err(anyhow!("Executor exceeded parse retry limit: {err}"));
                    }
                    meter.context_tokens = transcript.estimated_tokens();
                    transcript.push(ChatMessage::user(format!(
                        "Invalid action JSON ({err}). Reply ONLY with one valid JSON action.\n{}",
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
                    format!(
                        "BASH exit={:?} timed_out={} elapsed={}ms\nSTDOUT:\n{}\nSTDERR:\n{}",
                        res.exit_code, res.timed_out, res.elapsed_ms, res.stdout, res.stderr
                    )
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

    async fn execute_probes_turn(
        &self,
        runner: &ProbeRunner,
        cb: &mut CircuitBreaker,
        on_event: &mut dyn FnMut(ExecutorEvent),
    ) -> Result<String> {
        let mut all_text = String::new();
        let mut tripped_msgs = Vec::new();

        for spec in &self.probes {
            let report: ProbeReport = runner.run(spec, self.evaluator).await?;
            on_event(ExecutorEvent::ProbeFinished {
                probe_name: report.probe_name.clone(),
                passed: report.all_passed(),
                cache_hits: report.cache_hits,
            });
            all_text.push_str(&report.format_summary());

            for outcome in &report.outcomes {
                let passed = outcome.passed && !outcome.escalated && report.cleanup_ok;
                if let CircuitState::Tripped { streak, history } =
                    cb.record_outcome(&report.probe_name, &outcome.request_id, passed, &outcome.summary)
                {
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
        let s = "😀".repeat(40); // 160 bytes, 4-byte chars
        let truncated = truncate_head_tail(&s, 10, 10);
        assert!(truncated.contains("[truncated"));
        assert!(truncated.is_char_boundary(0));
    }

    #[tokio::test]
    async fn run_bash_executes_and_enforces_timeout() -> Result<()> {
        let dir = tempdir()?;
        let ok = run_bash(dir.path(), "echo hello_mochi", 5, 60).await?;
        assert!(!ok.timed_out);
        assert_eq!(ok.exit_code, Some(0));
        assert_eq!(ok.stdout.trim(), "hello_mochi");

        let slow = run_bash(dir.path(), "sleep 5", 1, 60).await?;
        assert!(slow.timed_out);
        assert!(slow.exit_code.is_none());
        Ok(())
    }

    #[test]
    fn mandatory_compaction_shrinks_transcript_and_keeps_system_and_tail() -> Result<()> {
        let mut t = Transcript::new("SYSTEM_RULES", None)?;
        for i in 0..10 {
            t.push(ChatMessage::user(format!("turn-{i}: {}", "x".repeat(80))))?;
        }
        assert!(t.maybe_compact(200, 0.5));
        assert_eq!(t.compactions, 1);
        assert_eq!(t.messages[0].content, "SYSTEM_RULES");
        assert!(t.messages[1].content.contains("[COMPACTED HISTORY]"));
        assert_eq!(t.messages.len(), 6); // system + digest + last 4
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
    async fn executor_loop_runs_bash_recovers_json_and_handles_meter() -> Result<()> {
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
            "not valid json oops", // tests self-healing parse retry
            r#"{"action":"bash","command":"touch built.txt && echo ok","timeout_sec":5}"#,
            r#"{"action":"run_probes"}"#,
            r#"{"action":"done","summary":"Built deliverable and passed hello_probe"}"#,
        ]);
        let specifier = FixingSpecifier;
        let mut events = Vec::new();
        let mut loop_runner = ExecutorLoop::new(&cfg, &mock, vec![probe], None, &specifier);
        let outcome = loop_runner
            .run("Build minimal hello tool", &mut |e| events.push(e))
            .await?;

        assert!(matches!(outcome, ExecutorOutcome::Done { turns: 4, .. }));
        assert!(dir.path().join("built.txt").exists());
        assert!(cfg.transcript_path().exists());

        // Verify resource meter was injected into LLM prompts.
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
