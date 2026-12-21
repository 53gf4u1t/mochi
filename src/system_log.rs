//! Unified System Log (`system.jsonl`): single append-only structured event log recording
//! startup timings, user messages, LLM respond calls, Decision Model batch scores, ToolGuard
//! verdicts, tool executions, self-prunes, Probe lifecycle events, and run summaries.

use crate::llm::{DecisionBatch, DecisionChoice, LlmClient, ModelCaps, ModelResponse, ResponseRequest};
use anyhow::Result;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static PROCESS_BOOT: OnceLock<Instant> = OnceLock::new();
static GLOBAL_LOG: OnceLock<Arc<SystemLog>> = OnceLock::new();

pub fn mark_process_boot() -> Instant { *PROCESS_BOOT.get_or_init(Instant::now) }
pub fn process_uptime_ms() -> u64 { PROCESS_BOOT.get_or_init(Instant::now).elapsed().as_millis() as u64 }
pub fn default_log_path(data_dir: &Path) -> PathBuf { data_dir.join("logs").join("system.jsonl") }

pub fn now_utc_ms_and_iso() -> (u64, String) {
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let iso = jiff::Timestamp::from_millisecond(ms as i64).map(|t| t.to_string()).unwrap_or_else(|_| format!("{ms}"));
    (ms, iso)
}

pub fn init_global_log(primary_path: PathBuf, mirror_path: Option<PathBuf>) -> Arc<SystemLog> {
    if let Some(existing) = GLOBAL_LOG.get() {
        if let Some(m) = mirror_path { let _ = existing.add_mirror(m); }
        return Arc::clone(existing);
    }
    let log = Arc::new(SystemLog::new(Some(primary_path), mirror_path));
    let _ = GLOBAL_LOG.set(Arc::clone(&log));
    Arc::clone(GLOBAL_LOG.get().unwrap_or(&log))
}

pub fn global_log() -> Arc<SystemLog> {
    GLOBAL_LOG.get().map(Arc::clone).unwrap_or_else(|| Arc::new(SystemLog::in_memory()))
}

pub fn emit(project_id: Option<&str>, conversation_id: Option<&str>, kind: SystemEventKind) {
    if let Some(g) = GLOBAL_LOG.get() { g.record(project_id, conversation_id, kind); }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TokenUsageTotals {
    pub llm_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    #[serde(default)] pub reasoning_tokens: usize,
    #[serde(default)] pub failed_calls: usize,
    #[serde(default)] pub decider_calls: usize,
    #[serde(default)] pub self_prunes: usize,
    pub cost_usd: f64,
    #[serde(default)] pub llm_wait_ms: u64,
}

impl TokenUsageTotals {
    pub fn cache_hit_pct(&self) -> f64 {
        if self.input_tokens == 0 { 0.0 } else { (self.cached_tokens as f64 / self.input_tokens as f64) * 100.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCallTrace {
    pub call_seq: usize,
    pub session: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub session_id: String,
    pub model: String,
    pub latency_ms: u64,
    pub input_items: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub output_tokens: usize,
    #[serde(default)] pub reasoning_tokens: usize,
    pub cost_usd: f64,
    pub prefix_stable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardEventRecord {
    pub agent: String,
    pub tool: String,
    pub stage: u8,
    pub passed: bool,
    pub threshold: f32,
    #[serde(default)] pub scores: BTreeMap<String, f32>,
    #[serde(default)] pub failed_modes: Vec<String>,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub backend: String,
    #[serde(default, skip_serializing_if = "String::is_empty")] pub reason_excerpt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub fallback_reason: Option<String>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GuardSummary {
    pub total_checks: usize,
    pub allowed: usize,
    pub stage1_blocked: usize,
    pub stage2_blocked: usize,
    #[serde(default)] pub by_mode_failures: BTreeMap<String, usize>,
    #[serde(default)] pub by_agent_tool: BTreeMap<String, usize>,
}

impl GuardSummary {
    pub fn record(&mut self, ev: &GuardEventRecord) {
        self.total_checks += 1;
        if ev.passed { self.allowed += 1; } else if ev.stage == 1 { self.stage1_blocked += 1; } else { self.stage2_blocked += 1; }
        *self.by_agent_tool.entry(format!("{}:{}", ev.agent, ev.tool)).or_insert(0) += 1;
        for fm in &ev.failed_modes { *self.by_mode_failures.entry(fm.clone()).or_insert(0) += 1; }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ResourceProfile {
    pub self_peak_rss_mb: f64,
    pub children_peak_rss_mb: f64,
    pub self_cpu_ms: u64,
    pub children_cpu_ms: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PhaseTimings {
    pub wall_ms: u64,
    pub specifier_ms: u64,
    pub executor_ms: u64,
    pub llm_wait_ms: u64,
    pub local_overhead_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub outcome: String,
    pub model: String,
    pub turns: usize,
    pub self_prunes: usize,
    pub probes_total: usize,
    pub probes_passed: usize,
    pub llm_calls: usize,
    #[serde(default)] pub failed_calls: usize,
    #[serde(default)] pub decider_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub warm_cache_hit_pct: f64,
    pub prefix_breaks: usize,
    pub output_tokens: usize,
    #[serde(default)] pub reasoning_tokens: usize,
    pub cost_usd: f64,
    pub wall_sec: f64,
    pub timings: PhaseTimings,
    pub resources: ResourceProfile,
    pub guard_summary: GuardSummary,
    pub transcript_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SystemEventKind {
    Startup { mode: String, version: String, workspace: String, init_ms: u64, settings_ms: u64, git_init_ms: u64 },
    Shutdown { exit_code: i32, wall_ms: u64, resources: ResourceProfile },
    CliCommand { command: String, ok: bool, duration_ms: u64, detail: String },
    TuiEvent { action: String, tab: String, detail: String },
    SettingsChanged { field: String, old_summary: String, new_summary: String, source: String },
    AuthEvent { provider: String, action: String, ok: bool, detail: String },
    DownloadEvent { target: String, url: String, status: String, bytes: u64, duration_ms: u64, detail: String },
    HttpRetry { label: String, attempt: usize, status: Option<u16>, delay_ms: u64, detail: String },
    ExtensionEvent { action: String, kind: String, name: String, ok: bool, detail: String },
    SandboxEvent { agent: String, command: String, denied_paths: usize, denied_network: bool, decision: String },
    ArchiveEvent { action: String, target: String, bytes: u64, duration_ms: u64, ok: bool },
    ScheduleEvent { action: String, schedule_id: String, kind: String, detail: String },
    CloneEvent { action: String, samples: usize, duration_ms: u64, detail: String },
    UserMessage { channel: String, chars: usize, attachments: usize },
    AgentTurn { agent: String, session_id: String, turn: usize, context_tokens: usize, context_limit: usize },
    LlmCall(LlmCallTrace),
    DeciderCall {
        session: String, session_id: String, model: String, mode_count: usize, latency_ms: u64,
        #[serde(default)] scores: BTreeMap<String, f32>, backend: String,
        #[serde(default, skip_serializing_if = "Option::is_none")] error: Option<String>,
    },
    ToolGuard(GuardEventRecord),
    ToolExec { agent: String, tool: String, call_id: String, ok: bool, duration_ms: u64, out_chars: usize, withheld_budget: bool },
    SelfPrune { agent: String, session_id: String, dropped_count: usize, tokens_saved: usize },
    ProbeEvent { probe_name: String, phase: String, passed: Option<bool>, version: Option<u64>, duration_ms: u64, detail: String },
    RunSummary(RunSummary),
}

impl SystemEventKind {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Startup { .. } => "startup",
            Self::Shutdown { .. } => "shutdown",
            Self::CliCommand { .. } => "cli_command",
            Self::TuiEvent { .. } => "tui_event",
            Self::SettingsChanged { .. } => "settings_changed",
            Self::AuthEvent { .. } => "auth_event",
            Self::DownloadEvent { .. } => "download_event",
            Self::HttpRetry { .. } => "http_retry",
            Self::ExtensionEvent { .. } => "extension_event",
            Self::SandboxEvent { .. } => "sandbox_event",
            Self::ArchiveEvent { .. } => "archive_event",
            Self::ScheduleEvent { .. } => "schedule_event",
            Self::CloneEvent { .. } => "clone_event",
            Self::UserMessage { .. } => "user_message",
            Self::AgentTurn { .. } => "agent_turn",
            Self::LlmCall(_) => "llm_call",
            Self::DeciderCall { .. } => "decider_call",
            Self::ToolGuard(_) => "tool_guard",
            Self::ToolExec { .. } => "tool_exec",
            Self::SelfPrune { .. } => "self_prune",
            Self::ProbeEvent { .. } => "probe_event",
            Self::RunSummary(_) => "run_summary",
        }
    }

    pub fn agent_name(&self) -> Option<&str> {
        match self {
            Self::SandboxEvent { agent, .. } | Self::AgentTurn { agent, .. } | Self::ToolExec { agent, .. } | Self::SelfPrune { agent, .. } => Some(agent),
            Self::ToolGuard(g) => Some(&g.agent),
            Self::LlmCall(c) => Some(&c.session),
            Self::DeciderCall { session, .. } => Some(session),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub ts: String,
    pub uptime_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub conversation_id: Option<String>,
    #[serde(flatten)] pub kind: SystemEventKind,
}

fn open_append_private(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() { fs::create_dir_all(parent)?; }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    Ok(opts.open(path)?)
}

struct LogSink { path: PathBuf, file: Option<File> }

pub struct SystemLog {
    seq: AtomicU64,
    sinks: Mutex<Vec<LogSink>>,
}

impl SystemLog {
    pub fn new(primary: Option<PathBuf>, mirror: Option<PathBuf>) -> Self {
        let mut sinks = Vec::new();
        for p in [primary, mirror].into_iter().flatten() {
            if !sinks.iter().any(|s: &LogSink| s.path == p) {
                let file = open_append_private(&p).ok();
                sinks.push(LogSink { path: p, file });
            }
        }
        Self { seq: AtomicU64::new(1), sinks: Mutex::new(sinks) }
    }
    pub fn in_memory() -> Self {
        Self { seq: AtomicU64::new(1), sinks: Mutex::new(Vec::new()) }
    }

    pub fn add_mirror(&self, path: PathBuf) -> Result<()> {
        let file = open_append_private(&path)?;
        let mut s = self.sinks.lock();
        if !s.iter().any(|k| k.path == path) { s.push(LogSink { path, file: Some(file) }); }
        Ok(())
    }

    pub fn record(&self, project_id: Option<&str>, conversation_id: Option<&str>, kind: SystemEventKind) {
        let mut sinks = self.sinks.lock();
        if sinks.is_empty() { return; }
        let (ts_ms, ts) = now_utc_ms_and_iso();
        let ev = SystemEvent {
            seq: self.seq.fetch_add(1, Ordering::Relaxed), ts_ms, ts, uptime_ms: process_uptime_ms(),
            project_id: project_id.map(str::to_string), conversation_id: conversation_id.map(str::to_string), kind,
        };
        let Ok(mut line) = serde_json::to_string(&ev) else { return };
        line.push('\n');
        let bytes = line.as_bytes();
        for sink in sinks.iter_mut() {
            if sink.file.is_none() { sink.file = open_append_private(&sink.path).ok(); }
            if let Some(f) = sink.file.as_mut() && f.write_all(bytes).is_err() {
                sink.file = open_append_private(&sink.path).ok();
                if let Some(f2) = sink.file.as_mut() { let _ = f2.write_all(bytes); }
            }
        }
    }
}

#[derive(Default)]
struct LiveSummaryAcc {
    trace_count: usize,
    warm_in: usize,
    warm_cached: usize,
    prefix_breaks: usize,
    guard_summary: GuardSummary,
    active_api_calls: usize,
    active_api_since: Option<Instant>,
    api_busy_wall_ms: u64,
}
impl LiveSummaryAcc {
    fn current_api_busy_wall_ms(&self) -> u64 {
        let open = self.active_api_since.map_or(0, |t| t.elapsed().as_millis() as u64);
        self.api_busy_wall_ms.saturating_add(open)
    }
}
struct ApiWaitGuard<'a>(&'a Mutex<LiveSummaryAcc>);
impl<'a> ApiWaitGuard<'a> {
    fn enter(acc: &'a Mutex<LiveSummaryAcc>) -> Self {
        let mut g = acc.lock();
        if g.active_api_calls == 0 { g.active_api_since = Some(Instant::now()); }
        g.active_api_calls += 1;
        Self(acc)
    }
}
impl Drop for ApiWaitGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.0.lock();
        g.active_api_calls = g.active_api_calls.saturating_sub(1);
        if g.active_api_calls == 0 && let Some(since) = g.active_api_since.take() {
            g.api_busy_wall_ms = g.api_busy_wall_ms.saturating_add(since.elapsed().as_millis() as u64);
        }
    }
}
#[derive(Default)]
struct PrefixSnapshot { model: String, inst_hash: [u8; 32], tools_hash: [u8; 32], item_hashes: Vec<[u8; 32]> }
struct RunContext { started: Instant, model: String, transcript_dir: PathBuf, project_id: Option<String>, conversation_id: Option<String> }

pub struct SystemLogLlmClient {
    inner: Arc<dyn LlmClient>,
    log: Arc<SystemLog>,
    totals: Arc<StdMutex<TokenUsageTotals>>,
    call_seq: AtomicUsize,
    #[cfg(any(test, feature = "test-support"))]
    traces: Mutex<Vec<LlmCallTrace>>,
    #[cfg(any(test, feature = "test-support"))]
    guard_events: Mutex<Vec<GuardEventRecord>>,
    acc: Mutex<LiveSummaryAcc>,
    prefixes: Mutex<HashMap<String, PrefixSnapshot>>,
    run_ctx: Option<RunContext>,
}

impl SystemLogLlmClient {
    pub fn new(inner: Arc<dyn LlmClient>) -> Self { Self::with_shared_and_log(inner, Arc::new(StdMutex::new(TokenUsageTotals::default())), global_log()) }
    pub fn with_shared(inner: Arc<dyn LlmClient>, totals: Arc<StdMutex<TokenUsageTotals>>) -> Self { Self::with_shared_and_log(inner, totals, global_log()) }
    pub fn with_shared_and_log(inner: Arc<dyn LlmClient>, totals: Arc<StdMutex<TokenUsageTotals>>, log: Arc<SystemLog>) -> Self {
        Self {
            inner, log, totals, call_seq: AtomicUsize::new(1),
            #[cfg(any(test, feature = "test-support"))]
            traces: Mutex::new(Vec::new()),
            #[cfg(any(test, feature = "test-support"))]
            guard_events: Mutex::new(Vec::new()),
            acc: Mutex::new(LiveSummaryAcc::default()), prefixes: Mutex::new(HashMap::new()), run_ctx: None,
        }
    }
    pub fn with_run_context(mut self, started: Instant, model: String, transcript_dir: PathBuf, project_id: Option<String>, conversation_id: Option<String>) -> Self {
        self.run_ctx = Some(RunContext { started, model, transcript_dir, project_id, conversation_id });
        self
    }
    pub fn log(&self) -> Arc<SystemLog> { Arc::clone(&self.log) }
    pub fn snapshot(&self) -> TokenUsageTotals { self.totals.lock().unwrap_or_else(|e| e.into_inner()).clone() }
    #[cfg(any(test, feature = "test-support"))]
    pub fn traces(&self) -> Vec<LlmCallTrace> { self.traces.lock().clone() }
    #[cfg(any(test, feature = "test-support"))]
    pub fn guard_events(&self) -> Vec<GuardEventRecord> { self.guard_events.lock().clone() }
    fn ids(&self) -> (Option<&str>, Option<&str>) {
        self.run_ctx.as_ref().map_or((None, None), |c| (c.project_id.as_deref(), c.conversation_id.as_deref()))
    }
    fn ids_for<'a>(&'a self, sid: &'a str) -> (Option<&'a str>, Option<&'a str>) {
        let (ctx_pid, ctx_cid) = self.ids();
        let (sid_pid, sid_cid) = parse_session_scope(sid);
        (sid_pid.or(ctx_pid), sid_cid.or(ctx_cid))
    }
    fn record_trace_acc(&self, trace: &LlmCallTrace) {
        let mut acc = self.acc.lock();
        acc.trace_count += 1;
        if trace.error.is_none() {
            if trace.prefix_stable.is_some() {
                acc.warm_in += trace.input_tokens;
                acc.warm_cached += trace.cached_tokens;
            }
            if trace.prefix_stable == Some(false) { acc.prefix_breaks += 1; }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_summary(&self, outcome: String, model: String, turns: usize, self_prunes: usize, probes_total: usize, probes_passed: usize, started: Instant, specifier_ms: u64, executor_ms: u64, transcript_dir: &Path) -> RunSummary {
        let usage = self.snapshot();
        let acc = self.acc.lock();
        build_run_summary_from_acc(outcome, model, turns, self_prunes, probes_total, probes_passed, &usage, acc.warm_in, acc.warm_cached, acc.prefix_breaks, acc.guard_summary.clone(), acc.current_api_busy_wall_ms(), started, specifier_ms, executor_ms, transcript_dir)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_summary(&self, outcome: String, model: String, turns: usize, self_prunes: usize, probes_total: usize, probes_passed: usize, started: Instant, specifier_ms: u64, executor_ms: u64, transcript_dir: &Path) -> RunSummary {
        let summary = self.build_summary(outcome, model, turns, self_prunes, probes_total, probes_passed, started, specifier_ms, executor_ms, transcript_dir);
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::RunSummary(summary.clone()));
        summary
    }

    fn emit_live_summary(&self) {
        let Some(ctx) = &self.run_ctx else { return };
        let usage = self.snapshot();
        let acc = self.acc.lock();
        let summary = build_run_summary_from_acc("in_progress".into(), ctx.model.clone(), acc.trace_count, usage.self_prunes, 0, 0, &usage, acc.warm_in, acc.warm_cached, acc.prefix_breaks, acc.guard_summary.clone(), acc.current_api_busy_wall_ms(), ctx.started, 0, 0, &ctx.transcript_dir);
        drop(acc);
        self.log.record(ctx.project_id.as_deref(), ctx.conversation_id.as_deref(), SystemEventKind::RunSummary(summary));
    }

    fn hash_json<T: Serialize + ?Sized>(val: &T) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        let _ = serde_json::to_writer(&mut h, val);
        *h.finalize().as_bytes()
    }

    fn is_stateless_session(sid: &str) -> bool {
        sid.contains(":tool_guard:") || sid.contains(":ext_router:")
            || matches!(parse_session_role(sid), "tool_guard" | "ext_router")
    }

    fn prepare_prefix_check(&self, req: &ResponseRequest<'_>) -> Option<(String, PrefixSnapshot, Option<bool>)> {
        let sid = req.session_id.map(str::trim).filter(|s| !s.is_empty())?;
        if Self::is_stateless_session(sid) { return None; }
        let snap = PrefixSnapshot {
            model: req.model.to_string(),
            inst_hash: *blake3::hash(req.instructions.unwrap_or("").as_bytes()).as_bytes(),
            tools_hash: Self::hash_json(req.tools),
            item_hashes: req.input.iter().map(Self::hash_json).collect(),
        };
        let stable = self.prefixes.lock().get(sid).map(|p| {
            p.model == snap.model
                && p.inst_hash == snap.inst_hash
                && p.tools_hash == snap.tools_hash
                && p.item_hashes.len() <= snap.item_hashes.len()
                && p.item_hashes.iter().zip(snap.item_hashes.iter()).all(|(a, b)| a == b)
        });
        Some((sid.to_string(), snap, stable))
    }
}

pub fn parse_session_role(sid: &str) -> &str {
    if sid.starts_with("mochi:") && let Some(role) = sid.split(':').nth(3) && !role.is_empty() { return role; }
    sid.rsplit(':').next().unwrap_or(sid)
}

/// Extracts `(project_id, conversation_id)` embedded in `mochi:<project>:<conv>:<role>:<inst>`,
/// ignoring synthetic non-session placeholders (`cli`, `project`, `smoke`, `default`).
pub fn parse_session_scope(sid: &str) -> (Option<&str>, Option<&str>) {
    let mut parts = sid.split(':');
    if parts.next() != Some("mochi") { return (None, None); }
    let pid = parts.next().filter(|s| !s.is_empty() && *s != "cli");
    let cid = parts.next().filter(|s| !s.is_empty() && !matches!(*s, "project" | "smoke" | "default"));
    (pid, cid)
}

#[allow(clippy::too_many_arguments)]
fn build_run_summary_from_acc(
    outcome: String, model: String, turns: usize, self_prunes: usize, probes_total: usize, probes_passed: usize,
    usage: &TokenUsageTotals, warm_in: usize, warm_cached: usize, prefix_breaks: usize, guard_summary: GuardSummary,
    api_busy_wall_ms: u64, started: Instant, specifier_ms: u64, executor_ms: u64, transcript_dir: &Path,
) -> RunSummary {
    let wall_ms = started.elapsed().as_millis() as u64;
    let warm_pct = if warm_in == 0 { 0.0 } else { ((warm_cached as f64 / warm_in as f64) * 1000.0).round() / 10.0 };
    RunSummary {
        outcome, model, turns, self_prunes: self_prunes.max(usage.self_prunes), probes_total, probes_passed,
        llm_calls: usage.llm_calls, failed_calls: usage.failed_calls, decider_calls: usage.decider_calls,
        input_tokens: usage.input_tokens, cached_tokens: usage.cached_tokens,
        cache_hit_pct: (usage.cache_hit_pct() * 100.0).round() / 100.0, warm_cache_hit_pct: warm_pct,
        prefix_breaks, output_tokens: usage.output_tokens, reasoning_tokens: usage.reasoning_tokens,
        cost_usd: usage.cost_usd, wall_sec: (wall_ms as f64 / 10.0).round() / 100.0,
        timings: PhaseTimings { wall_ms, specifier_ms, executor_ms, llm_wait_ms: usage.llm_wait_ms, local_overhead_ms: wall_ms.saturating_sub(api_busy_wall_ms) },
        resources: capture_resource_profile(), guard_summary, transcript_dir: transcript_dir.display().to_string(),
    }
}

#[async_trait::async_trait]
impl LlmClient for SystemLogLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let sid = req.session_id.unwrap_or("anon");
        let pending_prefix = self.prepare_prefix_check(&req);
        let prefix_stable = pending_prefix.as_ref().and_then(|(_, _, st)| *st);
        let (role_tag, req_model, input_items) = (parse_session_role(sid).to_string(), req.model.to_string(), req.input.len());
        let t0 = Instant::now();
        let res = { let _busy = ApiWaitGuard::enter(&self.acc); self.inner.respond(req).await };
        let latency_ms = t0.elapsed().as_millis() as u64;
        let (pid, cid) = self.ids_for(sid);
        let resp = match res {
            Ok(r) => {
                if let Some((psid, snap, _)) = pending_prefix {
                    self.prefixes.lock().insert(psid, snap);
                }
                r
            }
            Err(e) => {
                let call_seq = self.call_seq.fetch_add(1, Ordering::Relaxed);
                {
                    let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
                    t.failed_calls += 1; t.llm_wait_ms += latency_ms;
                }
                let trace = LlmCallTrace {
                    call_seq, session: role_tag, session_id: sid.to_string(), model: req_model, latency_ms, input_items,
                    input_tokens: 0, cached_tokens: 0, cache_hit_pct: 0.0, output_tokens: 0, reasoning_tokens: 0,
                    cost_usd: 0.0, prefix_stable, error: Some(e.to_string()),
                };
                self.record_trace_acc(&trace);
                #[cfg(any(test, feature = "test-support"))]
                self.traces.lock().push(trace.clone());
                self.log.record(pid, cid, SystemEventKind::LlmCall(trace));
                self.emit_live_summary();
                return Err(e);
            }
        };
        let (in_t, cached_t, out_t, reas_t) = (resp.input_tokens as usize, resp.cached_tokens as usize, resp.output_tokens as usize, resp.reasoning_tokens as usize);
        let pct = if in_t == 0 { 0.0 } else { (cached_t as f64 / in_t as f64) * 100.0 };
        let call_seq = self.call_seq.fetch_add(1, Ordering::Relaxed);
        {
            let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
            t.llm_calls += 1; t.input_tokens += in_t; t.cached_tokens += cached_t; t.output_tokens += out_t;
            t.reasoning_tokens += reas_t; t.cost_usd += resp.cost_usd; t.llm_wait_ms += latency_ms;
        }
        let trace = LlmCallTrace {
            call_seq, session: role_tag, session_id: sid.to_string(), model: resp.effective_model(&req_model), latency_ms, input_items,
            input_tokens: in_t, cached_tokens: cached_t, cache_hit_pct: (pct * 10.0).round() / 10.0,
            output_tokens: out_t, reasoning_tokens: reas_t, cost_usd: resp.cost_usd, prefix_stable, error: None,
        };
        self.record_trace_acc(&trace);
        #[cfg(any(test, feature = "test-support"))]
        self.traces.lock().push(trace.clone());
        self.log.record(pid, cid, SystemEventKind::LlmCall(trace));
        self.emit_live_summary();
        Ok(resp)
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.inner.model_caps(model).await }

    fn record_self_prune(&self, agent: &str, session_id: &str, dropped_count: usize, tokens_saved: usize) {
        self.totals.lock().unwrap_or_else(|e| e.into_inner()).self_prunes += 1;
        self.inner.record_self_prune(agent, session_id, dropped_count, tokens_saved);
        let (pid, cid) = self.ids_for(session_id);
        self.log.record(pid, cid, SystemEventKind::SelfPrune {
            agent: agent.to_string(), session_id: session_id.to_string(), dropped_count, tokens_saved,
        });
        self.emit_live_summary();
    }

    fn record_guard_event(&self, ev: GuardEventRecord) {
        self.acc.lock().guard_summary.record(&ev);
        #[cfg(any(test, feature = "test-support"))]
        self.guard_events.lock().push(ev.clone());
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::ToolGuard(ev.clone()));
        self.inner.record_guard_event(ev);
    }

    async fn decide_batch(&self, model: &str, state: Value, questions: &[DecisionChoice<'_>], session_id: Option<&str>) -> Result<Option<DecisionBatch>> {
        let sid = session_id.unwrap_or("anon");
        let t0 = Instant::now();
        let out = { let _busy = ApiWaitGuard::enter(&self.acc); self.inner.decide_batch(model, state, questions, session_id).await };
        if matches!(out, Ok(None)) { return Ok(None); }
        let latency_ms = t0.elapsed().as_millis() as u64;
        let call_seq = self.call_seq.fetch_add(1, Ordering::Relaxed);
        {
            let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
            if out.is_err() { t.failed_calls += 1; }
            t.decider_calls += 1; t.llm_wait_ms += latency_ms;
        }
        let ok_batch = out.as_ref().ok().and_then(Option::as_ref);
        let eff_model = ok_batch.map(|b| b.effective_model(model)).unwrap_or(model).to_string();
        let scores: BTreeMap<String, f32> = ok_batch.map(|b| b.scores.iter().map(|(k, &v)| (k.clone(), v)).collect()).unwrap_or_default();
        let err_str = out.as_ref().err().map(|e| e.to_string());
        let session = parse_session_role(sid).to_string();
        #[cfg(any(test, feature = "test-support"))]
        self.traces.lock().push(LlmCallTrace {
            call_seq, session: session.clone(), session_id: sid.to_string(), model: eff_model.clone(), latency_ms,
            input_items: questions.len(), input_tokens: 0, cached_tokens: 0, cache_hit_pct: 0.0,
            output_tokens: 0, reasoning_tokens: 0, cost_usd: 0.0, prefix_stable: None, error: err_str.clone(),
        });
        #[cfg(not(any(test, feature = "test-support")))]
        let _ = call_seq;
        let (pid, cid) = self.ids_for(sid);
        self.log.record(pid, cid, SystemEventKind::DeciderCall {
            session, session_id: sid.to_string(), model: eff_model, mode_count: questions.len(),
            latency_ms, scores, backend: "choice".into(), error: err_str,
        });
        self.emit_live_summary();
        out
    }
}

const MAX_LOG_LINE_BYTES: usize = 2 * 1024 * 1024;
const DISCARD_CHUNK_BYTES: usize = 8192;

enum BoundedLine { Eof, Ok, TooLong }

/// Reads one newline-delimited record up to `max_bytes` into `buf` without dropping valid final
/// lines missing `\n`, discarding over-cap line remainders in fixed 8 KiB chunks (bounded RAM).
fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>, max_bytes: usize) -> std::io::Result<BoundedLine> {
    buf.clear();
    let n = reader.by_ref().take((max_bytes as u64).saturating_add(1)).read_until(b'\n', buf)?;
    if n == 0 { return Ok(BoundedLine::Eof); }
    if buf.len() <= max_bytes { return Ok(BoundedLine::Ok); }
    let ended_with_nl = buf.ends_with(b"\n");
    buf.clear();
    if !ended_with_nl {
        loop {
            let available = reader.fill_buf()?;
            if available.is_empty() { break; }
            if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                break;
            }
            let take = available.len().min(DISCARD_CHUNK_BYTES);
            reader.consume(take);
        }
    }
    Ok(BoundedLine::TooLong)
}

pub fn read_system_log_filtered(path: &Path, kind_filter: Option<&str>, agent_filter: Option<&str>, max_tail: Option<usize>) -> Result<Vec<SystemEvent>> {
    if !path.exists() { return Ok(Vec::new()); }
    let mut reader = BufReader::new(File::open(path)?);
    let (mut buf, cap, mut ring) = (Vec::new(), max_tail.unwrap_or(usize::MAX), VecDeque::new());
    let af_low = agent_filter.map(str::to_ascii_lowercase);
    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_LOG_LINE_BYTES)? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => continue,
            BoundedLine::Ok => {}
        }
        let Ok(line) = std::str::from_utf8(&buf) else { continue };
        let Ok(ev) = serde_json::from_str::<SystemEvent>(line.trim()) else { continue };
        if kind_filter.is_some_and(|kf| !ev.kind.kind_name().eq_ignore_ascii_case(kf)) { continue; }
        if let Some(af) = &af_low && !ev.kind.agent_name().is_some_and(|a| a.to_ascii_lowercase().contains(af)) { continue; }
        if cap == 0 { continue; }
        if ring.len() >= cap { ring.pop_front(); }
        ring.push_back(ev);
    }
    Ok(ring.into_iter().collect())
}

#[cfg(any(test, feature = "test-support"))]
pub fn read_system_log(path: &Path) -> Result<Vec<SystemEvent>> { read_system_log_filtered(path, None, None, None) }

#[derive(Default)]
struct LogSummaryAcc {
    total_events: usize,
    llm_calls: usize,
    decider_calls: usize,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    reasoning_tokens: usize,
    cost_usd: f64,
    guards: GuardSummary,
    latest_summary: Option<RunSummary>,
    startup_ms: Option<u64>,
}
impl LogSummaryAcc {
    fn push(&mut self, ev: &SystemEvent) {
        self.total_events += 1;
        match &ev.kind {
            SystemEventKind::Startup { init_ms, .. } => self.startup_ms = Some(*init_ms),
            SystemEventKind::LlmCall(c) => {
                self.llm_calls += 1; self.input_tokens += c.input_tokens; self.cached_tokens += c.cached_tokens;
                self.output_tokens += c.output_tokens; self.reasoning_tokens += c.reasoning_tokens; self.cost_usd += c.cost_usd;
            }
            SystemEventKind::DeciderCall { .. } => self.decider_calls += 1,
            SystemEventKind::ToolGuard(g) => self.guards.record(g),
            SystemEventKind::RunSummary(s) => self.latest_summary = Some(s.clone()),
            _ => {}
        }
    }
    fn into_json(self) -> Value {
        let cache_pct = if self.input_tokens == 0 { 0.0 } else { ((self.cached_tokens as f64 / self.input_tokens as f64) * 10000.0).round() / 100.0 };
        serde_json::json!({
            "total_events": self.total_events, "startup_ms": self.startup_ms, "llm_calls": self.llm_calls, "decider_calls": self.decider_calls,
            "input_tokens": self.input_tokens, "cached_tokens": self.cached_tokens, "cache_hit_pct": cache_pct,
            "output_tokens": self.output_tokens, "reasoning_tokens": self.reasoning_tokens, "cost_usd": self.cost_usd,
            "guard_summary": self.guards, "latest_run_summary": self.latest_summary,
        })
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn summarize_system_log(events: &[SystemEvent]) -> Value {
    let mut acc = LogSummaryAcc::default();
    for ev in events { acc.push(ev); }
    acc.into_json()
}

pub fn summarize_system_log_file(path: &Path, kind_filter: Option<&str>, agent_filter: Option<&str>) -> Result<Value> {
    let mut acc = LogSummaryAcc::default();
    if !path.exists() { return Ok(acc.into_json()); }
    let mut reader = BufReader::new(File::open(path)?);
    let (mut buf, af_low) = (Vec::new(), agent_filter.map(str::to_ascii_lowercase));
    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_LOG_LINE_BYTES)? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => continue,
            BoundedLine::Ok => {}
        }
        let Ok(line) = std::str::from_utf8(&buf) else { continue };
        let Ok(ev) = serde_json::from_str::<SystemEvent>(line.trim()) else { continue };
        if kind_filter.is_some_and(|kf| !ev.kind.kind_name().eq_ignore_ascii_case(kf)) { continue; }
        if let Some(af) = &af_low && !ev.kind.agent_name().is_some_and(|a| a.to_ascii_lowercase().contains(af)) { continue; }
        acc.push(&ev);
    }
    Ok(acc.into_json())
}

#[cfg(unix)]
pub fn capture_resource_profile() -> ResourceProfile {
    let read_one = |who: libc::c_int| -> (f64, u64) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(who, &mut ru) } != 0 { return (0.0, 0); }
        let div = if cfg!(target_os = "macos") { 1024.0 * 1024.0 } else { 1024.0 };
        let sec = (ru.ru_utime.tv_sec as i64).saturating_add(ru.ru_stime.tv_sec as i64).max(0) as u64;
        let usec = (ru.ru_utime.tv_usec as i64).saturating_add(ru.ru_stime.tv_usec as i64).max(0) as u64;
        (((ru.ru_maxrss as f64 / div) * 10.0).round() / 10.0, sec.saturating_mul(1000).saturating_add(usec / 1000))
    };
    let (self_peak_rss_mb, self_cpu_ms) = read_one(libc::RUSAGE_SELF);
    let (children_peak_rss_mb, children_cpu_ms) = read_one(libc::RUSAGE_CHILDREN);
    ResourceProfile { self_peak_rss_mb, children_peak_rss_mb, self_cpu_ms, children_cpu_ms }
}

#[cfg(not(unix))]
pub fn capture_resource_profile() -> ResourceProfile { ResourceProfile::default() }
