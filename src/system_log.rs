//! Unified System Log (`system.jsonl`): single append-only structured event log recording
//! startup timings, user messages, LLM respond calls, Decision Model batch scores, ToolGuard
//! verdicts, tool executions, Fast-Output budget spills, self-prunes, Probe lifecycle events,
//! UserIntentState folds, and run summaries (RSS/CPU/token/cache/guard totals).

use crate::llm::{LlmClient, ModelCaps, ModelResponse, ResponseRequest};
use anyhow::Result;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static PROCESS_BOOT: OnceLock<Instant> = OnceLock::new();
static GLOBAL_LOG: OnceLock<Arc<SystemLog>> = OnceLock::new();

/// Captures exact process start instant at the top of `main()`.
pub fn mark_process_boot() -> Instant {
    *PROCESS_BOOT.get_or_init(Instant::now)
}

pub fn process_uptime_ms() -> u64 {
    PROCESS_BOOT.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub fn now_utc_ms_and_iso() -> (u64, String) {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let iso = jiff::Timestamp::from_millisecond(ms as i64)
        .map(|t| t.to_string())
        .unwrap_or_else(|_| format!("{ms}"));
    (ms, iso)
}

/// Returns the default global system log file path (`<data_dir>/logs/system.jsonl`).
pub fn default_log_path(data_dir: &Path) -> PathBuf {
    data_dir.join("logs").join("system.jsonl")
}

/// Initializes the global process-wide unified system log (`<data_dir>/logs/system.jsonl` + optional mirror).
pub fn init_global_log(primary_path: PathBuf, mirror_path: Option<PathBuf>) -> Arc<SystemLog> {
    if let Some(existing) = GLOBAL_LOG.get() {
        if let Some(m) = mirror_path {
            let _ = existing.add_mirror(m);
        }
        return Arc::clone(existing);
    }
    let log = Arc::new(SystemLog::new(Some(primary_path), mirror_path));
    let _ = GLOBAL_LOG.set(Arc::clone(&log));
    Arc::clone(GLOBAL_LOG.get().unwrap_or(&log))
}

/// Returns the global unified system log (falling back to a silent in-memory log in unit tests).
pub fn global_log() -> Arc<SystemLog> {
    if let Some(g) = GLOBAL_LOG.get() {
        return Arc::clone(g);
    }
    Arc::new(SystemLog::in_memory())
}

/// Convenience helper for emitting an event to the global system log.
pub fn emit(project_id: Option<&str>, conversation_id: Option<&str>, kind: SystemEventKind) {
    if let Some(g) = GLOBAL_LOG.get() {
        g.record(project_id, conversation_id, kind);
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TokenUsageTotals {
    pub llm_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    #[serde(default)]
    pub reasoning_tokens: usize,
    #[serde(default)]
    pub failed_calls: usize,
    #[serde(default)]
    pub decider_calls: usize,
    #[serde(default)]
    pub self_prunes: usize,
    pub cost_usd: f64,
    #[serde(default)]
    pub llm_wait_ms: u64,
}

impl TokenUsageTotals {
    pub fn cache_hit_pct(&self) -> f64 {
        if self.input_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64 / self.input_tokens as f64) * 100.0
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCallTrace {
    pub seq: usize,
    pub session: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub session_id: String,
    pub model: String,
    pub latency_ms: u64,
    pub input_items: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub output_tokens: usize,
    #[serde(default)]
    pub reasoning_tokens: usize,
    pub cost_usd: f64,
    pub prefix_stable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardEventRecord {
    pub agent: String,
    pub tool: String,
    pub stage: u8,
    pub passed: bool,
    pub threshold: f32,
    #[serde(default)]
    pub scores: BTreeMap<String, f32>,
    #[serde(default)]
    pub failed_modes: Vec<String>,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason_excerpt: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GuardSummary {
    pub total_checks: usize,
    pub allowed: usize,
    pub stage1_blocked: usize,
    pub stage2_blocked: usize,
    #[serde(default)]
    pub by_mode_failures: BTreeMap<String, usize>,
    #[serde(default)]
    pub by_agent_tool: BTreeMap<String, usize>,
}

impl GuardSummary {
    pub fn from_events(events: &[GuardEventRecord]) -> Self {
        let mut s = Self::default();
        for ev in events {
            s.total_checks += 1;
            if ev.passed {
                s.allowed += 1;
            } else if ev.stage == 1 {
                s.stage1_blocked += 1;
            } else {
                s.stage2_blocked += 1;
            }
            *s.by_agent_tool.entry(format!("{}:{}", ev.agent, ev.tool)).or_insert(0) += 1;
            for fm in &ev.failed_modes {
                *s.by_mode_failures.entry(fm.clone()).or_insert(0) += 1;
            }
        }
        s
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
    #[serde(default)]
    pub failed_calls: usize,
    #[serde(default)]
    pub decider_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub warm_cache_hit_pct: f64,
    pub prefix_breaks: usize,
    pub output_tokens: usize,
    #[serde(default)]
    pub reasoning_tokens: usize,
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
    Startup {
        mode: String,
        version: String,
        workspace: String,
        init_ms: u64,
        settings_ms: u64,
        git_init_ms: u64,
    },
    Shutdown {
        exit_code: i32,
        wall_ms: u64,
        resources: ResourceProfile,
    },
    CliCommand {
        command: String,
        ok: bool,
        duration_ms: u64,
        detail: String,
    },
    TuiEvent {
        action: String,
        tab: String,
        detail: String,
    },
    SettingsChanged {
        field: String,
        old_summary: String,
        new_summary: String,
        source: String,
    },
    AuthEvent {
        provider: String,
        action: String,
        ok: bool,
        detail: String,
    },
    DownloadEvent {
        target: String,
        url: String,
        status: String,
        bytes: u64,
        duration_ms: u64,
        detail: String,
    },
    ExtensionEvent {
        action: String,
        kind: String,
        name: String,
        ok: bool,
        detail: String,
    },
    SandboxEvent {
        agent: String,
        command: String,
        denied_paths: usize,
        denied_network: bool,
        decision: String,
    },
    ArchiveEvent {
        action: String,
        target: String,
        bytes: u64,
        duration_ms: u64,
        ok: bool,
    },
    ScheduleEvent {
        action: String,
        schedule_id: String,
        kind: String,
        detail: String,
    },
    CloneEvent {
        action: String,
        samples: usize,
        duration_ms: u64,
        detail: String,
    },
    UserMessage {
        channel: String,
        chars: usize,
        attachments: usize,
    },
    AgentTurn {
        agent: String,
        session_id: String,
        turn: usize,
        context_tokens: usize,
        context_limit: usize,
    },
    LlmCall(LlmCallTrace),
    DeciderCall {
        session: String,
        session_id: String,
        model: String,
        mode_count: usize,
        latency_ms: u64,
        #[serde(default)]
        scores: BTreeMap<String, f32>,
        backend: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    ToolGuard(GuardEventRecord),
    ToolExec {
        agent: String,
        tool: String,
        call_id: String,
        ok: bool,
        duration_ms: u64,
        out_chars: usize,
        withheld_budget: bool,
    },
    SelfPrune {
        agent: String,
        session_id: String,
        dropped_count: usize,
        tokens_saved: usize,
    },
    ProbeEvent {
        probe_name: String,
        phase: String,
        passed: Option<bool>,
        version: Option<u64>,
        duration_ms: u64,
        detail: String,
    },
    IntentStateUpdated {
        user_turns_folded: usize,
        goals: usize,
        requirements: usize,
        prohibitions: usize,
        non_goals: usize,
        artifacts: usize,
    },
    RunSummary(RunSummary),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub ts: String,
    pub uptime_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    #[serde(flatten)]
    pub kind: SystemEventKind,
}

/// Thread-safe, append-only JSONL system event sink with optional mirror target (`--log-out`).
pub struct SystemLog {
    seq: AtomicU64,
    paths: Mutex<Vec<PathBuf>>,
    in_memory: Mutex<Vec<SystemEvent>>,
    retain_memory: bool,
}

impl SystemLog {
    pub fn new(primary: Option<PathBuf>, mirror: Option<PathBuf>) -> Self {
        let mut paths = Vec::new();
        if let Some(p) = primary {
            paths.push(p);
        }
        if let Some(m) = mirror
            && !paths.contains(&m)
        {
            paths.push(m);
        }
        Self {
            seq: AtomicU64::new(1),
            paths: Mutex::new(paths),
            in_memory: Mutex::new(Vec::new()),
            retain_memory: false,
        }
    }

    pub fn in_memory() -> Self {
        Self {
            seq: AtomicU64::new(1),
            paths: Mutex::new(Vec::new()),
            in_memory: Mutex::new(Vec::new()),
            retain_memory: true,
        }
    }

    pub fn with_memory_retention(mut self) -> Self {
        self.retain_memory = true;
        self
    }

    pub fn add_mirror(&self, path: PathBuf) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let _ = opts.open(&path)?;
        let mut p = self.paths.lock();
        if !p.contains(&path) {
            p.push(path);
        }
        Ok(())
    }

    pub fn events(&self) -> Vec<SystemEvent> {
        self.in_memory.lock().clone()
    }

    pub fn record(
        &self,
        project_id: Option<&str>,
        conversation_id: Option<&str>,
        kind: SystemEventKind,
    ) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let (ts_ms, ts) = now_utc_ms_and_iso();
        let ev = SystemEvent {
            seq,
            ts_ms,
            ts,
            uptime_ms: process_uptime_ms(),
            project_id: project_id.map(str::to_string),
            conversation_id: conversation_id.map(str::to_string),
            kind,
        };
        if self.retain_memory {
            self.in_memory.lock().push(ev.clone());
        }
        let Ok(line) = serde_json::to_string(&ev) else {
            return;
        };
        let paths = self.paths.lock().clone();
        for p in paths {
            let _ = append_jsonl_private(&p, &line);
        }
    }
}

fn append_jsonl_private(path: &Path, line: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    writeln!(f, "{line}")?;
    Ok(())
}

#[derive(Default)]
struct PrefixSnapshot {
    inst_hash: [u8; 32],
    tools_hash: [u8; 32],
    item_hashes: Vec<[u8; 32]>,
}

struct RunContext {
    started: Instant,
    model: String,
    transcript_dir: PathBuf,
    project_id: Option<String>,
    conversation_id: Option<String>,
}

/// Transparent `LlmClient` wrapper that records EVERY LLM `respond`, `decide_noul`,
/// `decide_noul_batch`, `ToolGuard`, and `SelfPrune` event directly into `SystemLog`.
pub struct SystemLogLlmClient {
    inner: Arc<dyn LlmClient>,
    log: Arc<SystemLog>,
    totals: Arc<StdMutex<TokenUsageTotals>>,
    traces: Mutex<Vec<LlmCallTrace>>,
    guard_events: Mutex<Vec<GuardEventRecord>>,
    prefixes: Mutex<HashMap<String, PrefixSnapshot>>,
    run_ctx: Option<RunContext>,
}

impl SystemLogLlmClient {
    pub fn new(inner: Arc<dyn LlmClient>) -> Self {
        Self::with_shared_and_log(inner, Arc::new(StdMutex::new(TokenUsageTotals::default())), global_log())
    }

    pub fn with_shared(inner: Arc<dyn LlmClient>, totals: Arc<StdMutex<TokenUsageTotals>>) -> Self {
        Self::with_shared_and_log(inner, totals, global_log())
    }

    pub fn with_shared_and_log(
        inner: Arc<dyn LlmClient>,
        totals: Arc<StdMutex<TokenUsageTotals>>,
        log: Arc<SystemLog>,
    ) -> Self {
        Self {
            inner,
            log,
            totals,
            traces: Mutex::new(Vec::new()),
            guard_events: Mutex::new(Vec::new()),
            prefixes: Mutex::new(HashMap::new()),
            run_ctx: None,
        }
    }

    pub fn with_run_context(
        mut self,
        started: Instant,
        model: String,
        transcript_dir: PathBuf,
        project_id: Option<String>,
        conversation_id: Option<String>,
    ) -> Self {
        self.run_ctx = Some(RunContext { started, model, transcript_dir, project_id, conversation_id });
        self
    }

    pub fn log(&self) -> Arc<SystemLog> {
        Arc::clone(&self.log)
    }

    pub fn snapshot(&self) -> TokenUsageTotals {
        self.totals.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn traces(&self) -> Vec<LlmCallTrace> {
        self.traces.lock().clone()
    }

    pub fn guard_events(&self) -> Vec<GuardEventRecord> {
        self.guard_events.lock().clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_summary(
        &self,
        outcome: String,
        model: String,
        turns: usize,
        self_prunes: usize,
        probes_total: usize,
        probes_passed: usize,
        started: Instant,
        specifier_ms: u64,
        executor_ms: u64,
        transcript_dir: &Path,
    ) -> RunSummary {
        let usage = self.snapshot();
        let calls = self.traces();
        let guard_summary = GuardSummary::from_events(&self.guard_events());
        build_run_summary(
            outcome, model, turns, self_prunes, probes_total, probes_passed, &usage, &calls,
            guard_summary, started, specifier_ms, executor_ms, transcript_dir,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_summary(
        &self,
        outcome: String,
        model: String,
        turns: usize,
        self_prunes: usize,
        probes_total: usize,
        probes_passed: usize,
        started: Instant,
        specifier_ms: u64,
        executor_ms: u64,
        transcript_dir: &Path,
    ) -> RunSummary {
        let summary = self.build_summary(
            outcome, model, turns, self_prunes, probes_total, probes_passed, started, specifier_ms,
            executor_ms, transcript_dir,
        );
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::RunSummary(summary.clone()));
        summary
    }

    fn ids(&self) -> (Option<&str>, Option<&str>) {
        match &self.run_ctx {
            Some(c) => (c.project_id.as_deref(), c.conversation_id.as_deref()),
            None => (None, None),
        }
    }

    fn emit_live_summary(&self) {
        let Some(ctx) = &self.run_ctx else { return; };
        let usage = self.snapshot();
        let calls = self.traces();
        let gs = GuardSummary::from_events(&self.guard_events());
        let summary = build_run_summary(
            "in_progress".into(), ctx.model.clone(), calls.len(), usage.self_prunes, 0, 0, &usage,
            &calls, gs, ctx.started, 0, 0, &ctx.transcript_dir,
        );
        self.log.record(
            ctx.project_id.as_deref(),
            ctx.conversation_id.as_deref(),
            SystemEventKind::RunSummary(summary),
        );
    }

    fn hash_json<T: Serialize + ?Sized>(val: &T) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        let _ = serde_json::to_writer(&mut hasher, val);
        *hasher.finalize().as_bytes()
    }

    fn check_and_record_prefix(&self, sid: &str, req: &ResponseRequest<'_>) -> Option<bool> {
        let inst_hash = *blake3::hash(req.instructions.unwrap_or("").as_bytes()).as_bytes();
        let tools_hash = Self::hash_json(req.tools);
        let item_hashes: Vec<[u8; 32]> = req.input.iter().map(Self::hash_json).collect();
        let mut map = self.prefixes.lock();
        let stable = map.get(sid).map(|prev| {
            prev.inst_hash == inst_hash
                && prev.tools_hash == tools_hash
                && prev.item_hashes.len() <= item_hashes.len()
                && prev.item_hashes.iter().zip(item_hashes.iter()).all(|(a, b)| a == b)
        });
        map.insert(sid.to_string(), PrefixSnapshot { inst_hash, tools_hash, item_hashes });
        stable
    }
}

pub fn parse_session_role(sid: &str) -> &str {
    if sid.starts_with("mochi:")
        && let Some(role) = sid.split(':').nth(3)
        && !role.is_empty()
    {
        return role;
    }
    sid.rsplit(':').next().unwrap_or(sid)
}

#[allow(clippy::too_many_arguments)]
pub fn build_run_summary(
    outcome: String,
    model: String,
    turns: usize,
    self_prunes: usize,
    probes_total: usize,
    probes_passed: usize,
    usage: &TokenUsageTotals,
    calls: &[LlmCallTrace],
    guard_summary: GuardSummary,
    started: Instant,
    specifier_ms: u64,
    executor_ms: u64,
    transcript_dir: &Path,
) -> RunSummary {
    let wall_ms = started.elapsed().as_millis() as u64;
    let (warm_in, warm_cached) = calls
        .iter()
        .filter(|c| c.error.is_none() && c.prefix_stable.is_some())
        .fold((0usize, 0usize), |(i, c), t| (i + t.input_tokens, c + t.cached_tokens));
    let warm_pct = if warm_in == 0 {
        0.0
    } else {
        ((warm_cached as f64 / warm_in as f64) * 1000.0).round() / 10.0
    };
    let prefix_breaks = calls
        .iter()
        .filter(|c| c.error.is_none() && c.prefix_stable == Some(false))
        .count();
    RunSummary {
        outcome,
        model,
        turns,
        self_prunes: self_prunes.max(usage.self_prunes),
        probes_total,
        probes_passed,
        llm_calls: usage.llm_calls,
        failed_calls: usage.failed_calls,
        decider_calls: usage.decider_calls,
        input_tokens: usage.input_tokens,
        cached_tokens: usage.cached_tokens,
        cache_hit_pct: (usage.cache_hit_pct() * 100.0).round() / 100.0,
        warm_cache_hit_pct: warm_pct,
        prefix_breaks,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cost_usd: usage.cost_usd,
        wall_sec: (wall_ms as f64 / 10.0).round() / 100.0,
        timings: PhaseTimings {
            wall_ms,
            specifier_ms,
            executor_ms,
            llm_wait_ms: usage.llm_wait_ms,
            local_overhead_ms: wall_ms.saturating_sub(usage.llm_wait_ms),
        },
        resources: capture_resource_profile(),
        guard_summary,
        transcript_dir: transcript_dir.display().to_string(),
    }
}

#[async_trait::async_trait]
impl LlmClient for SystemLogLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let sid = req.session_id.unwrap_or("anon");
        let role_tag = parse_session_role(sid).to_string();
        let req_model = req.model.to_string();
        let prefix_stable = self.check_and_record_prefix(sid, &req);
        let input_items = req.input.len();
        let t0 = Instant::now();
        let res = self.inner.respond(req).await;
        let latency_ms = t0.elapsed().as_millis() as u64;
        let (pid, cid) = self.ids();
        let resp = match res {
            Ok(r) => r,
            Err(e) => {
                let seq = {
                    let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
                    t.failed_calls += 1;
                    t.llm_wait_ms += latency_ms;
                    t.llm_calls + t.failed_calls
                };
                let trace = LlmCallTrace {
                    seq, session: role_tag, session_id: sid.to_string(), model: req_model,
                    latency_ms, input_items, input_tokens: 0, cached_tokens: 0, cache_hit_pct: 0.0,
                    output_tokens: 0, reasoning_tokens: 0, cost_usd: 0.0, prefix_stable,
                    error: Some(e.to_string()),
                };
                self.traces.lock().push(trace.clone());
                self.log.record(pid, cid, SystemEventKind::LlmCall(trace));
                self.emit_live_summary();
                return Err(e);
            }
        };
        let (in_t, cached_t, out_t, reas_t) = (
            resp.input_tokens as usize,
            resp.cached_tokens as usize,
            resp.output_tokens as usize,
            resp.reasoning_tokens as usize,
        );
        let pct = if in_t == 0 { 0.0 } else { (cached_t as f64 / in_t as f64) * 100.0 };
        let seq = {
            let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
            t.llm_calls += 1;
            t.input_tokens += in_t;
            t.cached_tokens += cached_t;
            t.output_tokens += out_t;
            t.reasoning_tokens += reas_t;
            t.cost_usd += resp.cost_usd;
            t.llm_wait_ms += latency_ms;
            t.llm_calls
        };
        let trace = LlmCallTrace {
            seq, session: role_tag, session_id: sid.to_string(), model: resp.model.clone(),
            latency_ms, input_items, input_tokens: in_t, cached_tokens: cached_t,
            cache_hit_pct: (pct * 10.0).round() / 10.0, output_tokens: out_t,
            reasoning_tokens: reas_t, cost_usd: resp.cost_usd, prefix_stable, error: None,
        };
        self.traces.lock().push(trace.clone());
        self.log.record(pid, cid, SystemEventKind::LlmCall(trace));
        self.emit_live_summary();
        Ok(resp)
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        self.inner.model_caps(model).await
    }

    fn record_self_prune(&self) {
        self.totals.lock().unwrap_or_else(|e| e.into_inner()).self_prunes += 1;
        self.inner.record_self_prune();
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::SelfPrune {
            agent: "freehand".into(),
            session_id: String::new(),
            dropped_count: 0,
            tokens_saved: 0,
        });
        self.emit_live_summary();
    }

    fn record_guard_event(&self, ev: GuardEventRecord) {
        self.guard_events.lock().push(ev.clone());
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::ToolGuard(ev.clone()));
        self.inner.record_guard_event(ev);
    }

    async fn decide_noul_batch(
        &self,
        model: &str,
        state: Value,
        questions: &[(&str, &str, &str, &str)],
        session_id: Option<&str>,
    ) -> Result<Option<HashMap<String, f32>>> {
        let sid = session_id.unwrap_or("anon");
        let t0 = Instant::now();
        let out = self.inner.decide_noul_batch(model, state, questions, session_id).await;
        if matches!(out, Ok(None)) {
            return Ok(None);
        }
        let latency_ms = t0.elapsed().as_millis() as u64;
        let seq = {
            let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
            t.llm_calls += 1;
            t.decider_calls += 1;
            t.llm_wait_ms += latency_ms;
            t.llm_calls
        };
        let scores: BTreeMap<String, f32> = out
            .as_ref()
            .ok()
            .and_then(|o| o.as_ref())
            .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect())
            .unwrap_or_default();
        let err_str = out.as_ref().err().map(|e| e.to_string());
        let trace = LlmCallTrace {
            seq, session: parse_session_role(sid).to_string(), session_id: sid.to_string(),
            model: model.to_string(), latency_ms, input_items: questions.len(), input_tokens: 0,
            cached_tokens: 0, cache_hit_pct: 0.0, output_tokens: 0, reasoning_tokens: 0,
            cost_usd: 0.0, prefix_stable: None, error: err_str.clone(),
        };
        self.traces.lock().push(trace);
        let (pid, cid) = self.ids();
        self.log.record(pid, cid, SystemEventKind::DeciderCall {
            session: parse_session_role(sid).to_string(),
            session_id: sid.to_string(),
            model: model.to_string(),
            mode_count: questions.len(),
            latency_ms,
            scores,
            backend: "noul".into(),
            error: err_str,
        });
        self.emit_live_summary();
        out
    }

    async fn decide_noul(
        &self,
        model: &str,
        state: Value,
        instructions: &str,
        true_crit: &str,
        false_crit: &str,
        session_id: Option<&str>,
    ) -> Result<Option<(bool, f32)>> {
        let Some(map) = self
            .decide_noul_batch(model, state, &[("q", instructions, true_crit, false_crit)], session_id)
            .await?
        else {
            return Ok(None);
        };
        Ok(map.get("q").copied().map(|p| (p >= 0.5, p)))
    }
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
            Self::IntentStateUpdated { .. } => "intent_state_updated",
            Self::RunSummary(_) => "run_summary",
        }
    }

    pub fn agent_name(&self) -> Option<&str> {
        match self {
            Self::SandboxEvent { agent, .. }
            | Self::AgentTurn { agent, .. }
            | Self::ToolExec { agent, .. }
            | Self::SelfPrune { agent, .. } => Some(agent.as_str()),
            Self::ToolGuard(g) => Some(g.agent.as_str()),
            Self::LlmCall(c) => Some(c.session.as_str()),
            Self::DeciderCall { session, .. } => Some(session.as_str()),
            _ => None,
        }
    }
}

/// Streams structured `SystemEvent` records from a `system.jsonl` file using bounded memory
/// (retains at most `max_tail` matching events when `Some`, skipping truncated lines safely).
pub fn read_system_log_filtered(
    path: &Path,
    kind_filter: Option<&str>,
    agent_filter: Option<&str>,
    max_tail: Option<usize>,
) -> Result<Vec<SystemEvent>> {
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader};
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let cap = max_tail.unwrap_or(usize::MAX);
    let mut ring: VecDeque<SystemEvent> = VecDeque::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<SystemEvent>(trimmed) else {
            continue;
        };
        if let Some(kf) = kind_filter
            && !ev.kind.kind_name().eq_ignore_ascii_case(kf)
        {
            continue;
        }
        if let Some(af) = agent_filter
            && !ev
                .kind
                .agent_name()
                .is_some_and(|a| a.to_ascii_lowercase().contains(&af.to_ascii_lowercase()))
        {
            continue;
        }
        if cap == 0 {
            continue;
        }
        if ring.len() >= cap {
            ring.pop_front();
        }
        ring.push_back(ev);
    }
    Ok(ring.into_iter().collect())
}

/// Reads structured `SystemEvent` records from a `system.jsonl` file (skips truncated lines safely).
pub fn read_system_log(path: &Path) -> Result<Vec<SystemEvent>> {
    read_system_log_filtered(path, None, None, None)
}

/// Computes a human-readable aggregate summary from any `system.jsonl` file (used by `mochi log --summary`).
pub fn summarize_system_log(events: &[SystemEvent]) -> Value {
    let mut llm_calls = 0usize;
    let mut decider_calls = 0usize;
    let mut input_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut output_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut cost_usd = 0.0f64;
    let mut guards = Vec::new();
    let mut latest_summary: Option<RunSummary> = None;
    let mut startup_ms: Option<u64> = None;
    for ev in events {
        match &ev.kind {
            SystemEventKind::Startup { init_ms, .. } => startup_ms = Some(*init_ms),
            SystemEventKind::LlmCall(c) => {
                llm_calls += 1;
                input_tokens += c.input_tokens;
                cached_tokens += c.cached_tokens;
                output_tokens += c.output_tokens;
                reasoning_tokens += c.reasoning_tokens;
                cost_usd += c.cost_usd;
            }
            SystemEventKind::DeciderCall { .. } => decider_calls += 1,
            SystemEventKind::ToolGuard(g) => guards.push(g.clone()),
            SystemEventKind::RunSummary(s) => latest_summary = Some(s.clone()),
            _ => {}
        }
    }
    let cache_pct = if input_tokens == 0 {
        0.0
    } else {
        ((cached_tokens as f64 / input_tokens as f64) * 10000.0).round() / 100.0
    };
    serde_json::json!({
        "total_events": events.len(),
        "startup_ms": startup_ms,
        "llm_calls": llm_calls,
        "decider_calls": decider_calls,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_pct": cache_pct,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cost_usd": cost_usd,
        "guard_summary": GuardSummary::from_events(&guards),
        "latest_run_summary": latest_summary,
    })
}

#[cfg(unix)]
pub fn capture_resource_profile() -> ResourceProfile {
    let read_one = |who: libc::c_int| -> (f64, u64) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(who, &mut ru) } != 0 {
            return (0.0, 0);
        }
        let rss_mb = if cfg!(target_os = "macos") {
            ru.ru_maxrss as f64 / (1024.0 * 1024.0)
        } else {
            ru.ru_maxrss as f64 / 1024.0
        };
        let sec = (ru.ru_utime.tv_sec as i64).saturating_add(ru.ru_stime.tv_sec as i64).max(0) as u64;
        let usec = (ru.ru_utime.tv_usec as i64).saturating_add(ru.ru_stime.tv_usec as i64).max(0) as u64;
        let cpu_ms = sec.saturating_mul(1000).saturating_add(usec / 1000);
        ((rss_mb * 10.0).round() / 10.0, cpu_ms)
    };
    let (self_peak_rss_mb, self_cpu_ms) = read_one(libc::RUSAGE_SELF);
    let (children_peak_rss_mb, children_cpu_ms) = read_one(libc::RUSAGE_CHILDREN);
    ResourceProfile { self_peak_rss_mb, children_peak_rss_mb, self_cpu_ms, children_cpu_ms }
}

#[cfg(not(unix))]
pub fn capture_resource_profile() -> ResourceProfile {
    ResourceProfile::default()
}
