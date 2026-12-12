use std::{collections::HashMap, fs, path::{Path, PathBuf}, sync::{Arc, Mutex}, time::Instant};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::llm::{LlmClient, ModelCaps, ModelResponse, ResponseRequest};

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TokenUsageTotals {
    pub llm_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    #[serde(default)] pub reasoning_tokens: usize,
    #[serde(default)] pub failed_calls: usize,
    #[serde(default)] pub decider_calls: usize,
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
    pub seq: usize,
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
    /// `None` on cold first call of a session; `Some(true)` if exact `(instructions, tools, prev_input)`
    /// prefix matched byte-for-byte; `Some(false)` if harness mutated an earlier prefix item!
    pub prefix_stable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ResourceProfile {
    pub self_peak_rss_mb: f64, pub children_peak_rss_mb: f64, pub self_cpu_ms: u64, pub children_cpu_ms: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PhaseTimings {
    pub wall_ms: u64, pub specifier_ms: u64, pub executor_ms: u64, pub llm_wait_ms: u64, pub local_overhead_ms: u64,
}

#[derive(Default)]
struct PrefixSnapshot { inst_hash: [u8; 32], tools_hash: [u8; 32], item_hashes: Vec<[u8; 32]> }

struct LiveSink { path: PathBuf, started: Instant, model: String, transcript_dir: PathBuf }

/// Transparent `LlmClient` wrapper that accumulates exact token, reasoning-token, per-call prompt-cache,
/// prefix-stability, latency, error, and cost telemetry across all agents — flushing incrementally on every call.
pub struct CountingLlmClient {
    inner: Arc<dyn LlmClient>,
    totals: Arc<Mutex<TokenUsageTotals>>,
    traces: Mutex<Vec<LlmCallTrace>>,
    prefixes: Mutex<HashMap<String, PrefixSnapshot>>,
    live_sink: Option<LiveSink>,
}

impl CountingLlmClient {
    pub fn new(inner: Arc<dyn LlmClient>) -> Self {
        Self::with_shared(inner, Arc::new(Mutex::new(TokenUsageTotals::default())))
    }
    pub fn with_shared(inner: Arc<dyn LlmClient>, totals: Arc<Mutex<TokenUsageTotals>>) -> Self {
        Self { inner, totals, traces: Mutex::new(Vec::new()), prefixes: Mutex::new(HashMap::new()), live_sink: None }
    }
    pub fn with_live_sink(mut self, path: PathBuf, started: Instant, model: String, transcript_dir: PathBuf) -> Self {
        self.live_sink = Some(LiveSink { path, started, model, transcript_dir });
        self
    }

    pub fn snapshot(&self) -> TokenUsageTotals { self.totals.lock().unwrap().clone() }
    pub fn traces(&self) -> Vec<LlmCallTrace> { self.traces.lock().unwrap().clone() }

    fn flush_live(&self) {
        let Some(sink) = &self.live_sink else { return; };
        let usage = self.snapshot();
        let traces = self.traces();
        let m = BenchMetrics::build("in_progress".into(), sink.model.clone(), traces.len(), 0, 0, 0, &usage, traces, sink.started, 0, 0, &sink.transcript_dir);
        let _ = m.write_json(&sink.path);
    }

    fn check_and_record_prefix(&self, sid: &str, req: &ResponseRequest<'_>) -> Option<bool> {
        let inst_hash = *blake3::hash(req.instructions.unwrap_or("").as_bytes()).as_bytes();
        let tools_hash = *blake3::hash(&serde_json::to_vec(req.tools).unwrap_or_default()).as_bytes();
        let item_hashes: Vec<[u8; 32]> = req.input.iter().map(|it| *blake3::hash(&serde_json::to_vec(it).unwrap_or_default()).as_bytes()).collect();
        let mut map = self.prefixes.lock().unwrap();
        let stable = map.get(sid).map(|prev| {
            prev.inst_hash == inst_hash && prev.tools_hash == tools_hash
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

#[async_trait::async_trait]
impl LlmClient for CountingLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let sid = req.session_id.unwrap_or("anon");
        let role_tag = parse_session_role(sid).to_string();
        let req_model = req.model.to_string();
        let prefix_stable = self.check_and_record_prefix(sid, &req);
        let input_items = req.input.len();
        let t0 = Instant::now();
        let res = self.inner.respond(req).await;
        let latency_ms = t0.elapsed().as_millis() as u64;
        let resp = match res {
            Ok(r) => r,
            Err(e) => {
                let seq = { let mut t = self.totals.lock().unwrap(); t.failed_calls += 1; t.llm_wait_ms += latency_ms; t.llm_calls + t.failed_calls };
                self.traces.lock().unwrap().push(LlmCallTrace {
                    seq, session: role_tag, session_id: sid.to_string(), model: req_model, latency_ms, input_items,
                    input_tokens: 0, cached_tokens: 0, cache_hit_pct: 0.0, output_tokens: 0, reasoning_tokens: 0,
                    cost_usd: 0.0, prefix_stable, error: Some(e.to_string()),
                });
                self.flush_live();
                return Err(e);
            }
        };
        let (in_t, cached_t, out_t, reas_t) = (resp.input_tokens as usize, resp.cached_tokens as usize, resp.output_tokens as usize, resp.reasoning_tokens as usize);
        let pct = if in_t == 0 { 0.0 } else { (cached_t as f64 / in_t as f64) * 100.0 };
        let seq = {
            let mut t = self.totals.lock().unwrap();
            t.llm_calls += 1; t.input_tokens += in_t; t.cached_tokens += cached_t;
            t.output_tokens += out_t; t.reasoning_tokens += reas_t; t.cost_usd += resp.cost_usd; t.llm_wait_ms += latency_ms;
            t.llm_calls
        };
        self.traces.lock().unwrap().push(LlmCallTrace {
            seq, session: role_tag, session_id: sid.to_string(), model: resp.model.clone(), latency_ms, input_items,
            input_tokens: in_t, cached_tokens: cached_t, cache_hit_pct: (pct * 10.0).round() / 10.0,
            output_tokens: out_t, reasoning_tokens: reas_t, cost_usd: resp.cost_usd, prefix_stable, error: None,
        });
        self.flush_live();
        Ok(resp)
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.inner.model_caps(model).await }

    async fn decide_noul(&self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str, session_id: Option<&str>) -> Result<Option<(bool, f32)>> {
        let sid = session_id.unwrap_or("anon");
        let t0 = Instant::now();
        let out = self.inner.decide_noul(model, state, instructions, true_crit, false_crit, session_id).await;
        let latency_ms = t0.elapsed().as_millis() as u64;
        let seq = { let mut t = self.totals.lock().unwrap(); t.llm_calls += 1; t.decider_calls += 1; t.llm_wait_ms += latency_ms; t.llm_calls };
        self.traces.lock().unwrap().push(LlmCallTrace {
            seq, session: parse_session_role(sid).to_string(), session_id: sid.to_string(), model: model.to_string(), latency_ms, input_items: 1,
            input_tokens: 0, cached_tokens: 0, cache_hit_pct: 0.0, output_tokens: 0, reasoning_tokens: 0, cost_usd: 0.0,
            prefix_stable: None, error: out.as_ref().err().map(|e| e.to_string()),
        });
        self.flush_live();
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchMetrics {
    pub outcome: String, pub model: String, pub turns: usize, pub self_prunes: usize,
    pub probes_total: usize, pub probes_passed: usize, pub llm_calls: usize,
    #[serde(default)] pub failed_calls: usize, #[serde(default)] pub decider_calls: usize,
    pub input_tokens: usize, pub cached_tokens: usize, pub cache_hit_pct: f64,
    pub warm_cache_hit_pct: f64, pub prefix_breaks: usize, pub output_tokens: usize,
    #[serde(default)] pub reasoning_tokens: usize, pub cost_usd: f64, pub wall_sec: f64,
    pub timings: PhaseTimings, pub resources: ResourceProfile, pub calls: Vec<LlmCallTrace>,
    pub transcript_dir: String,
}

impl BenchMetrics {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        outcome: String, model: String, turns: usize, self_prunes: usize,
        probes_total: usize, probes_passed: usize, usage: &TokenUsageTotals,
        calls: Vec<LlmCallTrace>, started: Instant, specifier_ms: u64, executor_ms: u64,
        transcript_dir: &Path,
    ) -> Self {
        let wall_ms = started.elapsed().as_millis() as u64;
        let (warm_in, warm_cached) = calls.iter().filter(|c| c.error.is_none() && c.prefix_stable.is_some())
            .fold((0usize, 0usize), |(i, c), t| (i + t.input_tokens, c + t.cached_tokens));
        let warm_pct = if warm_in == 0 { 0.0 } else { ((warm_cached as f64 / warm_in as f64) * 1000.0).round() / 10.0 };
        let prefix_breaks = calls.iter().filter(|c| c.error.is_none() && c.prefix_stable == Some(false)).count();
        Self {
            outcome, model, turns, self_prunes, probes_total, probes_passed,
            llm_calls: usage.llm_calls, failed_calls: usage.failed_calls, decider_calls: usage.decider_calls,
            input_tokens: usage.input_tokens, cached_tokens: usage.cached_tokens,
            cache_hit_pct: (usage.cache_hit_pct() * 100.0).round() / 100.0,
            warm_cache_hit_pct: warm_pct, prefix_breaks,
            output_tokens: usage.output_tokens, reasoning_tokens: usage.reasoning_tokens, cost_usd: usage.cost_usd,
            wall_sec: (wall_ms as f64 / 10.0).round() / 100.0,
            timings: PhaseTimings { wall_ms, specifier_ms, executor_ms, llm_wait_ms: usage.llm_wait_ms, local_overhead_ms: wall_ms.saturating_sub(usage.llm_wait_ms) },
            resources: capture_resource_profile(), calls, transcript_dir: transcript_dir.display().to_string(),
        }
    }

    pub fn write_json(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

#[cfg(unix)]
pub fn capture_resource_profile() -> ResourceProfile {
    #[repr(C)] #[derive(Default, Copy, Clone)] struct Timeval { tv_sec: isize, tv_usec: i64 }
    #[repr(C)] #[derive(Default, Copy, Clone)] struct Rusage { ru_utime: Timeval, ru_stime: Timeval, ru_maxrss: isize, _pad: [isize; 13] }
    unsafe extern "C" { fn getrusage(who: i32, usage: *mut Rusage) -> i32; }
    let read_one = |who: i32| -> (f64, u64) {
        let mut ru = Rusage::default();
        if unsafe { getrusage(who, &mut ru) } != 0 { return (0.0, 0); }
        let rss_mb = if cfg!(target_os = "macos") { ru.ru_maxrss as f64 / (1024.0 * 1024.0) } else { ru.ru_maxrss as f64 / 1024.0 };
        let cpu_ms = ((ru.ru_utime.tv_sec + ru.ru_stime.tv_sec).max(0) as u64) * 1000 + ((ru.ru_utime.tv_usec + ru.ru_stime.tv_usec).max(0) as u64) / 1000;
        ((rss_mb * 10.0).round() / 10.0, cpu_ms)
    };
    let (self_peak_rss_mb, self_cpu_ms) = read_one(0);
    let (children_peak_rss_mb, children_cpu_ms) = read_one(-1);
    ResourceProfile { self_peak_rss_mb, children_peak_rss_mb, self_cpu_ms, children_cpu_ms }
}

#[cfg(not(unix))]
pub fn capture_resource_profile() -> ResourceProfile { ResourceProfile::default() }
