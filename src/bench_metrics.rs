use std::{collections::HashMap, fs, path::Path, sync::{Arc, Mutex}, time::Instant};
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
    pub model: String,
    pub latency_ms: u64,
    pub input_items: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub output_tokens: usize,
    pub cost_usd: f64,
    /// `None` on cold first call of a session; `Some(true)` if exact `(instructions, tools, prev_input)`
    /// prefix matched byte-for-byte; `Some(false)` if harness mutated an earlier prefix item!
    pub prefix_stable: Option<bool>,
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

#[derive(Default)]
struct PrefixSnapshot { inst_hash: [u8; 32], tools_hash: [u8; 32], item_hashes: Vec<[u8; 32]> }

/// Transparent `LlmClient` wrapper that accumulates exact token, per-call prompt-cache,
/// prefix-stability, latency, and cost telemetry across all agents.
pub struct CountingLlmClient {
    inner: Arc<dyn LlmClient>,
    totals: Arc<Mutex<TokenUsageTotals>>,
    traces: Mutex<Vec<LlmCallTrace>>,
    prefixes: Mutex<HashMap<String, PrefixSnapshot>>,
}

impl CountingLlmClient {
    pub fn new(inner: Arc<dyn LlmClient>) -> Self {
        Self::with_shared(inner, Arc::new(Mutex::new(TokenUsageTotals::default())))
    }

    pub fn with_shared(inner: Arc<dyn LlmClient>, totals: Arc<Mutex<TokenUsageTotals>>) -> Self {
        Self { inner, totals, traces: Mutex::new(Vec::new()), prefixes: Mutex::new(HashMap::new()) }
    }

    pub fn snapshot(&self) -> TokenUsageTotals { self.totals.lock().unwrap().clone() }
    pub fn traces(&self) -> Vec<LlmCallTrace> { self.traces.lock().unwrap().clone() }

    fn check_and_record_prefix(&self, sid: &str, req: &ResponseRequest<'_>) -> Option<bool> {
        let inst_hash = *blake3::hash(req.instructions.unwrap_or("").as_bytes()).as_bytes();
        let tools_json = serde_json::to_vec(req.tools).unwrap_or_default();
        let tools_hash = *blake3::hash(&tools_json).as_bytes();
        let item_hashes: Vec<[u8; 32]> = req.input.iter()
            .map(|it| *blake3::hash(&serde_json::to_vec(it).unwrap_or_default()).as_bytes()).collect();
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

#[async_trait::async_trait]
impl LlmClient for CountingLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let sid = req.session_id.unwrap_or("anon");
        let role_tag = sid.rsplit(':').next().unwrap_or(sid).to_string();
        let prefix_stable = self.check_and_record_prefix(sid, &req);
        let input_items = req.input.len();
        let t0 = Instant::now();
        let res = self.inner.respond(req).await;
        let latency_ms = t0.elapsed().as_millis() as u64;
        let resp = match res {
            Ok(r) => r,
            Err(e) => { self.totals.lock().unwrap().llm_wait_ms += latency_ms; return Err(e); }
        };
        let (in_t, cached_t, out_t) = (resp.input_tokens as usize, resp.cached_tokens as usize, resp.output_tokens as usize);
        let pct = if in_t == 0 { 0.0 } else { (cached_t as f64 / in_t as f64) * 100.0 };
        let seq = {
            let mut t = self.totals.lock().unwrap();
            t.llm_calls += 1; t.input_tokens += in_t; t.cached_tokens += cached_t;
            t.output_tokens += out_t; t.cost_usd += resp.cost_usd; t.llm_wait_ms += latency_ms;
            t.llm_calls
        };
        self.traces.lock().unwrap().push(LlmCallTrace {
            seq, session: role_tag, model: resp.model.clone(), latency_ms, input_items,
            input_tokens: in_t, cached_tokens: cached_t, cache_hit_pct: (pct * 10.0).round() / 10.0,
            output_tokens: out_t, cost_usd: resp.cost_usd, prefix_stable,
        });
        Ok(resp)
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> { self.inner.model_caps(model).await }

    async fn decide_noul(&self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str) -> Result<Option<(bool, f32)>> {
        let t0 = Instant::now();
        let out = self.inner.decide_noul(model, state, instructions, true_crit, false_crit).await;
        let mut t = self.totals.lock().unwrap();
        t.llm_calls += 1; t.llm_wait_ms += t0.elapsed().as_millis() as u64;
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchMetrics {
    pub outcome: String,
    pub model: String,
    pub turns: usize,
    pub self_prunes: usize,
    pub probes_total: usize,
    pub probes_passed: usize,
    pub llm_calls: usize,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub warm_cache_hit_pct: f64,
    pub prefix_breaks: usize,
    pub output_tokens: usize,
    pub cost_usd: f64,
    pub wall_sec: f64,
    pub timings: PhaseTimings,
    pub resources: ResourceProfile,
    pub calls: Vec<LlmCallTrace>,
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
        let (warm_in, warm_cached) = calls.iter().filter(|c| c.prefix_stable.is_some())
            .fold((0usize, 0usize), |(i, c), t| (i + t.input_tokens, c + t.cached_tokens));
        let warm_pct = if warm_in == 0 { 0.0 } else { ((warm_cached as f64 / warm_in as f64) * 1000.0).round() / 10.0 };
        let prefix_breaks = calls.iter().filter(|c| c.prefix_stable == Some(false)).count();
        Self {
            outcome, model, turns, self_prunes, probes_total, probes_passed,
            llm_calls: usage.llm_calls, input_tokens: usage.input_tokens, cached_tokens: usage.cached_tokens,
            cache_hit_pct: (usage.cache_hit_pct() * 100.0).round() / 100.0,
            warm_cache_hit_pct: warm_pct, prefix_breaks,
            output_tokens: usage.output_tokens, cost_usd: usage.cost_usd,
            wall_sec: (wall_ms as f64 / 10.0).round() / 100.0,
            timings: PhaseTimings {
                wall_ms, specifier_ms, executor_ms, llm_wait_ms: usage.llm_wait_ms,
                local_overhead_ms: wall_ms.saturating_sub(usage.llm_wait_ms),
            },
            resources: capture_resource_profile(), calls,
            transcript_dir: transcript_dir.display().to_string(),
        }
    }

    pub fn write_json(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[cfg(unix)]
pub fn capture_resource_profile() -> ResourceProfile {
    #[repr(C)] #[derive(Default, Copy, Clone)]
    struct Timeval { tv_sec: isize, tv_usec: i64 }
    #[repr(C)] #[derive(Default, Copy, Clone)]
    struct Rusage {
        ru_utime: Timeval, ru_stime: Timeval, ru_maxrss: isize, _pad: [isize; 13],
    }
    unsafe extern "C" { fn getrusage(who: i32, usage: *mut Rusage) -> i32; }
    let read_one = |who: i32| -> (f64, u64) {
        let mut ru = Rusage::default();
        if unsafe { getrusage(who, &mut ru) } != 0 { return (0.0, 0); }
        let rss_mb = if cfg!(target_os = "macos") {
            ru.ru_maxrss as f64 / (1024.0 * 1024.0)
        } else {
            ru.ru_maxrss as f64 / 1024.0
        };
        let cpu_ms = ((ru.ru_utime.tv_sec + ru.ru_stime.tv_sec).max(0) as u64) * 1000
            + ((ru.ru_utime.tv_usec + ru.ru_stime.tv_usec).max(0) as u64) / 1000;
        ((rss_mb * 10.0).round() / 10.0, cpu_ms)
    };
    let (self_peak_rss_mb, self_cpu_ms) = read_one(0);        // RUSAGE_SELF
    let (children_peak_rss_mb, children_cpu_ms) = read_one(-1); // RUSAGE_CHILDREN
    ResourceProfile { self_peak_rss_mb, children_peak_rss_mb, self_cpu_ms, children_cpu_ms }
}

#[cfg(not(unix))]
pub fn capture_resource_profile() -> ResourceProfile { ResourceProfile::default() }
