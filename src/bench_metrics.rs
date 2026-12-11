use std::{fs, path::Path, sync::{Arc, Mutex}, time::Instant};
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
}

impl TokenUsageTotals {
    pub fn cache_hit_pct(&self) -> f64 {
        if self.input_tokens == 0 { 0.0 } else { (self.cached_tokens as f64 / self.input_tokens as f64) * 100.0 }
    }
}

/// Transparent `LlmClient` wrapper that accumulates exact token, cache-hit, and cost telemetry
/// across Specifier, Executors, WebResearchAgent, and Decider calls for benchmark reporting.
pub struct CountingLlmClient {
    inner: Arc<dyn LlmClient>,
    totals: Arc<Mutex<TokenUsageTotals>>,
}

impl CountingLlmClient {
    pub fn new(inner: Arc<dyn LlmClient>) -> Self {
        Self::with_shared(inner, Arc::new(Mutex::new(TokenUsageTotals::default())))
    }

    pub fn with_shared(inner: Arc<dyn LlmClient>, totals: Arc<Mutex<TokenUsageTotals>>) -> Self {
        Self { inner, totals }
    }

    pub fn snapshot(&self) -> TokenUsageTotals {
        self.totals.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl LlmClient for CountingLlmClient {
    async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
        let resp = self.inner.respond(req).await?;
        let mut t = self.totals.lock().unwrap();
        t.llm_calls += 1;
        t.input_tokens += resp.input_tokens as usize;
        t.cached_tokens += resp.cached_tokens as usize;
        t.output_tokens += resp.output_tokens as usize;
        t.cost_usd += resp.cost_usd;
        Ok(resp)
    }

    async fn model_caps(&self, model: &str) -> Option<ModelCaps> {
        self.inner.model_caps(model).await
    }

    async fn decide_noul(
        &self, model: &str, state: Value, instructions: &str, true_crit: &str, false_crit: &str,
    ) -> Result<Option<(bool, f32)>> {
        self.totals.lock().unwrap().llm_calls += 1;
        self.inner.decide_noul(model, state, instructions, true_crit, false_crit).await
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
    pub output_tokens: usize,
    pub cost_usd: f64,
    pub wall_sec: f64,
    pub transcript_dir: String,
}

impl BenchMetrics {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        outcome: String, model: String, turns: usize, self_prunes: usize,
        probes_total: usize, probes_passed: usize, usage: &TokenUsageTotals,
        started: Instant, transcript_dir: &Path,
    ) -> Self {
        Self {
            outcome, model, turns, self_prunes, probes_total, probes_passed,
            llm_calls: usage.llm_calls, input_tokens: usage.input_tokens,
            cached_tokens: usage.cached_tokens, cache_hit_pct: (usage.cache_hit_pct() * 100.0).round() / 100.0,
            output_tokens: usage.output_tokens, cost_usd: usage.cost_usd,
            wall_sec: (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            transcript_dir: transcript_dir.display().to_string(),
        }
    }

    pub fn write_json(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}
