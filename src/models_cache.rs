use crate::config::UserSettings;
use crate::openai_types::ModelCaps;
use reqwest::Client;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

const CATALOG_TTL_SECS: u64 = 24 * 60 * 60;

pub fn cache_dir() -> PathBuf {
    std::env::var("MOCHI_CACHE_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| UserSettings::data_dir().join("cache"))
}

pub fn catalog_cache_path_for(endpoint: &str) -> PathBuf {
    let name = if endpoint.contains("opencode.ai") { "opencode_models.json" } else { "openrouter_models.json" };
    cache_dir().join(name)
}

pub fn catalog_cache_path() -> PathBuf { catalog_cache_path_for("https://openrouter.ai/api/v1/models") }

pub fn read_fresh_catalog(path: &std::path::Path, ttl: Duration) -> Option<HashMap<String, ModelCaps>> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let age = SystemTime::now().duration_since(modified).ok()?;
    if age > ttl { return None; }
    let bytes = fs::read(path).ok()?;
    let parsed: HashMap<String, ModelCaps> = serde_json::from_slice(&bytes).ok()?;
    if parsed.is_empty() { None } else { Some(parsed) }
}

pub fn write_catalog_atomic(path: &std::path::Path, map: &HashMap<String, ModelCaps>) {
    if map.is_empty() { return; }
    if let Some(parent) = path.parent() { let _ = fs::create_dir_all(parent); }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if let Ok(bytes) = serde_json::to_vec(map)
        && fs::write(&tmp, bytes).is_ok()
    {
        let _ = fs::rename(&tmp, path);
    }
}

async fn fetch_raw_models(http: &Client, endpoint: &str) -> anyhow::Result<Vec<ProviderModelInfo>> {
    let resp = http.get(endpoint).timeout(Duration::from_secs(6)).send().await?.error_for_status()?;
    Ok(resp.json::<ProviderModelsResp>().await?.data)
}

pub async fn load_or_fetch_catalog(http: &Client, endpoint: &str) -> HashMap<String, ModelCaps> {
    let is_public = endpoint.starts_with("https://openrouter.ai/") || endpoint.starts_with("https://opencode.ai/");
    let cache_path = catalog_cache_path_for(endpoint);
    if is_public && let Some(cached) = read_fresh_catalog(&cache_path, Duration::from_secs(CATALOG_TTL_SECS)) { return cached; }
    let mut out = HashMap::new();
    if let Ok(models) = fetch_raw_models(http, endpoint).await {
        for m in models {
            let (p_in, p_cr, p_cw) = m.prices();
            let cache_read_ratio = match (p_in, p_cr) { (Some(i), Some(c)) if i > 0.0 && c > 0.0 => ((c / i) as f32).clamp(0.05, 0.95), _ => 0.15 };
            out.insert(m.id.clone(), ModelCaps {
                context_length: m.context_len(), supports_cache_write: p_cw.is_some_and(|v| v > 0.0),
                supports_cache_read: p_cr.is_some_and(|v| v > 0.0), supports_tools: m.tools_supported(), cache_read_ratio,
            });
        }
        if is_public { write_catalog_atomic(&cache_path, &out); }
    }
    out
}

fn parse_price(raw: Option<&str>) -> Option<f64> { raw.and_then(|s| s.parse::<f64>().ok()) }

#[derive(Deserialize)] struct ProviderModelsResp { #[serde(default)] data: Vec<ProviderModelInfo> }
#[derive(Deserialize)]
struct ProviderModelInfo {
    id: String, #[serde(default)] name: Option<String>, #[serde(default)] context_length: Option<usize>, #[serde(default)] limit: Option<OcLimit>,
    #[serde(default)] pricing: Option<OpenRouterPricing>, #[serde(default)] cost: Option<OcCost>,
    #[serde(default)] supported_parameters: Vec<String>, #[serde(default)] capabilities: Option<OcCaps>,
}
impl ProviderModelInfo {
    fn context_len(&self) -> usize { self.context_length.or_else(|| self.limit.as_ref().and_then(|l| l.context)).unwrap_or(0) }
    fn tools_supported(&self) -> bool { self.supported_parameters.iter().any(|p| p == "tools") || self.capabilities.as_ref().and_then(|c| c.tools.as_ref()).is_some_and(|t| t.supported) }
    fn prices(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let or = self.pricing.as_ref();
        let oc = self.cost.as_ref().and_then(|c| c.text.as_ref()).and_then(|t| t.input.as_ref());
        (
            parse_price(or.and_then(|p| p.prompt.as_deref())).or_else(|| oc.and_then(|i| i.price)),
            parse_price(or.and_then(|p| p.input_cache_read.as_deref())).or_else(|| oc.and_then(|i| i.cache.as_ref()).and_then(|c| c.read)),
            parse_price(or.and_then(|p| p.input_cache_write.as_deref())).or_else(|| oc.and_then(|i| i.cache.as_ref()).and_then(|c| c.write)),
        )
    }
}
#[derive(Deserialize, Default)]
struct OpenRouterPricing { #[serde(default)] prompt: Option<String>, #[serde(default)] input_cache_read: Option<String>, #[serde(default)] input_cache_write: Option<String> }
#[derive(Deserialize)] struct OcLimit { #[serde(default)] context: Option<usize> }
#[derive(Deserialize)] struct OcCost { #[serde(default)] text: Option<OcCostText> }
#[derive(Deserialize)] struct OcCostText { #[serde(default)] input: Option<OcCostInput> }
#[derive(Deserialize)] struct OcCostInput { #[serde(default)] price: Option<f64>, #[serde(default)] cache: Option<OcCacheCost> }
#[derive(Deserialize)] struct OcCacheCost { #[serde(default)] read: Option<f64>, #[serde(default)] write: Option<f64> }
#[derive(Deserialize)] struct OcCaps { #[serde(default)] tools: Option<OcToolsCap> }
#[derive(Deserialize)] struct OcToolsCap { #[serde(default)] supported: bool }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption { pub id: String, pub context_label: String, pub free: bool, pub tag: String }

pub fn builtin_model_catalog_for(provider: &str) -> Vec<ModelOption> {
    use crate::config::*;
    if provider == "opencode" {
        return vec![
            ModelOption { id: OPENCODE_DECIDER_MODEL.into(), context_label: "64K".into(), free: true, tag: "Default Decision API".into() },
            ModelOption { id: OPENCODE_ORCHESTRATOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Orch/Spec VL".into() },
            ModelOption { id: OPENCODE_EXECUTOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Executor".into() },
            ModelOption { id: OPENCODE_RESEARCH_MODEL.into(), context_label: "262K".into(), free: true, tag: "Default Web Research".into() },
            ModelOption { id: "deepseek-v4.1-flash-free".into(), context_label: "256K".into(), free: true, tag: "Fast Chat Free".into() },
            ModelOption { id: "jev-1.14".into(), context_label: "64K".into(), free: false, tag: "Paid Decision API".into() },
            ModelOption { id: "muse-ember-1.0".into(), context_label: "1M".into(), free: false, tag: "Paid Responses API".into() },
            ModelOption { id: "gpt-6.1-sol".into(), context_label: "1M".into(), free: false, tag: "Paid Frontier".into() },
        ];
    }
    vec![
        ModelOption { id: DEFAULT_DECIDER_MODEL.into(), context_label: "S1".into(), free: true, tag: "Default Decision API".into() },
        ModelOption { id: DEFAULT_ORCHESTRATOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Orch/Spec".into() },
        ModelOption { id: DEFAULT_EXECUTOR_MODEL.into(), context_label: "1M".into(), free: true, tag: "Default Executor".into() },
        ModelOption { id: "nvidia/nemotron-3.5-lightning:free".into(), context_label: "1M".into(), free: true, tag: "Default Web Research".into() },
        ModelOption { id: "nvidia/nemotron-3.5-super-vl:free".into(), context_label: "1M".into(), free: true, tag: "Vision + Tools".into() },
        ModelOption { id: "anthropic/claude-sonnet-4".into(), context_label: "200K".into(), free: false, tag: "Paid Frontier".into() },
        ModelOption { id: "openai/gpt-4.1".into(), context_label: "1M".into(), free: false, tag: "Paid Frontier".into() },
    ]
}

pub async fn fetch_provider_catalog(provider: &str) -> anyhow::Result<Vec<ModelOption>> {
    use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENROUTER_MODELS_URL};
    let url = if provider == "opencode" { DEFAULT_OPENCODE_MODELS_URL } else { DEFAULT_OPENROUTER_MODELS_URL };
    let models = fetch_raw_models(&Client::new(), url).await?;
    let mut out = if provider == "opencode" { Vec::new() } else { vec![ModelOption { id: DEFAULT_DECIDER_MODEL.into(), context_label: "S1".into(), free: true, tag: "Decision API".into() }] };
    for m in models {
        let ctx = m.context_len();
        let context_label = if ctx >= 1_000_000 { format!("{}M", ctx / 1_000_000) } else if ctx >= 1000 { format!("{}K", ctx / 1000) } else { "-".into() };
        let free = m.id.ends_with(":free") || m.id.ends_with("-free") || m.prices().0 == Some(0.0);
        let tag = m.name.as_deref().unwrap_or("").chars().take(26).collect();
        out.push(ModelOption { id: m.id, context_label, free, tag });
    }
    out.sort_by(|a, b| b.free.cmp(&a.free).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}
