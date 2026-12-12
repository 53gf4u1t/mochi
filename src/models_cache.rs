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

pub async fn load_or_fetch_catalog(http: &Client, endpoint: &str) -> HashMap<String, ModelCaps> {
    let is_public = endpoint.starts_with("https://openrouter.ai/") || endpoint.starts_with("https://opencode.ai/");
    let cache_path = catalog_cache_path_for(endpoint);
    if is_public
        && let Some(cached) = read_fresh_catalog(&cache_path, Duration::from_secs(CATALOG_TTL_SECS))
    {
        return cached;
    }
    let mut out = HashMap::new();
    if let Ok(resp) = http.get(endpoint).timeout(Duration::from_secs(5)).send().await
        && resp.status().is_success()
        && let Ok(parsed) = resp.json::<ProviderModelsResp>().await
    {
        for m in parsed.data {
            let pricing = m.pricing.unwrap_or_default();
            let oc_in = m.cost.as_ref().and_then(|c| c.text.as_ref()).and_then(|t| t.input.as_ref());
            let p_in = parse_price(pricing.prompt.as_deref()).or_else(|| oc_in.and_then(|i| i.price));
            let p_cr = parse_price(pricing.input_cache_read.as_deref()).or_else(|| oc_in.and_then(|i| i.cache.as_ref()).and_then(|c| c.read));
            let p_cw = parse_price(pricing.input_cache_write.as_deref()).or_else(|| oc_in.and_then(|i| i.cache.as_ref()).and_then(|c| c.write));
            let cache_read_ratio = match (p_in, p_cr) {
                (Some(i), Some(c)) if i > 0.0 && c > 0.0 => ((c / i) as f32).clamp(0.05, 0.95),
                _ => 0.15,
            };
            let ctx = m.context_length.or_else(|| m.limit.and_then(|l| l.context)).unwrap_or(0);
            let tools_ok = m.supported_parameters.iter().any(|p| p == "tools")
                || m.capabilities.and_then(|c| c.tools).is_some_and(|t| t.supported);
            out.insert(m.id, ModelCaps {
                context_length: ctx,
                supports_cache_write: p_cw.is_some_and(|v| v > 0.0),
                supports_cache_read: p_cr.is_some_and(|v| v > 0.0),
                supports_tools: tools_ok,
                cache_read_ratio,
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
    id: String, #[serde(default)] context_length: Option<usize>, #[serde(default)] limit: Option<OcLimit>,
    #[serde(default)] pricing: Option<OpenRouterPricing>, #[serde(default)] cost: Option<OcCost>,
    #[serde(default)] supported_parameters: Vec<String>, #[serde(default)] capabilities: Option<OcCaps>,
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
    let val: serde_json::Value = Client::builder().timeout(Duration::from_secs(6)).build()?.get(url).send().await?.json().await?;
    let mut out = if provider == "opencode" { Vec::new() } else { vec![ModelOption { id: DEFAULT_DECIDER_MODEL.into(), context_label: "S1".into(), free: true, tag: "Decision API".into() }] };
    if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
        for m in arr {
            let Some(id) = m.get("id").and_then(|v| v.as_str()) else { continue; };
            let ctx = m.get("context_length").or_else(|| m.pointer("/limit/context")).and_then(|v| v.as_u64()).unwrap_or(0);
            let context_label = if ctx >= 1_000_000 { format!("{}M", ctx / 1_000_000) } else if ctx >= 1000 { format!("{}K", ctx / 1000) } else { "-".into() };
            let free = id.ends_with(":free") || id.ends_with("-free") || m.pointer("/pricing/prompt").and_then(|v| v.as_str()).is_some_and(|p| p == "0") || m.pointer("/cost/text/input/price").and_then(|v| v.as_f64()).is_some_and(|p| p == 0.0);
            let tag = m.get("name").and_then(|v| v.as_str()).unwrap_or("").chars().take(26).collect();
            out.push(ModelOption { id: id.into(), context_label, free, tag });
        }
    }
    out.sort_by(|a, b| b.free.cmp(&a.free).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}
