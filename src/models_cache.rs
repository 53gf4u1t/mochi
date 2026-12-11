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

pub fn catalog_cache_path() -> PathBuf {
    cache_dir().join("openrouter_models.json")
}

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
    let is_default_or = endpoint.starts_with("https://openrouter.ai/");
    let cache_path = catalog_cache_path();
    if is_default_or
        && let Some(cached) = read_fresh_catalog(&cache_path, Duration::from_secs(CATALOG_TTL_SECS))
    {
        return cached;
    }
    let mut out = HashMap::new();
    if let Ok(resp) = http.get(endpoint).timeout(Duration::from_secs(5)).send().await
        && resp.status().is_success()
        && let Ok(parsed) = resp.json::<OpenRouterModelsResp>().await
    {
        for m in parsed.data {
            let pricing = m.pricing.unwrap_or_default();
            let (p_in, p_cr) = (parse_price(pricing.prompt.as_deref()), parse_price(pricing.input_cache_read.as_deref()));
            let cache_read_ratio = match (p_in, p_cr) {
                (Some(i), Some(c)) if i > 0.0 && c > 0.0 => ((c / i) as f32).clamp(0.05, 0.95),
                _ => 0.15,
            };
            out.insert(m.id, ModelCaps {
                context_length: m.context_length.unwrap_or(0),
                supports_cache_write: parse_price(pricing.input_cache_write.as_deref()).is_some_and(|v| v > 0.0),
                supports_cache_read: p_cr.is_some_and(|v| v > 0.0),
                supports_tools: m.supported_parameters.iter().any(|p| p == "tools"),
                cache_read_ratio,
            });
        }
        if is_default_or { write_catalog_atomic(&cache_path, &out); }
    }
    out
}

fn parse_price(raw: Option<&str>) -> Option<f64> { raw.and_then(|s| s.parse::<f64>().ok()) }

#[derive(Deserialize)]
struct OpenRouterModelsResp { #[serde(default)] data: Vec<OpenRouterModelInfo> }
#[derive(Deserialize)]
struct OpenRouterModelInfo {
    id: String, #[serde(default)] context_length: Option<usize>,
    #[serde(default)] pricing: Option<OpenRouterPricing>, #[serde(default)] supported_parameters: Vec<String>,
}
#[derive(Deserialize, Default)]
struct OpenRouterPricing {
    #[serde(default)] prompt: Option<String>,
    #[serde(default)] input_cache_read: Option<String>,
    #[serde(default)] input_cache_write: Option<String>,
}
